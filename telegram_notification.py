import os
import asyncio
import glob
import logging
import time
import shutil
import json
import re
from datetime import datetime

from telegram import InlineKeyboardMarkup, InlineKeyboardButton, InputMediaPhoto
import telegram.error
from telegram.helpers import escape_markdown

logger = logging.getLogger()

VIDEO_FOLDER = os.getenv("VIDEO_FOLDER")
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

KEEP_HIGHLIGHTS_CLIPS = os.getenv("KEEP_HIGHLIGHTS_CLIPS", "true").strip().lower() in ("true", "1", "yes")

# A single event frame (no_person / no_significant_motion) is sent as a photo with the LLM
# description as its caption. Telegram re-compresses photos for display anyway, so we downscale
# the ~2.5 MB 4K frame to a sane size before sending (the on-disk frame is left full-res for the
# dashboard). Telegram's hard caption limit is 1024 chars; we clamp to it as a safety net.
TELEGRAM_FRAME_MAX_DIM = int(os.getenv("TELEGRAM_FRAME_MAX_DIM", "1920"))  # longest side; 0 disables
TELEGRAM_FRAME_JPEG_QUALITY = int(os.getenv("TELEGRAM_FRAME_JPEG_QUALITY", "88"))
TELEGRAM_CAPTION_MAX_CHARS = 1024

# Send the representative event frame as a photo (with the description as caption). When false, the
# description is delivered as a grouped text message instead — no image.
SEND_INSIGNIFICANT_FRAMES = os.getenv("SEND_INSIGNIFICANT_FRAMES", "true").strip().lower() in ("true", "1", "yes")


def _downscaled_jpeg_bytes(path: str) -> bytes:
    """Return JPEG bytes of the frame, downscaled to TELEGRAM_FRAME_MAX_DIM on the longest side.

    Telegram downscales/recompresses photos for display regardless, so shrinking a 4K frame here
    cuts the upload from ~2.5 MB to a few hundred KB with no visible loss. Falls back to the raw
    file bytes on any error (or when downscaling is disabled / the frame is already small enough).
    """
    try:
        if TELEGRAM_FRAME_MAX_DIM > 0:
            import cv2
            img = cv2.imread(path)
            if img is not None:
                h, w = img.shape[:2]
                scale = TELEGRAM_FRAME_MAX_DIM / max(h, w)
                if scale < 1.0:
                    img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
                ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, TELEGRAM_FRAME_JPEG_QUALITY])
                if ok:
                    return buf.tobytes()
    except Exception as e:
        logger.warning(f"Frame downscale failed for {path}: {e}; sending original.")
    with open(path, "rb") as f:
        return f.read()


def _truncate_caption(text: str, limit: int = TELEGRAM_CAPTION_MAX_CHARS) -> str:
    """Clamp a caption to Telegram's limit, cutting at a word boundary with an ellipsis."""
    if not text or len(text) <= limit:
        return text
    cut = text[: limit - 1]
    sp = cut.rfind(" ")
    if sp > limit * 0.6:  # only break on a space if it isn't too far back
        cut = cut[:sp]
    return cut.rstrip() + "…"

# --- State for Grouping "No Motion" Messages ---
# These are safe to use as module-level globals because the executor has max_workers=1,
# ensuring sequential processing and preventing race conditions.
no_motion_group_message_id = None
no_motion_grouped_videos = []

# --- NEW: Add a lock for Telegram message grouping ---
telegram_lock = asyncio.Lock()

# Mapping of sent full video messages to their source file paths
video_message_map = {}
message_map_lock = asyncio.Lock()

# Persistent mapping storage
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_TEMP_DIR = os.path.join(_SCRIPT_DIR, "temp")
_MAP_FILE_PATH = os.path.join(_TEMP_DIR, "message_map.json")
_GROUP_FILE_PATH = os.path.join(_TEMP_DIR, "no_motion_group.json")

# REID gallery destination path
REID_GALLERY_PATH = os.getenv("REID_GALLERY_PATH", os.path.join(_SCRIPT_DIR, "person_of_interest"))
REID_NEGATIVE_GALLERY_PATH = os.getenv("REID_NEGATIVE_GALLERY_PATH", os.path.join(_SCRIPT_DIR, "person_of_interest_negative"))
from path_utils import parse_datetime_from_path


def today_yyyymmdd() -> str:
    try:
        return datetime.now().strftime("%Y%m%d")
    except Exception:
        return time.strftime("%Y%m%d")


def entry_yyyymmdd(entry: object, video_path: str | None = None) -> str | None:
    """Best-effort date for a mapped Telegram message.

    Prefer explicit sent-day stored in `video_message_map`, fall back to video timestamp.
    """
    try:
        if isinstance(entry, dict):
            sent_day = entry.get("sent_yyyymmdd") or entry.get("sent_day") or entry.get("sent_date")
            if isinstance(sent_day, str) and re.fullmatch(r"\d{8}", sent_day):
                return sent_day
            sent_ts = entry.get("sent_ts") or entry.get("sent_timestamp")
            if isinstance(sent_ts, (int, float)):
                return datetime.fromtimestamp(sent_ts).strftime("%Y%m%d")
            if isinstance(sent_ts, str) and sent_ts.isdigit():
                return datetime.fromtimestamp(int(sent_ts)).strftime("%Y%m%d")
    except Exception:
        pass

    # Backward-compatibility / best-effort fallback
    try:
        if video_path:
            dt = parse_datetime_from_path(video_path)
            if dt:
                return dt.strftime("%Y%m%d")
    except Exception:
        pass
    return None

def _resolve_reid_daily_dir(video_path: str) -> str | None:
    """Resolve the daily crops directory (temp/YYYYMMDD) for a given video."""
    try:
        dt = parse_datetime_from_path(video_path)
        yyyymmdd = dt.strftime("%Y%m%d") if dt else None
        if not yyyymmdd:
            parts = re.split(r"[\\/]", video_path)
            parent_folder = parts[-2] if len(parts) >= 2 else ""
            m = re.search(r"(\d{8})(\d{2})", parent_folder)
            if m:
                yyyymmdd = m.group(1)
        if not yyyymmdd:
            return None
        return os.path.join(_TEMP_DIR, yyyymmdd)
    except Exception:
        return None


def compute_reid_paths_multi(video_path: str, file_basename: str, k: int = 3, gallery_path: str | None = None, matched_only: bool = False):
    """Compute (src,dst) pairs for bestN crops to copy/remove.

    Derives date from the actual video path using `parse_datetime_from_path`,
    supporting both legacy and new formats. Looks up files via glob so both
    matched-person crops (`_reid_best{idx}_m.jpg`) and unmarked crops
    (`_reid_best{idx}.jpg`) are found.

    Supports both positive and negative galleries via `gallery_path`.
    If `gallery_path` is None, defaults to REID_GALLERY_PATH.

    Args:
        matched_only: If True, return only crops with the `_m` suffix (matched
            person). Used by AUTO_CONFIRM to avoid showing crops of bystanders
            when multiple people crossed the gate.
    """
    results = []
    try:
        daily_dir = _resolve_reid_daily_dir(video_path)
        if not daily_dir:
            return results

        base, _ = os.path.splitext(file_basename)
        pattern = os.path.join(daily_dir, f"{base}_reid_best*.jpg")
        files = sorted(glob.glob(pattern))
        if matched_only:
            files = [f for f in files if f.lower().endswith("_m.jpg")]
        # Limit to k entries (sorted alphabetically puts lower indices first,
        # and matched crops — saved with lower indices — come before others).
        files = files[: max(1, int(k))]
        for src_file in files:
            dst_file = os.path.join(gallery_path or REID_GALLERY_PATH, os.path.basename(src_file))
            results.append((src_file, dst_file))
    except Exception:
        return results
    return results


def _parse_mode_payload(callback_raw: str, legacy_prefix: str, compact_prefix: str):
    """Parse callback payload with optional mode prefix.

    Supports both forms:
    - legacy: <legacy_prefix><path>
    - extended/compact: <legacy|compact><m|a>:<path>
    """
    if not isinstance(callback_raw, str):
        return None, None

    payload = None
    if callback_raw.startswith(legacy_prefix):
        payload = callback_raw[len(legacy_prefix):]
    elif callback_raw.startswith(compact_prefix):
        payload = callback_raw[len(compact_prefix):]
    else:
        return None, None

    mode = "all"
    rel = payload
    if payload.startswith("m:"):
        mode = "matched"
        rel = payload[2:]
    elif payload.startswith("a:"):
        mode = "all"
        rel = payload[2:]

    if not rel:
        return None, None
    return mode, rel


def _build_mode_callback(callback_file_rel: str, mode: str, compact_prefix: str) -> str:
    """Build compact mode callback data for Telegram's 64-byte limit."""
    tag = "m" if mode == "matched" else "a"
    return f"{compact_prefix}{tag}:{callback_file_rel.replace(os.path.sep, '/')}"


def load_message_map_from_disk():
    try:
        if os.path.exists(_MAP_FILE_PATH):
            with open(_MAP_FILE_PATH, 'r', encoding='utf-8') as f:
                data = json.load(f)
                if isinstance(data, dict):
                    return data
    except Exception as e:
        logger.warning(f"Failed to load message map: {e}")
    return {}

def save_message_map_to_disk():
    try:
        os.makedirs(_TEMP_DIR, exist_ok=True)
        # Prune to keep only the latest 400 entries
        try:
            if len(video_message_map) > 400:
                # preserve insertion order; pop oldest
                keys = list(video_message_map.keys())
                for k in keys[: len(video_message_map) - 200]:
                    video_message_map.pop(k, None)
        except Exception:
            pass
        with open(_MAP_FILE_PATH, 'w', encoding='utf-8') as f:
            json.dump(video_message_map, f, ensure_ascii=False)
    except Exception as e:
        logger.warning(f"Failed to save message map: {e}")

# Initialize mapping from disk on import
video_message_map.update(load_message_map_from_disk())

# --- Persistent state for 'no motion' group ---
def load_group_state_from_disk():
    try:
        if os.path.exists(_GROUP_FILE_PATH):
            with open(_GROUP_FILE_PATH, 'r', encoding='utf-8') as f:
                data = json.load(f)
                if isinstance(data, dict):
                    mid = data.get("message_id")
                    vids = data.get("videos")
                    if isinstance(vids, list):
                        return {"message_id": mid, "videos": vids}
    except Exception as e:
        logger.warning(f"Failed to load no-motion group state: {e}")
    return {"message_id": None, "videos": []}

def save_group_state_to_disk(message_id, videos):
    try:
        os.makedirs(_TEMP_DIR, exist_ok=True)
        payload = {"message_id": message_id, "videos": videos}
        with open(_GROUP_FILE_PATH, 'w', encoding='utf-8') as f:
            json.dump(payload, f, ensure_ascii=False)
    except Exception as e:
        logger.warning(f"Failed to save no-motion group state: {e}")

# Initialize no-motion group state from disk on import
try:
    _grp = load_group_state_from_disk()
    no_motion_group_message_id = _grp.get("message_id")
    no_motion_grouped_videos = _grp.get("videos") or []
    if no_motion_group_message_id and not isinstance(no_motion_group_message_id, int):
        # Guard against unexpected types
        try:
            no_motion_group_message_id = int(no_motion_group_message_id)
        except Exception:
            no_motion_group_message_id = None
except Exception as e:
    logger.warning(f"Failed to initialize no-motion group state: {e}")

async def reaction_callback(update, context):
    """
    Handles message reaction updates. If a user reacts with 🤔 to a full video
    message sent via the "Глянути" button, copy that video to temp/training for
    further analysis.
    """
    mr = getattr(update, "message_reaction", None)
    if not mr:
        return

    try:
        new_reactions = getattr(mr, "new_reaction", None) or []
    except Exception:
        new_reactions = []
    # Also capture removed reactions (old_reaction) to handle suffix append on removal
    try:
        old_reactions = getattr(mr, "old_reaction", None) or []
    except Exception:
        old_reactions = []

    # Determine reaction types present
    has_thinking = False
    has_shrug = False
    has_up = False
    has_down = False
    for r in new_reactions:
        emoji = getattr(r, "emoji", None)
        if emoji == "🤔":
            has_thinking = True
        elif isinstance(emoji, str) and emoji.startswith("🤷"):
            # Covers man/woman shrugging variations
            has_shrug = True
        elif emoji == "👍":
            has_up = True
        elif emoji == "👎":
            has_down = True
    # Detect removal of thumbs up/down/shrug
    removed_up = any(getattr(r, "emoji", None) == "👍" for r in old_reactions)
    removed_down = any(getattr(r, "emoji", None) == "👎" for r in old_reactions)
    removed_shrug = any(isinstance(getattr(r, "emoji", None), str) and getattr(r, "emoji", None).startswith("🤷") for r in old_reactions)

    message_id = getattr(mr, "message_id", None)
    chat = getattr(mr, "chat", None)
    chat_id = getattr(chat, "id", None)

    # Find mapped video path
    key = f"{chat_id}:{message_id}"
    entry = video_message_map.get(key)
    if isinstance(entry, str):
        # Backward compatibility: only path stored
        video_path = entry
        # Reconstruct base caption
        if video_path.startswith(os.path.join(VIDEO_FOLDER, '')):
            rel = video_path[len(os.path.join(VIDEO_FOLDER, '')):].replace(os.path.sep, '/')
        else:
            rel = os.path.basename(video_path)
        caption = f"Осьо відео `{escape_markdown(rel, version=2)}`"
        entry = {"path": video_path, "caption": caption, "sent_yyyymmdd": entry_yyyymmdd({}, video_path=video_path)}
        video_message_map[key] = entry
    else:
        video_path = entry.get("path") if entry else None
        caption = entry.get("caption") if entry else None
    if not video_path:
        try:
            all_rs = []
            all_rs.extend([r for r in new_reactions if getattr(r, "emoji", None)])
            all_rs.extend([r for r in old_reactions if getattr(r, "emoji", None)])
            emojis_str = ",".join([getattr(r, "emoji", "?") for r in all_rs]) or "unknown"
        except Exception:
            emojis_str = "unknown"
        logger.warning(f"[unknown] Reaction(s) {emojis_str} received for message {message_id}, but no video mapping found.")
        return

    file_basename = os.path.basename(video_path)

    # Only gate thumbs up/down actions to current-day messages.
    # Thinking/shrug actions should still work for older messages.
    try:
        thumbs_action = bool(has_up or has_down or removed_up or removed_down)
        if thumbs_action:
            entry_day = entry_yyyymmdd(entry, video_path=video_path)
            if entry_day != today_yyyymmdd():
                logger.debug(f"[{file_basename}] Ignoring 👍/👎 reactions for non-today message_id={message_id} (day={entry_day}).")
                has_up = False
                has_down = False
                removed_up = False
                removed_down = False
    except Exception:
        # If we can't validate day, safest is to skip thumbs side-effects.
        has_up = False
        has_down = False
        removed_up = False
        removed_down = False

    # Determine parse mode for caption edits
    parse_mode = None
    if isinstance(entry, dict):
        parse_mode = entry.get("mode")
    if not parse_mode:
        parse_mode = 'MarkdownV2' if (caption and caption.startswith("Осьо відео ")) else 'Markdown'

    # Preserve inline button if present (significant-motion messages use Markdown + "Глянути")
    reply_markup = None
    try:
        if parse_mode == 'Markdown' and video_path:
            safe_video_folder = os.path.join(VIDEO_FOLDER, '') if VIDEO_FOLDER else None
            if safe_video_folder and video_path.startswith(safe_video_folder):
                callback_file = video_path[len(safe_video_folder):].replace(os.path.sep, '/')
            else:
                callback_file = os.path.basename(video_path)
            reply_markup = InlineKeyboardMarkup([[InlineKeyboardButton("Глянути", callback_data=callback_file)]])
    except Exception:
        reply_markup = None

    # Apply actions based on reactions
    new_caption = caption or ""
    # REID gallery sync: remove on thumbs removal, copy on thumbs present (supports multiple best crops)
    try:
        pairs = []
        if has_up or has_down or removed_up or removed_down:
            pairs = compute_reid_paths_multi(video_path, file_basename, k=3)
        if pairs:
            if removed_up or removed_down:
                for _src, dst in pairs:
                    try:
                        if os.path.exists(dst):
                            os.remove(dst)
                            logger.info(f"[{file_basename}] REID gallery frame removed: {dst}")
                    except Exception as e:
                        logger.warning(f"[{file_basename}] Failed to remove REID gallery frame: {e}")
            if has_up or has_down:
                # Instead of immediate copy, send crops for review and a confirm button
                try:
                    media_group = []
                    for src, _dst in pairs:
                        try:
                            if os.path.exists(src):
                                with open(src, 'rb') as photo_file:
                                    media_group.append(InputMediaPhoto(media=photo_file.read()))
                            else:
                                logger.debug("[%s] REID source not found for review: %s", file_basename, src)
                        except Exception as e:
                            logger.warning(f"[{file_basename}] Failed to read REID crop {src}: {e}")

                    reply_target_message_id = None
                    sent_media_group = False
                    if media_group:
                        try:
                            media_msgs = await context.bot.send_media_group(
                                chat_id=chat_id,
                                media=media_group,
                                reply_to_message_id=message_id
                            )
                            try:
                                if (isinstance(media_msgs, (list, tuple)) and len(media_msgs) > 0):
                                    reply_target_message_id = getattr(media_msgs[-1], 'message_id', None)
                                    sent_media_group = reply_target_message_id is not None
                                    logger.debug(f"[{file_basename}] Will reply to media group message_id={reply_target_message_id} (original={message_id}).")
                                else:
                                    logger.info(f"[{file_basename}] media_msgs is not a non-empty list/tuple; skipping reply.")
                            except Exception as e:
                                logger.warning(f"[{file_basename}] Exception extracting reply_target_message_id: {e}")
                                reply_target_message_id = None
                            logger.info(f"[{file_basename}] Sent {len(media_group)} REID crops for review.")
                        except Exception as e:
                            logger.warning(f"[{file_basename}] Failed to send review crops: {e}")

                        # Build confirm button referencing the video path
                        try:
                            safe_video_folder = os.path.join(VIDEO_FOLDER, '') if VIDEO_FOLDER else None
                            if safe_video_folder and video_path.startswith(safe_video_folder):
                                callback_file = video_path[len(safe_video_folder):].replace(os.path.sep, '/')
                            else:
                                callback_file = os.path.basename(video_path)
                            confirm_markup = InlineKeyboardMarkup(
                                [[
                                    InlineKeyboardButton("100%", callback_data=_build_mode_callback(callback_file, "all", compact_prefix="C:")),
                                    InlineKeyboardButton("Та нє", callback_data=f"DECLINE:{callback_file}")
                                ]]
                            )
                            if sent_media_group and reply_target_message_id:
                                await context.bot.send_message(
                                    chat_id=chat_id,
                                    text="Точняк?",
                                    reply_markup=confirm_markup,
                                    reply_to_message_id=reply_target_message_id
                                )
                                logger.info(f"[{file_basename}] Sent confirmation prompt for REID crops.")
                            else:
                                logger.info(f"[{file_basename}] Skipping confirmation prompt: no crops sent.")
                        except Exception as e:
                            logger.warning(f"[{file_basename}] Failed to send confirmation prompt: {e}")
                except Exception as e:
                    logger.warning(f"[{file_basename}] Unexpected error preparing review step: {e}")
        # Remove from negative gallery on shrug removal
        if removed_shrug:
            try:
                neg_pairs_rm = compute_reid_paths_multi(video_path, file_basename, k=3, gallery_path=REID_NEGATIVE_GALLERY_PATH)
                for _src, dst in neg_pairs_rm:
                    try:
                        if os.path.exists(dst):
                            os.remove(dst)
                            logger.info(f"[{file_basename}] NEGATIVE gallery frame removed: {dst}")
                    except Exception as e:
                        logger.warning(f"[{file_basename}] Failed to remove NEGATIVE gallery frame: {e}")
            except Exception as e:
                logger.warning(f"[{file_basename}] Unexpected error preparing NEGATIVE gallery removal: {e}")
        # Copy to negative gallery on shrug reaction
        if has_shrug:
            try:
                os.makedirs(REID_NEGATIVE_GALLERY_PATH, exist_ok=True)
            except Exception:
                pass
            neg_pairs = compute_reid_paths_multi(video_path, file_basename, k=3, gallery_path=REID_NEGATIVE_GALLERY_PATH)
            for src, dst in neg_pairs:
                try:
                    if os.path.exists(src):
                        shutil.copy2(src, dst)
                        logger.info(f"[{file_basename}] REID frame copied to NEGATIVE gallery: {dst}")
                    else:
                        logger.debug("[%s] REID source not found for negative copy: %s", file_basename, src)
                except Exception as e:
                    logger.warning(f"[{file_basename}] Failed to copy REID frame to negative gallery: {e}")
    except Exception as e:
        logger.warning(f"[{file_basename}] Unexpected error during REID gallery sync: {e}")

    if has_up:
        logger.info(f"[{file_basename}] Reaction detected: object went away.")
        if parse_mode == 'MarkdownV2':
            new_caption = (new_caption or "") + " \\- *Юху\\!*"
        else:
            new_caption = (new_caption or "") + " - *Юху!*"
    if has_down:
        logger.info(f"[{file_basename}] Reaction detected: object came back.")
        if parse_mode == 'MarkdownV2':
            new_caption = (new_caption or "") + " \\- *Ex\\.\\.\\.*"
        else:
            new_caption = (new_caption or "") + " - *Ex...*"
    if has_thinking:
        logger.info(f"[{file_basename}] Reaction detected: video marked for further analysis (via 🤔 reaction).")
        # Copy to TEMP_DIR/training
        try:
            script_dir = os.path.dirname(os.path.abspath(__file__))
            temp_dir = os.path.join(script_dir, "temp")
            training_dir = os.path.join(temp_dir, "training")
            os.makedirs(training_dir, exist_ok=True)
            dest_path = os.path.join(training_dir, file_basename)
            base, ext = os.path.splitext(file_basename)
            counter = 1
            while os.path.exists(dest_path):
                dest_path = os.path.join(training_dir, f"{base}_{counter}{ext}")
                counter += 1
            shutil.copy2(video_path, dest_path)
            logger.info(f"[{file_basename}] Copied to training: {dest_path}")
        except Exception as e:
            logger.error(f"[{file_basename}] Failed to copy video to training: {e}")
        # Append note
        if parse_mode == 'MarkdownV2':
            new_caption = (new_caption or "") + "\n_Глянемо\\.\\.\\._"
        else:
            new_caption = (new_caption or "") + "\n_Глянемо..._"

    # If shrug reaction added, append a note
    if has_shrug:
        logger.info(f"[{file_basename}] Reaction detected: crops saved to negative gallery (via 🤷 reaction).")
        if parse_mode == 'MarkdownV2':
            new_caption = (new_caption or "") + " \\- _Записали\\.\\.\\._"
        else:
            new_caption = (new_caption or "") + " - _Записали..._"

    # If a thumbs up/down/shrug was removed, append the 'Нєа...' suffix and log
    if removed_up or removed_down or removed_shrug:
        logger.info(f"[{file_basename}] Reaction removed.")
        if parse_mode == 'MarkdownV2':
            new_caption = (new_caption or "") + " \\- _Нєа\\.\\.\\._"
        else:
            new_caption = (new_caption or "") + " - _Нєа..._"

    # Edit message caption if changed
    try:
        if new_caption and new_caption != caption:
            await context.bot.edit_message_caption(chat_id=chat_id, message_id=message_id, caption=new_caption, parse_mode=parse_mode, reply_markup=reply_markup)
            # Persist updated caption
            async with message_map_lock:
                sent_day = entry_yyyymmdd(entry, video_path=video_path)
                video_message_map[key] = {"path": video_path, "caption": new_caption, "mode": parse_mode, "sent_yyyymmdd": sent_day}
                save_message_map_to_disk()
    except telegram.error.BadRequest as e:
        # Retry with escaped base portion; preserve suffix formatting
        try:
            base_only = caption or ""
            suffix_only = new_caption[len(base_only):] if new_caption and base_only and new_caption.startswith(base_only) else (new_caption or "")
            escaped_base = escape_markdown(base_only, version=(2 if parse_mode == 'MarkdownV2' else 1))
            updated_text2 = escaped_base + suffix_only
            await context.bot.edit_message_caption(chat_id=chat_id, message_id=message_id, caption=updated_text2, parse_mode=parse_mode, reply_markup=reply_markup)
            async with message_map_lock:
                sent_day = entry_yyyymmdd(entry, video_path=video_path)
                video_message_map[key] = {"path": video_path, "caption": updated_text2, "mode": parse_mode, "sent_yyyymmdd": sent_day}
                save_message_map_to_disk()
        except Exception as e2:
            logger.warning(f"[{file_basename}] Failed to edit caption after escape: {e2}", exc_info=True)
    except Exception as e:
        logger.warning(f"[{file_basename}] Unexpected error editing caption: {e}", exc_info=True)


async def wait_for_unlock(media_path: str, max_wait: int = 120, interval: int = 10, logger: logging.Logger = None, file_basename: str = "") -> bool:
    """Waits for a "*.lock" file to disappear up to max_wait seconds.

    Returns True if a lock was observed during waiting, False otherwise.
    """
    start = time.monotonic()
    lock_path = media_path + ".lock"
    saw_lock = False
    while os.path.exists(lock_path) and (time.monotonic() - start) < max_wait:
        if logger:
            logger.info(f"[{file_basename}] Waiting for lock file on {media_path} to be released...")
        saw_lock = True
        await asyncio.sleep(interval)

    if os.path.exists(lock_path) and logger:
        logger.warning(f"[{file_basename}] Lock file still exists after {max_wait} seconds. Proceeding anyway: {lock_path}")
    return saw_lock


async def delete_with_retries(media_path: str, retries: int = 5, delay: int = 10, logger: logging.Logger = None, file_basename: str = "") -> None:
    """Deletes a file with simple retry/backoff."""
    for attempt in range(1, retries + 1):
        try:
            os.remove(media_path)
            if logger:
                logger.info(f"[{file_basename}] Temporary media file deleted: {media_path}")
            return
        except FileNotFoundError:
            # Already gone, treat as success
            if logger:
                logger.info(f"[{file_basename}] Temporary media file already deleted: {media_path}")
            return
        except Exception as e:
            if logger:
                logger.warning(f"[{file_basename}] Failed to delete temporary media file {media_path} (attempt {attempt}/{retries}): {e}")
            if attempt < retries:
                await asyncio.sleep(delay)


async def cleanup_temp_media(media_path: str, file_path: str, logger: logging.Logger, file_basename: str) -> None:
    """Waits for optional lock then deletes temporary media file if different from original."""
    if media_path == file_path or not os.path.exists(media_path):
        return
    await asyncio.sleep(10)  # Initial delay before checking for lock
    saw_lock = await wait_for_unlock(media_path, max_wait=120, interval=10, logger=logger, file_basename=file_basename)
    if saw_lock:
        # Grace period after lock release
        await asyncio.sleep(10)
    await delete_with_retries(media_path, retries=5, delay=10, logger=logger, file_basename=file_basename)


async def button_callback(update, context):
    """
    Handles button presses from inline keyboards in Telegram messages.
    When a user clicks a "Глянути" button, this function sends the corresponding full video.

    Args:
        update (telegram.Update): The update object from the Telegram API.
        context (telegram.ext.ContextTypes.DEFAULT_TYPE): The context object.
    """
    query = update.callback_query
    await query.answer() # Acknowledge callback quickly

    # Parse callback data
    raw = query.data

    # Handle confirm action for REID crops
    confirm_mode, confirm_rel = _parse_mode_payload(raw, legacy_prefix="CONFIRM:", compact_prefix="C:")
    if confirm_mode is not None and confirm_rel is not None:
        try:
            callback_file_rel = confirm_rel.replace('/', os.path.sep)
            file_path = os.path.join(VIDEO_FOLDER, callback_file_rel)
            file_basename = os.path.basename(file_path)
            logger.info(f"[{file_basename}] Confirm callback received. mode={confirm_mode}")

            if confirm_mode == "matched":
                # Mirror AUTO_CONFIRM review behavior (matched-only; fallback to all).
                pairs = compute_reid_paths_multi(file_path, file_basename, k=3, matched_only=True)
                if not pairs:
                    pairs = compute_reid_paths_multi(file_path, file_basename, k=3)
            else:
                pairs = compute_reid_paths_multi(file_path, file_basename, k=3)

            for src, dst in pairs:
                try:
                    if os.path.exists(src):
                        shutil.copy2(src, dst)
                        logger.info(f"[{file_basename}] REID frame copied to gallery: {dst}")
                except Exception as e:
                    logger.warning(f"[{file_basename}] Failed to copy REID frame to gallery on confirm: {e}")
            # Update prompt message to 'Записали...' with revert button
            try:
                revert_markup = InlineKeyboardMarkup(
                    [[InlineKeyboardButton("Нє-нє-нє", callback_data=f"REVERT:{callback_file_rel.replace(os.path.sep, '/')}")]]
                )
                await query.edit_message_text(text="Записали...", reply_markup=revert_markup)
            except Exception as e:
                logger.warning(f"[{file_basename}] Failed to edit message to 'Записали...': {e}")
        except Exception as e:
            logger.warning(f"Confirm action failed: {e}")
        return

    # Handle confirm-to-negative action for REID crops
    neg_mode, neg_rel = _parse_mode_payload(raw, legacy_prefix="CONFIRM_NEG:", compact_prefix="N:")
    if neg_mode is not None and neg_rel is not None:
        try:
            callback_file_rel = neg_rel.replace('/', os.path.sep)
            file_path = os.path.join(VIDEO_FOLDER, callback_file_rel)
            file_basename = os.path.basename(file_path)
            logger.info(f"[{file_basename}] Negative confirm callback received. mode={neg_mode}")
            try:
                if neg_mode == "matched":
                    # Mirror AUTO_DECLINE review behavior (matched-only; fallback to all).
                    neg_pairs = compute_reid_paths_multi(
                        file_path,
                        file_basename,
                        k=3,
                        gallery_path=REID_NEGATIVE_GALLERY_PATH,
                        matched_only=True,
                    )
                    if not neg_pairs:
                        neg_pairs = compute_reid_paths_multi(
                            file_path,
                            file_basename,
                            k=3,
                            gallery_path=REID_NEGATIVE_GALLERY_PATH,
                        )
                else:
                    neg_pairs = compute_reid_paths_multi(
                        file_path,
                        file_basename,
                        k=3,
                        gallery_path=REID_NEGATIVE_GALLERY_PATH,
                    )
                for src, dst in neg_pairs:
                    try:
                        if os.path.exists(src):
                            shutil.copy2(src, dst)
                            logger.info(f"[{file_basename}] REID frame copied to NEGATIVE gallery: {dst}")
                    except Exception as e:
                        logger.warning(f"[{file_basename}] Failed to copy REID frame to negative gallery on confirm: {e}")
            except Exception as e:
                logger.warning(f"[{file_basename}] Unexpected error preparing NEGATIVE confirm copy: {e}")
            # Update prompt message to 'Записали...' with revert button (negative)
            try:
                revert_markup = InlineKeyboardMarkup(
                    [[InlineKeyboardButton("Нє-нє-нє", callback_data=f"REVERT_NEG:{callback_file_rel.replace(os.path.sep, '/')}")]]
                )
                await query.edit_message_text(text="Записали...", reply_markup=revert_markup)
            except Exception as e:
                logger.warning(f"[{file_basename}] Failed to edit message to 'Записали...' (negative): {e}")
        except Exception as e:
            logger.warning(f"Negative confirm action failed: {e}")
        return

    # Auto confirm action: edit caption/text, keep only 'Глянути', send crops + standard confirm prompt
    if isinstance(raw, str) and raw.startswith("AUTO_CONFIRM:"):
        try:
            callback_file_rel = raw[len("AUTO_CONFIRM:"):].replace('/', os.path.sep)
            file_path = os.path.join(VIDEO_FOLDER, callback_file_rel)
            file_basename = os.path.basename(file_path)
            logger.info(f"[{file_basename}] Auto confirm button received.")

            # Build single-button markup with only 'Глянути'
            single_row = [[InlineKeyboardButton("Глянути", callback_data=callback_file_rel.replace(os.path.sep, '/'))]]
            single_markup = InlineKeyboardMarkup(single_row)

            # Preserve original parse mode if available
            try:
                msg_key = f"{query.message.chat_id}:{query.message.message_id}"
                original_entry = video_message_map.get(msg_key)
                original_mode = (original_entry.get("mode") if isinstance(original_entry, dict) else None) or 'Markdown'
            except Exception:
                original_mode = 'Markdown'

            # Edit the original message to append ' ✅' and remove extra buttons
            try:
                # Prefer stored caption to preserve formatting
                try:
                    base_text = (original_entry.get("caption") if isinstance(original_entry, dict) else None) or getattr(query.message, 'caption', None) or getattr(query.message, 'text', '') or ''
                except Exception:
                    base_text = getattr(query.message, 'caption', None) or getattr(query.message, 'text', '') or ''
                new_text = (base_text or '') + " \u2705"
                if getattr(query.message, 'caption', None):
                    await query.edit_message_caption(caption=new_text, reply_markup=single_markup, parse_mode=original_mode)
                else:
                    await query.edit_message_text(text=new_text, reply_markup=single_markup, parse_mode=original_mode)
                # Persist updated caption
                try:
                    sent_day = (original_entry.get("sent_yyyymmdd") if isinstance(original_entry, dict) else None) or today_yyyymmdd()
                    async with message_map_lock:
                        video_message_map[msg_key] = {"path": (original_entry.get("path") if isinstance(original_entry, dict) else file_path), "caption": new_text, "mode": original_mode, "sent_yyyymmdd": sent_day}
                        save_message_map_to_disk()
                except Exception:
                    pass
            except Exception as e:
                logger.warning(f"[{file_basename}] Failed to edit message on auto confirm: {e}")

            # Send REID crops for review (standard 'Точняк?' prompt).
            # Prefer matched-person-only crops so bystanders aren't shown
            # when multiple people crossed the gate. Fall back to all if
            # no matched-marked crops are found (older videos / no match).
            try:
                pairs = compute_reid_paths_multi(file_path, file_basename, k=3, matched_only=True)
                if not pairs:
                    pairs = compute_reid_paths_multi(file_path, file_basename, k=3)
                media_group = []
                for src, _dst in pairs:
                    try:
                        if os.path.exists(src):
                            with open(src, 'rb') as photo_file:
                                media_group.append(InputMediaPhoto(media=photo_file.read()))
                    except Exception as e:
                        logger.warning(f"[{file_basename}] Failed to read REID crop {src}: {e}")

                reply_target_message_id = None
                sent_media_group = False
                if media_group:
                    try:
                        media_msgs = await context.bot.send_media_group(
                            chat_id=query.message.chat_id,
                            media=media_group,
                            reply_to_message_id=query.message.message_id
                        )
                        try:
                            if (isinstance(media_msgs, (list, tuple)) and len(media_msgs) > 0):
                                reply_target_message_id = getattr(media_msgs[-1], 'message_id', None)
                                sent_media_group = reply_target_message_id is not None
                                logger.debug(f"[{file_basename}] Will reply to media group message_id={reply_target_message_id} (original={query.message.message_id}).")
                        except Exception as e:
                            logger.warning(f"[{file_basename}] Exception extracting reply_target_message_id: {e}")
                            reply_target_message_id = None
                        logger.info(f"[{file_basename}] Sent {len(media_group)} REID crops for review (auto confirm).")
                    except Exception as e:
                        logger.warning(f"[{file_basename}] Failed to send review crops (auto confirm): {e}")

                # Build confirm prompt with standard positive confirm
                try:
                    confirm_mode = "matched" if compute_reid_paths_multi(file_path, file_basename, k=3, matched_only=True) else "all"
                    confirm_markup = InlineKeyboardMarkup(
                        [[
                            InlineKeyboardButton("100%", callback_data=_build_mode_callback(callback_file_rel, confirm_mode, compact_prefix="C:")),
                            InlineKeyboardButton("Та нє", callback_data=f"DECLINE:{callback_file_rel.replace(os.path.sep, '/')}" )
                        ]]
                    )
                    if sent_media_group and reply_target_message_id:
                        await context.bot.send_message(
                            chat_id=query.message.chat_id,
                            text="Точняк?",
                            reply_markup=confirm_markup,
                            reply_to_message_id=reply_target_message_id
                        )
                        logger.info(f"[{file_basename}] Sent confirmation prompt for REID crops (auto confirm).")
                except Exception as e:
                    logger.warning(f"[{file_basename}] Failed to send confirmation prompt (auto confirm): {e}")
            except Exception as e:
                logger.warning(f"[{file_basename}] Unexpected error preparing review step (auto confirm): {e}")
        except Exception as e:
            logger.warning(f"Auto confirm action failed: {e}")
        return

    # Auto decline action: edit caption/text, keep only 'Глянути', log and send crops + negative confirm prompt
    if isinstance(raw, str) and raw.startswith("AUTO_DECLINE:"):
        try:
            callback_file_rel = raw[len("AUTO_DECLINE:"):].replace('/', os.path.sep)
            file_path = os.path.join(VIDEO_FOLDER, callback_file_rel)
            file_basename = os.path.basename(file_path)
            logger.info(f"[{file_basename}] AUTO Reaction removed.")
            logger.info(f"[{file_basename}] Auto decline button received.")

            # Build single-button markup with only 'Глянути'
            single_row = [[InlineKeyboardButton("Глянути", callback_data=callback_file_rel.replace(os.path.sep, '/'))]]
            single_markup = InlineKeyboardMarkup(single_row)

            # Preserve original parse mode if available
            try:
                msg_key = f"{query.message.chat_id}:{query.message.message_id}"
                original_entry = video_message_map.get(msg_key)
                original_mode = (original_entry.get("mode") if isinstance(original_entry, dict) else None) or 'Markdown'
            except Exception:
                original_mode = 'Markdown'

            # Edit the original message to append ' ❌' and remove extra buttons
            try:
                # Prefer stored caption to preserve formatting
                try:
                    base_text = (original_entry.get("caption") if isinstance(original_entry, dict) else None) or getattr(query.message, 'caption', None) or getattr(query.message, 'text', '') or ''
                except Exception:
                    base_text = getattr(query.message, 'caption', None) or getattr(query.message, 'text', '') or ''
                new_text = (base_text or '') + " \u274C"
                if getattr(query.message, 'caption', None):
                    await query.edit_message_caption(caption=new_text, reply_markup=single_markup, parse_mode=original_mode)
                else:
                    await query.edit_message_text(text=new_text, reply_markup=single_markup, parse_mode=original_mode)
                # Persist updated caption
                try:
                    sent_day = (original_entry.get("sent_yyyymmdd") if isinstance(original_entry, dict) else None) or today_yyyymmdd()
                    async with message_map_lock:
                        video_message_map[msg_key] = {"path": (original_entry.get("path") if isinstance(original_entry, dict) else file_path), "caption": new_text, "mode": original_mode, "sent_yyyymmdd": sent_day}
                        save_message_map_to_disk()
                except Exception:
                    pass
            except Exception as e:
                logger.warning(f"[{file_basename}] Failed to edit message on auto decline: {e}")

            # Send REID crops for review with negative confirmation prompt
            try:
                pairs = compute_reid_paths_multi(file_path, file_basename, k=3, matched_only=True)
                if not pairs:
                    pairs = compute_reid_paths_multi(file_path, file_basename, k=3)
                media_group = []
                for src, _dst in pairs:
                    try:
                        if os.path.exists(src):
                            with open(src, 'rb') as photo_file:
                                media_group.append(InputMediaPhoto(media=photo_file.read()))
                    except Exception as e:
                        logger.warning(f"[{file_basename}] Failed to read REID crop {src}: {e}")

                reply_target_message_id = None
                sent_media_group = False
                if media_group:
                    try:
                        media_msgs = await context.bot.send_media_group(
                            chat_id=query.message.chat_id,
                            media=media_group,
                            reply_to_message_id=query.message.message_id
                        )
                        try:
                            if (isinstance(media_msgs, (list, tuple)) and len(media_msgs) > 0):
                                reply_target_message_id = getattr(media_msgs[-1], 'message_id', None)
                                sent_media_group = reply_target_message_id is not None
                                logger.debug(f"[{file_basename}] Will reply to media group message_id={reply_target_message_id} (original={query.message.message_id}).")
                        except Exception as e:
                            logger.warning(f"[{file_basename}] Exception extracting reply_target_message_id: {e}")
                            reply_target_message_id = None
                        logger.info(f"[{file_basename}] Sent {len(media_group)} REID crops for review (auto decline).")
                    except Exception as e:
                        logger.warning(f"[{file_basename}] Failed to send review crops (auto decline): {e}")

                # Build confirm prompt with negative confirm
                try:
                    neg_confirm_mode = "matched" if compute_reid_paths_multi(file_path, file_basename, k=3, matched_only=True) else "all"
                    confirm_markup = InlineKeyboardMarkup(
                        [[
                            InlineKeyboardButton("100%", callback_data=_build_mode_callback(callback_file_rel, neg_confirm_mode, compact_prefix="N:")),
                            InlineKeyboardButton("Та нє", callback_data=f"DECLINE:{callback_file_rel.replace(os.path.sep, '/')}" )
                        ]]
                    )
                    if sent_media_group and reply_target_message_id:
                        await context.bot.send_message(
                            chat_id=query.message.chat_id,
                            text="Хіба нє?",
                            reply_markup=confirm_markup,
                            reply_to_message_id=reply_target_message_id
                        )
                        logger.info(f"[{file_basename}] Sent negative confirmation prompt for REID crops (auto decline).")
                except Exception as e:
                    logger.warning(f"[{file_basename}] Failed to send negative confirmation prompt (auto decline): {e}")
            except Exception as e:
                logger.warning(f"[{file_basename}] Unexpected error preparing review step (auto decline): {e}")
        except Exception as e:
            logger.warning(f"Auto decline action failed: {e}")
        return

    # Handle revert action to remove copied crops
    if isinstance(raw, str) and raw.startswith("REVERT:"):
        try:
            callback_file_rel = raw[len("REVERT:"):].replace('/', os.path.sep)
            file_path = os.path.join(VIDEO_FOLDER, callback_file_rel)
            file_basename = os.path.basename(file_path)
            logger.info(f"[{file_basename}] Revert callback received.")
            pairs = compute_reid_paths_multi(file_path, file_basename, k=3)
            for _src, dst in pairs:
                try:
                    if os.path.exists(dst):
                        os.remove(dst)
                        logger.info(f"[{file_basename}] REID gallery frame removed on revert: {dst}")
                except Exception as e:
                    logger.warning(f"[{file_basename}] Failed to remove REID frame on revert: {e}")
            # Update prompt message to final state without button
            try:
                await query.edit_message_text(text="ну нє то нє...")
            except Exception as e:
                logger.warning(f"[{file_basename}] Failed to edit message to final state: {e}")
        except Exception as e:
            logger.warning(f"Revert action failed: {e}")
        return

    # Handle revert negative action to remove copied negative crops
    if isinstance(raw, str) and raw.startswith("REVERT_NEG:"):
        try:
            callback_file_rel = raw[len("REVERT_NEG:"):].replace('/', os.path.sep)
            file_path = os.path.join(VIDEO_FOLDER, callback_file_rel)
            file_basename = os.path.basename(file_path)
            logger.info(f"[{file_basename}] Revert NEGATIVE callback received.")
            try:
                neg_pairs_rm = compute_reid_paths_multi(file_path, file_basename, k=3, gallery_path=REID_NEGATIVE_GALLERY_PATH)
                for _src, dst in neg_pairs_rm:
                    try:
                        if os.path.exists(dst):
                            os.remove(dst)
                            logger.info(f"[{file_basename}] NEGATIVE gallery frame removed on revert: {dst}")
                    except Exception as e:
                        logger.warning(f"[{file_basename}] Failed to remove NEGATIVE frame on revert: {e}")
            except Exception as e:
                logger.warning(f"[{file_basename}] Unexpected error preparing NEGATIVE revert removal: {e}")
            # Update prompt message to final state without button
            try:
                await query.edit_message_text(text="ну нє то нє...")
            except Exception as e:
                logger.warning(f"[{file_basename}] Failed to edit message to final state (negative): {e}")
        except Exception as e:
            logger.warning(f"Revert NEGATIVE action failed: {e}")
        return

    # Handle decline action: finalize without copying crops
    if isinstance(raw, str) and raw.startswith("DECLINE:"):
        try:
            callback_file_rel = raw[len("DECLINE:"):].replace('/', os.path.sep)
            file_path = os.path.join(VIDEO_FOLDER, callback_file_rel)
            file_basename = os.path.basename(file_path)
            logger.info(f"[{file_basename}] Decline callback received.")
            try:
                await query.edit_message_text(text="ну нє то нє")
            except Exception as e:
                logger.warning(f"[{file_basename}] Failed to edit message to decline state: {e}")
        except Exception as e:
            logger.warning(f"Decline action failed: {e}")
        return

    # Default: view video action
    callback_file_rel = raw.replace('/', os.path.sep)
    # Precompute safe caption path to avoid backslashes in f-string expressions
    safe_rel = raw.replace('\\', '/')
    escaped_rel_v2 = escape_markdown(safe_rel, version=2)
    file_path = os.path.join(VIDEO_FOLDER, callback_file_rel)
    file_basename = os.path.basename(file_path)

    logger.info(f"[{file_basename}] Button callback received for: {callback_file_rel}")

    if not os.path.exists(file_path):
        logger.error(f"[{file_basename}] Video file not found for callback: {file_path}")
        try:
            await query.edit_message_text(text=f"{query.message.text}\n\n_{escaped_rel_v2}: Відео файл не знайдено._", parse_mode='MarkdownV2')
        except Exception as edit_e:
            logger.error(f"[{file_basename}] Error editing message for not found file: {edit_e}", exc_info=True)
        return
    # Only view action remains

    # "Глянути" view button
    logger.info(f"[{file_basename}] Sending video from callback...")
    try:
        with open(file_path, 'rb') as video_file:
            sent_video_msg = await context.bot.send_video(
                chat_id=query.message.chat_id, video=video_file, parse_mode='MarkdownV2',
                caption=f"Осьо відео `{escaped_rel_v2}`", reply_to_message_id=query.message.message_id
            )
        try:
            key = f"{query.message.chat_id}:{sent_video_msg.message_id}"
            base_caption = f"Осьо відео `{escaped_rel_v2}`"
            async with message_map_lock:
                video_message_map[key] = {"path": file_path, "caption": base_caption, "mode": "MarkdownV2", "sent_yyyymmdd": today_yyyymmdd()}
                save_message_map_to_disk()
            logger.info(f"[{file_basename}] Mapped message {sent_video_msg.message_id} to video path (persisted).")
        except Exception as map_e:
            logger.warning(f"[{file_basename}] Failed to persist sent video mapping: {map_e}")
        logger.info(f"[{file_basename}] Video sent successfully from callback.")
    except FileNotFoundError:
        logger.error(f"[{file_basename}] Video file disappeared before sending from callback: {file_path}")
        try:
            await query.edit_message_text(text=f"{query.message.text}\n\n_{escaped_rel_v2} Помилка: Відео файл зник._", parse_mode='MarkdownV2')
        except Exception as edit_e:
            logger.warning(f"[{file_basename}] Failed to edit message after video disappeared: {edit_e}", exc_info=True)
    except Exception as e:
        logger.error(f"[{file_basename}] Failed to send video from callback: {e}", exc_info=True)
        pass


async def send_extra_frame_reply(app, frame_path, caption, reply_to_message_id, file_basename):
    """Send a secondary low-motion event frame as a threaded reply to an already-sent message.

    Used for gate_crossing / significant_motion videos that also produced leftover low-motion frames
    (analyzed after the primary highlight was sent). The frame is downscaled and the caption clamped,
    like the primary photo path. No button — the parent highlight message already carries one.
    """
    if not (frame_path and os.path.exists(frame_path)):
        return
    cap = _truncate_caption(caption)
    async with telegram_lock:
        try:
            await app.bot.send_photo(
                chat_id=CHAT_ID, photo=_downscaled_jpeg_bytes(frame_path), caption=cap,
                reply_to_message_id=reply_to_message_id, parse_mode='Markdown'
            )
        except telegram.error.BadRequest as e:
            logger.warning(f"[{file_basename}] BadRequest on extra-frame reply: {e}. Retrying with escaped Markdown.")
            await app.bot.send_photo(
                chat_id=CHAT_ID, photo=_downscaled_jpeg_bytes(frame_path),
                caption=_truncate_caption(escape_markdown(cap, version=1)),
                reply_to_message_id=reply_to_message_id, parse_mode='Markdown'
            )
    logger.info(f"[{file_basename}] Sent extra event-frame reply.")


def _group_markup(videos, label):
    """One row of buttons for a grouped message, skipping videos without one (`empty`
    recordings). None when no video has a button (Telegram rejects an empty keyboard)."""
    row = [InlineKeyboardButton(label(v), callback_data=v['callback'])
           for v in videos if v.get('button', True)]
    return InlineKeyboardMarkup([row]) if row else None


async def send_notifications(app, video_response, clip_path, file_path, file_basename, timestamp_text, preserve_media_on_failure: bool = False, allow_plain_fallback: bool = True, photo_frame: str | None = None, new_group: bool = False, show_button: bool = True):
    """
    Sends Telegram notifications based on analysis results, including:
    - Animation or message with button for significant motion.
    - A single event-frame photo with description + button for no_person / no_significant_motion.
    - Grouped messages for no-motion events (and frame-bearing events when SEND_INSIGNIFICANT_FRAMES is off).
    - Cleanup of temporary media files.

    Args:
        app (telegram.ext.Application): The configured Telegram application instance.
        video_response (str): The caption/message to send.
        clip_path (str|None): Path to the generated highlight clip, if any.
        file_path (str): Original video file path.
        file_basename (str): Basename of the original video file.
        timestamp_text (str): Short timestamp text used for buttons/captions.
        preserve_media_on_failure (bool): Preserve highlight media when send fails (for external retries).
        allow_plain_fallback (bool): If True, allow plain-message fallback with button when animation send fails. Typically False during initial/retry sends, then True after all retries are exhausted for a final notification attempt.
        photo_frame (str|None): Path to a single representative event frame (no_person / no_significant_motion).
            When set (and there is no highlight clip), the frame is sent as a standalone photo with
            video_response as its caption and a "Глянути" button, instead of joining the grouped message.
        new_group (bool): For grouped (text) messages, start a new group message instead of editing
            the current one — a new message notifies the phone, an edit doesn't. Used to alert on
            the first `empty` recording of an outage.
        show_button (bool): For grouped (text) messages, add a button for this video. False for
            `empty` recordings — the file is corrupt, there's nothing to watch.
    """
    global no_motion_group_message_id, no_motion_grouped_videos

    sent_message = None

    async with telegram_lock:
        # --- REFINED DECISION LOGIC ---
        is_significant_motion = clip_path is not None

        safe_video_folder = os.path.join(VIDEO_FOLDER, '')
        if file_path.startswith(safe_video_folder):
            callback_file = file_path[len(safe_video_folder):].replace(os.path.sep, '/')
        else:
            callback_file = file_basename

        if is_significant_motion:
            media_path = clip_path
            if not os.path.exists(media_path):
                logger.warning(f"[{file_basename}] Highlight clip not found, using original video.")
                media_path = file_path
            send_success = False
            # Single button row: only "Глянути"
            keyboard = [[InlineKeyboardButton("Глянути", callback_data=callback_file)]]
            # If message contains celebratory/sad suffix, add auto confirm/decline buttons
            try:
                if ("*Юху!*" in video_response) or ("*Ех...*" in video_response):
                    keyboard[0].append(InlineKeyboardButton("\u2705", callback_data=f"AUTO_CONFIRM:{callback_file}"))
                    keyboard[0].append(InlineKeyboardButton("\u274C", callback_data=f"AUTO_DECLINE:{callback_file}"))
            except Exception:
                pass
            reply_markup = InlineKeyboardMarkup(keyboard)
            try:
                with open(media_path, 'rb') as animation_file:
                    sent_message = await app.bot.send_animation(
                        chat_id=CHAT_ID,
                        animation=animation_file,
                        caption=video_response,
                        reply_markup=reply_markup,
                        parse_mode='Markdown'
                    )
                logger.info(f"[{file_basename}] Animation sent successfully.")
                send_success = True
                # Persist mapping
                try:
                    async with message_map_lock:
                        video_message_map[f"{CHAT_ID}:{sent_message.message_id}"] = {"path": file_path, "caption": video_response, "mode": "Markdown", "sent_yyyymmdd": today_yyyymmdd()}
                        save_message_map_to_disk()
                    logger.info(f"[{file_basename}] Mapped animation message {sent_message.message_id} to video path (persisted).")
                except Exception as map_e:
                    logger.warning(f"[{file_basename}] Failed to persist animation mapping: {map_e}")
            except telegram.error.BadRequest as bad_request_error:
                logger.warning(f"[{file_basename}] BadRequest error: {bad_request_error}. Retrying with escaped Markdown.")
                try:
                    with open(media_path, 'rb') as animation_file:
                        sent_message = await app.bot.send_animation(
                            chat_id=CHAT_ID,
                            animation=animation_file,
                            caption=escape_markdown(video_response, version=1),
                            reply_markup=reply_markup,
                            parse_mode='Markdown'
                        )
                    logger.info(f"[{file_basename}] Animation sent successfully after escaping Markdown.")
                    send_success = True
                    try:
                        escaped_caption = escape_markdown(video_response, version=1)
                        async with message_map_lock:
                            video_message_map[f"{CHAT_ID}:{sent_message.message_id}"] = {"path": file_path, "caption": escaped_caption, "mode": "Markdown", "sent_yyyymmdd": today_yyyymmdd()}
                            save_message_map_to_disk()
                        logger.info(f"[{file_basename}] Mapped escaped animation message {sent_message.message_id} to video path (persisted).")
                    except Exception as map_e:
                        logger.warning(f"[{file_basename}] Failed to persist escaped animation mapping: {map_e}")
                except Exception as retry_error:
                    logger.error(f"[{file_basename}] Failed to send animation after escaping Markdown: {retry_error}. Status: error", exc_info=True)
                    if allow_plain_fallback:
                        logger.info(f"[{file_basename}] Sending plain message with button to Telegram...")
                        try:
                            sent_message = await app.bot.send_message(
                                chat_id=CHAT_ID,
                                text=video_response,
                                reply_markup=reply_markup,
                                parse_mode='Markdown'
                            )
                            logger.info(f"[{file_basename}] Plain message with button sent successfully.")
                            send_success = True
                            try:
                                async with message_map_lock:
                                    video_message_map[f"{CHAT_ID}:{sent_message.message_id}"] = {"path": file_path, "caption": video_response, "mode": "Markdown", "sent_yyyymmdd": today_yyyymmdd()}
                                    save_message_map_to_disk()
                                logger.info(f"[{file_basename}] Mapped plain message {sent_message.message_id} to video path (persisted).")
                            except Exception as map_e:
                                logger.warning(f"[{file_basename}] Failed to persist plain message mapping: {map_e}")
                        except telegram.error.BadRequest as bad_request_error_fallback:
                            logger.warning(f"[{file_basename}] BadRequest error on fallback: {bad_request_error_fallback}. Retrying with escaped Markdown.")
                            try:
                                sent_message = await app.bot.send_message(
                                    chat_id=CHAT_ID,
                                    text=escape_markdown(video_response, version=1),
                                    reply_markup=reply_markup,
                                    parse_mode='Markdown'
                                )
                                logger.info(f"[{file_basename}] Message sent successfully after escaping Markdown.")
                                send_success = True
                                try:
                                    escaped_text = escape_markdown(video_response, version=1)
                                    async with message_map_lock:
                                        video_message_map[f"{CHAT_ID}:{sent_message.message_id}"] = {"path": file_path, "caption": escaped_text, "mode": "Markdown", "sent_yyyymmdd": today_yyyymmdd()}
                                        save_message_map_to_disk()
                                    logger.info(f"[{file_basename}] Mapped escaped plain message {sent_message.message_id} to video path (persisted).")
                                except Exception as map_e:
                                    logger.warning(f"[{file_basename}] Failed to persist escaped plain message mapping: {map_e}")
                            except Exception as e_final_fallback:
                                logger.error(f"[{file_basename}] Failed to send message after escaping Markdown: {e_final_fallback}. Status: error", exc_info=True)
                        except Exception as e_send:
                            logger.error(f"[{file_basename}] Failed to send plain message: {e_send}. Status: error", exc_info=True)
                    else:
                        # Skip plain fallback; propagate so caller can retry later
                        raise

            # Conditional cleanup: preserve media on failure if requested
            if KEEP_HIGHLIGHTS_CLIPS:
                logger.debug(f"[{file_basename}] Keeping highlight clip: {media_path}")
            else:
                try:
                    if (not preserve_media_on_failure) or send_success:
                        await cleanup_temp_media(media_path, file_path, logger, file_basename)
                    else:
                        logger.info(f"[{file_basename}] Preserving media for retries: {media_path}")
                except Exception as e_clean:
                    logger.warning(f"[{file_basename}] Cleanup step encountered an error: {e_clean}")

        elif SEND_INSIGNIFICANT_FRAMES and photo_frame and os.path.exists(photo_frame):
            # --- Single event frame (no_person / no_significant_motion) as a photo + caption + button ---
            # A standalone photo (unlike a media group) can carry an inline keyboard, so the
            # description and the "Глянути" full-video button live on one self-contained message.
            keyboard = [[InlineKeyboardButton("Глянути", callback_data=callback_file)]]
            reply_markup = InlineKeyboardMarkup(keyboard)
            caption = _truncate_caption(video_response)
            send_success = False
            try:
                sent_message = await app.bot.send_photo(
                    chat_id=CHAT_ID,
                    photo=_downscaled_jpeg_bytes(photo_frame),
                    caption=caption,
                    reply_markup=reply_markup,
                    parse_mode='Markdown'
                )
                send_success = True
            except telegram.error.BadRequest as bad_request_error:
                logger.warning(f"[{file_basename}] BadRequest on frame photo: {bad_request_error}. Retrying with escaped Markdown.")
                try:
                    sent_message = await app.bot.send_photo(
                        chat_id=CHAT_ID,
                        photo=_downscaled_jpeg_bytes(photo_frame),
                        caption=_truncate_caption(escape_markdown(caption, version=1)),
                        reply_markup=reply_markup,
                        parse_mode='Markdown'
                    )
                    send_success = True
                except Exception as retry_error:
                    logger.error(f"[{file_basename}] Failed to send frame photo after escaping Markdown: {retry_error}.", exc_info=True)
            except Exception as e_send:
                logger.error(f"[{file_basename}] Failed to send frame photo: {e_send}.", exc_info=True)

            if not send_success:
                # Photo couldn't be sent. Fall back to a plain text message with the description and
                # button (only when allowed); otherwise raise so the caller can schedule retries.
                if not allow_plain_fallback:
                    raise telegram.error.TelegramError(f"[{file_basename}] Frame photo send failed; deferring for retry.")
                logger.info(f"[{file_basename}] Falling back to plain text message with button for frame event.")
                try:
                    sent_message = await app.bot.send_message(
                        chat_id=CHAT_ID, text=caption, reply_markup=reply_markup, parse_mode='Markdown'
                    )
                    send_success = True
                except telegram.error.BadRequest:
                    sent_message = await app.bot.send_message(
                        chat_id=CHAT_ID, text=escape_markdown(caption, version=1),
                        reply_markup=reply_markup, parse_mode='Markdown'
                    )
                    send_success = True

            if send_success and sent_message:
                logger.info(f"[{file_basename}] Sent event frame photo with description and button.")
                try:
                    async with message_map_lock:
                        video_message_map[f"{CHAT_ID}:{sent_message.message_id}"] = {"path": file_path, "caption": caption, "mode": "Markdown", "sent_yyyymmdd": today_yyyymmdd()}
                        save_message_map_to_disk()
                except Exception as map_e:
                    logger.warning(f"[{file_basename}] Failed to persist frame photo mapping: {map_e}")

        else: # --- This block now handles ALL non-significant videos without a photo frame ---
            video_info = {'text': video_response, 'callback': callback_file, 'timestamp': timestamp_text,
                          'button': show_button}

            if new_group and no_motion_group_message_id:
                logger.info(f"[{file_basename}] Starting a new message group (alert).")
                no_motion_group_message_id = None

            if no_motion_group_message_id and len(no_motion_grouped_videos) < 4:
                logger.info(f"[{file_basename}] Adding to existing insignificant message group.")
                no_motion_grouped_videos.append(video_info)
                # Persist state immediately so we can recover after restart
                try:
                    save_group_state_to_disk(no_motion_group_message_id, no_motion_grouped_videos)
                except Exception as e:
                    logger.warning(f"[{file_basename}] Failed to persist group state after append: {e}")

                # Build the updated message
                full_text = "\n".join([v['text'] for v in no_motion_grouped_videos])

                # --- Create a single row of buttons (none for empty recordings) ---
                reply_markup = _group_markup(no_motion_grouped_videos, lambda v: v['timestamp'])

                try:
                    await app.bot.edit_message_text(
                        chat_id=CHAT_ID,
                        message_id=no_motion_group_message_id,
                        text=full_text,
                        reply_markup=reply_markup,
                        parse_mode='Markdown'
                    )
                    logger.info(f"[{file_basename}] Successfully edited message to extend group.")
                    try:
                        save_group_state_to_disk(no_motion_group_message_id, no_motion_grouped_videos)
                    except Exception as e:
                        logger.warning(f"[{file_basename}] Failed to persist group state after edit: {e}")
                except telegram.error.BadRequest as e:
                    if "message is not modified" in str(e).lower():
                        logger.info(f"[{file_basename}] Message was not modified, skipping edit.")
                    else:
                        logger.warning(f"[{file_basename}] Could not edit message: {e}. Retrying with escaped Markdown.")
                        try:
                            await app.bot.edit_message_text(
                                chat_id=CHAT_ID,
                                message_id=no_motion_group_message_id,
                                text=escape_markdown(full_text, version=1),
                                reply_markup=reply_markup,
                                parse_mode='Markdown'
                            )
                            logger.info(f"[{file_basename}] Message edited successfully after escaping Markdown.")
                            try:
                                save_group_state_to_disk(no_motion_group_message_id, no_motion_grouped_videos)
                            except Exception as e2:
                                logger.warning(f"[{file_basename}] Failed to persist group state after escaped edit: {e2}")
                        except Exception as retry_error:
                            logger.error(f"[{file_basename}] Failed to edit message after escaping Markdown: {retry_error}. Status: error", exc_info=True)
                            no_motion_group_message_id = None
                            no_motion_grouped_videos.clear()
                            try:
                                save_group_state_to_disk(no_motion_group_message_id, no_motion_grouped_videos)
                            except Exception as e3:
                                logger.warning(f"[{file_basename}] Failed to persist group state after clearing: {e3}")
                            # Re-raise to allow caller to schedule retries
                            raise
                except Exception as e_edit:
                    logger.error(f"[{file_basename}] Edit message failed: {e_edit}. Status: error", exc_info=True)
                    no_motion_group_message_id = None
                    no_motion_grouped_videos.clear()
                    try:
                        save_group_state_to_disk(no_motion_group_message_id, no_motion_grouped_videos)
                    except Exception as e4:
                        logger.warning(f"[{file_basename}] Failed to persist group state after clearing: {e4}")
                    # Re-raise to allow caller to schedule retries
                    raise

            elif no_motion_group_message_id is None or len(no_motion_grouped_videos) >= 4:
                logger.info(f"[{file_basename}] Starting a new insignificant message group.")
                no_motion_grouped_videos = [video_info]

                # Create the first button for the new message (none for an empty recording)
                reply_markup = _group_markup(no_motion_grouped_videos, lambda v: "Глянути")

                try:
                    sent_message = await app.bot.send_message(
                        chat_id=CHAT_ID,
                        text=video_info['text'],
                        reply_markup=reply_markup,
                        parse_mode='Markdown'
                    )
                    no_motion_group_message_id = sent_message.message_id
                    logger.info(f"[{file_basename}] New group message sent. Message ID: {no_motion_group_message_id}")
                    try:
                        save_group_state_to_disk(no_motion_group_message_id, no_motion_grouped_videos)
                    except Exception as e:
                        logger.warning(f"[{file_basename}] Failed to persist group state after new group send: {e}")
                except telegram.error.BadRequest as e:
                    logger.warning(f"[{file_basename}] Could not send new group message: {e}. Retrying with escaped Markdown.")
                    try:
                        sent_message = await app.bot.send_message(
                            chat_id=CHAT_ID,
                            text=escape_markdown(video_info['text'], version=1),
                            reply_markup=reply_markup,
                            parse_mode='Markdown'
                        )
                        no_motion_group_message_id = sent_message.message_id
                        logger.info(f"[{file_basename}] New group message sent successfully after escaping Markdown. Message ID: {no_motion_group_message_id}")
                        try:
                            save_group_state_to_disk(no_motion_group_message_id, no_motion_grouped_videos)
                        except Exception as e2:
                            logger.warning(f"[{file_basename}] Failed to persist group state after escaped new group send: {e2}")
                    except Exception as retry_error:
                        logger.error(f"[{file_basename}] Failed to send new group message after escaping Markdown: {retry_error}. Status: error", exc_info=True)
                        no_motion_group_message_id = None
                        no_motion_grouped_videos.clear()
                        try:
                            save_group_state_to_disk(no_motion_group_message_id, no_motion_grouped_videos)
                        except Exception as e3:
                            logger.warning(f"[{file_basename}] Failed to persist group state after clearing: {e3}")
                        # Re-raise to allow caller to schedule retries
                        raise
                except Exception as e_send:
                    logger.error(f"[{file_basename}] Failed to send new group message: {e_send}. Status: error", exc_info=True)
                    no_motion_group_message_id = None
                    no_motion_grouped_videos.clear()
                    try:
                        save_group_state_to_disk(no_motion_group_message_id, no_motion_grouped_videos)
                    except Exception as e4:
                        logger.warning(f"[{file_basename}] Failed to persist group state after clearing: {e4}")
                    # Re-raise to allow caller to schedule retries
                    raise

        logger.info(f"[{file_basename}] Telegram interaction finished.")
        return sent_message  # primary message (e.g. the highlight) — used as the reply anchor for extra frames

