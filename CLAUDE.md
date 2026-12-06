# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Surveillance video analysis system ("Споглядайко") that monitors a folder for new `.mp4` files, detects motion and objects, generates AI descriptions via Google Gemini, and sends results to Telegram. Designed for a residential gate/entrance camera with gate crossing detection, person re-identification, and optional Tesla integration.

Companion Android dashboard app: [analyze-video-dashboard](https://github.com/alivespirit/analyze-video-dashboard) (Jetpack Compose, consumes the JSON API from `tools/log_dashboard/`).

## Running the Application

```bash
# Setup
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Run (requires .env with GEMINI_API_KEY, TELEGRAM_TOKEN, TELEGRAM_CHAT_ID, VIDEO_FOLDER)
python main.py
```

The app auto-restarts when any `.py` file is modified (via watchdog + `os.execv`). In a supervised deployment set `RESTART_VIA_SUPERVISOR=true` so the restart exits (code `RESTART_EXIT_CODE`, default `42`) and the supervisor relaunches instead of `os.execv` — see the **Master Service (Windows / shawl)** section below.

## Testing a Single Video

```bash
python tools/run_detect_motion.py /path/to/video.mp4 [output_dir] [--log-level DEBUG]
```

There is no automated test suite. Validation is done via `tools/validate_log_replay.py` for batch re-analysis.

## Architecture

**Pipeline**: File monitoring → Motion detection (local or remote worker) → AI analysis → Telegram notification

**Executor lanes** (critical design choice):
- `motion_executor`: ThreadPoolExecutor(max_workers=1) — CPU-bound local motion detection runs serially
- The analysis stage runs in one of **three status-routed lanes** (separate pools so they can't head-of-line block each other; each pool size is the rate-limiter for its resource):
  - `fast_executor` (`FAST_ANALYSIS_WORKERS`, default 4) — instant work: `no_motion`, `gate_crossing`, `empty` (pure formatting, no external call)
  - `llm_executor` (`LOCAL_LLM_MAX_WORKERS`, default 1) — `no_person`, `no_significant_motion` (local Ollama vision LLM; the worker's single GPU serializes, so 1)
  - `gemini_executor` (`GEMINI_MAX_WORKERS`, default 1) — `significant_motion`, `error` (Gemini API; small to stay under RPM quota; off-peak these return instant placeholders)
  - Routing is by `motion_result['status']` in `main.py`'s process loop. Net effect: a `gate_crossing` returns instantly even while several `no_person` clips sit in the local LLM, and Gemini runs **in parallel** with the local LLM instead of behind it.
- Remote worker dispatch is fully async (no executor slot consumed while waiting on HTTP)
- All executors are driven by a single asyncio event loop in `main.py`

### Core Modules

| Module | Role |
|--------|------|
| `main.py` | Entry point, asyncio orchestration, watchdog file monitoring, Telegram bot setup, processing ledger, auto-restart, retention cleanup, Tesla SoC scheduler |
| `detect_motion.py` | Core vision: background subtraction, YOLO tracking (OpenVINO), gate crossing detection, ReID triggering, highlight clip generation, car speed estimation |
| `analyze_video.py` | Gemini API calls with dynamic model selection (time-based Pro vs Flash), fallback chains, prompt loading from `config/prompt.txt`. Routes `no_person`/`no_significant_motion` videos to the local vision model (`analyze_frame.py`) instead of Gemini |
| `analyze_frame.py` | Local frame description via Ollama (qwen3-vl on the worker GPU). Analyzes saved event frames for low-motion videos; English output from `config/prompt_frame.txt`. Falls back to a placeholder when Ollama is unavailable |
| `telegram_notification.py` | Message delivery with retry logic, grouped notifications, inline callbacks for full video, media validation. Sends `no_person`/`no_significant_motion` as a single event-frame photo (downscaled) + description caption + "Глянути" button (gated by `SEND_INSIGNIFICANT_FRAMES`); falls back to the grouped text message when off. Respects `KEEP_HIGHLIGHTS_CLIPS` for clip cleanup. `send_notifications(new_group=True)` starts a fresh group message (phone notification) — used for the first `empty` recording of an outage. |
| `person_id.py` | Intel OpenVINO ReID model, gallery embedding with disk caching (keyed by gallery path + model path) and incremental rebuild (per-file signatures), negative gallery support, cosine similarity matching |
| `path_utils.py` | Timestamp extraction from video filenames |
| `router_control.py` | Huawei WS5200 router web-API client (stdlib only): SCRAM login + `reboot.cgi`. Used by the empty-recording auto-reboot; CLI `--check` / `--reboot` |
| `power_monitor.py` | Mains power (master on battery = blackout): Telegram "Світло усьо" / "Світло знову тут" alerts, 48h master/worker power history (battery / off / unknown) for the dashboard, `get_status()` |
| `camera_monitor.py` | Camera LAN reachability (stdlib only): TCP+TLS probe every 60 s, router cross-check, offline/back Telegram alerts, `get_status()` for the dashboard; CLI `--check` |
| `worker/client.py` | Master-side worker dispatch: async HTTP, health check with caching over primary/fallback routes (`WORKER_URL` / `WORKER_URL_FALLBACK`), background health monitor, wait-for-wake after WOL, local fallback (lazy YOLO load), log replay with `[W]` tagging, Wake-on-LAN |
| `worker/server.py` | FastAPI worker server: path translation (Windows↔Linux), video copy, detect_motion, result copy back to CIFS, gallery cache pre-warming (skipped on battery) |
| `worker/gpu_health.py` | Worker CUDA health: subprocess `cuInit` probe, 503 gate on `/detect-motion` while broken, self-healing reboot with cooldown/daily cap (see **Worker GPU Self-Heal**) |
| `worker/nas_failover.sh` | Worker-side bash service: switches the `mnt-nas.mount` CIFS source to the master's Wi-Fi IP when the direct link is down (runtime drop-in under `/run`), fails back when stable; on battery turns Wi-Fi on (rfkill) only while the direct link is down |
| `tools/log_dashboard/app.py` | FastAPI dashboard: HTML log viewer + JSON API for Android app (per-video summaries, stats, monitoring, events, image/clip serving, ReID gallery management) |

### Data Flow

1. `main.py` watchdog detects new `.mp4` → waits for a stable size → near-empty files become status `empty` (no motion detection) → otherwise checks worker availability (waiting for a waking worker after a recent WOL)
2. If worker available: async HTTP dispatch to `worker/server.py`; otherwise queues to `motion_executor` locally
3. `detect_motion.py` returns result dict with status, clip path, person/car counts, crossing info, ReID results
4. `analyze_video.py` decides whether to call Gemini based on motion status and time of day
5. `telegram_notification.py` sends animation/photo/text with retry and grouping logic; undeliverable messages go to the persistent Telegram outbox (see below)

### Directory Structure

```
analyze-video/
├── main.py, detect_motion.py, analyze_video.py   # core pipeline
├── telegram_notification.py, person_id.py        # core pipeline
├── path_utils.py                                 # utility
├── router_control.py                             # router reboot via web API (stdlib only)
├── camera_monitor.py                             # camera LAN reachability probe + alerts (stdlib only)
├── power_monitor.py                              # mains power alerts + master/worker power history
├── config/                                       # runtime configuration files
│   ├── roi.json, roi-1080p.json, roi-4k.json     # ROI polygons
│   ├── tracker.yaml                              # ByteTrack/BoTSORT config
│   ├── gemini_models.env                         # Gemini model names (hot-reload)
│   └── prompt.txt                               # Gemini prompt (Ukrainian)
├── worker/                                       # remote worker package
│   ├── server.py                                 # FastAPI worker server
│   ├── client.py                                 # master-side dispatch client + WOL
│   ├── worker.service                            # systemd unit
│   ├── nas_failover.sh, nas-failover.service     # NAS mount failover (ethernet ↔ Wi-Fi)
│   └── requirements.txt                          # worker-only dependencies
├── tools/                                        # dev/ops utilities
│   ├── deploy_master.sh                          # safe remote deploy to the master over the NAS
│   ├── empty_size_report.py                      # calibrate EMPTY_VIDEO_MAX_BYTES from logs
│   └── log_dashboard/                            # HTML dashboard + JSON API
│       ├── app.py                                # FastAPI app (HTML routes + /api/* JSON routes)
│       ├── templates/                            # Jinja2 HTML templates
│       └── static/                               # CSS
├── models/                                       # YOLO + ReID model files
└── temp/                                         # runtime temp files, caches, and daily dirs
    ├── processing_ledger.json                    # file processing status tracker
    ├── tesla_soc.txt                             # Tesla SoC cache
    ├── router_reboot.json                        # router auto-reboot history (cooldown / daily cap)
    ├── camera_status.json                        # camera monitor state (status, outages, queued alerts)
    ├── power_status.json                         # power monitor state (master/worker segments, outage, heartbeat, queued alerts)
    └── YYYYMMDD/                                 # daily dirs with highlight clips, frames, ReID crops
```

### Key Configuration

- **`.env`**: All secrets and runtime config (API keys, paths, thresholds)
- **`config/gemini_models.env`**: Gemini model names, re-read on every call (no restart needed)
- **`config/roi-1080p.json` / `config/roi-4k.json`**: Resolution-specific ROI polygons for motion detection and tracking
- **`config/tracker.yaml`**: ByteTrack/BoTSORT tracking parameters
- **`config/prompt.txt`**: Gemini prompt (in Ukrainian)

### Resolution Handling

`detect_motion.py` has a `RES_CONFIGS` dict with per-resolution settings (1080p, 4K). ROI configs are loaded from resolution-specific JSON files in `config/` with fallback to `config/roi.json`. 4K frames are downscaled to 1080p for highlight output. Insignificant/no_person frames are saved at original resolution (4K).

### Remote Worker

Motion detection can be offloaded to a worker machine over HTTP (`worker/server.py`, FastAPI). The master dispatches asynchronously via `worker/client.py` and falls back to local processing if the worker is unavailable. Worker logs are replayed into the master log with `[W]` inserted after the `[filename]` bracket. See `worker/README.md` for setup.

Key worker env vars: `WORKER_ENABLED`, `WORKER_URL`, `WORKER_URL_FALLBACK`, `WORKER_TIMEOUT`, `WORKER_MIN_BATTERY`.

The worker `/health` endpoint reports: status, active/max tasks, battery percent, load averages (1m/5m/15m), memory usage, CPU temperature (Package id 0 from coretemp), NAS route, and GPU (CUDA) health (`gpu_*`, see **Worker GPU Self-Heal**).

### Wake-on-LAN

The master can automatically wake the worker when power is restored. When the worker health check fails and the master is plugged in (AC power), a WOL magic packet is sent via the configured network interface with a 5-minute cooldown between attempts. Implemented in `worker/client.py`.

Key env vars: `WORKER_WAKE_ON_LAN` (bool, default false), `WORKER_WAKE_ON_LAN_MAC` (MAC address), `WORKER_WAKE_ON_LAN_IFACE_IP` (bind IP for WOL broadcast, default `10.0.0.1`).

WOL also requires the master battery to be at least `WORKER_WAKE_ON_LAN_MIN_MASTER_BATTERY` % (default `30`, `0` = AC only): after a blackout the worker is likely as drained as the master, and waking it at a few % risks it suspending again immediately.

A background `worker_monitor_loop` (started in `main.py`, not part of the critical `tasks` set) re-runs the health check every `WORKER_MONITOR_INTERVAL` s (default `60`, `0` = off), so WOL fires soon after power returns even when no videos arrive. Failures from the monitor log at DEBUG; online/offline transitions still log. When a video finds the worker down within `WORKER_WOL_WAIT_SECONDS` (default `120`) of a WOL packet, `wait_for_worker_wake` polls `/health` asynchronously before falling back to local — only for the first `WORKER_WOL_WAIT_MAX_ATTEMPTS` (default `3`) WOL attempts of an outage. The WOL send itself (`_send_wol_packet` / `try_wol_if_needed`: AC check + 5-min cooldown) is the lifeline for a remote site with no physical access — change it only with great care.

### Dual-Route Failover

`WORKER_URL_FALLBACK` (master, default empty) is a second URL for the same worker (its Wi-Fi IP via the router). `_check_worker_health` tries `WORKER_URL` then the fallback; the first that answers becomes the active route (`get_worker_url()`), used by dispatch and the dashboard health proxy. WOL is only sent when all routes fail. On the worker, `worker/nas_failover.sh` (systemd `nas-failover.service`) switches `mnt-nas.mount`'s CIFS source to the master's Wi-Fi IP via a `/run` drop-in when the direct link is down, and fails back when it's stable and the worker is idle. See `worker/README.md`.

**Wi-Fi on battery.** TLP blocks the worker's Wi-Fi on battery (`DEVICES_TO_DISABLE_ON_BAT="bluetooth wifi"`), which would make failover impossible there. `nas_failover.sh` overrides it only when needed: on battery, direct link down (2 checks) and Wi-Fi blocked → `rfkill unblock wifi`, wait up to `WIFI_UP_TIMEOUT` (90 s) for the fallback, fail over; once failed back to primary → `rfkill block wifi` again. Fallback never answers → Wi-Fi off, retry after `WIFI_RETRY_BACKOFF` (600 s). It only blocks a Wi-Fi it unblocked itself (`/run/nas-failover.wifi-on`), never while the NAS is on the fallback route, and leaves Wi-Fi to TLP on AC. TLP config is unchanged (TLP only acts on power-source changes / `tlp start`). `WIFI_ON_BATTERY_FAILOVER=0` = old behaviour.

**Route alerts.** `_check_worker_health` also tracks the worker-reported `nas_route` (`get_nas_route()`) and calls an optional callback (`set_route_change_callback`, fully guarded) on a link or NAS route change. `main.py` registers `on_worker_route_change`, which hops onto the event loop (`call_soon_threadsafe`) and, after `WORKER_ROUTE_ALERT_DELAY_SECONDS` (default `120`), sends a plain-text Ukrainian Telegram alert with the `USERNAME` mention **only if** the current route differs from the last one announced — short flaps stay silent, the final state is always reported (failover ⚠️ / recovery ✅). A failed send is logged and retried on the next change.

### Worker GPU Self-Heal (CUDA error 804)

Root cause seen in production: unattended-upgrades updates the NVIDIA driver at night (~every 2 months: 2026-05-22, 07-25, 10-10, 12-05). needrestart restarts `worker.service`, and the new userspace libcuda vs the still-loaded old kernel module fails every CUDA init with error 804. TensorRT then **segfaults** the worker on the first video with significant motion (videos without tracking still pass), while `/health` kept saying `ok`. Only a reboot fixes it.

`worker/gpu_health.py` probes CUDA in a **subprocess** (ctypes `cuInit` + `cuDeviceGetCount`, ~0.2 s). It runs at startup, every `WORKER_GPU_CHECK_INTERVAL` (300 s; skipped on battery while healthy) and on demand in `/detect-motion` when the last result is stale. A broken driver can crash/poison the caller, and a fresh process sees the current libcuda. While broken: `/detect-motion` → 503 `gpu_unavailable` (the master doesn't retry a 503 → local at once), `/health` keeps `status: ok` and adds `gpu_status` (`ok`/`error`/`rebooting`/`unknown`/`absent`/`disabled`), `gpu_error` (with a `driver mismatch: kernel module X, libcuda Y` hint), `gpu_reboot_blocked`, etc., plus live `gpu_pstate` / `gpu_power_w` from `nvidia-smi` (10 s cache; idle = P8 / ~1 W — the GTX 1650 Ti has no runtime D3, so it never powers off fully). Two failures `WORKER_GPU_CONFIRM_SECONDS` apart → `rebooting` → after `WORKER_GPU_REBOOT_DELAY_SECONDS` (90) and once idle, `WORKER_GPU_REBOOT_COMMAND` (`sudo -n /usr/bin/systemctl reboot`). Limits (`WORKER_GPU_REBOOT_COOLDOWN_SECONDS` 6 h, `WORKER_GPU_REBOOT_MAX_PER_DAY` 2) are persisted in `WORKER_GPU_STATE_FILE` (`temp/gpu_reboot.json`, recorded before the call) so a GPU a reboot doesn't fix can't cause a loop.

Master (`worker/client.py`): `_track_gpu` treats `gpu_status` error/rebooting as "unavailable for dispatch" **without** WOL or marking the worker offline, and records `get_worker_unavailable_reason()` for the per-video log (`Worker unavailable (GPU error: …), processing locally.`). On a change of (gpu_status, gpu_reboot_blocked) it calls the callback set by `set_gpu_change_callback`. `main.on_worker_gpu_change` sends plain-text Ukrainian Telegram alerts with the `USERNAME` mention, not debounced (the worker already confirms): 🔄 rebooting / ⚠️ broken + why no reboot ("треба глянути вручну") / ✅ back with the duration. An unconfirmed `error` (no blocked reason yet) and a never-announced blip are silent. The dashboard passes the fields through `/api/monitoring` → `worker`. The Android Worker card shows a GPU row.

### Highlight Clips and Daily Directories

Highlight clips are saved to daily subdirectories under `TEMP_DIR` (`temp/YYYYMMDD/<video>.mp4`). The `KEEP_HIGHLIGHTS_CLIPS` env var (default `true`) controls whether clips are preserved after Telegram send — when true, clips remain for viewing in the Android dashboard and are cleaned up by the daily directory retention process. Both `main.py` and `telegram_notification.py` check this setting.

Insignificant/no_person frames and ReID crops are also saved to these daily directories:
- Frames: `{hour}H{video_stem}_{tag}_{frameIdx}.jpg` (tag = `insignificant` or `no_person`)
- ReID crops: `{video_stem}_reid_best{N}.jpg`

### Gate-Crossing Crop Magnifier (highlight PiP)

A live picture-in-picture magnifier of the person at the gate, baked into the highlight clip pixels entirely within the existing per-frame draw loop in `detect_motion.py` — no buffering, no second pass, no dependency on the post-hoc ReID best-crop selection (which runs once at the end of the video, *after* frames are already written, so it isn't available at write time).

Each appended frame: among persons whose bbox center is within the gate band, the **most-recent line crosser** wins the single PiP slot (`event_last_cross_frame`, recorded at the visual-crossing check), so when several people cross one-by-one the PiP hands off to whoever just crossed even if an earlier, larger person is still lingering in the band; ties / not-yet-crossed people fall back to nearest-to-line then largest box. **Hysteresis** (`prev_pip_eid`) holds the current subject while it stays in the band unless another candidate crosses *more recently* — this kills frame-to-frame flicker between two people who are near the line but haven't crossed yet, while still triggering the hand-off on an actual crossing. The chosen person is cropped from a **clean (un-annotated) frame copy** (`clean_frame_overlay`, reusing the existing `frame_for_reid` copy when present), zoomed (aspect-preserving) into the lower-right corner **above** the event text — `draw_event_overlay` returns its box top-y so the PiP anchors above it — with a two-line "funnel" connector (box top-right→PiP top-left, box bottom-right→PiP bottom-left). The PiP border and funnel lines use the **same color as the drawn bounding box**: `COLOR_PERSON` (green) normally, `COLOR_HIGHLIGHT` (red) when the person is in `LINE_Y_TOLERANCE` or within the `HIGHLIGHT_WINDOW_FRAMES` highlight window. The connector lines are drawn before the crop/background so they clip cleanly at the PiP edge. Helper: `draw_crop_overlay()`.

Visibility is positional, not crossing-confirmed: the PiP shows while the person's center is within the gate band (so it appears as they approach/cross and disappears once they move away), not while they linger far from the gate. The band defaults to `(LINE_Y_TOLERANCE + REID_LINE_EXTRA_TOLERANCE) * GATE_CROP_OVERLAY_BAND_SCALE` (resolution-aware); the bare tolerance is only a few frames wide, so the scale (default `4.0`) is the knob that keeps the PiP on screen long enough. **Visibility linger** (`GATE_CROP_OVERLAY_LINGER_FRAMES`, default `10`, `overlay_visible_until`): once the subject has been in-band, brief dips back out of the band (bbox-center jitter at the edge) keep the PiP on — using the subject's current still-tracked box — for up to N frames, so the visibility threshold doesn't blink the PiP on/off. The hand-off / selection is separate (`persons_by_eid` provides the lingering box even when out of band).

**Drawn on the downscaled output frame, cropped from the native source.** The PiP is composited *after* the per-frame resize-to-1080p (in the append block), but the crop is taken from the native (e.g. 4K) `clean_frame_overlay` and resized **once, directly** to its on-screen size. This avoids the upscale-then-frame-downscale double-resample of drawing on the 4K frame — a 4K crop shown at native size is already ~2x vs the 1080p output and stays sharp. `draw_crop_overlay` takes a `scale` (source→target) arg: it crops in source coords, then draws the PiP/funnel/border in target coords with `OVERLAY_PAD_X/PAD_Y/BOX_THICKNESS` scaled by it so margins/thickness match the downscaled boxes and text (`text_top_y` is likewise scaled at the call site). By default the PiP is never enlarged beyond the native crop's pixels (pure downscale = sharpest); `GATE_CROP_OVERLAY_ALLOW_UPSCALE=true` lifts that so `WIDTH_FRAC` can drive a larger (upscaled) PiP.

Key env vars (master, read at module load): `GATE_CROP_OVERLAY_ENABLED` (default `true`), `GATE_CROP_OVERLAY_WIDTH_FRAC` (default `0.18`, PiP width as a fraction of frame width), `GATE_CROP_OVERLAY_BAND` (absolute px override; `-1` = derive at runtime), `GATE_CROP_OVERLAY_BAND_SCALE` (default `4.0`, multiplier on the derived band — bigger = visible longer), `GATE_CROP_OVERLAY_UPPER_BODY` (default `false`, crop only the top 50% / head+torso), `GATE_CROP_OVERLAY_ALLOW_UPSCALE` (default `false`; when false the PiP is clamped to the native crop size so it only ever downscales the source). The connector geometry uses the full bbox even when `UPPER_BODY` crops only the top half.

### Tesla SoC

Tesla State of Charge is fetched by a periodic scheduler in `main.py` (`tesla_soc_scheduler`) and written to a cache file (`TESLA_SOC_FILE`, default `temp/tesla_soc.txt`). `detect_motion.py` only reads the cache — it has no Tesla credentials or API calls.

### ReID Gallery Cache

`person_id.py` caches gallery embeddings as NPZ files in `REID_CACHE_DIR` (default `temp/`). The cache filename includes a hash of both the gallery path and the model path, so master and worker (which use different ReID models) maintain separate cache files even when `REID_CACHE_DIR` points to shared NAS storage. The worker pre-warms its cache at startup and periodically via a background loop in `worker/server.py` (`GALLERY_PRECHECK_INTERVAL`, default 60 s; `0` = startup only). The periodic precheck is skipped while the worker is on battery (it compiles the ReID model and stats every gallery file over CIFS).

**Incremental rebuild.** The NPZ also stores per-file `file_sigs` (`size|mtime_ns`, aligned with `paths`). When the gallery signature changes, unchanged files reuse their stored embeddings (from the in-memory cache, else the stale NPZ) and only new/changed files are read and embedded — adding one crop costs ~1 s instead of a ~3 min full re-read over CIFS (which used to exceed `WORKER_TIMEOUT` and push the video to local processing). The overall signature bytes are unchanged, so pre-existing NPZ files stay valid; a stale legacy NPZ without `file_sigs` triggers one full rebuild that upgrades it.

### Empty Recordings (`empty` status)

When the router's Wi-Fi misbehaves the camera uploads near-empty files (≤~100 KB instead of MBs). After the stability wait, `main.handle_event` classifies a file of `≤ EMPTY_VIDEO_MAX_BYTES` (default `200000` — kept low because legit 640x360/896x512 low-res clips can be small; `0` = only 0-byte files) as status `empty` — after one re-check `EMPTY_VIDEO_CONFIRM_SECONDS` (default `20`) later, so a stalled-but-resuming upload isn't misclassified. `empty` skips motion detection (and the worker/WOL wait) entirely, logs `... Status: empty` (picked up by the dashboard), runs in the fast lane, and `analyze_video` returns a "📭 Порожнє відео (N КБ)" line. It goes into the grouped text message **without a button** (`send_notifications(show_button=False)`, persisted in the outbox entry; `_group_markup` skips it and sends no keyboard when no video in the group has one), but the first `empty` of an outage (no other `empty` within `EMPTY_ALERT_GAP_SECONDS`, default `1800`) starts a **new** group message (`send_notifications(new_group=True)`) with the `USERNAME` mention appended, so the phone gets a notification; later ones join silently (no mention — mentions in message edits don't notify). `wait_for_file_stable` returns the stable size and gives up on a file still at 0 bytes after `ZERO_SIZE_FILE_TIMEOUT_SECONDS` (default `300`) — previously it waited forever. The Android app doesn't know `empty` yet: it renders it with the generic unknown colour/label (every `when` has an `else`).

### Router Auto-Reboot (`empty` recordings)

Empty recordings mean the router's Wi-Fi is failing, and the worker can't fix it (it's on that Wi-Fi), so the master — cabled to the router — reboots it via `router_control.py`, which drives the router's own web-UI JSON API with stdlib only (`urllib`/`hashlib`/`hmac`; nothing to install on the master): `GET /html/index.html` for the session cookie + CSRF meta tags → SCRAM-SHA256 login (`/api/system/user_login_nonce` → `/api/system/user_login_proof`, server signature verified) → `POST /api/service/reboot.cgi`. Every POST carries `{"csrf": {...}}` and each response returns the next token pair. Quirk: Huawei's CryptoJS `HmacSHA256(message, key)` takes (message, key), so `hmac(saltPwd, "Client Key")` is HMAC keyed by `"Client Key"`. This firmware (11.0.3.10) has no `rebootplan`/`delayreboot` (404). Manual use: `python router_control.py --check` (login/logout only) or `--reboot`.

`main.handle_event` calls `note_empty_for_router_reboot` after each `empty` notification. It triggers when `ROUTER_REBOOT_EMPTY_COUNT` (default `2`) empties land within `ROUTER_REBOOT_WINDOW_SECONDS` (default `1800`), **or** when `ROUTER_REBOOT_CONSECUTIVE_COUNT` (default = `ROUTER_REBOOT_EMPTY_COUNT`, `0` = off) empties arrive in a row over any time span — at night the camera sends only 1-2 videos/hour so the window never fills, but while the Wi-Fi is broken no good upload lands in between. Any non-empty file (`note_upload_ok_for_router_reboot`, called as soon as the size check passes) resets the streak; the streak is persisted with the reboot history so a restart mid-night doesn't lose it, and it resets after a reboot. It sends a plain-text Ukrainian Telegram notice with the `USERNAME` mention **first** (the reboot takes the internet down for ~1-2 min; later messages go through the outbox), then runs `reboot_router` in a thread (fire-and-forget task, never blocks the pipeline). On failure (e.g. wrong credentials) a ⚠️ alert with the mention is sent. Limits stop a reboot loop when the camera, not the router, is at fault: `ROUTER_REBOOT_COOLDOWN_SECONDS` (default `7200`) and `ROUTER_REBOOT_MAX_PER_DAY` (default `3`, rolling 24h). Attempts are recorded **before** the call (a failed attempt still counts) in `ROUTER_REBOOT_STATE_FILE` (default `temp/router_reboot.json`, `{"reboots": [...], "empty_streak": n, "streak_start_ts": ts}`) so restarts don't reset the limits. Empties seen while blocked stay in the window and the streak, so the first empty after the cooldown can trigger immediately if the outage persists. The notice says "N шт поспіль за 12 хв" (streak rule, with the time from the first to the last empty of the streak — takes precedence when both fire) or "N шт за 30 хв" (window rule only, i.e. good uploads in between).

Key env vars (master): `ROUTER_REBOOT_ENABLED` (default `false`), `ROUTER_URL` (default `http://192.168.1.1`), `ROUTER_USERNAME` / `ROUTER_PASSWORD`, or `ROUTER_SECRET_FILE` (file with `username=` / `password=` lines).

### Camera Monitor (`camera_monitor.py`)

The master probes the camera (Reolink E1 Zoom, static `192.168.1.42`) on its LAN address every `CAMERA_CHECK_INTERVAL` (default `60` s): TCP connect **plus a TLS handshake** on `CAMERA_PORT` (`443`, `CAMERA_PROBE=tls`; `tcp` = connect only). The handshake matters — a hung Reolink still SYN-ACKs from its kernel while the web server is dead. No login: Reolink has few session slots and locks out on failed logins. ICMP isn't used (unknown whether the camera answers; Windows ping needs a subprocess with localized output). The TLS context accepts any cert/old ciphers (`SECLEVEL=0`) — only handshake completion counts.

- **Master-side fault guard.** When the camera fails, the router (host of `ROUTER_URL`, or `CAMERA_LAN_CHECK=host[:port]`, `off` to disable) is TCP-probed too; if it fails as well, status becomes `unknown` (not judged), the failure streak is discarded and the offline clock restarts once the LAN is back. This also absorbs router reboots. An already-`offline` camera stays `offline`.
- **Offline / back.** `offline` after `CAMERA_OFFLINE_AFTER_SECONDS` (default `300`) of continuous failures; `online` on the first good probe. Alerts (plain text + `USERNAME` mention, via `main._send_camera_alert`): "⚠️ Камера відпала о HH:MM 😢" (time of the first failed probe) and "✅ Камера ожила! (валялась 47 хв)". Shorter failure streaks send nothing but are logged and kept as outage segments.
- **Undeliverable alerts** stay in `pending_alerts` in the state file and are retried every cycle (oldest first, ` ⏳` suffix on late delivery, dropped after 24 h) — the camera outage may coincide with an internet outage. Not part of the video outbox.
- **State** in `CAMERA_STATE_FILE` (default `temp/camera_status.json`): status, `since_ts`, `fail_since_ts`, `last_ok_ts`, `outages` (48 h, every failure streak incl. blips), `pending_alerts`. Written only on changes; live fields (`last_check_ts`, `latency_ms`, `lan_ok`, `detail`) are in memory. A restart neither re-alerts nor loses "offline since"; a camera that came back while the app was down gets its ✅ on the first probe.
- **Not linked to the router auto-reboot** — deliberately separate issues.
- Runs as `camera_monitor_loop` (task in `main()`, not in the critical `tasks` set; disabled when `CAMERA_HOST` is empty). Manual probe: `python camera_monitor.py --check [host]` (TCP, TLS, router).
- **API.** `/api/monitoring` → `camera` (`get_status()` + `last_recording_ts`, newest ledger `detected_ts` — catches "answers on the LAN but stopped uploading"); `/api/camera` → the same block alone (cheap, polled by the app's Today screen); `/api/events/latest` → `camera_status` + `camera_offline_since` ("HH:MM" while offline) for the app's persistent notification. `null` when not monitored. The Android app shows a Camera card (24 h availability strip) on Monitoring, a red banner on the Today list while offline, and prefixes the persistent status notification with "⚠️ Камера відпала о HH:MM".

Key env vars (master): `CAMERA_HOST` (e.g. `192.168.1.42`; empty = disabled), `CAMERA_PORT`, `CAMERA_PROBE`, `CAMERA_PROBE_TIMEOUT` (`5`), `CAMERA_CHECK_INTERVAL`, `CAMERA_OFFLINE_AFTER_SECONDS`, `CAMERA_LAN_CHECK`, `CAMERA_STATE_FILE`.

### Power Monitor (`power_monitor.py`)

Master and worker are laptops on the same grid, so **the master on battery = blackout**. `power_monitor_loop` (task in `main()`, not in the critical `tasks` set) reads `psutil.sensors_battery()` every `POWER_CHECK_INTERVAL` (default `60` s) and samples the worker state `worker.client` already caches from `/health` (`get_worker_power_state()`: `online` / `on_battery` from the worker's `battery_plugged` / `offline` when no route answers) — no extra network calls; samples older than `POWER_WORKER_STALE_SECONDS` (`300`) are ignored.

- **Alerts** (plain text + `USERNAME` mention via `main._send_power_alert`): "Світло усьо о HH:MM 😢" once on battery for `POWER_OUTAGE_CONFIRM_SECONDS` (default `120`; time = the switch to battery; shorter flickers send nothing), "Світло знову тут! 🎉\nНе було 2 години 5 хвилин." when plugged again (Ukrainian plurals in `_fmt_duration_uk`). Undeliverable alerts stay in `pending_alerts` and are retried every cycle (` ⏳` suffix, dropped after 24 h) — same scheme as the camera monitor.
- **Master off.** A heartbeat `last_seen_ts` is persisted every cycle on battery and every `POWER_HEARTBEAT_SECONDS` (`300`) on AC. At startup, `psutil.boot_time() > last_seen_ts` means the machine was off: an `off` segment `[last_seen, boot]` is recorded and power is taken as back at boot (the back alert's duration ends there). `boot <= last_seen` = only the app restarted → nothing recorded. A gap of > max(300 s, 5 cycles) inside the running loop = sleep/hibernate → `off` segment too.
- **History:** per node (`master`, `worker`) the non-online segments `{start, end|null, kind: battery|off|unknown}` for 48 h (worker = `unknown` while the master itself was off). Zero-length segments are dropped.
- **State** in `POWER_STATE_FILE` (default `temp/power_status.json`). Disabled by `POWER_MONITOR_ENABLED=false` or automatically on a machine without a battery sensor.
- **API.** `/api/monitoring` → `power`: `{grid: on|off|unknown, outage_since_ts, master: {status, since_ts, segments_24h}, worker: {...}|null, ...}`; `null` when disabled. The Android Monitoring tab shows status chips `online` / `on battery` (yellow) / `offline` on the Camera, Master and Worker cards (camera = on battery while the master is, same grid) and a 24h strip on each card: green online, yellow on battery, red off/outage, grey unknown (the camera strip overlays the master's battery periods, and its off periods as grey, under the camera's own outages).

### Telegram Outbox

`schedule_notification_retries` (5/15/30-minute in-memory retries after a failed send) first persists the message to `temp/telegram_outbox.json` (`outbox_add`, `state="retrying"`, `pid`). A successful retry removes it; if the final plain attempt also fails the entry becomes `state="queued"` (ledger `telegram_status="queued_outbox"`) instead of being dropped. `telegram_outbox_flusher` (task in `main()`, not in the critical `tasks` set) runs `flush_telegram_outbox` every `TELEGRAM_OUTBOX_INTERVAL` (default `60` s): queued entries — and entries owned by a different (dead) pid, i.e. left over from before a restart — are sent oldest-first via `send_notifications(..., allow_plain_fallback=True)` with a ` ⏳` suffix, `TELEGRAM_OUTBOX_SEND_SPACING` (3 s) apart; `RetryAfter` (429) is honoured and the same message retried; any other failure stops the round (still offline — logged once per outage). Entries older than `TELEGRAM_OUTBOX_MAX_AGE_HOURS` (72) are dropped (`outbox_expired`). The flusher never touches this process's own `retrying` entries. The `new_group` alert flag is not persisted (late `empty` lines join the current group).

### Restart Recovery

A JSON ledger (`temp/processing_ledger.json`) tracks file processing status. After restart, files within `RESTART_RECOVERY_WINDOW_SECONDS` (default 180s) are re-queued.

- `on_created` records a `queued` entry (`detected_ts`) immediately, so a file detected right before a restart (still in its stability wait) is recovered from the ledger. Pruning (100 entries) sorts by `end_ts`/`start_ts`/`detected_ts` — without `detected_ts` a fresh `queued` entry sorted as 0 and was evicted on the very write that added it.
- The mtime scans have no upper bound (`mtime >= window_start`): a file still uploading keeps getting newer mtimes, and the new watcher's initial snapshot absorbs it without ever firing `created`, so recovery is its only path.
- `FileHandler.handle_event` is an in-flight guard (class-level `_inflight_paths`, shared by the watcher's and recovery's handlers) around `_handle_event`: a concurrent duplicate is skipped, while re-copying an already-finished file still reprocesses it.

### Master Service (Windows / shawl)

In production the master (native Windows 10) runs as a Windows service via **shawl** (a maintained Rust service wrapper; NSSM is the common alternative but unmaintained since 2017), not the old Startup-folder `.bat`. This gives start-at-boot **without an interactive login** (survives an unattended power-cycle) and **auto-restart on crash** — the app has no crash supervisor of its own, so an unhandled exception otherwise exits for good ([main.py](main.py) top-level `except`).

- **Target a real interpreter, not the Microsoft Store alias.** `...\AppData\Local\Microsoft\WindowsApps\python.exe` is a per-user reparse stub that fails under a service with `os error 1920` ("file cannot be accessed by the system") and whose path moves on every Store update. Install python.org Python (all-users), disable the Store aliases, and point the service at a project venv's `.venv\Scripts\python.exe`.
- **`RESTART_VIA_SUPERVISOR`** (`main.py`, default `false`): set `true` on the master. The `.py`-change self-restart then exits with `RESTART_EXIT_CODE` (default `42`) and lets shawl relaunch, instead of `os.execv`. On Windows `os.execv` spawns a *new* PID and exits the current one, so under a PID-tracking supervisor the supervisor's fresh copy **and** the exec'd child both run → duplicate instance (double Telegram polling, dashboard port clash). `false` preserves the original in-process `os.execv` (correct only with no supervisor).
- **Service creation** — `--restart` relaunches on any unexpected exit but not on a commanded `sc stop`; `--no-log-cmd` stops shawl from capturing the app's stdout (the app already writes its own rotating logs to `LOG_PATH`, which the dashboard reads — otherwise logs are duplicated), keeping only shawl's own start/stop/restart log:
  ```bat
  shawl add --name AnalyzeVideo --cwd "C:\NAS\analyze-video" --restart --no-log-cmd ^
    --log-dir "C:\NAS\logs\shawl" -- "C:\NAS\analyze-video\.venv\Scripts\python.exe" "C:\NAS\analyze-video\main.py"
  sc config AnalyzeVideo start= delayed-auto
  ```
- **Dashboard firewall.** The service runs as LocalSystem under a *different* `python.exe` than any interactive run, so a previously-approved inbound rule doesn't apply — add one for the dashboard port or remote clients get `ERR_CONNECTION_TIMED_OUT` (silent drop, not refusal): `netsh advfirewall firewall add rule name="AnalyzeVideo Dashboard 8192" dir=in action=allow protocol=TCP localport=8192`. Set `LOG_DASHBOARD_HOST=0.0.0.0` so a boot-time or IP change can't strand the bind.
- **Deploy cycle:** `sc stop AnalyzeVideo` → copy files → `sc start AnalyzeVideo` (clean), rather than relying on the file-watch restart under the supervisor. When only remote access via the worker is available, use `bash tools/deploy_master.sh <files>` on the worker (backup, staged `.new` + rename with `main.py` last, then a delayed in-place rewrite of `main.py` to trigger one restart). The self-watcher is watchdog's **`PollingObserver`** (5 s snapshots): a renamed-in file gets a new file ID and shows up as deleted+created, never `modified`, so renames and an immediate `touch` do **not** trigger a restart — only an in-place content write after the next snapshot does.
- **Crash log.** shawl's `--no-log-cmd` discards stderr, so the top of `main.py` installs `sys.excepthook` / `threading.excepthook` hooks (stdlib-only, fully wrapped so they can never raise) that append uncaught exceptions to `crash.log` in `LOG_PATH`, falling back to the script directory (e.g. a crash before `.env` is loaded). Check `C:\NAS\logs\crash.log` and `C:\NAS\analyze-video\crash.log` when the app doesn't come back. A `SyntaxError` in `main.py` itself can't be caught this way — `deploy_master.sh` compile-checks first.

### Fast Processing Mode

When motion queue backlog exceeds a threshold, adaptive frame skipping kicks in — controlled by `FAST_MOTION_STRIDE`, `FAST_TRACK_FULL_UNTIL_SECONDS`, `FAST_TRACK_SKIP_FROM_SECONDS` env vars.

### Local Frame Analysis (Ollama / qwen3-vl)

Wind/sun produce many low-motion recordings (`no_person`, `no_significant_motion`) that used to consume Gemini's daily quota. These are now described by a local vision model (Ollama) running on the worker GPU, freeing Gemini for `significant_motion` videos. `analyze_frame.py` reads the saved event frames, base64-encodes them, and POSTs to Ollama's `/api/generate`. Runs at all hours (no quota); falls back to the original placeholder messages if Ollama is unreachable.

**Multi-frame mode (default).** When a video has ≥2 event frames they go to Ollama in ONE multi-image call (multi-frame prompt), so the model sees the whole short clip and can narrate progression and dedup naturally — more coherent than per-frame, and for reasoning models much faster (one reasoning pass instead of N + a merge). A 1-frame video is a single-image call. Set `OLLAMA_MULTI_FRAME=false` to fall back to the legacy per-frame analysis + text-only combine merge.

`detect_motion` always collects saved event-frame paths into the result dict field `event_frames` (gated only by `SAVE_INSIGNIFICANT_FRAMES`, i.e. whether frames are saved to disk at all). `analyze_video` picks the most detailed one via `_pick_best_frame` and returns it as `photo_frame`; the worker translates `event_frames` to master-perspective in `translate_result_paths`. (The old always-empty `insignificant_frames` list/parameter has been removed end-to-end.)

**Telegram delivery of frame descriptions.** When `analyze_frames_local` returns a description, the result carries `photo_frame` (the chosen frame). `telegram_notification.send_notifications` then sends a single photo (frame) with the description as caption and a "Глянути" full-video button — a standalone photo, unlike a media-group album, *can* carry an inline keyboard. Gated by `SEND_INSIGNIFICANT_FRAMES` (default `true`, read in `telegram_notification.py`); when `false`, the description falls through to the grouped text message. The frame is downscaled before upload via `TELEGRAM_FRAME_MAX_DIM` (default `1920`, longest side; `0` disables) / `TELEGRAM_FRAME_JPEG_QUALITY` (default `88`) — the on-disk frame stays full-res for the dashboard. The caption is clamped to Telegram's 1024-char limit (`_truncate_caption`), so keep the prompt's output under ~900 chars. If the photo send fails it falls back to a plain text message with the button (on the final retry), mirroring the animation path.

**Leftover-frame replies for clip-bearing videos.** A `gate_crossing`/`significant_motion` video can also carry leftover low-motion frames in `event_frames` (from secondary events), which the early-return analysis path ignores. After the primary highlight is sent, `main.handle_event` fires `schedule_extra_frame_reply` (fire-and-forget `asyncio` task): it runs `analyze_frames_local` in the `llm` lane (so the highlight is never delayed), and if a description comes back, posts the best frame (`_pick_best_frame`) as a threaded reply to the highlight via `telegram_notification.send_extra_frame_reply` (photo + caption, **no button** — the parent highlight already has one). `send_notifications` returns the primary message so it can be the reply anchor. Sent only when the LLM returns a description (Ollama down → stays quiet). Gated by `SEND_GATE_EXTRA_FRAMES` (default `true`). Purpose: surface an occasionally-interesting frame (e.g. a poorly-tracked person of interest) that the gate-crossing path would otherwise drop.

Key env vars (master): `LOCAL_FRAME_ANALYSIS_ENABLED` (default `true`), `OLLAMA_URL` (default `http://10.0.0.2:11434`), `OLLAMA_MODEL` (default `qwen3-vl:2b-instruct` — use the `-instruct` variant; the plain `qwen3-vl:2b` has mandatory chain-of-thought that breaks `num_predict` and adds 30-60s of latency), `OLLAMA_TIMEOUT` (default `60`), `OLLAMA_ATTEMPTS` (default `2`, total tries per frame — retries on a request error or empty response), `OLLAMA_IMAGE_MAX_DIM` (default `1280`, longest side; frames are downscaled before sending — a 4K frame's huge vision-patch count costs the model ~30s to encode, vs ~11s at 1280 / ~6s at 896, with grounding intact; the on-disk frame is untouched; set `0` to disable). Sampling knobs: `OLLAMA_TEMPERATURE` (default `0.8`, high for livelier/funnier output), `OLLAMA_TOP_K` (default `20`) and `OLLAMA_TOP_P` (default `0.92`) — the tight top_k/top_p clamp is what keeps the high temperature coherent (blocks the long-tail tokens that otherwise cause the 2B model to ramble/loop), `OLLAMA_NUM_PREDICT` (default `80`, caps output length — prevents the small model from rambling until it fills the context and gets aborted), `OLLAMA_REPEAT_PENALTY` (default `1.3`), `OLLAMA_MAX_CHARS` (default `300`) — a response longer than this is treated as a rambling/repetition loop (the high-temperature failure mode) and triggers a retry via `OLLAMA_ATTEMPTS`, `OLLAMA_MULTI_FRAME` (default `true`, see multi-frame mode above; `false` = legacy per-frame + combine), `OLLAMA_MULTI_MAX_FRAMES` (default `4`, cap on images per multi-frame call — extras are sampled evenly across the clip and the drop is logged), `OLLAMA_COMBINE_FRAMES` (default `true`; only used in legacy mode — merges per-frame sentences via a text-only follow-up call), `OLLAMA_THINK` (default unset/omitted; set `true` for reasoning models like gemma4 — with `OLLAMA_NUM_PREDICT=-1` — see below), `OLLAMA_KEEP_ALIVE` (default `-1` = model resident forever; set e.g. `30m` to unload during idle hours and free RAM/GPU — accepts int seconds or a duration string), `OLLAMA_PROMPT_FILE` / `OLLAMA_MULTI_PROMPT_FILE` / `OLLAMA_COMBINE_PROMPT_FILE` (override prompt file paths to swap prompts per model without editing the defaults). Worker setup: run `ollama serve` with `OLLAMA_HOST=0.0.0.0:11434`; the client sends `keep_alive` per request (from `OLLAMA_KEEP_ALIVE`), which overrides the server's own keep-alive. Prompts (all English defaults, re-read every call so edits take effect without restart): `config/prompt_frame.txt` (single frame), `config/prompt_frame_multi.txt` (multi-frame), `config/prompt_frame_combine.txt` (legacy merge).

**Random output format (`{format}` placeholder).** A prompt may contain a `{format}` placeholder (e.g. `config/prompt_frame_long_uk.txt`); `_apply_format` in `analyze_frame.py` substitutes it **per call** with one of two format snippets, chosen by a real coin flip in code — with probability `OLLAMA_HOKKU_PROBABILITY` (0–1, default `0` = always prose) it picks the hokku snippet, else prose. The randomness MUST be in code: an LLM can't make a fair random choice (greedy/low-temp decoding collapses "pick a number 1-20" to a constant — almost always 13), so asking the model to roll a die never varies. Snippets: `config/prompt_frame_fmt_prose_uk.txt` (override `OLLAMA_FORMAT_PROSE_FILE`) and `config/prompt_frame_fmt_hokku_uk.txt` (override `OLLAMA_FORMAT_HOKKU_FILE`). The shared scene/subject/anti-russism rules stay in the prompt body; only the format line is swapped. Applied at every single/multi prompt load and is a no-op for prompts without `{format}` (short/refine/Gemini). Each round logs the chosen format. `OLLAMA_HOKKU_PROBABILITY=1` forces hokku (handy for testing).

#### Alternative model: gemma4 (Ukrainian output)

`gemma4:e4b-it-q4_K_M` produces good Ukrainian (where qwen3-vl:2b is weak), at the cost of speed. Two model-specific gotchas, both handled by env only (no code change):

- **Reasoning is the quality/speed dial.** Gemma 4 is a reasoning model: on image calls it emits ~700-1000 hidden reasoning tokens (Ollama 0.20.3 discards them — not in `response` or `thinking`) before the answer. `OLLAMA_THINK=true` (with `OLLAMA_NUM_PREDICT=-1` so the reasoning isn't truncated to an empty response) gives well-grounded Ukrainian — it reads timestamps off the frame and rarely fabricates — but costs ~50-75s/frame (CPU-bound; see below). `OLLAMA_THINK=false` is ~5-10x faster (`eval_count` ~800→~40, normal `num_predict` works) but hallucinates absent objects and produces shakier grammar. We chose thinking ON: these are low-priority clips with no quota, so quality wins over latency. Note the throughput risk: at ~2-4 min/video, busy windy days can back the queue up.
- **It does not fit 4 GB VRAM.** E4B is ~8B total params (Per-Layer Embeddings); the q4 build loads to ~10.6 GB with only ~3 GB in VRAM, so it runs mostly on CPU. Higher precision (q8 = 12 GB) is slower, not better; the base (non-`it`) variant follows the prompt worse. E4B-q4-it is the sweet spot for quality on this hardware; the smaller E2B fits VRAM better (faster) at lower quality.

Multi-frame mode helps gemma especially: one reasoning pass over all frames instead of N, so a 3-frame video drops from ~4 min to ~1.5 min, and the model narrates the clip's progression coherently (validated to be both faster and better-grounded than per-frame+combine).

Recommended gemma env block: `OLLAMA_MODEL=gemma4:e4b-it-q4_K_M`, `OLLAMA_THINK=true`, `OLLAMA_NUM_PREDICT=-1`, `OLLAMA_PROMPT_FILE=config/prompt_frame_uk.txt`, `OLLAMA_MULTI_PROMPT_FILE=config/prompt_frame_multi_uk.txt`, `OLLAMA_MAX_CHARS=450` (Ukrainian runs longer), `OLLAMA_TIMEOUT=200` (thinking ON can take ~75s/frame), and optionally `OLLAMA_KEEP_ALIVE=30m` to free RAM/GPU during idle hours. Ukrainian prompts live in `config/prompt_frame_uk.txt`, `config/prompt_frame_multi_uk.txt`, `config/prompt_frame_combine_uk.txt`.

#### Two-stage mode: fast vision + Ukrainian refiner (recommended for clean Ukrainian)

Setting `OLLAMA_REFINE_MODEL` switches `analyze_frame.py` to a two-stage pipeline that gives the cleanest, russism-free Ukrainian:
1. **Stage 1 — vision (English):** `OLLAMA_MODEL` (a fast vision model, e.g. `qwen3-vl:2b-instruct`) describes each frame **per-frame, single-image** (the 2B model mishandles multi-image input, so multi-frame mode is bypassed in this path). English; grounding only — language doesn't matter here.
2. **Stage 2 — refine (Ukrainian):** `OLLAMA_REFINE_MODEL` (a dedicated Ukrainian model, e.g. `lapa` — `hf.co/lapa-llm/lapa-v0.1.2-instruct-GGUF:Q4_K_M`) merges the per-frame English descriptions into ONE cheeky Ukrainian sentence via a text-only call. lapa is Gemma-3-12B-based and native-Ukrainian, so it writes idiomatic, russism-free output and even cleans russisms in its input. The refine prompt (`config/prompt_frame_refine_uk.txt`) also strips any "camera" mentions the vision model leaks.

Why two models: lapa is a strong *text* Ukrainian model but its GGUF release ships no vision projector (`mmproj`), so it can't see images — it does the writing, a small vision model does the seeing. **VRAM note:** lapa (~9 GB) and qwen can't both sit in the 4 GB GPU; lapa's mere residency slows qwen even when qwen is 100% GPU. Set `OLLAMA_REFINE_NUM_GPU=0` to run lapa fully on CPU (frees GPU for qwen). Expect ~30s/frame + ~15-37s refine ≈ ~45s (1 frame) to ~130s (multi-frame) — quality-over-speed, as chosen.

Two-stage env vars: `OLLAMA_REFINE_MODEL` (unset = single-model mode; set = enable two-stage), `OLLAMA_REFINE_PROMPT_FILE` (default `config/prompt_frame_refine_uk.txt`; uses a `{descriptions}` placeholder), `OLLAMA_REFINE_NUM_GPU` (set `0` to force the refiner onto CPU), `OLLAMA_REFINE_KEEP_ALIVE` (overrides keep-alive for the refine model only; set `-1` so lapa — CPU-resident, 0 VRAM — never unloads and never pays its ~50s cold load; ~free given the worker's RAM headroom), `OLLAMA_REFINE_TEMPERATURE` (default `0.8`), `OLLAMA_REFINE_NUM_PREDICT` (default `120`), `OLLAMA_REFINE_REPEAT_PENALTY` (default `1.1`). Stage 1 uses the standard `OLLAMA_*` knobs; `OLLAMA_MAX_CHARS` (raise to ~450 for Ukrainian) guards both stages.

**Switching between the two setups (env-only, no code change):**
- *Two-stage (clean Ukrainian, recommended):* `OLLAMA_MODEL=qwen3-vl:2b-instruct`, `OLLAMA_PROMPT_FILE=config/prompt_frame.txt` (English), `OLLAMA_REFINE_MODEL=hf.co/lapa-llm/lapa-v0.1.2-instruct-GGUF:Q4_K_M`, `OLLAMA_REFINE_NUM_GPU=0`, `OLLAMA_REFINE_KEEP_ALIVE=-1` (keep lapa resident — kills its ~50s cold load; free on a 32 GB worker since it's 0 VRAM), `OLLAMA_MAX_CHARS=450`, `OLLAMA_TIMEOUT=200`. (Leave `OLLAMA_THINK` unset — qwen doesn't reason.)
- *Single-model gemma4:* **unset `OLLAMA_REFINE_MODEL`** and use the gemma env block above.

## Log Dashboard

The log dashboard (`tools/log_dashboard/app.py`) serves two roles:
1. **HTML dashboard** — browser-based log viewer with per-day insights, filters, charts, and inline video player
2. **JSON API** — consumed by the Android dashboard app

Enable via `ENABLE_LOG_DASHBOARD=true`. Default port: `8192`.

### JSON API endpoints

| Endpoint | Description |
|----------|-------------|
| `GET /api/days` | List of available log days (YYYY-MM-DD) |
| `GET /api/today/videos?day=` | Per-video summary (status, gate, ReID, processing time, `has_frames` indicator) |
| `GET /api/today/video/{basename}/logs?day=` | Log entries for a specific video |
| `GET /api/today/video/{basename}/reid-crops` | ReID crop image URLs (from TEMP_DIR daily dirs) |
| `GET /api/today/video/{basename}/frames` | Insignificant/no_person frame URLs (from TEMP_DIR daily dirs) |
| `GET /api/today/video/{basename}/highlight` | Highlight clip URL if available (from TEMP_DIR daily dirs) |
| `GET /api/today/gate-crossings?day=` | Videos with ReID crops: basename, time, direction, status, scores, crop URLs |
| `GET /api/today/stats?day=` | Aggregated stats (status counts, gate counts, processing times, away/back intervals). For today, open away intervals get `dur` filled with elapsed time and an `ongoing: true` flag. A second away while one is open closes the earlier one as `missed_end: true` (end unknown, `end_before` = the next away's HH:MM); a second back in a row gives `missed_start: true` (`start_after` = the previous back's HH:MM). Reactions declined as false positives (`Reaction removed.` / `AUTO Reaction removed.`) are dropped before pairing, so they don't cause a missed mark. Each interval carries `start_video`/`end_video` and `start_crop`/`end_crop` (first ReID crop URL or null) |
| `GET /api/stats/overall` | Overall stats with per-day data, events heatmap, weekday heatmap. Heatmaps use the union of (log-file days, cached days) excluding today so the pattern window survives log retention; weekday cells include per-bin `away_occurrences` / `back_occurrences` |
| `GET /api/stats/reid` | ReID auto-detection accuracy per day: TP/FP/FN, precision/recall/F1, average match score, 7-day MA. Each per-day entry also returns `events: [{video, hhmmss, kind: TP\|FP\|FN\|FPFN, score, crop_url}]` for the recognition-wall view. Persisted in `temp/reid_metrics_cache.json` (v3) and never pruned |
| `GET /api/camera` | Camera reachability alone (`{camera: {...}\|null}`) — see Camera Monitor |
| `GET /api/monitoring` | Master CPU/RAM/battery + `telegram_outbox_pending` + `camera` (see Camera Monitor) + `power` (see Power Monitor) + worker health proxy (incl. worker-reported `nas_route`/`nas_source`, plus master-side `route` (`primary`/`fallback`), `route_url`, `fallback_configured`) + recent processing ledger |
| `GET /api/events/latest?since=` | Away/back events with current home/away status (for notifications), plus `camera_status` / `camera_offline_since`. May include `next_prediction: {kind: "away"\|"back", predicted_hhmm, confidence, basis_count, basis_total, imminent}` when the same-weekday pattern has ≥4 samples, ≥30% confidence, and the predicted time is within a 3-hour horizon (back predictions also require ≥20 min after the away start) |
| `POST /api/reid/copy` | Copy ReID crop to positive or negative gallery |
| `GET /api/image/{basename}` | Serve images (crops, frames) from TEMP_DIR or VIDEO_FOLDER |
| `GET /api/highlight/{basename}` | Serve highlight clips from TEMP_DIR daily dirs |

All `?day=` parameters default to today (or latest available day). API responses use per-day caching (30s TTL, max 7 days in memory). The `_walk_daily_dirs()` helper restricts file searches to `YYYYMMDD`-named subdirectories of `TEMP_DIR` to avoid scanning unrelated folders (e.g., `training/`).

The `has_frames` field in `/api/today/videos` is derived from "Saved ... frame to" log messages via `collect_metrics()`, avoiding filesystem scans during video list construction.

Worker health is proxied via `_get_worker_health()` with 30s cache. When the worker is configured (`WORKER_URL` set) but unreachable, returns `{"status": "offline"}` instead of `null`.

The worker part of `/api/monitoring` merges two sources: the worker's own `/health` (`nas_route` from the `nas-failover` drop-in, `nas_source` from `/proc/mounts`) and the master's live routing state from `worker.client.get_worker_url()` (`route`, `route_url`, `fallback_configured`) — the dashboard runs in the master process, so no extra call is needed. `route` is the last route that answered, so it's meaningful only while `status` is `ok`.

`/api/monitoring` reads master stats from `psutil` — `cpu_percent(interval=None)` (non-blocking, 10s cache), `virtual_memory()`, `sensors_battery()`.

## Language Note

User-facing messages, Telegram captions, and the Gemini prompt are in Ukrainian.

## Tools Directory

- `tools/run_detect_motion.py` — Single video analysis CLI
- `tools/validate_log_replay.py` — Batch re-analysis from logs
- `tools/reid_gallery_dedupe.py` — Find duplicate ReID gallery images
- `tools/empty_size_report.py` — Smallest recordings in the logs with their status (calibrate `EMPTY_VIDEO_MAX_BYTES`)
- `tools/deploy_master.sh` — Remote deploy to the master's workdir over the NAS (compile check, backup, staged rename with `main.py` last, delayed in-place restart trigger)
- `tools/finetuning/` — YOLO training and export scripts
- `tools/log_dashboard/` — FastAPI web dashboard + JSON API for Android app (enable via `ENABLE_LOG_DASHBOARD=true`)
