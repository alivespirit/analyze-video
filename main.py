# --- Crash logger: keep this block FIRST, stdlib-only, and never let it raise ----------------
# The Windows service wrapper (shawl --no-log-cmd) discards stderr, so an uncaught exception
# during startup (bad import, bad .env value, ...) would otherwise leave no trace at all.
# Append any uncaught exception — main thread or other threads — to crash.log in LOG_PATH
# (falls back to this script's directory if LOG_PATH isn't loaded yet / isn't writable).
# Then hand off to the previous hook, so behaviour is otherwise unchanged.
import os
import sys
import threading
import traceback


def _write_crash_log(kind, exc_type, exc_value, exc_tb):
    try:
        if exc_type is not None and issubclass(exc_type, (KeyboardInterrupt, SystemExit)):
            return
        import datetime as _dt
        text = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        header = (f"===== {_dt.datetime.now():%Y-%m-%d %H:%M:%S} {kind} "
                  f"pid={os.getpid()} python={sys.version.split()[0]} =====\n")
        for log_dir in (os.getenv("LOG_PATH"), os.path.dirname(os.path.abspath(__file__))):
            if not log_dir:
                continue
            try:
                with open(os.path.join(log_dir, "crash.log"), "a", encoding="utf-8") as f:
                    f.write(header + text + "\n")
                return
            except Exception:
                continue
    except Exception:
        pass


def _install_crash_logger():
    try:
        prev_hook = sys.excepthook

        def _hook(exc_type, exc_value, exc_tb):
            try:
                _write_crash_log("uncaught exception", exc_type, exc_value, exc_tb)
            except Exception:
                pass
            try:
                prev_hook(exc_type, exc_value, exc_tb)
            except Exception:
                pass

        sys.excepthook = _hook

        prev_thread_hook = threading.excepthook

        def _thread_hook(args):
            try:
                name = getattr(getattr(args, "thread", None), "name", "?")
                _write_crash_log(f"uncaught exception in thread {name}",
                                 args.exc_type, args.exc_value, args.exc_traceback)
            except Exception:
                pass
            try:
                prev_thread_hook(args)
            except Exception:
                pass

        threading.excepthook = _thread_hook
    except Exception:
        pass


_install_crash_logger()
# ---------------------------------------------------------------------------------------------

import asyncio
import concurrent.futures
import logging
import sys
import time
import json
import psutil
import threading
import shutil
import re
from types import SimpleNamespace
from datetime import datetime, timedelta

from dotenv import load_dotenv
from telegram.ext import Application, CallbackQueryHandler, MessageReactionHandler

from watchdog.events import FileSystemEventHandler
from watchdog.observers.polling import PollingObserver as Observer

from logging.handlers import TimedRotatingFileHandler


RESTART_REQUESTED = False
MAIN_SCRIPT_PATH = os.path.abspath(__file__)

# Load environment variables early, before reading any config from os.getenv.
# Important: override=True ensures that changes to .env take effect across self-restarts
# (os.execv inherits the parent environment). If you need a different env file, set DOTENV_PATH.
DOTENV_LOADED_FROM = None
try:
    dotenv_path = os.getenv("DOTENV_PATH")
    if not dotenv_path:
        dotenv_path = os.path.join(os.path.dirname(MAIN_SCRIPT_PATH), ".env")
    if dotenv_path and os.path.exists(dotenv_path):
        DOTENV_LOADED_FROM = dotenv_path
        load_dotenv(dotenv_path=dotenv_path, override=True)
    else:
        # Fallback: default search behavior (current working directory, etc.)
        load_dotenv(override=True)
except Exception:
    # Never fail startup because of dotenv issues.
    pass

class MainScriptChangeHandler(FileSystemEventHandler):
    def __init__(self, stop_event_ref, watch_dir):
        self.stop_event = stop_event_ref
        self.watch_dir = os.path.abspath(watch_dir)
        self.triggered_restart = False # Ensure we only trigger once

    def on_modified(self, event):
        """
        Handles the file modification event from watchdog.
        If a top-level Python file (*.py) in SCRIPT_DIR is modified, trigger graceful restart.
        """
        if self.triggered_restart:
            return

        changed_path = os.path.abspath(event.src_path)
        # React to .py files directly under SCRIPT_DIR, under tools/log_dashboard, or under worker/
        log_dashboard_dir = os.path.join(self.watch_dir, "tools", "log_dashboard")
        worker_dir = os.path.join(self.watch_dir, "worker")
        is_main_dir_py = os.path.dirname(changed_path) == self.watch_dir and changed_path.endswith('.py')
        is_log_dashboard_py = os.path.dirname(changed_path) == log_dashboard_dir and changed_path.endswith('.py')
        is_worker_py = os.path.dirname(changed_path) == worker_dir and changed_path.endswith('.py')
        if is_main_dir_py or is_log_dashboard_py or is_worker_py:
            logger.info(f"Detected change in {changed_path}. Initiating graceful restart...")
            global RESTART_REQUESTED
            RESTART_REQUESTED = True
            self.stop_event.set() # Signal all other components to stop
            self.triggered_restart = True # Prevent further triggers from this handler instance

class LogDashboardChangeHandler(FileSystemEventHandler):
    def __init__(self, runner, exts=(".py", ".html", ".css")):
        self.runner = runner
        self.exts = exts
        self._last_restart = 0

    def on_modified(self, event):
        if event.is_directory:
            return
        if not any(event.src_path.endswith(ext) for ext in self.exts):
            return
        # Debounce rapid successive changes
        now = time.time()
        if now - self._last_restart < 0.5:
            return
        self._last_restart = now
        logger.info(f"Log dashboard change detected in {event.src_path}. Restarting dashboard...")
        try:
            self.runner.restart()
            logger.info("Log dashboard restarted.")
        except Exception as e:
            logger.error(f"Failed to restart log dashboard: {e}", exc_info=True)

class DashboardRunner:
    def __init__(self, app, host: str, port: int, log_level: str = "info"):
        self.app = app
        self.host = host
        self.port = port
        self.log_level = log_level
        self.server = None
        self.thread = None

    def start(self):
        import uvicorn
        config = uvicorn.Config(self.app, host=self.host, port=self.port, log_level=self.log_level)
        self.server = uvicorn.Server(config)

        def _run_dashboard():
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            self.server.run()

        self.thread = threading.Thread(target=_run_dashboard, name="LogDashboard", daemon=True)
        self.thread.start()
        logger.info(f"Log dashboard started at http://{self.host}:{self.port}")

    def stop(self):
        if self.server is not None:
            try:
                self.server.should_exit = True
            except Exception:
                pass
        if self.thread and self.thread.is_alive():
            try:
                self.thread.join(timeout=3.0)
            except Exception:
                pass
        self.server = None
        self.thread = None

    def restart(self):
        self.stop()
        self.start()

LOG_PATH = os.getenv("LOG_PATH", default="")
ENABLE_LOG_DASHBOARD = os.getenv("ENABLE_LOG_DASHBOARD", "false").lower() == "true"
LOG_DASHBOARD_PORT = int(os.getenv("LOG_DASHBOARD_PORT", "8000"))
LOG_DASHBOARD_HOST = os.getenv("LOG_DASHBOARD_HOST", "0.0.0.0")
RESTART_RECOVERY_WINDOW_SECONDS = int(os.getenv("RESTART_RECOVERY_WINDOW_SECONDS", "180"))
# When running under an external service supervisor (shawl/NSSM/Task Scheduler), restart by
# exiting with RESTART_EXIT_CODE and letting the supervisor relaunch us, instead of os.execv.
# On Windows os.execv spawns a NEW pid and lets this process exit, so a supervisor sees "its"
# process die and starts a SECOND instance (duplicate Telegram polling + dashboard port clash).
# Default false preserves the original in-process os.execv self-restart (correct with no supervisor).
RESTART_VIA_SUPERVISOR = os.getenv("RESTART_VIA_SUPERVISOR", "false").lower() == "true"
RESTART_EXIT_CODE = int(os.getenv("RESTART_EXIT_CODE", "42"))
RETENTION_DAYS = int(os.getenv("RETENTION_DAYS", "8"))
RETENTION_CLEANUP_TIME = os.getenv("RETENTION_CLEANUP_TIME", "00:10")  # HH:MM
TEMP_RETENTION_DAYS = 30

class CustomTimedRotatingFileHandler(TimedRotatingFileHandler):
    def rotation_filename(self, default_name):
        """
        Produce a custom rotated filename without a post-rename step.

        Default TimedRotatingFileHandler builds `default_name` like:
        <dir>/<basename>.YYYY-MM-DD (for when="midnight")

        We transform it to:
        <dir>/<basename_without_ext>_YYYY-MM-DD.log
        """
        dir_name, base_name = os.path.split(self.baseFilename)
        # Extract the date suffix from default_name (everything after "<base_name>.")
        _, default_base = os.path.split(default_name)
        if default_base.startswith(base_name + "."):
            suffix = default_base[len(base_name) + 1:]
        else:
            # Fallback: use the default base as-is (unlikely, but safe)
            suffix = default_base

        # Remove trailing .log only if present
        base_no_ext = base_name[:-4] if base_name.endswith(".log") else base_name
        return os.path.join(dir_name, f"{base_no_ext}_{suffix}.log")

    def getFilesToDelete(self):
        """
        Return the list of old rotated files to delete, honoring backupCount.

        Supports both patterns to ensure cleanup works even if older runs used
        the default naming or the custom naming:
          - <basename>.YYYY-MM-DD
          - <basename_without_ext>_YYYY-MM-DD.log
        """
        if self.backupCount <= 0:
            return []

        dir_name, base_name = os.path.split(self.baseFilename)
        base_no_ext = base_name[:-4] if base_name.endswith(".log") else base_name

        candidates = []
        try:
            for fname in os.listdir(dir_name or "."):
                # Pattern 1: default rotation `<basename>.YYYY-MM-DD`
                if fname.startswith(base_name + "."):
                    suffix = fname[len(base_name) + 1:]
                    if hasattr(self, "extMatch") and self.extMatch and self.extMatch.match(suffix):
                        candidates.append(os.path.join(dir_name, fname))
                        continue

                # Pattern 2: custom rotation `<basename_without_ext>_YYYY-MM-DD.log`
                if fname.startswith(base_no_ext + "_") and fname.endswith(".log"):
                    suffix = fname[len(base_no_ext) + 1:-4]
                    if hasattr(self, "extMatch") and self.extMatch and self.extMatch.match(suffix):
                        candidates.append(os.path.join(dir_name, fname))
        except FileNotFoundError:
            return []

        # Sort by modification time (oldest first) for robust cleanup
        try:
            candidates.sort(key=lambda p: os.path.getmtime(p))
        except Exception:
            # Fallback to lexicographic sort if mtime fails
            candidates.sort()

        if len(candidates) <= self.backupCount:
            return []
        # Delete oldest files beyond backupCount
        return candidates[: len(candidates) - self.backupCount]

# Custom filter to suppress stacktraces for network errors while keeping the error messages
class NetworkErrorFilter(logging.Filter):
    def filter(self, record):
        """
        Suppresses stack traces for common, non-critical network errors.
        This keeps the logs cleaner by showing the error message without the full traceback.
        """
        # Only suppress stacktraces (exc_info) for network-related errors, keep the message
        if record.levelname == 'ERROR' and record.exc_info:
            message = record.getMessage()
            if any(phrase in message for phrase in [
                'Exception happened while polling for updates',
                'getaddrinfo failed',
                'ConnectError',
                'NetworkError'
            ]):
                # Keep the error message but remove the stacktrace
                record.exc_info = None
                record.exc_text = None
                record.stack_info = None
        return True


class SocketSendBurstFilter(logging.Filter):
    """Collapse bursts of identical low-level socket warnings.

    Keeps the first message, suppresses duplicates for a short cooldown,
    then emits one summary line before allowing the next original message.
    """

    def __init__(self, cooldown_s: float = 5.0):
        super().__init__()
        self.cooldown_s = float(max(0.1, cooldown_s))
        self._last_emit_ts = 0.0
        self._suppressed = 0
        self._lock = threading.Lock()

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = record.getMessage()
        except Exception:
            return True

        # Target only this noisy warning pattern.
        if msg != "socket.send() raised exception.":
            return True

        now = time.monotonic()
        with self._lock:
            if (now - self._last_emit_ts) < self.cooldown_s:
                self._suppressed += 1
                return False

            # Cooldown elapsed: emit one summary about previously suppressed duplicates.
            if self._suppressed > 0:
                record.msg = (
                    "socket.send() raised exception. "
                    f"(suppressed {self._suppressed} duplicate warnings over ~{self.cooldown_s:.0f}s)"
                )
                record.args = ()
                self._suppressed = 0

            self._last_emit_ts = now
            return True

# --- Logging Setup ---
log_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
log_file = os.path.join(LOG_PATH, "video_processor.log")
file_handler = CustomTimedRotatingFileHandler(
    log_file, when="midnight", interval=1, backupCount=60, encoding='utf8', utc=False
)
file_handler.setFormatter(log_formatter)
file_handler.setLevel(logging.INFO)

# Console Handler
console_handler = logging.StreamHandler()
console_handler.setFormatter(log_formatter)
console_handler.setLevel(logging.INFO)

# --- FIX: Apply the filter directly to the handlers ---
network_filter = NetworkErrorFilter()
socket_burst_filter = SocketSendBurstFilter(cooldown_s=5.0)
file_handler.addFilter(network_filter)
file_handler.addFilter(socket_burst_filter)
console_handler.addFilter(network_filter)
console_handler.addFilter(socket_burst_filter)

# Get the root logger and add handlers
logger = logging.getLogger()
logger.setLevel(logging.INFO) # Set root logger level
logger.addHandler(file_handler)
logger.addHandler(console_handler)
# ---------------------

if DOTENV_LOADED_FROM:
    logger.info(f"Loaded environment variables from: {DOTENV_LOADED_FROM} (override=True)")
else:
    logger.info("Loaded environment variables from default dotenv search (override=True)")

logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("telegram.ext").setLevel(logging.WARNING)
logging.getLogger("moviepy").setLevel(logging.WARNING) # Keep moviepy logs quiet
logging.getLogger("ultralytics").setLevel(logging.WARNING) # Suppress YOLO logs

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
USERNAME = os.getenv("TELEGRAM_NOTIFY_USERNAME")
VIDEO_FOLDER = os.getenv("VIDEO_FOLDER")
OBJECT_DETECTION_MODEL_PATH = os.getenv("OBJECT_DETECTION_MODEL_PATH", default=os.path.join("models", "yolo12n_openvino_model"))
TESLA_EMAIL = os.getenv("TESLA_EMAIL")
TESLA_REFRESH_TOKEN = os.getenv("TESLA_REFRESH_TOKEN")

# --- Define and create a local temporary directory ---
# Get the directory where the script is located
SCRIPT_DIR = os.path.dirname(MAIN_SCRIPT_PATH) # MAIN_SCRIPT_PATH is already defined
# Define the path for the temp subfolder
TEMP_DIR = os.path.join(SCRIPT_DIR, "temp")
# Create the temp directory if it doesn't exist; this is safe to run every time.
try:
    os.makedirs(TEMP_DIR, exist_ok=True)
    logger.info(f"Temporary file directory ensured at: {TEMP_DIR}")
except OSError as e:
    logger.critical(f"Could not create temporary directory at {TEMP_DIR}: {e}", exc_info=True)
    exit(1) # Can't proceed without a temp dir, so exit.
# ---------------------------------------------

# Marker file to record restart timestamp
RESTART_MARKER_PATH = os.path.join(TEMP_DIR, "restart_marker.json")
# Processing ledger to track file statuses across restarts
PROCESSING_LEDGER_PATH = os.path.join(TEMP_DIR, "processing_ledger.json")
PROCESSING_LEDGER_LOCK = threading.RLock()

# Keep highlight clips after telegram send (cleaned up by daily dir retention instead)
KEEP_HIGHLIGHTS_CLIPS = os.getenv("KEEP_HIGHLIGHTS_CLIPS", "true").strip().lower() in ("true", "1", "yes")

# --- Check Environment Variables ---
if not all([GEMINI_API_KEY, TELEGRAM_TOKEN, CHAT_ID, USERNAME, VIDEO_FOLDER]):
    logger.critical("ERROR: One or more essential environment variables are missing. Exiting.")
    exit(1) # Exit if critical env vars are missing
if not os.path.isdir(VIDEO_FOLDER):
    logger.critical(f"ERROR: VIDEO_FOLDER '{VIDEO_FOLDER}' does not exist or is not a directory. Exiting.")
    exit(1)
if not os.path.exists(OBJECT_DETECTION_MODEL_PATH):
    logger.critical(f"ERROR: OBJECT_DETECTION_MODEL_PATH '{OBJECT_DETECTION_MODEL_PATH}' does not exist. Exiting.")
    exit(1)
# -----------------------------------

# Import after .env and logging are configured to ensure modules read env vars
from analyze_video import analyze_video, _pick_best_frame
from analyze_frame import analyze_frames_local
from worker.client import (
    detect_motion_local,
    detect_motion_remote_async,
    worker_available,
    invalidate_worker_health,
    get_worker_battery,
    wait_for_worker_wake,
    worker_monitor_loop,
    get_worker_url,
    get_nas_route,
    set_route_change_callback,
    set_gpu_change_callback,
    get_worker_unavailable_reason,
    WORKER_ENABLED,
    WORKER_URL,
    WORKER_URL_FALLBACK,
)
from telegram_notification import button_callback, send_notifications, reaction_callback, cleanup_temp_media, send_extra_frame_reply
from path_utils import parse_datetime_from_path
import re
from camera_monitor import camera_monitor_loop, _fmt_duration_uk as _fmt_duration_short
from power_monitor import power_monitor_loop, _fmt_duration_uk

# Initialize the Application
try:
    application = Application.builder() \
        .token(TELEGRAM_TOKEN) \
        .http_version("1.1") \
        .get_updates_http_version("1.1") \
        .connection_pool_size(32) \
        .pool_timeout(60) \
        .read_timeout(60) \
        .write_timeout(60) \
        .build()
    logger.info("Telegram Application built successfully.")
except Exception as e:
     logger.critical(f"Failed to build Telegram Application: {e}", exc_info=True)
     exit(1)

# Thread Pool Executor for Blocking Tasks
# We limit the pool to 1 worker. This effectively creates a processing queue,
# preventing multiple CPU-heavy 'detect_motion' tasks from running simultaneously
# and overwhelming the system.
max_workers = 1
# Analysis runs in separate concurrency lanes, picked per video by motion status (see process loop).
# Each lane is its own pool so lanes can't head-of-line block each other, and each pool's size is the
# natural rate-limiter for the resource it uses:
#   - fast:   instant work (no_motion, gate_crossing) — pure formatting, no external call
#   - llm:    local vision LLM (Ollama) — the worker's single GPU serializes, so default 1
#   - gemini: Gemini API — keep small to stay under the RPM quota, default 1
# Effect: a gate_crossing returns instantly even while several no_person clips sit in the local LLM,
# and Gemini (significant_motion) runs in parallel with the local LLM (no_person) instead of behind it.
FAST_ANALYSIS_WORKERS = int(os.getenv("FAST_ANALYSIS_WORKERS", "2"))
LOCAL_LLM_MAX_WORKERS = int(os.getenv("LOCAL_LLM_MAX_WORKERS", "1"))
GEMINI_MAX_WORKERS = int(os.getenv("GEMINI_MAX_WORKERS", "1"))
# Clip-bearing videos (gate_crossing/significant_motion) can also produce leftover low-motion frames.
# When enabled, the best such frame is analyzed by the local LLM (in the llm lane, off the critical
# path) and posted as a threaded reply to the highlight — so an occasionally-interesting frame
# (e.g. a poorly-tracked person of interest) isn't silently dropped.
SEND_GATE_EXTRA_FRAMES = os.getenv("SEND_GATE_EXTRA_FRAMES", "true").strip().lower() in ("true", "1", "yes")
# Near-empty recordings (camera upload broken — typically the router's Wi-Fi misbehaving)
# get status `empty`: no motion detection, a distinct Telegram line. A real 4K clip is MBs;
# broken uploads land as <~100 KB; legit 640x360 low-res clips can be small, so keep a
# margin (check logs before raising). 0 = only 0-byte files count as empty.
EMPTY_VIDEO_MAX_BYTES = int(os.getenv("EMPTY_VIDEO_MAX_BYTES", "200000"))
# Before declaring a file empty, wait this long and re-check its size, so a stalled-but-
# still-uploading file isn't misclassified. 0 = no re-check.
EMPTY_VIDEO_CONFIRM_SECONDS = float(os.getenv("EMPTY_VIDEO_CONFIRM_SECONDS", "20"))
# A 0-byte file that never grows is declared empty after this long (it used to wait forever).
ZERO_SIZE_FILE_TIMEOUT_SECONDS = float(os.getenv("ZERO_SIZE_FILE_TIMEOUT_SECONDS", "300"))
# An `empty` file starts a NEW Telegram group message (→ a phone notification) when no other
# empty file was seen within this many seconds (start of a new outage); otherwise it joins
# the current group silently, so a long outage doesn't ping for every file.
EMPTY_ALERT_GAP_SECONDS = float(os.getenv("EMPTY_ALERT_GAP_SECONDS", "1800"))
_last_empty_ts = 0.0
# Auto router reboot (router_control.py, Huawei WS5200 web API, stdlib only): when
# ROUTER_REBOOT_EMPTY_COUNT empty recordings arrive within ROUTER_REBOOT_WINDOW_SECONDS, or
# ROUTER_REBOOT_CONSECUTIVE_COUNT empties arrive in a row with no good upload in between (any time
# span — at night the camera sends only 1-2 videos/hour, so the window never fills), post a
# Telegram notice and reboot the router. Guarded by a cooldown and a rolling-24h cap, persisted in
# ROUTER_REBOOT_STATE_FILE so restarts don't reset them (if the camera itself is broken, a reboot
# won't help — the limits stop a reboot loop). Credentials: ROUTER_USERNAME/ROUTER_PASSWORD or
# ROUTER_SECRET_FILE; ROUTER_URL (default http://192.168.1.1).
ROUTER_REBOOT_ENABLED = os.getenv("ROUTER_REBOOT_ENABLED", "false").strip().lower() in ("true", "1", "yes")
ROUTER_REBOOT_EMPTY_COUNT = max(1, int(os.getenv("ROUTER_REBOOT_EMPTY_COUNT", "2")))
ROUTER_REBOOT_WINDOW_SECONDS = float(os.getenv("ROUTER_REBOOT_WINDOW_SECONDS", "1800"))
# Consecutive empties regardless of time (0 = off). Any non-empty upload resets the streak; it's
# persisted in the state file so a restart in the middle of a quiet night doesn't lose it.
ROUTER_REBOOT_CONSECUTIVE_COUNT = max(0, int(os.getenv("ROUTER_REBOOT_CONSECUTIVE_COUNT", str(ROUTER_REBOOT_EMPTY_COUNT))))
ROUTER_REBOOT_COOLDOWN_SECONDS = float(os.getenv("ROUTER_REBOOT_COOLDOWN_SECONDS", "7200"))
ROUTER_REBOOT_MAX_PER_DAY = int(os.getenv("ROUTER_REBOOT_MAX_PER_DAY", "3"))
ROUTER_REBOOT_STATE_FILE = os.getenv("ROUTER_REBOOT_STATE_FILE", "")  # default: TEMP_DIR/router_reboot.json
_router_empty_ts: list[float] = []
_router_reboot_running = False
if ROUTER_REBOOT_ENABLED:
    logger.info(f"Router auto-reboot enabled: {ROUTER_REBOOT_EMPTY_COUNT} empty recordings within "
                f"{int(ROUTER_REBOOT_WINDOW_SECONDS)}s or {ROUTER_REBOOT_CONSECUTIVE_COUNT} in a row; cooldown {int(ROUTER_REBOOT_COOLDOWN_SECONDS)}s, "
                f"max {ROUTER_REBOOT_MAX_PER_DAY}/24h.")
try:
    # A dedicated executor for CPU-bound motion detection to ensure it runs one at a time.
    motion_executor = concurrent.futures.ThreadPoolExecutor(max_workers=max_workers)
    logger.info("ThreadPoolExecutor for motion detection initialized with a single worker.")

    # I/O-bound analysis lanes (see note above).
    fast_executor = concurrent.futures.ThreadPoolExecutor(max_workers=FAST_ANALYSIS_WORKERS)
    llm_executor = concurrent.futures.ThreadPoolExecutor(max_workers=LOCAL_LLM_MAX_WORKERS)
    gemini_executor = concurrent.futures.ThreadPoolExecutor(max_workers=GEMINI_MAX_WORKERS)
    logger.info("Analysis executors initialized (fast=%d, local_llm=%d, gemini=%d).",
                FAST_ANALYSIS_WORKERS, LOCAL_LLM_MAX_WORKERS, GEMINI_MAX_WORKERS)
except Exception as e:
     logger.critical(f"Failed to initialize ThreadPoolExecutors: {e}", exc_info=True)
     exit(1)


# --- Motion queue depth tracking (for adaptive fast-processing) ---
# ThreadPoolExecutor doesn't expose its queue size as public API; we track it ourselves.
# Depth includes the currently running item (if any) plus all waiting submissions.
MOTION_QUEUE_FAST_THRESHOLD = int(os.getenv("MOTION_QUEUE_FAST_THRESHOLD", "8"))
# Hysteresis thresholds (preferred). If not set, fall back to MOTION_QUEUE_FAST_THRESHOLD.
MOTION_QUEUE_FAST_ENTER_THRESHOLD = int(
    os.getenv("MOTION_QUEUE_FAST_ENTER_THRESHOLD", str(MOTION_QUEUE_FAST_THRESHOLD))
)
MOTION_QUEUE_FAST_EXIT_THRESHOLD = int(
    os.getenv("MOTION_QUEUE_FAST_EXIT_THRESHOLD", str(max(0, MOTION_QUEUE_FAST_ENTER_THRESHOLD - 3)))
)
MOTION_QUEUE_DEPTH_LOCK = threading.Lock()
MOTION_QUEUE_DEPTH = 0
MOTION_FAST_MODE_ENABLED = False


def motion_queue_dec() -> int:
    global MOTION_QUEUE_DEPTH
    global MOTION_FAST_MODE_ENABLED
    with MOTION_QUEUE_DEPTH_LOCK:
        MOTION_QUEUE_DEPTH = max(0, int(MOTION_QUEUE_DEPTH) - 1)
        if MOTION_FAST_MODE_ENABLED and int(MOTION_QUEUE_DEPTH) <= int(MOTION_QUEUE_FAST_EXIT_THRESHOLD):
            MOTION_FAST_MODE_ENABLED = False
        return int(MOTION_QUEUE_DEPTH)


def motion_queue_inc_and_decide_fast() -> tuple[int, bool]:
    """Increment motion queue depth and decide if this task should use fast processing.

    Uses hysteresis:
      - enable fast mode when queue depth (before increment) >= ENTER threshold
      - disable fast mode when queue depth drops to <= EXIT threshold (handled in motion_queue_dec)
    """
    global MOTION_QUEUE_DEPTH
    global MOTION_FAST_MODE_ENABLED
    with MOTION_QUEUE_DEPTH_LOCK:
        queue_before = int(MOTION_QUEUE_DEPTH)
        if not MOTION_FAST_MODE_ENABLED and int(MOTION_QUEUE_FAST_ENTER_THRESHOLD) > 0 and queue_before >= int(MOTION_QUEUE_FAST_ENTER_THRESHOLD):
            MOTION_FAST_MODE_ENABLED = True

        fast = bool(MOTION_FAST_MODE_ENABLED)
        MOTION_QUEUE_DEPTH = queue_before + 1
        return int(MOTION_QUEUE_DEPTH), fast


# --- FileHandler (uses executor) ---
class FileHandler(FileSystemEventHandler):
    def __init__(self, loop, app):
        self.loop = loop
        self.app = app
        self.logger = logging.getLogger(__name__)

    def on_created(self, event):
        """
        Handles the 'file created' event from watchdog for .mp4 files.
        Schedules the `handle_event` coroutine to run on the event loop.

        Args:
            event (watchdog.events.FileSystemEvent): The event object from watchdog.
        """
        if event.is_directory: return
        if not event.src_path.endswith('.mp4'): return

        # Record the file immediately so restart recovery can pick it up even if we
        # restart while waiting for the file to become stable (mid-write).
        try:
            update_processing_ledger(event.src_path, "queued", {"detected_ts": time.time()})
        except Exception as e:
            # Ledger write must not break the watchdog thread.
            self.logger.warning(f"Failed to write queued ledger entry for {event.src_path}: {e}")

        coro = self.handle_event(event)
        if self.loop.is_running():
            asyncio.run_coroutine_threadsafe(coro, self.loop)
        else:
            self.logger.warning(f"Event loop not running when trying to schedule handler for {event.src_path}")

    # Paths currently in handle_event, shared by every FileHandler instance (the watcher's and
    # restart recovery's), so the same file can't be processed twice concurrently. Only touched
    # on the event loop, so no lock is needed.
    _inflight_paths: set = set()

    async def handle_event(self, event):
        """Duplicate guard around `_handle_event` (watcher vs. restart recovery overlap).
        Only concurrent duplicates are skipped: re-copying a finished file still reprocesses it."""
        file_path = event.src_path
        if file_path in FileHandler._inflight_paths:
            self.logger.info(f"[{os.path.basename(file_path)}] Already being processed; skipping duplicate event.")
            return
        FileHandler._inflight_paths.add(file_path)
        try:
            await self._handle_event(event)
        finally:
            FileHandler._inflight_paths.discard(file_path)

    async def _handle_event(self, event):
        """
        The core asynchronous handler for processing a new video file.

        This function orchestrates the entire pipeline for a single video:
        1.  Waits for the file to be fully written to disk.
        2.  Runs motion detection: async on the remote worker, or in `motion_executor` (CPU-bound) locally.
        3.  Runs `analyze_video` in a status-routed concurrency lane (fast / local-LLM / Gemini) so
            instant work isn't blocked by slow analysis and Gemini runs in parallel with the local LLM.
        4.  Acquires a lock to safely interact with Telegram.
        5.  Sends the results (animation, text, photos) to the Telegram chat.
        6.  Groups messages for insignificant motion to avoid spam.
        7.  Cleans up temporary files (highlight clips, frames).

        Args:
            event (watchdog.events.FileSystemEvent): The event object from watchdog.
        """
        # This function is replaced with the new logic
        file_path = event.src_path
        file_basename = os.path.basename(file_path)
        # Build timestamp text like "HHHMMM" for buttons, robust to legacy/new formats
        dt = None
        try:
            dt = parse_datetime_from_path(file_path)
        except Exception:
            dt = None
        if dt:
            timestamp_text = f"{dt.strftime('%H')}H{dt.strftime('%M')}M"
        else:
            # Fallback for unexpected names: derive HH from parent folder, MM from basename
            parent = file_path.split(os.path.sep)[-2] if os.path.sep in file_path else ""
            hh = parent[-2:] if len(parent) >= 2 and parent[-2:].isdigit() else None
            mm = None
            m_mmss = re.match(r"^(\d{2})M(\d{2})S", file_basename)
            if m_mmss:
                mm = m_mmss.group(1)
            else:
                m_digits = re.match(r"^(\d{2})(\d{2})", file_basename)
                if m_digits:
                    mm = m_digits.group(1)
            safe_hh = hh if (isinstance(hh, str) and len(hh) == 2 and hh.isdigit()) else "00"
            safe_mm = mm if (isinstance(mm, str) and len(mm) == 2 and mm.isdigit()) else "00"
            timestamp_text = f"{safe_hh}H{safe_mm}M"
        self.logger.info(f"[{file_basename}] New file detected: {file_path.split(os.path.sep)[-2]}/{file_basename}")

        # Ensure the file is represented in the ledger even if this handler is invoked
        # from restart recovery (which bypasses the watchdog on_created callback).
        update_processing_ledger(file_path, "queued", {"detected_ts": time.time()})

        try:
            file_size = await self.wait_for_file_stable(file_path, file_basename)
            if file_size <= EMPTY_VIDEO_MAX_BYTES and EMPTY_VIDEO_CONFIRM_SECONDS > 0:
                # Re-check once: a stalled upload may still resume.
                await asyncio.sleep(EMPTY_VIDEO_CONFIRM_SECONDS)
                if os.path.getsize(file_path) != file_size:
                    self.logger.info(f"[{file_basename}] Small file is still growing; waiting for it to finish.")
                    file_size = await self.wait_for_file_stable(file_path, file_basename)
        except FileNotFoundError:
            self.logger.warning(f"[{file_basename}] File disappeared before analysis could start.")
            return
        except Exception as e_wait:
            self.logger.error(f"[{file_basename}] Error waiting for file stability: {e_wait}", exc_info=True)
            return

        fast_processing = False
        queue_depth = None
        is_empty = file_size <= EMPTY_VIDEO_MAX_BYTES
        if not is_empty:
            note_upload_ok_for_router_reboot()  # a good upload breaks the empty streak
        try:
            current_loop = asyncio.get_running_loop()
            if is_empty:
                self.logger.warning(
                    f"[{file_basename}] Near-empty file ({file_size} bytes <= {EMPTY_VIDEO_MAX_BYTES}), "
                    f"skipping motion detection. Status: empty"
                )
                update_processing_ledger(file_path, "started", {"start_ts": time.time(), "empty": True})
                motion_result = {'status': 'empty', 'clip_path': None, 'file_size': file_size}
            else:
                battery_for_fast_decision = psutil.sensors_battery()
                master_on_battery = bool(battery_for_fast_decision is not None and not battery_for_fast_decision.power_plugged)
                # Health check is blocking HTTP (up to a few seconds when the worker is down) —
                # run it off the event loop so Telegram polling isn't stalled.
                use_worker = WORKER_ENABLED and await current_loop.run_in_executor(None, worker_available)
                if WORKER_ENABLED and not use_worker:
                    # A WOL packet was sent recently: give the worker time to boot rather than
                    # immediately falling back to (slow) local processing. No-op otherwise.
                    use_worker = await wait_for_worker_wake(file_basename)

                queue_depth, fast_processing = motion_queue_inc_and_decide_fast()
                fast_forced_worker_offline_battery = False
                if WORKER_ENABLED and (not use_worker) and master_on_battery and (not fast_processing):
                    fast_processing = True
                    fast_forced_worker_offline_battery = True

                update_processing_ledger(
                    file_path,
                    "started",
                    {
                        "start_ts": time.time(),
                        "fast_processing": fast_processing,
                        "motion_queue_depth": queue_depth,
                        "fast_forced_worker_offline_battery": fast_forced_worker_offline_battery,
                    },
                )
            
                # --- Run motion detection: async remote (worker) or sync local (executor) ---
                self.logger.info(
                    f"[{file_basename}] Queuing motion detection... (motion_queue_depth={queue_depth}, fast_processing={fast_processing})"
                )
                if WORKER_ENABLED and not use_worker:
                    reason = get_worker_unavailable_reason()
                    self.logger.warning(
                        f"[{file_basename}] Worker unavailable{f' ({reason})' if reason else ''}, processing locally."
                    )
                if use_worker:
                    # Async remote dispatch — no executor needed, multiple can run concurrently
                    try:
                        motion_queue_dec()  # don't hold the queue slot while waiting on I/O
                        motion_result = await detect_motion_remote_async(file_path, TEMP_DIR, fast_processing)
                    except Exception as e:
                        self.logger.warning(f"[{file_basename}] Worker dispatch failed: {e!r}. Falling back to local.")
                        invalidate_worker_health()
                        # Re-acquire queue slot for local processing
                        queue_depth, fast_processing = motion_queue_inc_and_decide_fast()
                        if master_on_battery and not fast_processing:
                            fast_processing = True
                            self.logger.info(
                                f"[{file_basename}] Enabling fast processing for local fallback: worker offline + master on battery."
                            )
                        try:
                            motion_future = current_loop.run_in_executor(
                                motion_executor, detect_motion_local, file_path, TEMP_DIR, fast_processing
                            )
                        except Exception:
                            motion_queue_dec()
                            raise
                        motion_future.add_done_callback(lambda _f: motion_queue_dec())
                        motion_result = await motion_future
                else:
                    # Local CPU-bound processing in single-worker executor
                    try:
                        motion_future = current_loop.run_in_executor(
                            motion_executor, detect_motion_local, file_path, TEMP_DIR, fast_processing
                        )
                    except Exception:
                        motion_queue_dec()
                        raise
                    motion_future.add_done_callback(lambda _f: motion_queue_dec())
                    motion_result = await motion_future
            self.logger.info(f"[{file_basename}] Motion detection complete. Status: {motion_result.get('status')}")

            # 2. Run the analysis stage in a status-specific concurrency lane so instant work
            # (gate_crossing/no_motion) is never queued behind slow local-LLM analysis, and Gemini
            # (significant_motion) runs in parallel with the local LLM (no_person) — see executor note.
            status = motion_result.get('status')
            if status in ("no_motion", "gate_crossing", "empty"):
                analysis_executor, lane = fast_executor, "fast"
            elif status in ("no_person", "no_significant_motion"):
                analysis_executor, lane = llm_executor, "llm"
            else:  # significant_motion, error, or unknown → Gemini path (or instant off-peak placeholder)
                analysis_executor, lane = gemini_executor, "gemini"
            self.logger.info(f"[{file_basename}] Queuing motion analysis ({status} → {lane} lane)...")
            analysis_result = await current_loop.run_in_executor(
                analysis_executor, analyze_video, motion_result, file_path
            )

            video_response = analysis_result['response']
            clip_path = analysis_result.get('clip_path')
            photo_frame = analysis_result.get('photo_frame')
            # Leftover low-motion frames from a clip-bearing video (gate_crossing/significant_motion)
            # — analyzed and replied separately after the highlight is sent (see below).
            extra_frames = motion_result.get('event_frames') or []
            self.logger.info(f"[{file_basename}] Analysis complete.")
            update_processing_ledger(file_path, "completed", {"end_ts": time.time()})
        except Exception as e:
            self.logger.error(f"[{file_basename}] Error during video processing pipeline: {e}", exc_info=True)
            video_response = f"_{timestamp_text}:_ \u274C Відео не вдалося проаналізувати: " + str(e)[:512] + "..."
            clip_path = None
            photo_frame = None
            status = None
            extra_frames = []
            update_processing_ledger(file_path, "failed", {"end_ts": time.time(), "error": str(e)[:256]})

        battery = psutil.sensors_battery()
        worker_bat = get_worker_battery() if WORKER_ENABLED else None
        worker_bat_text = f" / W {int(worker_bat)}%" if worker_bat is not None else ""
        if battery is not None and not battery.power_plugged:
            battery_time_left = time.strftime("%H:%M", time.gmtime(battery.secsleft))
            if battery.percent <= 50:
                video_response += f"\n\U0001FAAB *{battery.percent}% ~{battery_time_left}{worker_bat_text}*"
                if battery.percent <= 10:
                    video_response += "\n_I don't feel so good, Mr.Stark. I don't want to go..._ \U0001F622"
            else:
                video_response += f"\n\U0001F50B *{battery.percent}% ~{battery_time_left}{worker_bat_text}*"

        # Visibility: mark fast-processed videos in Telegram message
        if fast_processing:
            video_response += " \u26A1\uFE0F"

        # First empty file of an outage starts a fresh group message so the phone pings;
        # later ones in the same outage join the group silently.
        new_group = False
        if status == "empty":
            global _last_empty_ts
            now_ts = time.time()
            new_group = (now_ts - _last_empty_ts) > EMPTY_ALERT_GAP_SECONDS
            _last_empty_ts = now_ts
            if new_group:
                self.logger.warning(f"[{file_basename}] Empty recording — camera upload problem (check the router).")
                # Mention the user on the alert line only: it starts a new message (mentions in
                # message edits don't notify, so later empties in the same group skip it).
                if USERNAME:
                    video_response += f"\n{USERNAME}"

        try:
            primary_msg = await send_notifications(self.app, video_response, clip_path, file_path, file_basename, timestamp_text, preserve_media_on_failure=True, allow_plain_fallback=False, photo_frame=photo_frame, new_group=new_group, show_button=(status != "empty"))
            update_processing_ledger(file_path, "completed", {"telegram_status": "sent"})
            # For clip-bearing videos, surface any leftover low-motion frame as a threaded reply (async).
            if status in ("gate_crossing", "significant_motion"):
                schedule_extra_frame_reply(self.app, extra_frames, file_path, file_basename,
                                           timestamp_text, getattr(primary_msg, "message_id", None))
        except Exception as e_send:
            logger.error(f"[{file_basename}] Telegram send failed, scheduling retries: {e_send}")
            update_processing_ledger(file_path, "completed", {"telegram_status": "failed", "last_error": str(e_send)[:256]})
            schedule_notification_retries(
                self.app,
                video_response,
                clip_path,
                file_path,
                file_basename,
                timestamp_text,
                delays=(300, 600, 900),
                photo_frame=photo_frame,
                show_button=(status != "empty"),
            )
            # Do not raise; allow pipeline to finish without blocking future videos

        if status == "empty":
            note_empty_for_router_reboot(file_basename)


    async def wait_for_file_stable(self, file_path, file_basename, wait_seconds=2, checks=2):
        """
        Waits until the file size hasn't changed for a certain period.
        This ensures the file is fully written before processing begins.

        Args:
            file_path (str): The path to the file to check.
            file_basename (str): The basename of the file for logging.
            wait_seconds (int): The interval between size checks.
            checks (int): The number of consecutive stable checks required.

        Returns:
            int: The stable file size in bytes (0 if the file stayed empty for
            ZERO_SIZE_FILE_TIMEOUT_SECONDS).

        Raises:
            FileNotFoundError: If the file disappears during the check.
        """
        self.logger.debug("[%s] Checking file stability for: %s", file_basename, file_path)
        last_size = -1
        stable_checks = 0
        started = time.monotonic()
        while stable_checks < checks:
            try:
                current_size = os.path.getsize(file_path)
                if current_size == 0 and time.monotonic() - started >= ZERO_SIZE_FILE_TIMEOUT_SECONDS:
                    self.logger.warning(
                        f"[{file_basename}] File still 0 bytes after {ZERO_SIZE_FILE_TIMEOUT_SECONDS:.0f}s; treating as empty."
                    )
                    return 0
                if current_size == last_size and current_size > 0: # Ensure size is not zero
                    stable_checks += 1
                    self.logger.debug("[%s] File size stable (%d bytes), check %d/%d.", file_basename, current_size, stable_checks, checks)
                else:
                    stable_checks = 0 # Reset if size changes or is zero
                    self.logger.debug("[%s] File size changed/zero (%d -> %d bytes). Resetting stability check.", file_basename, last_size, current_size)
                last_size = current_size
            except FileNotFoundError:
                self.logger.warning(f"[{file_basename}] File not found during stability check: {file_path}")
                raise # Re-raise the error
            except Exception as e:
                 self.logger.error(f"[{file_basename}] Error checking file size: {e}", exc_info=True)
                 raise # Re-raise unexpected errors

            if stable_checks < checks:
                await asyncio.sleep(wait_seconds) # Wait before the next check

        self.logger.info(f"[{file_basename}] File considered stable at {last_size} bytes.")
        return last_size


# --- Restart Recovery Utilities ---
def write_restart_marker(path: str):
    try:
        payload = {"restart_requested_at": time.time()}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        logger.info(f"Wrote restart marker: {path}")
    except Exception as e:
        logger.error(f"Failed to write restart marker '{path}': {e}")


def read_restart_marker(path: str):
    try:
        if not os.path.exists(path):
            return None
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        ts = float(data.get("restart_requested_at", 0))
        return ts if ts > 0 else None
    except Exception as e:
        logger.error(f"Failed to read restart marker '{path}': {e}")
        return None


def read_processing_ledger(path: str):
    with PROCESSING_LEDGER_LOCK:
        try:
            if not os.path.exists(path):
                return {}
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}


def write_processing_ledger(path: str, ledger: dict):
    with PROCESSING_LEDGER_LOCK:
        try:
            tmp_path = path + ".tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(ledger, f)
            # On Windows, Defender's real-time scan can briefly hold the .tmp file
            # open after the write, causing os.replace() to fail with WinError 5.
            # Retry a few times with a short delay to ride out the scan window.
            for attempt in range(5):
                try:
                    os.replace(tmp_path, path)
                    break
                except OSError:
                    if attempt == 4:
                        raise
                    time.sleep(0.05 * (attempt + 1))
        except Exception as e:
            logger.error(f"Failed to write processing ledger '{path}': {e}")


def prune_processing_ledger(ledger: dict, max_entries: int = 100) -> dict:
    """Keep only the last `max_entries` entries by most recent timestamp (end_ts/start_ts)."""
    try:
        items = []
        for k, v in ledger.items():
            # detected_ts: a just-queued entry (no start/end yet) must not sort as ts=0 and be
            # evicted on the very write that adds it — restart recovery relies on it.
            ts = v.get("end_ts") or v.get("start_ts") or v.get("detected_ts") or 0
            items.append((ts, k, v))
        items.sort(key=lambda x: x[0], reverse=True)
        pruned = items[:max_entries]
        return {k: v for _, k, v in pruned}
    except Exception as e:
        logger.error(f"Failed to prune processing ledger: {e}")
        return ledger


# --- Retention Cleanup ---
def cleanup_old_videos(root: str, days: int, logger: logging.Logger) -> int:
    """Delete .mp4 files older than `days` under `root`. Returns count deleted."""
    cutoff = time.time() - days * 86400
    deleted = 0
    try:
        for dirpath, _dirnames, filenames in os.walk(root):
            for fn in filenames:
                if not fn.lower().endswith('.mp4'):
                    continue
                fp = os.path.join(dirpath, fn)
                try:
                    mtime = os.path.getmtime(fp)
                    if mtime < cutoff:
                        os.remove(fp)
                        deleted += 1
                except Exception:
                    continue
    except Exception as e:
        logger.warning(f"Retention cleanup failed: {e}")
    logger.info(f"Retention cleanup done. Deleted {deleted} old video(s) (> {days}d).")
    return deleted


def cleanup_empty_folders(root: str, logger: logging.Logger) -> int:
    """Remove empty directories under `root` (bottom-up). Returns count removed."""
    removed = 0
    try:
        for dirpath, dirnames, filenames in os.walk(root, topdown=False):
            # Do not remove the root folder itself
            if os.path.abspath(dirpath) == os.path.abspath(root):
                continue
            try:
                # If there are any files, not empty
                if filenames:
                    continue
                # If any subdir still exists, not empty
                if dirnames:
                    continue
                os.rmdir(dirpath)
                removed += 1
            except Exception:
                continue
    except Exception as e:
        logger.warning(f"Empty folder cleanup failed: {e}")
    if removed:
        logger.info(f"Empty folder cleanup done. Removed {removed} empty folder(s).")
    return removed


def cleanup_old_temp_days(temp_root: str, days: int, logger: logging.Logger) -> int:
    """Remove temp_root/YYYYMMDD directories older than `days` (recursive). Returns count removed."""
    removed = 0
    try:
        if not os.path.isdir(temp_root):
            return 0
        cutoff_date = datetime.now().date() - timedelta(days=int(days))
        for name in os.listdir(temp_root):
            if not re.fullmatch(r"\d{8}", name):
                continue
            day_path = os.path.join(temp_root, name)
            if not os.path.isdir(day_path):
                continue
            try:
                day = datetime.strptime(name, "%Y%m%d").date()
            except Exception:
                continue
            if day < cutoff_date:
                try:
                    shutil.rmtree(day_path, ignore_errors=False)
                    removed += 1
                except Exception:
                    # If partial removal fails, keep going
                    continue
    except Exception as e:
        logger.warning(f"Temp daily cleanup failed: {e}")
    if removed:
        logger.info(f"Temp daily cleanup done. Removed {removed} day folder(s) (> {days}d).")
    return removed


def run_retention_cleanup(video_root: str, video_days: int, temp_root: str, temp_days: int, logger: logging.Logger) -> None:
    """Run all retention-related cleanup tasks."""
    try:
        cleanup_old_videos(video_root, video_days, logger)
        cleanup_empty_folders(video_root, logger)
        cleanup_old_temp_days(temp_root, temp_days, logger)
    except Exception as e:
        logger.warning(f"Retention cleanup job failed: {e}")


async def retention_scheduler(stop_event: asyncio.Event, root: str, days: int, logger: logging.Logger):
    """Run daily at configured time to remove old videos."""
    # Parse HH:MM
    try:
        hh, mm = [int(x) for x in RETENTION_CLEANUP_TIME.split(':')]
    except Exception:
        hh, mm = 0, 10
    while not stop_event.is_set():
        now = datetime.now()
        target = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
        if target <= now:
            target += timedelta(days=1)
        wait_secs = (target - now).total_seconds()
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=wait_secs)
            if stop_event.is_set():
                break
        except asyncio.TimeoutError:
            pass
        # Run cleanup (in thread executor to avoid blocking)
        loop = asyncio.get_running_loop()
        try:
            await loop.run_in_executor(None, run_retention_cleanup, VIDEO_FOLDER, days, TEMP_DIR, TEMP_RETENTION_DAYS, logger)
        except Exception as e:
            logger.warning(f"Scheduled retention cleanup failed: {e}")


# --- Tesla SoC periodic fetcher ---
TESLA_SOC_FILE = os.path.join(TEMP_DIR, "tesla_soc.txt")
TESLA_SOC_FETCH_ENABLED = bool(TESLA_EMAIL and TESLA_REFRESH_TOKEN)
TESLA_SOC_FRESH_SECONDS = 7200   # skip API if cache is younger than 2 hours
TESLA_SOC_POLL_SECONDS = 600     # try API every 10 minutes when cache is stale


def _mount_tls13_adapter(tesla):
    """Force the teslapy session onto TLS 1.3.

    Since ~June 2026 Tesla's legacy Owner API (owner-api.teslamotors.com) rejects
    access tokens that were NOT minted over TLS 1.3 with `403 forbidden, see
    .../fleet-api` -- even for old vehicles that can't use the Fleet API. Minting
    the token over TLS 1.3 makes the Owner API accept it again (teslapy already
    lists vehicles via /api/1/products, which still works; only /api/1/vehicles
    became Fleet-only). Mirrors teslamate's fix (PRs #5390 / #5406). The mounted
    adapter covers token refresh (the part that matters) and all data calls.
    """
    import ssl
    import requests
    from urllib3.poolmanager import PoolManager

    class _TLS13HTTPAdapter(requests.adapters.HTTPAdapter):
        def init_poolmanager(self, connections, maxsize, block=False, **kwargs):
            ctx = ssl.create_default_context()
            ctx.minimum_version = ssl.TLSVersion.TLSv1_3
            kwargs["ssl_context"] = ctx
            self.poolmanager = PoolManager(
                num_pools=connections, maxsize=maxsize, block=block, **kwargs
            )

    tesla.mount("https://", _TLS13HTTPAdapter(max_retries=3))


def fetch_tesla_soc():
    """Fetch Tesla SoC from the API and write to cache file. Returns battery_level or None."""
    try:
        import teslapy
    except ImportError:
        logger.warning("teslapy not installed, cannot fetch Tesla SoC.")
        return None

    def _read_charge_state(tesla):
        vehicles = tesla.vehicle_list()
        if not vehicles:
            return None
        return vehicles[0].get_vehicle_data().get("charge_state", {})

    logger.debug("Tesla SoC: calling API...")
    try:
        with teslapy.Tesla(email=TESLA_EMAIL, cache_file=os.path.join(TEMP_DIR, "tesla_token_cache.json")) as tesla:
            _mount_tls13_adapter(tesla)
            if not tesla.authorized:
                tesla.refresh_token(refresh_token=TESLA_REFRESH_TOKEN)
            try:
                charge_state = _read_charge_state(tesla)
            except Exception as e:
                # A token cached before this fix was minted over <TLS1.3, so the
                # Owner API rejects it with 403. Re-mint over TLS 1.3 (the adapter
                # is already mounted) and retry once; this also heals the cache.
                status = getattr(getattr(e, "response", None), "status_code", None)
                if status == 403 and tesla.authorized:
                    logger.debug("Tesla SoC: Owner API rejected cached token (403); re-minting over TLS 1.3.")
                    tesla.refresh_token()
                    charge_state = _read_charge_state(tesla)
                else:
                    raise
            if charge_state is None:
                logger.debug("Tesla SoC: no vehicles found.")
                return None
            battery_level = charge_state.get("battery_level")
            if battery_level is not None:
                try:
                    with open(TESLA_SOC_FILE, "w") as f:
                        f.write(str(battery_level))
                except IOError as e:
                    logger.warning("Tesla SoC: could not write cache file: %s", e)
                logger.info("Tesla SoC fetched: %s%%", battery_level)
                return battery_level
            logger.debug("Tesla SoC: battery_level not in API response.")
            return None
    except Exception as e:
        if "408 Client Error" in str(e):
            logger.debug("Tesla SoC: vehicle is asleep.")
        else:
            logger.warning("Tesla SoC: API call failed: %s", e)
        return None


async def tesla_soc_scheduler(stop_event: asyncio.Event):
    """Periodically fetch Tesla SoC in the background.

    If the cache file is fresh (< 2 hours old), skip the API call.
    Otherwise, attempt the API every 10 minutes.
    """
    loop = asyncio.get_running_loop()
    while not stop_event.is_set():
        # Check if cache is fresh enough
        try:
            if os.path.exists(TESLA_SOC_FILE):
                age = time.time() - os.path.getmtime(TESLA_SOC_FILE)
                if age < TESLA_SOC_FRESH_SECONDS:
                    # Cache is fresh, sleep until it would go stale
                    wait = TESLA_SOC_FRESH_SECONDS - age + 10
                    try:
                        await asyncio.wait_for(stop_event.wait(), timeout=wait)
                    except asyncio.TimeoutError:
                        pass
                    continue
        except OSError:
            pass

        # Cache is stale or missing — try the API
        try:
            await loop.run_in_executor(None, fetch_tesla_soc)
        except Exception as e:
            logger.debug("Tesla SoC scheduler error: %s", e)

        # Wait before next attempt
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=TESLA_SOC_POLL_SECONDS)
        except asyncio.TimeoutError:
            pass


def update_processing_ledger(file_path: str, status: str, extra: dict | None = None):
    with PROCESSING_LEDGER_LOCK:
        ledger = read_processing_ledger(PROCESSING_LEDGER_PATH)
        entry = ledger.get(file_path, {})

        prev_status = entry.get("status")
        # Never downgrade a completed entry; allow completed->completed updates.
        if prev_status == "completed" and status != "completed":
            if extra:
                entry.update(extra)
                ledger[file_path] = entry
                ledger = prune_processing_ledger(ledger, 100)
                write_processing_ledger(PROCESSING_LEDGER_PATH, ledger)
            return

        # Avoid downgrading started->queued (can happen on duplicate FS events).
        if prev_status == "started" and status == "queued":
            status = "started"

        entry.update({"status": status})
        if extra:
            entry.update(extra)
        ledger[file_path] = entry
        ledger = prune_processing_ledger(ledger, 100)
        write_processing_ledger(PROCESSING_LEDGER_PATH, ledger)


def schedule_extra_frame_reply(app, frames: list, file_path: str, file_basename: str,
                               timestamp_text: str, reply_to_message_id):
    """Fire-and-forget: analyze leftover low-motion frames from a clip-bearing video and post the
    best one as a threaded reply to the already-sent highlight. Runs the LLM in the `llm` lane so it
    never delays the highlight or the fast lane. Stays quiet if the LLM has nothing to say."""
    if not SEND_GATE_EXTRA_FRAMES or not frames:
        return

    async def runner():
        try:
            loop = asyncio.get_running_loop()
            description = await loop.run_in_executor(llm_executor, analyze_frames_local, frames, file_basename)
            if not description:
                return  # Ollama unavailable or nothing notable — the highlight already went out
            best = _pick_best_frame(frames)
            if not best:
                return
            caption = f"_{timestamp_text}_: \U0001F916 " + description
            await send_extra_frame_reply(app, best, caption, reply_to_message_id, file_basename)
        except Exception as e:
            logger.warning(f"[{file_basename}] Extra-frame reply failed: {e}")

    try:
        asyncio.create_task(runner(), name=f"ExtraFrame-{file_basename}")
    except Exception:
        asyncio.create_task(runner())


# --- Persistent Telegram outbox ---------------------------------------------------------------
# Messages that couldn't be delivered are persisted here at the FIRST failure, so nothing is lost
# when the in-memory retry chain (schedule_notification_retries) gives up during a long internet
# outage, or when the app restarts mid-outage. Entry lifecycle:
#   state="retrying", pid=<this process>  — the retry chain owns it; removed on success
#   state="queued"                         — retry chain exhausted; the flusher delivers it
# Entries owned by a different (dead) pid are treated as queued, so a restart picks them up.
TELEGRAM_OUTBOX_PATH = os.path.join(TEMP_DIR, "telegram_outbox.json")
TELEGRAM_OUTBOX_INTERVAL = float(os.getenv("TELEGRAM_OUTBOX_INTERVAL", "60"))        # flusher period (s)
TELEGRAM_OUTBOX_SEND_SPACING = float(os.getenv("TELEGRAM_OUTBOX_SEND_SPACING", "3"))  # between sends (s)
TELEGRAM_OUTBOX_MAX_AGE_HOURS = float(os.getenv("TELEGRAM_OUTBOX_MAX_AGE_HOURS", "72"))
TELEGRAM_OUTBOX_LOCK = threading.RLock()


def _outbox_load() -> list:
    try:
        with open(TELEGRAM_OUTBOX_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except FileNotFoundError:
        return []
    except Exception as e:
        logger.warning(f"Telegram outbox unreadable ({e}); starting empty.")
        return []


def _outbox_save(entries: list) -> None:
    tmp = TELEGRAM_OUTBOX_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(entries, f, ensure_ascii=False)
    os.replace(tmp, TELEGRAM_OUTBOX_PATH)


def outbox_add(file_path, file_basename, video_response, clip_path, photo_frame, timestamp_text, show_button=True):
    """Persist an undelivered message (state=retrying, owned by this process). Never raises."""
    try:
        with TELEGRAM_OUTBOX_LOCK:
            entries = [e for e in _outbox_load() if e.get("file_path") != file_path]
            entries.append({
                "file_path": file_path, "file_basename": file_basename,
                "video_response": video_response, "clip_path": clip_path,
                "photo_frame": photo_frame, "timestamp_text": timestamp_text, "show_button": show_button,
                "queued_ts": time.time(), "state": "retrying", "pid": os.getpid(),
            })
            _outbox_save(entries)
    except Exception as e:
        logger.warning(f"[{file_basename}] Could not persist message to Telegram outbox: {e}")


def outbox_remove(file_path) -> None:
    try:
        with TELEGRAM_OUTBOX_LOCK:
            entries = _outbox_load()
            kept = [e for e in entries if e.get("file_path") != file_path]
            if len(kept) != len(entries):
                _outbox_save(kept)
    except Exception as e:
        logger.warning(f"Telegram outbox remove failed: {e}")


def outbox_mark_queued(file_path) -> None:
    try:
        with TELEGRAM_OUTBOX_LOCK:
            entries = _outbox_load()
            for e in entries:
                if e.get("file_path") == file_path:
                    e["state"] = "queued"
            _outbox_save(entries)
    except Exception as e:
        logger.warning(f"Telegram outbox update failed: {e}")


def _retry_after_seconds(exc) -> float | None:
    """Seconds Telegram asked us to wait (RetryAfter / 429), else None."""
    ra = getattr(exc, "retry_after", None)
    if ra is None:
        return None
    try:
        return float(ra.total_seconds()) if hasattr(ra, "total_seconds") else float(ra)
    except Exception:
        return None


_outbox_offline_logged = False


async def flush_telegram_outbox(app) -> None:
    """Deliver queued messages oldest-first; stop at the first failure (still offline)."""
    global _outbox_offline_logged
    with TELEGRAM_OUTBOX_LOCK:
        entries = _outbox_load()
    pid = os.getpid()
    due = sorted(
        (e for e in entries if e.get("state") == "queued" or e.get("pid") != pid),
        key=lambda e: e.get("queued_ts") or 0,
    )
    if not due:
        return
    max_age = TELEGRAM_OUTBOX_MAX_AGE_HOURS * 3600
    sent = 0
    i = 0
    while i < len(due):
        e = due[i]
        file_path = e.get("file_path")
        basename = e.get("file_basename") or os.path.basename(file_path or "")
        age = time.time() - (e.get("queued_ts") or 0)
        if max_age > 0 and age > max_age:
            logger.warning(f"[{basename}] Dropping Telegram outbox message older than {TELEGRAM_OUTBOX_MAX_AGE_HOURS:.0f}h.")
            outbox_remove(file_path)
            update_processing_ledger(file_path, "completed", {"telegram_status": "outbox_expired"})
            i += 1
            continue
        try:
            # " ⏳" marks a late delivery (like " ⚡️" marks fast processing).
            await send_notifications(
                app, (e.get("video_response") or "") + " ⏳", e.get("clip_path"), file_path, basename,
                e.get("timestamp_text") or "", preserve_media_on_failure=True, allow_plain_fallback=True,
                photo_frame=e.get("photo_frame"), show_button=e.get("show_button", True),
            )
        except Exception as ex:
            wait = _retry_after_seconds(ex)
            if wait is not None:  # rate-limited: honour it and retry the same message
                await asyncio.sleep(min(wait + 1, 120))
                continue
            if not _outbox_offline_logged:
                logger.warning(f"Telegram outbox: delivery failed, will retry ({len(due) - i} pending): {ex!r}")
                _outbox_offline_logged = True
            return
        _outbox_offline_logged = False
        outbox_remove(file_path)
        update_processing_ledger(file_path, "completed", {"telegram_status": "sent_from_outbox", "end_ts": time.time()})
        logger.info(f"[{basename}] Delivered from Telegram outbox (queued {age / 60:.0f} min ago).")
        if clip_path_cleanup := (e.get("clip_path") if not KEEP_HIGHLIGHTS_CLIPS else None):
            try:
                await cleanup_temp_media(clip_path_cleanup, file_path, logger, basename)
            except Exception:
                pass
        sent += 1
        i += 1
        if i < len(due):
            await asyncio.sleep(TELEGRAM_OUTBOX_SEND_SPACING)
    if sent:
        logger.info(f"Telegram outbox: delivered {sent} queued message(s).")


async def telegram_outbox_flusher(stop_event: asyncio.Event) -> None:
    """Periodically deliver queued Telegram messages. Never raises (not in the critical task set)."""
    if TELEGRAM_OUTBOX_INTERVAL <= 0:
        return
    while not stop_event.is_set():
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=TELEGRAM_OUTBOX_INTERVAL)
            break
        except asyncio.TimeoutError:
            pass
        try:
            await flush_telegram_outbox(application)
        except Exception as e:
            logger.warning(f"Telegram outbox flush failed: {e!r}")


# --- Worker route alerts (direct ethernet <-> Wi-Fi fallback) ---------------------------------
# worker.client calls on_worker_route_change(kind) from whichever thread ran the health check.
# The alert is debounced: after WORKER_ROUTE_ALERT_DELAY_SECONDS we compare the *current* route
# with the last one announced, so a short flap sends nothing and the final state is always sent.
WORKER_ROUTE_ALERT_DELAY_SECONDS = float(os.getenv("WORKER_ROUTE_ALERT_DELAY_SECONDS", "120"))
_route_alert_loop = None
_route_announced = {"link": "primary", "nas": "primary"}
_route_alert_pending: set = set()
_ROUTE_ALERT_TEXT = {
    ("link", "fallback"): "\u26A0\uFE0F Зв'язок із воркером — через резервний канал Wi-Fi: пряме з'єднання не відповідає.",
    ("link", "primary"): "\u2705 Зв'язок із воркером знову через пряме з'єднання.",
    ("nas", "fallback"): "\u26A0\uFE0F Воркер перемкнув доступ до NAS на резервний канал Wi-Fi: пряме з'єднання не відповідає.",
    ("nas", "primary"): "\u2705 Воркер повернув доступ до NAS на пряме з'єднання.",
}


def _current_route(kind: str) -> str:
    if kind == "link":
        url = get_worker_url()
        return "fallback" if (WORKER_URL_FALLBACK and url == WORKER_URL_FALLBACK and url != WORKER_URL) else "primary"
    return get_nas_route() or "primary"


async def _send_route_alert(text: str) -> None:
    # Plain text (no Markdown): usernames with "_" would break Markdown parsing.
    await application.bot.send_message(chat_id=CHAT_ID, text=text)


async def _route_alert(kind: str) -> None:
    try:
        await asyncio.sleep(WORKER_ROUTE_ALERT_DELAY_SECONDS)
    finally:
        _route_alert_pending.discard(kind)
    try:
        current = _current_route(kind)
        if current == _route_announced.get(kind):
            return  # flapped back (or nothing to report)
        text = _ROUTE_ALERT_TEXT.get((kind, current))
        if not text:
            return
        await _send_route_alert(f"{text} {USERNAME}" if USERNAME else text)
        _route_announced[kind] = current
        logger.info(f"Sent worker route alert: {kind} -> {current}.")
    except Exception as e:
        logger.warning(f"Worker route alert ({kind}) failed: {e!r}")


def _schedule_route_alert(kind: str) -> None:
    if kind in _route_alert_pending:
        return
    _route_alert_pending.add(kind)
    asyncio.create_task(_route_alert(kind), name=f"RouteAlert-{kind}")


async def _send_camera_alert(text: str) -> None:
    """Camera monitor alerts (camera_monitor.py), plain text with the USERNAME mention."""
    await _send_route_alert(f"{text} {USERNAME}" if USERNAME else text)


async def _send_power_alert(text: str) -> None:
    """Power monitor alerts (power_monitor.py), plain text with the USERNAME mention."""
    await _send_route_alert(f"{text} {USERNAME}" if USERNAME else text)


def on_worker_route_change(kind: str) -> None:
    """Called by worker.client from any thread; hands off to the event loop. Never raises."""
    loop = _route_alert_loop
    if loop is None or loop.is_closed():
        return
    try:
        loop.call_soon_threadsafe(_schedule_route_alert, kind)
    except Exception:
        pass


# --- Worker GPU alerts (worker/gpu_health.py: CUDA probe + self-healing reboot) -----------------
# worker.client calls on_worker_gpu_change(prev, cur, info) from the health-check thread when the
# worker's gpu_status (ok/error/rebooting) or its reboot-blocked reason changes. Not debounced:
# the worker already confirms a failure with two probes. An unconfirmed "error" (no reboot yet,
# nothing blocking it) is not announced — the worker reboots or reports why not within ~30 s.
_gpu_announced = "ok"  # last state told to the user
_gpu_bad_since = None  # wall time the GPU was first seen broken (survives the worker's reboot)
_GPU_BLOCKED_UK = {
    "disabled": "Автоперезавантаження вимкнене",
    "daily_limit": "Ліміт автоперезавантажень на добу вичерпано",
    "command_failed": "Не вдалося перезавантажити воркер",
}


def _gpu_alert_text(prev, cur, info):
    err = info.get("gpu_error") or "невідома помилка"
    if cur == "rebooting":
        return f"\U0001F504 Воркер: GPU не працює ({err}). Перезавантажую воркер, а поки обробляю відео сам."
    if cur == "error":
        blocked = info.get("gpu_reboot_blocked")
        if not blocked:
            return None  # unconfirmed: the worker reboots, or reports why not, within ~30 s
        lead = "GPU не працює і після перезавантаження" if blocked == "cooldown" else "GPU не працює"
        text = f"\u26A0\uFE0F Воркер: {lead} ({err}). Обробляю відео сам."
        last = info.get("gpu_last_reboot_ts")
        if blocked == "cooldown" and last:
            text += f" Воркер уже перезавантажувався о {datetime.fromtimestamp(last).strftime('%H:%M')}"
        elif blocked in _GPU_BLOCKED_UK:
            text += f" {_GPU_BLOCKED_UK[blocked]}"
        else:
            return text
        return text + " — треба глянути вручну."
    if cur == "ok":
        dur = _fmt_duration_uk(time.time() - _gpu_bad_since) if _gpu_bad_since else None
        tail = " після перезавантаження" if prev == "rebooting" else ""
        return f"\u2705 Воркер: GPU знову працює{tail}" + (f" (не працювала {dur})." if dur else ".")
    return None


async def _gpu_alert(prev, cur, info) -> None:
    global _gpu_announced, _gpu_bad_since
    try:
        if cur in ("error", "rebooting") and _gpu_bad_since is None:
            _gpu_bad_since = min(time.time(), info.get("gpu_fail_since_ts") or time.time())
        if cur == "ok" and _gpu_announced == "ok":
            _gpu_bad_since = None  # a blip that was never announced
            return
        text = _gpu_alert_text(prev, cur, info)
        if not text:
            return
        await _send_route_alert(f"{text} {USERNAME}" if USERNAME else text)
        _gpu_announced = cur
        if cur == "ok":
            _gpu_bad_since = None
        logger.info(f"Sent worker GPU alert: {prev} -> {cur}.")
    except Exception as e:
        logger.warning(f"Worker GPU alert ({prev} -> {cur}) failed: {e!r}")


def on_worker_gpu_change(prev, cur, info) -> None:
    """Called by worker.client from any thread; hands off to the event loop. Never raises."""
    loop = _route_alert_loop
    if loop is None or loop.is_closed():
        return
    try:
        loop.call_soon_threadsafe(lambda: asyncio.create_task(_gpu_alert(prev, cur, info), name="GpuAlert"))
    except Exception:
        pass


# --- Auto router reboot on empty recordings (see ROUTER_REBOOT_* config) ----------------------
def _router_state_path() -> str:
    return ROUTER_REBOOT_STATE_FILE or os.path.join(TEMP_DIR, "router_reboot.json")


def _load_router_state() -> dict:
    """{"reboots": [ts, ...], "empty_streak": n, "streak_start_ts": ts|null}. Never raises."""
    try:
        with open(_router_state_path(), "r", encoding="utf-8") as f:
            data = json.load(f)
        start = data.get("streak_start_ts")
        return {"reboots": [float(t) for t in data.get("reboots", [])],
                "empty_streak": int(data.get("empty_streak", 0)),
                "streak_start_ts": float(start) if start is not None else None}
    except FileNotFoundError:
        pass
    except Exception as e:
        logger.warning(f"Router reboot state unreadable ({e!r}); treating as empty.")
    return {"reboots": [], "empty_streak": 0, "streak_start_ts": None}


def _save_router_state(state: dict) -> None:
    path = _router_state_path()
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(state, f)
        os.replace(tmp, path)
    except Exception as e:
        logger.warning(f"Failed to save router reboot state: {e!r}")


def note_upload_ok_for_router_reboot() -> None:
    """A non-empty upload: the camera's Wi-Fi works, so reset the consecutive-empty streak. Never raises."""
    if not ROUTER_REBOOT_ENABLED:
        return
    try:
        state = _load_router_state()
        if state["empty_streak"]:
            state["empty_streak"] = 0
            state["streak_start_ts"] = None
            _save_router_state(state)
    except Exception as e:
        logger.warning(f"Router empty-streak reset failed: {e!r}")


def note_empty_for_router_reboot(file_basename: str) -> None:
    """Called on the event loop for each `empty` recording; may start a router reboot. Never raises."""
    global _router_reboot_running
    if not ROUTER_REBOOT_ENABLED:
        return
    try:
        now = time.time()
        _router_empty_ts.append(now)
        _router_empty_ts[:] = [t for t in _router_empty_ts if now - t <= ROUTER_REBOOT_WINDOW_SECONDS]
        window_count = len(_router_empty_ts)
        state = _load_router_state()
        if state["empty_streak"] == 0:
            state["streak_start_ts"] = now  # first empty of a new streak
        state["empty_streak"] += 1
        streak = state["empty_streak"]
        reboots = state["reboots"] = [t for t in state["reboots"] if now - t <= 86400]
        by_window = window_count >= ROUTER_REBOOT_EMPTY_COUNT
        by_streak = ROUTER_REBOOT_CONSECUTIVE_COUNT > 0 and streak >= ROUTER_REBOOT_CONSECUTIVE_COUNT
        logger.info(f"[{file_basename}] Router reboot check: {window_count} empty within "
                    f"{int(ROUTER_REBOOT_WINDOW_SECONDS / 60)} min, {streak} in a row.")
        if not (by_window or by_streak) or _router_reboot_running:
            _save_router_state(state)
            return
        if reboots and now - max(reboots) < ROUTER_REBOOT_COOLDOWN_SECONDS:
            logger.info(f"[{file_basename}] Router reboot skipped: cooldown "
                        f"({int((now - max(reboots)) / 60)} min since last).")
            _save_router_state(state)
            return
        if len(reboots) >= ROUTER_REBOOT_MAX_PER_DAY:
            logger.warning(f"[{file_basename}] Router reboot skipped: {len(reboots)} reboots in the last 24h "
                           f"(cap {ROUTER_REBOOT_MAX_PER_DAY}).")
            _save_router_state(state)
            return
        # Record the attempt up front: a failed/crashed attempt still counts toward the limits.
        reboots.append(now)
        streak_start = state["streak_start_ts"]
        state["empty_streak"] = 0
        state["streak_start_ts"] = None
        _save_router_state(state)
        _router_empty_ts.clear()
        # Streak wins when both rules fire (the defaults are equal, so 2 empties in a row within the
        # window trip both): "no good upload in between" is the more telling fact.
        if by_streak:
            reason = f"{streak} шт поспіль"
            if streak >= 2 and streak_start is not None:
                reason += f" за {_fmt_duration_short(now - streak_start)}"
        else:
            reason = f"{window_count} шт за {int(round(ROUTER_REBOOT_WINDOW_SECONDS / 60))} хв"
        _router_reboot_running = True
        asyncio.create_task(_router_reboot(file_basename, reason), name="RouterReboot")
    except Exception as e:
        _router_reboot_running = False
        logger.warning(f"[{file_basename}] Router reboot trigger failed: {e!r}")


async def _router_reboot(file_basename: str, reason: str) -> None:
    global _router_reboot_running
    mention = f" {USERNAME}" if USERNAME else ""
    try:
        logger.warning(f"[{file_basename}] Empty recordings ({reason}) — rebooting router.")
        # Notice first: the reboot takes the internet down for ~1-2 min.
        try:
            await asyncio.wait_for(_send_route_alert(
                f"\U0001F504 Порожняка: {reason}. "
                f"Пробуєм перезавантажити роутер{mention}"), timeout=30)
        except Exception as e:
            logger.warning(f"Router reboot notice not sent ({e!r}); rebooting anyway.")
        from router_control import reboot_router
        ok, msg = await asyncio.to_thread(reboot_router, None, None, None, 15)
        if ok:
            logger.info(f"Router reboot: {msg}.")
        else:
            logger.error(f"Router reboot failed: {msg}")
            try:
                await _send_route_alert(f"⚠️ Не вдалося перезавантажити роутер: {msg}{mention}")
            except Exception as e:
                logger.warning(f"Router reboot failure notice not sent: {e!r}")
    except Exception as e:
        logger.error(f"Router reboot task failed: {e!r}")
    finally:
        _router_reboot_running = False


def schedule_notification_retries(app,
                                  video_response: str,
                                  clip_path: str | None,
                                  file_path: str,
                                  file_basename: str,
                                  timestamp_text: str,
                                  delays: tuple[int, ...] = (300, 600, 900),
                                  photo_frame: str | None = None,
                                  show_button: bool = True):
    # Persist first, so the message survives a restart or the retries below running out.
    outbox_add(file_path, file_basename, video_response, clip_path, photo_frame, timestamp_text, show_button)

    async def retry_sender():
        for delay in delays:
            try:
                await asyncio.sleep(delay)
                await send_notifications(app, video_response, clip_path, file_path, file_basename, timestamp_text, preserve_media_on_failure=True, allow_plain_fallback=False, photo_frame=photo_frame, show_button=show_button)
                logger.info(f"[{file_basename}] Telegram retry succeeded after {delay} seconds.")
                update_processing_ledger(file_path, "completed", {"telegram_status": "sent_retry", "retry_delay": delay, "end_ts": time.time()})
                outbox_remove(file_path)
                return
            except Exception as e:
                logger.error(f"[{file_basename}] Telegram retry failed after {delay} seconds: {e}")
                update_processing_ledger(file_path, "completed", {"telegram_status": "retry_failed", "last_error": str(e)[:256]})
                continue
        logger.warning(f"[{file_basename}] Telegram retries exhausted; attempting plain message.")
        try:
            # Final attempt: allow plain fallback
            await send_notifications(app, video_response, clip_path, file_path, file_basename, timestamp_text, preserve_media_on_failure=True, allow_plain_fallback=True, photo_frame=photo_frame, show_button=show_button)
            update_processing_ledger(file_path, "completed", {"telegram_status": "sent_plain_after_retries", "end_ts": time.time()})
            outbox_remove(file_path)
        except Exception as e_final:
            logger.error(f"[{file_basename}] Final plain message attempt failed: {e_final}")
            # Hand over to the outbox flusher instead of dropping the message.
            outbox_mark_queued(file_path)
            update_processing_ledger(file_path, "completed", {"telegram_status": "queued_outbox", "last_error": str(e_final)[:256]})
            logger.warning(f"[{file_basename}] Message queued in Telegram outbox; will be sent when Telegram is reachable.")
            return  # keep the clip: the flusher still needs it (and cleans it up after sending)
        try:
            if clip_path and not KEEP_HIGHLIGHTS_CLIPS:
                await cleanup_temp_media(clip_path, file_path, logger, file_basename)
            elif clip_path and KEEP_HIGHLIGHTS_CLIPS:
                logger.debug(f"[{file_basename}] Keeping highlight clip: {clip_path}")
        except Exception as e_clean:
            logger.warning(f"[{file_basename}] Cleanup after exhausted retries failed: {e_clean}")

    try:
        asyncio.create_task(retry_sender(), name=f"TelegramRetry-{file_basename}")
    except Exception:
        # Fallback: run without named task
        asyncio.create_task(retry_sender())


async def recover_missed_files_since(since_ts: float):
    """
    Scan the recent hour directories for .mp4 files modified since
    (since_ts - RESTART_RECOVERY_WINDOW_SECONDS), and process them.

    No upper mtime bound: a file still being uploaded keeps getting a newer mtime, so a
    `<= now` check taken before the scan can miss exactly the in-flight file that the new
    watcher's initial snapshot already absorbed (it never fires `created` for it). Overlap
    with the watcher is handled by FileHandler's in-flight guard.

    Runs after the Telegram application is started to ensure notifications work.
    """
    try:
        # Wait until Telegram application is running
        for _ in range(50):  # up to ~10s
            if getattr(application, "running", False):
                break
            await asyncio.sleep(0.2)

        window_start = max(0.0, since_ts - RESTART_RECOVERY_WINDOW_SECONDS)
        window_end = time.time()

        start_dt = datetime.fromtimestamp(window_start)
        end_dt = datetime.fromtimestamp(window_end)

        # Generate candidate hour dir names between start_dt and end_dt
        candidate_dirs = set()
        cursor = start_dt.replace(minute=0, second=0, microsecond=0)
        while cursor <= end_dt:
            candidate_dirs.add(cursor.strftime("%Y%m%d%H"))
            cursor += timedelta(hours=1)

        ledger = read_processing_ledger(PROCESSING_LEDGER_PATH)
        files_to_process = []
        seen_paths = set()
        mtime_candidates = 0
        day_mtime_candidates = 0
        fallback_mtime_candidates = 0
        ledger_candidates = 0
        day_dirs_found = 0
        for hour_dir in candidate_dirs:
            dir_path = os.path.join(VIDEO_FOLDER, hour_dir)
            if not os.path.isdir(dir_path):
                continue
            try:
                for name in os.listdir(dir_path):
                    if not name.endswith(".mp4"):
                        continue
                    fpath = os.path.join(dir_path, name)
                    try:
                        mtime = os.path.getmtime(fpath)
                    except Exception:
                        continue
                    if mtime >= window_start:
                        entry = ledger.get(fpath)
                        if entry and entry.get("status") == "completed":
                            continue
                        if fpath not in seen_paths:
                            files_to_process.append((mtime, fpath))
                            seen_paths.add(fpath)
                            mtime_candidates += 1
            except Exception as e:
                logger.error(f"Error scanning directory '{dir_path}': {e}")

        # Primary layout scan: VIDEO_FOLDER/YYYY/MM/DD/<video>.mp4
        # Scan only the day folders that overlap the recovery window.
        try:
            day_cursor = start_dt.date()
            while day_cursor <= end_dt.date():
                day_path = os.path.join(
                    VIDEO_FOLDER,
                    f"{day_cursor.year:04d}",
                    f"{day_cursor.month:02d}",
                    f"{day_cursor.day:02d}",
                )
                if os.path.isdir(day_path):
                    day_dirs_found += 1
                    try:
                        for name in os.listdir(day_path):
                            if not name.endswith(".mp4"):
                                continue
                            fpath = os.path.join(day_path, name)
                            try:
                                mtime = os.path.getmtime(fpath)
                            except Exception:
                                continue
                            if mtime < window_start:
                                continue
                            entry = ledger.get(fpath)
                            if entry and entry.get("status") == "completed":
                                continue
                            if fpath in seen_paths:
                                continue
                            files_to_process.append((mtime, fpath))
                            seen_paths.add(fpath)
                            day_mtime_candidates += 1
                    except Exception as e:
                        logger.error(f"Error scanning directory '{day_path}': {e}")
                day_cursor += timedelta(days=1)
        except Exception as e:
            logger.error(f"Restart recovery day-scan failed: {e}")

        # Fallback: if the storage layout isn't VIDEO_FOLDER/YYYYMMDDHH/, the hour-dir scan
        # can miss everything (e.g., VIDEO_FOLDER/<DD>/file.mp4). Do a bounded recursive scan
        # under VIDEO_FOLDER to catch recent files by mtime.
        # IMPORTANT: do NOT do this just because the window is quiet; only do it if we
        # couldn't find any expected day directories at all (layout mismatch).
        if mtime_candidates == 0 and day_mtime_candidates == 0 and day_dirs_found == 0:
            try:
                max_depth = 3
                root_parts = os.path.abspath(VIDEO_FOLDER).rstrip(os.path.sep).split(os.path.sep)
                for dirpath, dirnames, filenames in os.walk(VIDEO_FOLDER, topdown=True):
                    abs_dirpath = os.path.abspath(dirpath)
                    parts = abs_dirpath.rstrip(os.path.sep).split(os.path.sep)
                    depth = max(0, len(parts) - len(root_parts))
                    if depth >= max_depth:
                        dirnames[:] = []

                    for name in filenames:
                        if not name.endswith(".mp4"):
                            continue
                        fpath = os.path.join(dirpath, name)
                        try:
                            mtime = os.path.getmtime(fpath)
                        except Exception:
                            continue
                        if mtime < window_start:
                            continue
                        entry = ledger.get(fpath)
                        if entry and entry.get("status") == "completed":
                            continue
                        if fpath in seen_paths:
                            continue
                        files_to_process.append((mtime, fpath))
                        seen_paths.add(fpath)
                        fallback_mtime_candidates += 1
            except Exception as e:
                logger.error(f"Restart recovery fallback scan failed: {e}")

        # Include ALL files that are started/failed in the ledger (regardless of start_ts), as long as they exist.
        # This ensures we don't miss in-progress items that began before the recovery window.
        try:
            for fpath, entry in ledger.items():
                if entry.get("status") == "completed":
                    continue
                if not os.path.exists(fpath):
                    continue
                if fpath in seen_paths:
                    continue
                # Use ledger start_ts if available; otherwise fall back to file mtime, else window_start
                ts = float(entry.get("start_ts") or 0) or os.path.getmtime(fpath) or window_start
                files_to_process.append((ts, fpath))
                seen_paths.add(fpath)
                ledger_candidates += 1
        except Exception as e:
            logger.error(f"Error merging ledger entries for recovery: {e}")

        if not files_to_process:
            logger.info("Restart recovery: No missed files found in window.")
            return

        files_to_process.sort(key=lambda x: x[0])
        logger.info(f"Restart recovery: Found {len(files_to_process)} file(s) to process.")

        # Use FileHandler directly to run the standard pipeline
        loop = asyncio.get_running_loop()
        fh = FileHandler(loop, application)
        processed_count = 0
        failed_count = 0
        for _, fpath in files_to_process:
            try:
                event = SimpleNamespace(src_path=fpath, is_directory=False)
                await fh.handle_event(event)
                logger.info(f"Restart recovery: Processed {fpath}")
                processed_count += 1
            except Exception as e:
                logger.error(f"Restart recovery: Failed processing {fpath}: {e}", exc_info=True)
                failed_count += 1

        logger.info(
            f"Restart recovery summary: candidates={len(files_to_process)} (mtime={mtime_candidates}, day_mtime={day_mtime_candidates}, fallback_mtime={fallback_mtime_candidates}, ledger={ledger_candidates}), "
            f"processed={processed_count}, failed={failed_count}"
        )
    except Exception as e:
        logger.error(f"Restart recovery task failed: {e}", exc_info=True)


# Add the callback handler
application.add_handler(CallbackQueryHandler(button_callback))
application.add_handler(MessageReactionHandler(reaction_callback))


# --- Main Execution and Shutdown Logic ---

async def run_telegram_bot(stop_event):
    """
    Initializes and runs the Telegram bot's polling mechanism.
    It listens for the `stop_event` to perform a graceful shutdown.

    Args:
        stop_event (asyncio.Event): An event that signals when the task should stop.
    """
    logger.info("Starting Telegram bot polling...")
    try:
        await application.initialize()
        logger.info("Telegram application initialized.")
        await application.start()
        logger.info("Telegram application started.")
        await application.updater.start_polling(poll_interval=5.0, timeout=20, allowed_updates=["message_reaction", "callback_query"])
        logger.info("Telegram bot polling started.")
        await stop_event.wait() # Wait for the signal to stop
    except asyncio.CancelledError:
        logger.info("Telegram bot task cancelled.")
    except Exception as e:
        logger.error(f"Error in Telegram bot task: {e}", exc_info=True)
        stop_event.set() # Signal shutdown on error
    finally:
        logger.info("Stopping Telegram bot...")
        if application.updater and application.updater.running: # Check if running before stopping
             logger.info("Stopping updater polling...")
             await application.updater.stop()
        if application.running: # Check if running before stopping
            logger.info("Stopping application...")
            await application.stop()
        logger.info("Telegram bot stopped.")


async def run_file_watcher(stop_event):
    """
    Initializes and runs the watchdog observer to monitor the video folder.
    It listens for the `stop_event` to perform a graceful shutdown.

    Args:
        stop_event (asyncio.Event): An event that signals when the task should stop.
    """
    logger.info("Starting file watcher...")
    observer = None
    try:
        loop = asyncio.get_running_loop()
        event_handler = FileHandler(loop, application) # Pass configured app
        observer = Observer(timeout=5)
        # VIDEO_FOLDER existence already checked at startup

        observer.schedule(event_handler, path=VIDEO_FOLDER, recursive=True) # WATCH RECURSIVELY
        observer.start()
        logger.info(f"Watching for new files in: {VIDEO_FOLDER} (Recursive Mode)")

        while not stop_event.is_set(): # Check stop_event more frequently
             if not observer.is_alive():
                 logger.error("File watcher observer thread died unexpectedly.")
                 stop_event.set()
                 break
             await asyncio.sleep(5)

    except asyncio.CancelledError:
        logger.info("File watcher task cancelled.")
    except Exception as e:
        logger.error(f"Error in File watcher task: {e}", exc_info=True)
        stop_event.set() # Signal shutdown on error
    finally:
        logger.info("Stopping file watcher...")
        if observer and observer.is_alive():
            observer.stop()
            try:
                # Give the observer thread some time to join
                observer.join(timeout=5.0)
                if observer.is_alive():
                     logger.warning("Observer thread did not stop cleanly after 5 seconds.")
            except Exception as e_join:
                 logger.error(f"Error joining observer thread: {e_join}", exc_info=True)

        logger.info("File watcher stopped.")

async def run_main_script_watcher(stop_event, watch_dir):
    """
    Watches SCRIPT_DIR for any top-level Python file (*.py) changes (non-recursive).
    On change, sets `stop_event` to trigger a graceful restart.

    Args:
        stop_event (asyncio.Event): Global stop event to set on change.
        watch_dir (str): Absolute path to the directory to watch (non-recursive).
    """
    watch_dir = os.path.abspath(watch_dir)
    logger.info(f"Starting self-watcher for directory: {watch_dir} (*.py, non-recursive + worker/ + tools/log_dashboard/)")
    observer = None
    try:
        event_handler = MainScriptChangeHandler(stop_event, watch_dir)
        observer = Observer(timeout=5)
        observer.schedule(event_handler, path=watch_dir, recursive=False)
        worker_dir = os.path.join(watch_dir, "worker")
        if os.path.isdir(worker_dir):
            observer.schedule(event_handler, path=worker_dir, recursive=False)
        log_dashboard_dir = os.path.join(watch_dir, "tools", "log_dashboard")
        if os.path.isdir(log_dashboard_dir):
            observer.schedule(event_handler, path=log_dashboard_dir, recursive=False)
        observer.start()
        logger.info("Self-watcher started.")

        while not stop_event.is_set():
            if not observer.is_alive():
                logger.error("Self-watcher observer thread died unexpectedly.")
                stop_event.set()
                break
            await asyncio.sleep(5)

    except asyncio.CancelledError:
        logger.info("Main script watcher task cancelled.")
    except Exception as e:
        logger.error(f"Error in Main script watcher task: {e}", exc_info=True)
        stop_event.set()
    finally:
        logger.info("Stopping main script watcher...")
        if observer and observer.is_alive():
            observer.stop()
            try:
                observer.join(timeout=2.0)
                if observer.is_alive():
                    logger.warning("Self-watcher observer thread did not stop cleanly after 2 seconds.")
            except Exception as e_join:
                logger.error(f"Error joining self-watcher observer thread: {e_join}", exc_info=True)
        logger.info("Main script watcher stopped.")

async def main():
    """
    The main entry point of the application.

    It sets up and runs the primary asynchronous tasks:
    - The Telegram bot poller.
    - The video folder file watcher.
    - The self-watcher for auto-restarts.

    It also handles graceful shutdown on Ctrl+C or task failure, and orchestrates
    the self-restart mechanism if the main script is modified.
    """
    stop_event = asyncio.Event()
    # Optionally start the log dashboard in a background thread
    dashboard_runner = None
    if ENABLE_LOG_DASHBOARD:
        try:
            from tools.log_dashboard.app import app as log_dashboard_app
            dashboard_runner = DashboardRunner(log_dashboard_app, LOG_DASHBOARD_HOST, LOG_DASHBOARD_PORT, log_level="info")
            dashboard_runner.start()
        except Exception as e:
            logger.error(f"Failed to start log dashboard: {e}")
    global RESTART_REQUESTED # Allow main to modify it if needed, though not strictly necessary here
    RESTART_REQUESTED = False # Ensure it's reset if main is somehow called again in same process (unlikely)

    # Schedule daily retention cleanup
    asyncio.create_task(retention_scheduler(stop_event, VIDEO_FOLDER, RETENTION_DAYS, logger))
    # Schedule periodic Tesla SoC fetching
    if TESLA_SOC_FETCH_ENABLED:
        asyncio.create_task(tesla_soc_scheduler(stop_event), name="TeslaSoCSchedulerTask")
    # Periodic worker health check → WOL even when no videos arrive (not in `tasks`, so a
    # failure here can never take the app down). Reference kept so the task isn't GC'd.
    worker_monitor_task = asyncio.create_task(worker_monitor_loop(stop_event), name="WorkerMonitorTask")
    # Telegram alerts when the worker link / NAS switches between ethernet and Wi-Fi fallback.
    global _route_alert_loop
    _route_alert_loop = asyncio.get_running_loop()
    set_route_change_callback(on_worker_route_change)
    set_gpu_change_callback(on_worker_gpu_change)
    # Delivers Telegram messages queued during long outages (also not in `tasks`).
    outbox_task = asyncio.create_task(telegram_outbox_flusher(stop_event), name="TelegramOutboxTask")
    # Camera LAN reachability probe + Telegram alerts (CAMERA_HOST; also not in `tasks`).
    camera_monitor_task = asyncio.create_task(camera_monitor_loop(stop_event, _send_camera_alert),
                                              name="CameraMonitorTask")
    # Mains power (master on battery = blackout) + master/worker power history (also not in `tasks`).
    power_monitor_task = asyncio.create_task(power_monitor_loop(stop_event, _send_power_alert),
                                             name="PowerMonitorTask")
    # Use task names for better debugging if needed
    telegram_task = asyncio.create_task(run_telegram_bot(stop_event), name="TelegramBotTask")
    watcher_task = asyncio.create_task(run_file_watcher(stop_event), name="FileWatcherTask")
    main_script_monitor_task = asyncio.create_task(
        run_main_script_watcher(stop_event, SCRIPT_DIR),
        name="MainScriptWatcherTask"
    )

    tasks = {telegram_task, watcher_task, main_script_monitor_task}
    recovery_task_ref = None

    # If a restart marker exists, schedule recovery of missed files
    marker_ts = read_restart_marker(RESTART_MARKER_PATH)
    if marker_ts is not None:
        # Only recover for recent restarts within a reasonable window (e.g., 10 minutes)
        if (time.time() - marker_ts) <= max(600, RESTART_RECOVERY_WINDOW_SECONDS * 2):
            logger.info("Restart marker detected. Scheduling missed-file recovery...")
            recovery_task_ref = asyncio.create_task(recover_missed_files_since(marker_ts), name="MissedFilesRecoveryTask")
            try:
                recovery_task_ref.add_done_callback(lambda t: logger.info("MissedFilesRecoveryTask completed."))
            except Exception:
                pass
        else:
            logger.info("Restart marker is too old. Skipping recovery.")
        try:
            os.remove(RESTART_MARKER_PATH)
        except Exception:
            pass

    # Add log dashboard watcher to auto-restart the dashboard on changes
    if ENABLE_LOG_DASHBOARD and dashboard_runner is not None:
        try:
            log_dashboard_dir = os.path.join(SCRIPT_DIR, "tools", "log_dashboard")
            if os.path.isdir(log_dashboard_dir):
                observer = Observer(timeout=5)
                observer.schedule(LogDashboardChangeHandler(dashboard_runner), path=log_dashboard_dir, recursive=True)
                observer.start()
                logger.info(f"Watching log dashboard directory for changes: {log_dashboard_dir}")

                async def _monitor_dashboard_observer(stop_event):
                    try:
                        while not stop_event.is_set():
                            if not observer.is_alive():
                                logger.error("Log dashboard watcher died unexpectedly.")
                                break
                            await asyncio.sleep(5)
                    finally:
                        try:
                            observer.stop()
                            observer.join(timeout=2.0)
                        except Exception:
                            pass

                dashboard_watch_task = asyncio.create_task(_monitor_dashboard_observer(stop_event), name="LogDashboardWatcher")
                tasks.add(dashboard_watch_task)
        except Exception as e:
            logger.error(f"Failed to initialize log dashboard watcher: {e}")
    logger.info("Application started. Press Ctrl+C to exit. Will auto-restart on any *.py change in SCRIPT_DIR.")

    # Monitor tasks
    try:
        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)

        for task in done:
            task_name = task.get_name()
            try:
                result = task.result() # Re-raises exception if task failed

                if RESTART_REQUESTED and stop_event.is_set(): # Primary check: Is a restart underway?
                    if task == main_script_monitor_task:
                        logger.info(f"Task '{task_name}' (script monitor) completed, as it initiated the restart sequence.")
                    else:
                        # Other tasks are completing because stop_event was set by the script monitor for restart
                        logger.info(f"Task '{task_name}' completed as part of the graceful shutdown for restart. Result: {result}")
                elif stop_event.is_set(): # If not a restart, but stop_event is set (e.g., Ctrl+C or error in another task)
                    logger.info(f"Task '{task_name}' completed during a general shutdown sequence. Result: {result}")
                else:
                    # No restart requested, and stop_event wasn't set before this task completed.
                    # This implies the task finished on its own, which is unexpected for long-running tasks.
                    logger.warning(f"Task '{task_name}' completed unexpectedly (no global stop signal was active). Result: {result}")
                    # Since this task finished unexpectedly, ensure the global stop_event is set to terminate others.
                    # This will be handled by the block after this loop if not already set by an exception.

            except asyncio.CancelledError:
                  logger.info(f"Task '{task_name}' was cancelled.")
                  # Cancellation is usually part of a stop sequence.
            except Exception as task_exc:
                logger.error(f"Task '{task_name}' failed with exception:", exc_info=task_exc)
                if RESTART_REQUESTED: # If a restart was pending, cancel it due to this error
                    logger.warning("Task failure detected, cancelling pending script restart.")
                    RESTART_REQUESTED = False
                # Ensure stop_event is set on failure, if not already.
                if not stop_event.is_set():
                    stop_event.set()

        # After processing tasks in 'done':
        # If stop_event is not set, it means a task in 'done' completed cleanly but unexpectedly
        # (and wasn't the restart monitor, and didn't cause an exception that set stop_event).
        # Or, it could mean 'done' is empty, which shouldn't happen with FIRST_COMPLETED unless tasks is empty.
        if not stop_event.is_set():
              # This implies a task from 'done' finished cleanly, and the 'else' for unexpected completion above was hit.
              # The warning for that specific task was logged. Now ensure overall shutdown for pending tasks.
              logger.warning("An unexpected task completion occurred. Initiating shutdown of remaining tasks...")
              stop_event.set()
        # If RESTART_REQUESTED is true, stop_event is already set by MainScriptChangeHandler.
        # If Ctrl+C happened, stop_event is set by the KeyboardInterrupt handler.
        # If a task errored/cancelled, the loop above set stop_event.

    except KeyboardInterrupt:
        logger.info("\nCtrl+C detected. Initiating graceful shutdown...")
        stop_event.set()
        RESTART_REQUESTED = False # Ctrl+C should not trigger a restart

    except asyncio.CancelledError:
        logger.info("Main task cancelled.")
        stop_event.set() # Ensure stop event is set if main is cancelled externally

    finally:
        logger.info("Shutdown sequence started.")
        if not stop_event.is_set():
            logger.warning("Shutdown sequence started but stop_event was not set. Setting now.")
            stop_event.set() # Ensure stop_event is set

        logger.info("Waiting for tasks to finish...")
        # Wait for all tasks to complete shutdown routines
        # Using gather allows catching exceptions from tasks during shutdown as well
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for i, result in enumerate(results):
             task = list(tasks)[i] # Order might not be guaranteed, but helps identify
             task_name = task.get_name()
             if isinstance(result, Exception) and not isinstance(result, asyncio.CancelledError):
                 logger.error(f"Task '{task_name}' raised an exception during shutdown: {result}", exc_info=result)
             elif isinstance(result, asyncio.CancelledError):
                 logger.info(f"Task '{task_name}' was cancelled during shutdown.")
             else:
                 logger.info(f"Task '{task_name}' finished shutdown cleanly.")

        logger.info("All application tasks have finished.")

        # Ensure recovery task is not left hanging
        if recovery_task_ref is not None and not recovery_task_ref.done():
            try:
                recovery_task_ref.cancel()
                await asyncio.gather(recovery_task_ref, return_exceptions=True)
            except Exception:
                pass

        # Stop dashboard if running
        if dashboard_runner is not None:
            try:
                dashboard_runner.stop()
                logger.info("Log dashboard stopped.")
            except Exception as e_dash:
                logger.error(f"Error stopping log dashboard: {e_dash}")

        if RESTART_REQUESTED:
            logger.info("Fast shutdown for restart: Not waiting for current analysis to finish.")
            # Shutdown immediately without waiting for the worker.
            motion_executor.shutdown(wait=False, cancel_futures=True)
            for ex in (fast_executor, llm_executor, gemini_executor):
                ex.shutdown(wait=False, cancel_futures=True)
            logger.info("Executors issued fast shutdown command.")

            # Write restart marker before restarting so files missed during the
            # restart window are recovered on the next startup.
            write_restart_marker(RESTART_MARKER_PATH)
            # Flush standard streams before exiting/exec, as they might be inherited
            sys.stdout.flush()
            sys.stderr.flush()

            if RESTART_VIA_SUPERVISOR:
                # Supervisor-driven restart: exit and let shawl/NSSM/Task Scheduler
                # relaunch us. Avoids os.execv's duplicate-instance trap on Windows
                # (see RESTART_VIA_SUPERVISOR definition above). Use os._exit so we
                # terminate immediately without asyncio loop teardown, mirroring the
                # abrupt hand-off os.execv used to do.
                logger.info(
                    f"RESTART_REQUESTED is True. Exiting with code {RESTART_EXIT_CODE} "
                    "for supervisor-driven restart (RESTART_VIA_SUPERVISOR=true)."
                )
                os._exit(RESTART_EXIT_CODE)
            else:
                logger.info("RESTART_REQUESTED is True. Executing self-restart via os.execv...")
                # Replace the current process with a new one
                # sys.executable is the path to the Python interpreter
                # sys.argv are the original command-line arguments
                try:
                    os.execv(sys.executable, [sys.executable] + sys.argv)
                except Exception as e_exec:
                    # This part will only be reached if os.execv fails, which is rare
                    logger.critical(f"FATAL: os.execv failed during restart attempt: {e_exec}", exc_info=True)
                    # At this point, the script cannot restart itself and will exit.
        else:
            logger.info("Graceful shutdown: Allowing current analysis to finish...")
            # For a normal shutdown (e.g., Ctrl+C), we wait for the current task to complete.
            motion_executor.shutdown(wait=True, cancel_futures=False)
            for ex in (fast_executor, llm_executor, gemini_executor):
                ex.shutdown(wait=True, cancel_futures=False)
            logger.info("Main application finished cleanly (no restart requested).")


# Run the main function
if __name__ == "__main__":
    try:
        # Basic check before starting async loop
        if not VIDEO_FOLDER or not os.path.isdir(VIDEO_FOLDER):
             print(f"ERROR: VIDEO_FOLDER '{VIDEO_FOLDER}' is not set or not a valid directory. Cannot start.")
        else:
             asyncio.run(main())
    except KeyboardInterrupt:
        # This catch is mainly to prevent the final asyncio traceback on Ctrl+C
        # The actual handling is inside main()
        logger.info("\nExiting application due to KeyboardInterrupt in __main__.")
    except Exception as main_e:
        # Catch any unexpected errors during asyncio.run(main()) itself
        logger.critical(f"Critical error during application startup or main loop: {main_e}", exc_info=True)
