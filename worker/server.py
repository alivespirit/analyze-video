"""
Remote worker server for motion detection.

Runs on the worker machine (10.0.0.2) as a FastAPI app.
Receives master-perspective paths, translates them, copies the video locally,
runs detect_motion, copies results to CIFS mount, and returns the result dict.

Start with:
    uvicorn worker.server:app --host 0.0.0.0 --port 8741
"""

import asyncio
import concurrent.futures
import logging
import os
import shutil
import tempfile
import threading
import time as _time

import psutil
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

load_dotenv()

# --- Path mapping configuration ---
MASTER_PATH_PREFIX = os.getenv("MASTER_PATH_PREFIX", "C:\\NAS\\")
WORKER_PATH_PREFIX = os.getenv("WORKER_PATH_PREFIX", "/mnt/nas/")

# Normalize master prefix for comparison (forward-slash, lowercase)
_MASTER_PREFIX_NORM = MASTER_PATH_PREFIX.replace("\\", "/").rstrip("/") + "/"
_MASTER_PREFIX_NORM_UPPER = _MASTER_PREFIX_NORM.upper()

# --- NAS failover visibility (see worker/nas_failover.sh) ---
# The failover script marks "fallback" by writing this runtime drop-in; absent = primary.
NAS_FAILOVER_DROPIN = os.getenv(
    "NAS_FAILOVER_DROPIN", "/run/systemd/system/mnt-nas.mount.d/50-nas-failover.conf"
)
_NAS_MOUNT_POINT = WORKER_PATH_PREFIX.rstrip("/") or "/"

# --- Worker settings ---
WORKER_MAX_CONCURRENT = int(os.getenv("WORKER_MAX_CONCURRENT", "2"))
GALLERY_PRECHECK_INTERVAL = int(os.getenv("GALLERY_PRECHECK_INTERVAL", "60"))

# --- Logging setup ---
log_formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
logger = logging.getLogger()
logger.setLevel(logging.INFO)
console_handler = logging.StreamHandler()
console_handler.setFormatter(log_formatter)
logger.addHandler(console_handler)

# Suppress noisy third-party loggers
for name in ("httpx", "uvicorn.access", "moviepy", "ultralytics"):
    logging.getLogger(name).setLevel(logging.WARNING)

# --- Import detect_motion after env is loaded ---
from detect_motion import detect_motion  # noqa: E402
from worker import gpu_health  # noqa: E402

# --- Executor and task tracking ---
executor = concurrent.futures.ThreadPoolExecutor(max_workers=WORKER_MAX_CONCURRENT)
_active_tasks = 0
_task_lock = asyncio.Lock()

app = FastAPI(title="Analyze Video Worker")


# --- Path translation helpers ---

def master_to_worker_path(master_path: str) -> str:
    """Translate a master (Windows) path to a worker (Linux/CIFS) path.

    Example: C:\\NAS\\foo\\bar → /mnt/nas/foo/bar
    """
    p = master_path.replace("\\", "/")
    if p.upper().startswith(_MASTER_PREFIX_NORM_UPPER):
        p = WORKER_PATH_PREFIX.rstrip("/") + "/" + p[len(_MASTER_PREFIX_NORM):]
    return p


def worker_to_master_path(worker_path: str) -> str:
    """Translate a worker (Linux/CIFS) path back to a master (Windows) path.

    Example: /mnt/nas/foo/bar → C:\\NAS\\foo\\bar
    """
    prefix = WORKER_PATH_PREFIX.rstrip("/") + "/"
    if worker_path.startswith(prefix):
        remainder = worker_path[len(prefix):]
        return MASTER_PATH_PREFIX.rstrip("\\") + "\\" + remainder.replace("/", "\\")
    return worker_path


def translate_result_paths(result: dict, local_output_dir: str, cifs_output_dir: str) -> dict:
    """Rewrite local output paths in the result dict to master-perspective paths.

    Files have already been copied from local_output_dir to cifs_output_dir.
    We replace the local prefix with the CIFS prefix, then convert to master path.
    """
    local_prefix = local_output_dir.rstrip("/") + "/"
    cifs_prefix = cifs_output_dir.rstrip("/") + "/"

    def rewrite(path):
        if not path or not isinstance(path, str):
            return path
        if path.startswith(local_prefix):
            cifs_path = cifs_prefix + path[len(local_prefix):]
            return worker_to_master_path(cifs_path)
        return worker_to_master_path(path)

    if result.get("clip_path"):
        result["clip_path"] = rewrite(result["clip_path"])

    if result.get("event_frames"):
        result["event_frames"] = [rewrite(p) for p in result["event_frames"]]

    if result.get("reid") and isinstance(result["reid"], dict):
        if result["reid"].get("best_path"):
            result["reid"]["best_path"] = rewrite(result["reid"]["best_path"])

    return result


# --- Log capture handler ---

class LogCaptureHandler(logging.Handler):
    """Temporary handler that captures formatted log lines from a specific thread only."""

    def __init__(self, formatter, thread_id):
        super().__init__()
        self.setFormatter(formatter)
        self.thread_id = thread_id
        self.records = []

    def emit(self, record):
        if record.thread != self.thread_id:
            return
        try:
            self.records.append(self.format(record))
        except Exception:
            pass


# --- Copy helpers ---

def copy_outputs(local_output_dir: str, cifs_output_dir: str, retries: int = 3, retry_delay: float = 3.0) -> None:
    """Copy all generated output files from local temp to CIFS mount.

    Retries the entire copy on OSError (e.g. transient CIFS disconnection).
    """
    for attempt in range(retries):
        try:
            for root, dirs, files in os.walk(local_output_dir):
                for f in files:
                    src = os.path.join(root, f)
                    rel = os.path.relpath(src, local_output_dir)
                    dst = os.path.join(cifs_output_dir, rel)
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    shutil.copy2(src, dst)
            return
        except OSError as e:
            if attempt < retries - 1:
                logger.warning("copy_outputs failed (attempt %d/%d): %s. Retrying in %.0fs...", attempt + 1, retries, e, retry_delay)
                _time.sleep(retry_delay)
            else:
                raise


# --- Worker processing function ---

def process_video(video_path_cifs: str, cifs_output_dir: str, fast_processing: bool):
    """Copy video locally, run detect_motion, copy results to CIFS mount.

    Returns (result_dict, captured_log_lines).
    """
    local_tmp = tempfile.mkdtemp(prefix="worker_")
    local_video = os.path.join(local_tmp, os.path.basename(video_path_cifs))
    local_output = os.path.join(local_tmp, "output")
    os.makedirs(local_output, exist_ok=True)

    try:
        # Copy video from CIFS to local for fast I/O
        shutil.copy2(video_path_cifs, local_video)

        # Capture logs during detect_motion (filtered to this thread only)
        capture = LogCaptureHandler(log_formatter, threading.current_thread().ident)
        logger.addHandler(capture)
        try:
            result = detect_motion(local_video, local_output, fast_processing)
        finally:
            logger.removeHandler(capture)

        # Copy output files to CIFS mount
        copy_outputs(local_output, cifs_output_dir)

        # Translate paths in result to master perspective
        translate_result_paths(result, local_output, cifs_output_dir)

        return result, capture.records

    finally:
        # Clean up local temp
        shutil.rmtree(local_tmp, ignore_errors=True)


# --- Request model ---

class DetectMotionRequest(BaseModel):
    video_path: str
    output_dir: str
    fast_processing: bool = False


# --- Gallery cache pre-warming ---

_precheck_lock = threading.Lock()
_DEFAULT_REID_MODEL = "models/reid/intel/person-reidentification-retail-0288/FP16/person-reidentification-retail-0288.xml"


def _run_gallery_precheck():
    """Instantiate PersonReID to trigger a cache build/validate cycle.

    Near-instant no-op if gallery hasn't changed (in-memory sig check).
    Reads gallery over CIFS and saves NPZ only when the gallery signature differs.
    Non-reentrant: skipped if a rebuild is already running.
    """
    if not _precheck_lock.acquire(blocking=False):
        return
    try:
        gallery_path = os.getenv("REID_GALLERY_PATH", "")
        model_path = os.getenv("REID_MODEL_PATH", _DEFAULT_REID_MODEL)
        if not gallery_path or not os.path.isdir(gallery_path):
            return
        neg_gallery_path = os.getenv("REID_NEGATIVE_GALLERY_PATH") or None
        t0 = _time.monotonic()
        from person_id import PersonReID
        PersonReID(model_path, gallery_path, negative_gallery_path=neg_gallery_path)
        elapsed = _time.monotonic() - t0
        if elapsed > 10.0:
            logger.info("Gallery cache rebuilt in %.1fs.", elapsed)
    except Exception as e:
        logger.warning("Gallery precheck failed: %s", e)
    finally:
        _precheck_lock.release()


def _on_battery() -> bool:
    try:
        b = psutil.sensors_battery()
        return bool(b is not None and not b.power_plugged)
    except Exception:
        return False


async def _gallery_precheck_loop():
    loop = asyncio.get_running_loop()
    await loop.run_in_executor(None, _run_gallery_precheck)  # immediate on startup
    if GALLERY_PRECHECK_INTERVAL <= 0:
        return  # startup-only; a stale cache is refreshed incrementally by the next video
    while True:
        await asyncio.sleep(GALLERY_PRECHECK_INTERVAL)
        # Each precheck compiles the ReID model and stats every gallery file over CIFS —
        # skip it on battery to keep the worker idle; the next video refreshes incrementally.
        if _on_battery():
            continue
        await loop.run_in_executor(None, _run_gallery_precheck)


@app.on_event("startup")
async def startup():
    asyncio.create_task(_gallery_precheck_loop())
    asyncio.create_task(gpu_health.gpu_monitor_loop(lambda: _active_tasks, _on_battery))


# --- Endpoints ---

def _nas_status():
    """(route, source): route is "primary"/"fallback" per the nas-failover drop-in; source is
    the CIFS source currently mounted at the NAS mount point (None if not mounted right now,
    e.g. automount idle). Reads /proc/mounts only — never touches a possibly-hung mount."""
    route = "fallback" if os.path.exists(NAS_FAILOVER_DROPIN) else "primary"
    source = None
    try:
        with open("/proc/mounts", "r") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 3 and parts[1] == _NAS_MOUNT_POINT and parts[2] in ("cifs", "smb3"):
                    source = parts[0]
    except Exception:
        pass
    return route, source


@app.get("/health")
async def health():
    battery = psutil.sensors_battery()
    battery_pct = battery.percent if battery else None
    mem = psutil.virtual_memory()
    try:
        load1, load5, load15 = os.getloadavg()
    except (OSError, AttributeError):
        load1 = load5 = load15 = None
    try:
        nas_route, nas_source = _nas_status()
    except Exception:
        nas_route, nas_source = None, None
    cpu_temp = None
    try:
        temps = psutil.sensors_temperatures()
        if temps:
            for entry in temps.get("coretemp", []):
                if entry.label == "Package id 0":
                    cpu_temp = entry.current
                    break
    except Exception:
        pass
    return {
        "status": "ok",
        "active_tasks": _active_tasks,
        "max_tasks": WORKER_MAX_CONCURRENT,
        "battery_percent": battery_pct,
        "battery_plugged": battery.power_plugged if battery else None,
        "battery_time_left_s": battery.secsleft if battery and battery.secsleft > 0 else None,
        "load_avg_1m": load1,
        "load_avg_5m": load5,
        "load_avg_15m": load15,
        "memory_percent": mem.percent,
        "memory_used_mb": mem.used // (1024 * 1024),
        "memory_total_mb": mem.total // (1024 * 1024),
        "cpu_temp_c": cpu_temp,
        "nas_route": nas_route,
        "nas_source": nas_source,
        # "status" stays "ok" while the GPU is broken (the worker answers; power/link unaffected) —
        # the master reads gpu_status to stop dispatching and alert.
        **gpu_health.get_status(),
        **(await gpu_health.read_perf()),
    }


@app.post("/detect-motion")
async def detect_motion_endpoint(req: DetectMotionRequest):
    global _active_tasks

    # Translate master paths to worker CIFS paths
    video_path_cifs = master_to_worker_path(req.video_path)
    cifs_output_dir = master_to_worker_path(req.output_dir)

    video_basename = os.path.basename(video_path_cifs)
    logger.info("[%s] Received from master. fast_processing=%s", video_basename, req.fast_processing)

    # A broken CUDA driver makes TensorRT segfault the whole server: refuse instead, so the
    # master falls back to local at once (503 is not retried by the master).
    gpu_error = await gpu_health.ensure_checked()
    if gpu_error:
        logger.warning("[%s] Rejected: GPU unavailable (%s).", video_basename, gpu_error)
        raise HTTPException(status_code=503, detail=f"gpu_unavailable: {gpu_error}")

    async with _task_lock:
        _active_tasks += 1

    try:
        loop = asyncio.get_running_loop()
        result, logs = await loop.run_in_executor(
            executor, process_video, video_path_cifs, cifs_output_dir, req.fast_processing
        )
        logger.info("[%s] Processing complete. Status: %s", video_basename, result.get("status"))
        return {"result": result, "logs": logs}
    except Exception as e:
        logger.error("[%s] Processing failed: %s", video_basename, e, exc_info=True)
        return {"result": {"status": "error", "clip_path": None}, "logs": [str(e)]}
    finally:
        async with _task_lock:
            _active_tasks -= 1
