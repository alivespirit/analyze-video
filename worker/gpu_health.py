"""
Worker GPU (CUDA) health: probe, dispatch gate and self-healing reboot.

Why: after unattended-upgrades updates the NVIDIA driver, the new userspace libcuda no longer
matches the kernel module that is still loaded, and every CUDA init fails (error 804,
CUDA_ERROR_COMPAT_NOT_SUPPORTED_ON_DEVICE) until a reboot. TensorRT then *segfaults* the worker
on the first video with motion, systemd restarts it, the next video crashes it again — while
/health keeps answering "ok", so the master pays 3 dispatch attempts per video before falling
back to local.

What this does:
- probe: a tiny subprocess calls cuInit + cuDeviceGetCount through ctypes (~0.2 s). A
  subprocess, because a broken driver can crash or poison the calling process, and a fresh
  process loads the *current* libcuda from disk (the server may still have the old one mapped).
- gate: while the GPU is broken, /detect-motion answers 503 at once (the master falls back to
  local) instead of segfaulting; /health reports gpu_status so the master stops dispatching.
- self-heal: a confirmed failure (2 probes WORKER_GPU_CONFIRM_SECONDS apart) reboots the
  machine via WORKER_GPU_REBOOT_COMMAND after WORKER_GPU_REBOOT_DELAY_SECONDS (so the master
  sees "rebooting" and alerts), only when idle, with a cooldown and a daily cap persisted in
  WORKER_GPU_STATE_FILE so a GPU that a reboot doesn't fix can't cause a reboot loop.

Stdlib only.
"""

import asyncio
import json
import logging
import os
import shlex
import subprocess
import sys
import threading
import time
from datetime import datetime

logger = logging.getLogger()


def _env_bool(name: str, default: bool) -> bool:
    return os.getenv(name, "true" if default else "false").strip().lower() in ("1", "true", "yes", "on")


# 0 = GPU checks off entirely (no probe, no gate, no reboot) — e.g. an OpenVINO-only worker.
GPU_CHECK_INTERVAL = float(os.getenv("WORKER_GPU_CHECK_INTERVAL", "300"))
GPU_CONFIRM_SECONDS = float(os.getenv("WORKER_GPU_CONFIRM_SECONDS", "30"))
GPU_PROBE_TIMEOUT = float(os.getenv("WORKER_GPU_PROBE_TIMEOUT", "30"))
GPU_REBOOT_ENABLED = _env_bool("WORKER_GPU_REBOOT", True)
GPU_REBOOT_DELAY_SECONDS = float(os.getenv("WORKER_GPU_REBOOT_DELAY_SECONDS", "90"))
GPU_REBOOT_COOLDOWN_SECONDS = float(os.getenv("WORKER_GPU_REBOOT_COOLDOWN_SECONDS", "21600"))
GPU_REBOOT_MAX_PER_DAY = int(os.getenv("WORKER_GPU_REBOOT_MAX_PER_DAY", "2"))
GPU_REBOOT_COMMAND = os.getenv("WORKER_GPU_REBOOT_COMMAND", "sudo -n /usr/bin/systemctl reboot")
GPU_STATE_FILE = os.getenv("WORKER_GPU_STATE_FILE", os.path.join("temp", "gpu_reboot.json"))

# Exit codes of the probe script.
_RC_OK, _RC_ERROR, _RC_ABSENT = 0, 2, 3

_PROBE = r"""
import ctypes, re, sys
try:
    lib = ctypes.CDLL("libcuda.so.1")
except OSError as e:
    print(f"libcuda not found: {e}"); sys.exit(3)

def name(rc):
    s = ctypes.c_char_p()
    try:
        lib.cuGetErrorName(rc, ctypes.byref(s))
    except Exception:
        pass
    return s.value.decode() if s.value else "?"

def mismatch():
    # Loaded kernel module vs the libcuda on disk: differ after a driver upgrade until reboot.
    try:
        with open("/proc/driver/nvidia/version") as f:
            kern = re.search(r"Kernel Module\s+(?:for \S+\s+)?([\d.]+)", f.read()).group(1)
        with open("/proc/self/maps") as f:  # the libcuda this process actually loaded
            lib_v = re.search(r"libcuda\.so\.(\d+\.[\d.]+)\s*$", f.read(), re.M)
        if lib_v and lib_v.group(1) != kern:
            return f"; driver mismatch: kernel module {kern}, libcuda {lib_v.group(1)}"
    except Exception:
        pass
    return ""

rc = lib.cuInit(0)
if rc:
    print(f"cuInit: {rc} {name(rc)}{mismatch()}"); sys.exit(2)
n = ctypes.c_int(0)
rc = lib.cuDeviceGetCount(ctypes.byref(n))
if rc:
    print(f"cuDeviceGetCount: {rc} {name(rc)}{mismatch()}"); sys.exit(2)
if n.value < 1:
    print("no CUDA devices"); sys.exit(2)
print(f"{n.value} device(s)")
"""

_probe_lock = threading.Lock()
_state = {
    "status": "disabled" if GPU_CHECK_INTERVAL <= 0 else "unknown",  # ok/error/rebooting/absent
    "error": None,
    "checked_ts": None,
    "fail_since_ts": None,
    "fail_count": 0,
    "reboot_at_ts": None,
    "reboot_blocked": None,  # disabled / cooldown / daily_limit / command_failed
    "reboot_issued_ts": None,
}
_reboots: list = []  # wall timestamps of reboot attempts (persisted)
_last_block_logged = None


# --- Persistence -------------------------------------------------------------------------------
def _load_reboots() -> None:
    global _reboots
    try:
        with open(GPU_STATE_FILE, "r", encoding="utf-8") as f:
            _reboots = [float(t) for t in json.load(f).get("reboots", [])]
    except FileNotFoundError:
        _reboots = []
    except Exception as e:
        logger.warning("GPU state file %s unreadable (%r); starting empty.", GPU_STATE_FILE, e)
        _reboots = []


def _save_reboots() -> None:
    try:
        os.makedirs(os.path.dirname(GPU_STATE_FILE) or ".", exist_ok=True)
        tmp = GPU_STATE_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"reboots": _reboots, "last_error": _state["error"]}, f)
        os.replace(tmp, GPU_STATE_FILE)
    except Exception as e:
        logger.warning("Failed to write GPU state file %s: %r", GPU_STATE_FILE, e)


_load_reboots()


# --- Probe -------------------------------------------------------------------------------------
def _run_probe():
    """(status, detail): status is "ok", "error" or "absent"."""
    try:
        p = subprocess.run(
            [sys.executable, "-I", "-c", _PROBE],
            capture_output=True, text=True, timeout=GPU_PROBE_TIMEOUT,
        )
    except subprocess.TimeoutExpired:
        return "error", f"CUDA probe hung for {GPU_PROBE_TIMEOUT:.0f}s"
    except Exception as e:  # couldn't even start the interpreter: not a GPU verdict
        return None, f"probe could not run: {e!r}"
    out = (p.stdout or "").strip() or (p.stderr or "").strip()[-300:]
    if p.returncode == _RC_OK:
        return "ok", out
    if p.returncode == _RC_ABSENT:
        return "absent", out
    if p.returncode < 0:  # killed by a signal, e.g. SIGSEGV inside the driver
        return "error", f"CUDA probe crashed (signal {-p.returncode}) {out}".strip()
    return "error", out or f"CUDA probe exit {p.returncode}"


def check_now(max_age: float = 0.0) -> str:
    """Probe (serialized) and update the state; returns the status. With max_age, a probe
    finished less than max_age seconds ago is reused (a concurrent caller just ran one)."""
    with _probe_lock:
        ts = _state["checked_ts"]
        if max_age > 0 and ts is not None and time.time() - ts < max_age:
            return _state["status"]
        status, detail = _run_probe()
        now = time.time()
        if status is None:
            logger.warning("GPU check skipped: %s", detail)
            return _state["status"]
        _state["checked_ts"] = now
        prev = _state["status"]
        if status == "ok":
            if prev in ("error", "rebooting"):
                logger.warning("GPU recovered (%s).", detail)
            elif prev != "ok":
                logger.info("GPU check ok: %s.", detail)
            _state.update(status="ok", error=None, fail_since_ts=None, fail_count=0,
                          reboot_at_ts=None, reboot_blocked=None)
        elif status == "absent":
            if prev != "absent":
                logger.info("GPU check: %s — GPU checks inactive.", detail)
            _state.update(status="absent", error=None, fail_since_ts=None, fail_count=0)
        else:
            _state["fail_count"] += 1
            if _state["fail_since_ts"] is None:
                _state["fail_since_ts"] = now
            if prev != "rebooting":
                _state["status"] = "error"
            if detail != _state["error"] or _state["fail_count"] <= 2:
                logger.error("GPU check failed (%d in a row): %s", _state["fail_count"], detail)
            _state["error"] = detail
        return _state["status"]


def gate_reason():
    """Non-None (the error) while the GPU is known broken: don't start detection."""
    if _state["status"] in ("error", "rebooting"):
        return _state["error"] or _state["status"]
    return None


async def ensure_checked():
    """Before a detection: probe if the last result is stale (e.g. periodic checks were skipped
    on battery), then return gate_reason(). The GPU is about to be used anyway."""
    if GPU_CHECK_INTERVAL <= 0:
        return None
    ts = _state["checked_ts"]
    if ts is None or time.time() - ts >= GPU_CHECK_INTERVAL:
        await asyncio.get_running_loop().run_in_executor(None, check_now, 5.0)
    return gate_reason()


# --- Self-heal ---------------------------------------------------------------------------------
def _block(reason: str, msg: str) -> None:
    global _last_block_logged
    _state["reboot_blocked"] = reason
    if _last_block_logged != (reason, _state["fail_since_ts"]):
        _last_block_logged = (reason, _state["fail_since_ts"])
        logger.warning("GPU broken, no automatic reboot: %s", msg)


def _maybe_reboot(active_tasks: int) -> None:
    if _state["status"] == "error" and _state["fail_count"] >= 2:
        if not GPU_REBOOT_ENABLED:
            _block("disabled", "WORKER_GPU_REBOOT is off.")
            return
        now = time.time()
        recent = [t for t in _reboots if now - t < 86400]
        if _reboots and now - _reboots[-1] < GPU_REBOOT_COOLDOWN_SECONDS:
            _block("cooldown", "last reboot at %s, cooldown %.0f h." % (
                datetime.fromtimestamp(_reboots[-1]).strftime("%H:%M"), GPU_REBOOT_COOLDOWN_SECONDS / 3600))
            return
        if len(recent) >= GPU_REBOOT_MAX_PER_DAY:
            _block("daily_limit", f"{len(recent)} reboots in 24 h (max {GPU_REBOOT_MAX_PER_DAY}).")
            return
        _state.update(status="rebooting", reboot_at_ts=now + GPU_REBOOT_DELAY_SECONDS, reboot_blocked=None)
        logger.warning("GPU broken (%s): rebooting the worker in %.0fs to reload the NVIDIA driver.",
                       _state["error"], GPU_REBOOT_DELAY_SECONDS)
        return
    if _state["status"] != "rebooting":
        return
    issued = _state.get("reboot_issued_ts")
    if issued:
        if time.time() - issued > 600:  # command "succeeded" but we're still running
            _state.update(status="error", reboot_at_ts=None, reboot_issued_ts=None)
            _block("command_failed", "reboot was issued 10 min ago but the machine is still up.")
        return
    if time.time() < (_state["reboot_at_ts"] or 0):
        return
    if active_tasks > 0:
        logger.info("GPU reboot postponed: %d task(s) still running.", active_tasks)
        return
    # Record before running: a failed attempt still counts against the limits.
    _reboots.append(time.time())
    del _reboots[:-20]
    _save_reboots()
    logger.warning("Rebooting the worker now (GPU: %s): %s", _state["error"], GPU_REBOOT_COMMAND)
    try:
        p = subprocess.run(shlex.split(GPU_REBOOT_COMMAND), capture_output=True, text=True, timeout=60)
        if p.returncode == 0:
            _state["reboot_issued_ts"] = time.time()
            return  # systemd stops this service shortly
        err = ((p.stderr or "") + (p.stdout or "")).strip()[-300:] or f"exit {p.returncode}"
    except Exception as e:
        err = repr(e)
    _state.update(status="error", reboot_at_ts=None)
    _block("command_failed", f"reboot command failed: {err}")


async def gpu_monitor_loop(active_tasks_fn, on_battery_fn) -> None:
    """Probe at startup and every GPU_CHECK_INTERVAL (skipped on battery while healthy — it
    wakes the dGPU; /detect-motion probes on demand instead); a failure is re-probed after
    GPU_CONFIRM_SECONDS and a confirmed one drives the reboot. Never raises."""
    if GPU_CHECK_INTERVAL <= 0:
        logger.info("GPU checks disabled (WORKER_GPU_CHECK_INTERVAL=0).")
        return
    loop = asyncio.get_running_loop()
    tick = max(5.0, min(GPU_CONFIRM_SECONDS, GPU_CHECK_INTERVAL))
    while True:
        try:
            st = _state["status"]
            ts = _state["checked_ts"]
            age = float("inf") if ts is None else time.time() - ts
            if st == "absent":
                return
            if st == "error" and _state["fail_count"] < 2:
                due = age >= GPU_CONFIRM_SECONDS - 1
            elif st == "rebooting":
                due = False
            else:
                due = age >= GPU_CHECK_INTERVAL and (ts is None or st != "ok" or not on_battery_fn())
            if due:
                await loop.run_in_executor(None, check_now)
            _maybe_reboot(active_tasks_fn())
        except Exception as e:
            logger.warning("GPU monitor iteration failed: %r", e)
        await asyncio.sleep(tick)


# --- Live perf state (for the dashboard) --------------------------------------------------------
# nvidia-smi is cheap (~25 ms) and does not wake the GPU out of its low P-state when polled every
# few seconds (verified on the GTX 1650 Ti: steady P8 / ~1 W). Cached so /health callers (master
# monitor, dashboard) don't each spawn one.
GPU_PERF_CACHE_SECONDS = float(os.getenv("WORKER_GPU_PERF_CACHE_SECONDS", "10"))
_perf_cache = {"ts": 0.0, "data": {"gpu_pstate": None, "gpu_power_w": None}}
_perf_lock = asyncio.Lock()


def _parse_float(s: str):
    try:
        return round(float(s), 2)
    except (TypeError, ValueError):  # "[N/A]", "[Not Supported]"
        return None


async def read_perf() -> dict:
    """{"gpu_pstate": "P8", "gpu_power_w": 1.04}; None values when unknown (no nvidia-smi, broken
    driver, field unsupported). Never raises."""
    empty = {"gpu_pstate": None, "gpu_power_w": None}
    if _state["status"] in ("absent", "disabled"):
        return empty
    async with _perf_lock:
        if time.monotonic() - _perf_cache["ts"] < GPU_PERF_CACHE_SECONDS:
            return _perf_cache["data"]
        data = empty
        try:
            proc = await asyncio.create_subprocess_exec(
                "nvidia-smi", "--query-gpu=pstate,power.draw", "--format=csv,noheader,nounits",
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
            )
            try:
                out, _ = await asyncio.wait_for(proc.communicate(), timeout=5)
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()
                raise
            if proc.returncode == 0:
                parts = [p.strip() for p in out.decode().splitlines()[0].split(",")]
                pstate = parts[0] if parts and parts[0].startswith("P") else None
                data = {"gpu_pstate": pstate, "gpu_power_w": _parse_float(parts[1]) if len(parts) > 1 else None}
        except Exception:
            pass
        _perf_cache.update(ts=time.monotonic(), data=data)
        return data


def get_status() -> dict:
    """Fields merged into the worker's /health."""
    now = time.time()
    return {
        "gpu_status": _state["status"],
        "gpu_error": _state["error"],
        "gpu_checked_ts": _state["checked_ts"],
        "gpu_fail_since_ts": _state["fail_since_ts"],
        "gpu_reboot_at_ts": _state["reboot_at_ts"],
        "gpu_reboot_blocked": _state["reboot_blocked"],
        "gpu_last_reboot_ts": _reboots[-1] if _reboots else None,
        "gpu_reboots_24h": sum(1 for t in _reboots if now - t < 86400),
    }
