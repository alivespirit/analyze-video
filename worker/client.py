"""
Dispatch module for remote motion detection.

Provides:
- detect_motion_remote_async(): async remote dispatch (no executor needed)
- detect_motion_local(): lazy-loaded local fallback (avoids loading YOLO model at import time)
- worker_available(): cached health check

The async remote path allows multiple videos to be dispatched to the worker
concurrently (utilizing its 2+ slots), while local fallback uses the
single-worker motion_executor to avoid overloading the master CPU.
"""

import asyncio
import logging
import os
import re
import socket
import time

import httpx

logger = logging.getLogger()

# --- Configuration (master .env) ---
WORKER_URL = os.getenv("WORKER_URL", "http://10.0.0.2:8741")
# Optional second route to the SAME worker (e.g. its Wi-Fi IP via the router), used when
# the primary (direct-ethernet) route stops answering. Health checks always try WORKER_URL
# first, so traffic returns to the primary route as soon as it works again. Empty = disabled
# (behaviour identical to single-URL mode).
WORKER_URL_FALLBACK = os.getenv("WORKER_URL_FALLBACK", "").strip()
WORKER_ENABLED = os.getenv("WORKER_ENABLED", "false").lower() == "true"
WORKER_TIMEOUT = float(os.getenv("WORKER_TIMEOUT", "120"))
# Dispatch retry policy. The direct master<->worker link can briefly flap (NIC
# EEE/power-save renegotiation) and drop the idle HTTP connection while the worker
# processes. Retry a few times with a backoff long enough for the link to re-establish,
# rather than immediately falling back to the (much slower) local path.
WORKER_DISPATCH_ATTEMPTS = int(os.getenv("WORKER_DISPATCH_ATTEMPTS", "3"))
WORKER_DISPATCH_BACKOFF = float(os.getenv("WORKER_DISPATCH_BACKOFF", "10.0"))
WORKER_TCP_KEEPALIVE_IDLE = int(os.getenv("WORKER_TCP_KEEPALIVE_IDLE", "15"))
# Cap the connect phase so a retry against a still-down link fails fast instead of
# hanging for the full WORKER_TIMEOUT (which is meant for the read/processing wait).
WORKER_CONNECT_TIMEOUT = float(os.getenv("WORKER_CONNECT_TIMEOUT", "10.0"))
WORKER_HEALTH_CACHE_SECONDS = float(os.getenv("WORKER_HEALTH_CACHE_SECONDS", "30"))
WORKER_MIN_BATTERY = int(os.getenv("WORKER_MIN_BATTERY", "5"))

# Wake-on-LAN configuration
WORKER_WAKE_ON_LAN = os.getenv("WORKER_WAKE_ON_LAN", "false").lower() in ("true", "1", "yes")
WORKER_WAKE_ON_LAN_MAC = os.getenv("WORKER_WAKE_ON_LAN_MAC", "")
WORKER_WAKE_ON_LAN_IFACE_IP = os.getenv("WORKER_WAKE_ON_LAN_IFACE_IP", "10.0.0.1")
WORKER_WAKE_ON_LAN_BROADCAST_IP = os.getenv("WORKER_WAKE_ON_LAN_BROADCAST_IP", "10.0.0.255")
_WOL_COOLDOWN_SECONDS = 300  # 5 minutes between WOL attempts
# Master battery must be at least this % (in addition to being on AC) before WOL is sent.
# Right after a blackout the worker's battery is likely as drained as the master's; waking
# it at a few % risks it immediately suspending again on its low-battery action. The
# periodic monitor keeps re-checking, so WOL fires once the master has charged past this.
# 0 = only require AC (old behaviour).
WORKER_WAKE_ON_LAN_MIN_MASTER_BATTERY = float(os.getenv("WORKER_WAKE_ON_LAN_MIN_MASTER_BATTERY", "30"))
_last_wol_ts = 0.0
# Background monitor: re-check health (and thus send WOL via the normal failure path) every
# N seconds even when no videos arrive, so the worker is woken soon after power returns
# instead of at the first morning video. 0 = disabled.
WORKER_MONITOR_INTERVAL = float(os.getenv("WORKER_MONITOR_INTERVAL", "60"))
# After a WOL packet, a new video waits up to this long for the worker to boot before
# falling back to local processing. 0 = never wait (old behaviour).
WORKER_WOL_WAIT_SECONDS = float(os.getenv("WORKER_WOL_WAIT_SECONDS", "120"))
# Only wait for the first N WOL attempts of an outage — if the worker doesn't wake, later
# videos stop paying the wait and go straight to local.
WORKER_WOL_WAIT_MAX_ATTEMPTS = int(os.getenv("WORKER_WOL_WAIT_MAX_ATTEMPTS", "3"))
_wol_attempts_since_online = 0

# --- Cached health state ---
_last_health_time = 0.0
_last_health_ok = False
_last_worker_battery = None  # last-seen worker battery percent
_active_worker_url = WORKER_URL  # route that last answered /health
_last_nas_route = None  # worker-reported NAS route ("primary"/"fallback"), None until first seen
_route_change_callback = None  # fn(kind) with kind "link"/"nas"; set by main for Telegram alerts
# Last answer to /health, for the power monitor: "online" / "on_battery" / "offline" + wall time.
_worker_power_state = None
_worker_power_ts = 0.0
# Worker GPU health (worker/gpu_health.py): "ok" / "error" / "rebooting", None until reported
# (older worker, GPU checks disabled, no GPU). error/rebooting = answers but can't process.
_last_gpu_key = None  # (gpu_status, gpu_reboot_blocked) last seen
_gpu_change_callback = None  # fn(prev, cur, info) on a gpu_status change; set by main for alerts
_unavailable_reason = None  # why the last health check said "unavailable", for the per-video log

# --- Lazy-loaded local detect_motion ---
_detect_motion_fn = None


def detect_motion_local(input_video_path, output_dir, fast_processing=False):
    """Lazy-loading wrapper for detect_motion.

    Defers importing detect_motion (and loading the YOLO model) until
    the first time local processing is actually needed.
    """
    global _detect_motion_fn
    if _detect_motion_fn is None:
        logger.info("Loading local detect_motion (first local fallback)...")
        from detect_motion import detect_motion
        _detect_motion_fn = detect_motion
    return _detect_motion_fn(input_video_path, output_dir, fast_processing)


def get_worker_battery():
    """Return the last-known worker battery percent, or None if unknown."""
    return _last_worker_battery


def get_worker_url():
    """Return the worker base URL currently in use (primary or fallback route)."""
    return _active_worker_url


def get_nas_route():
    """Last worker-reported NAS route ("primary"/"fallback"), or None if not seen yet."""
    return _last_nas_route


def get_worker_power_state():
    """(state, wall_ts) of the last /health check: state is "online", "on_battery" (answers but
    unplugged), "offline" (no route answered) or None if never checked."""
    return _worker_power_state, _worker_power_ts


def _set_worker_power_state(state):
    global _worker_power_state, _worker_power_ts
    _worker_power_state = state
    _worker_power_ts = time.time()


def set_route_change_callback(fn):
    """Register fn(kind) called (from any thread) when the "link" or "nas" route changes."""
    global _route_change_callback
    _route_change_callback = fn


def set_gpu_change_callback(fn):
    """Register fn(prev, cur, info) called (from any thread) when the worker's gpu_status
    ("ok" / "error" / "rebooting") or its gpu_reboot_blocked reason changes.
    info = the worker's gpu_* /health fields."""
    global _gpu_change_callback
    _gpu_change_callback = fn


def get_worker_unavailable_reason():
    """Short reason the worker was last found unavailable ("offline", "GPU error: ...", ...)."""
    return _unavailable_reason


def _track_gpu(data):
    """Follow the worker-reported gpu_status; returns True if the GPU can't be used."""
    global _last_gpu_key
    cur = data.get("gpu_status")
    bad = cur in ("error", "rebooting")
    key = (cur, data.get("gpu_reboot_blocked"))
    if cur not in ("ok", "error", "rebooting") or key == _last_gpu_key:
        return bad
    prev = _last_gpu_key[0] if _last_gpu_key else None
    _last_gpu_key = key
    if prev is None and cur == "ok":
        return False  # first sight, healthy: nothing to report
    if bad:
        logger.warning("Worker GPU %s%s: %s — processing locally until it recovers.", cur,
                       f" (reboot blocked: {key[1]})" if key[1] else "", data.get("gpu_error"))
    elif prev != "ok":
        logger.info("Worker GPU is ok again.")
    cb = _gpu_change_callback
    if cb is not None:
        try:
            cb(prev, cur, {k: v for k, v in data.items() if k.startswith("gpu_")})
        except Exception as e:
            logger.debug("GPU change callback failed: %r", e)
    return bad


def _notify_route_change(kind):
    cb = _route_change_callback
    if cb is None:
        return
    try:
        cb(kind)
    except Exception as e:
        logger.debug("Route change callback failed: %r", e)


def _candidate_urls():
    urls = [WORKER_URL]
    if WORKER_URL_FALLBACK and WORKER_URL_FALLBACK != WORKER_URL:
        urls.append(WORKER_URL_FALLBACK)
    return urls


def _send_wol_packet(mac_address: str):
    """Send Wake-on-LAN magic packet via the configured interface."""
    import socket
    mac_bytes = bytes.fromhex(mac_address.replace(":", "").replace("-", ""))
    magic = b'\xff' * 6 + mac_bytes * 16
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        sock.bind((WORKER_WAKE_ON_LAN_IFACE_IP, 0))
        sock.sendto(magic, (WORKER_WAKE_ON_LAN_BROADCAST_IP, 9))
    finally:
        sock.close()


def try_wol_if_needed():
    """Send WOL if enabled, master is plugged in, and cooldown has elapsed."""
    global _last_wol_ts, _wol_attempts_since_online
    if not WORKER_WAKE_ON_LAN or not WORKER_WAKE_ON_LAN_MAC:
        return
    now = time.monotonic()
    if now - _last_wol_ts < _WOL_COOLDOWN_SECONDS:
        return
    try:
        import psutil
        battery = psutil.sensors_battery()
        if battery and battery.power_plugged and battery.percent >= WORKER_WAKE_ON_LAN_MIN_MASTER_BATTERY:
            _send_wol_packet(WORKER_WAKE_ON_LAN_MAC)
            _last_wol_ts = now
            logger.info("Sent WOL packet to %s (master plugged in)", WORKER_WAKE_ON_LAN_MAC)
            _wol_attempts_since_online += 1
        elif battery and battery.power_plugged:
            logger.debug("Skipping WOL: master battery %s%% < %s%%", battery.percent, WORKER_WAKE_ON_LAN_MIN_MASTER_BATTERY)
        else:
            logger.debug("Skipping WOL: master not plugged in")
    except Exception as e:
        logger.warning("WOL failed: %s", e)


def _check_worker_health(log_failures: bool = True) -> bool:
    """Query GET /health with a short timeout. Returns True if worker is available.

    Tries each route (WORKER_URL, then WORKER_URL_FALLBACK if set); the first one that
    answers becomes the active route for dispatch. If no route answers, retries once after
    a short delay before returning False (and sending WOL), to avoid marking the worker
    unavailable on a transient network blip.

    log_failures=False logs failures at DEBUG (used by the periodic monitor, so a long
    outage doesn't write two warnings a minute).
    """
    global _last_worker_battery, _active_worker_url, _last_nas_route, _unavailable_reason
    log_fail = logger.warning if log_failures else logger.debug
    for attempt in range(2):
        errors = []
        for url in _candidate_urls():
            try:
                resp = httpx.get(f"{url}/health", timeout=2.0)
                resp.raise_for_status()
                data = resp.json()
                status_ok = data.get("status") == "ok"
                battery = data.get("battery_percent")
                nas_route = data.get("nas_route")
            except Exception as e:
                errors.append(e if len(_candidate_urls()) == 1 else f"{url}: {e!r}")
                continue
            _set_worker_power_state("on_battery" if data.get("battery_plugged") is False else "online")
            if url != _active_worker_url:
                logger.warning("Worker route switched: %s -> %s", _active_worker_url, url)
                _active_worker_url = url
                _notify_route_change("link")
            if nas_route and nas_route != _last_nas_route:
                if _last_nas_route is not None or nas_route != "primary":
                    logger.warning("Worker NAS route: %s -> %s", _last_nas_route or "unknown", nas_route)
                _last_nas_route = nas_route
                _notify_route_change("nas")
            gpu_bad = _track_gpu(data)
            if not status_ok:
                _unavailable_reason = f"status {data.get('status')!r}"
                return False
            _last_worker_battery = battery
            if gpu_bad:
                # Answers but can't run detection — no WOL, power state stays as reported.
                _unavailable_reason = f"GPU {data.get('gpu_status')}: {data.get('gpu_error')}"
                return False
            if battery is not None and battery < WORKER_MIN_BATTERY:
                logger.warning("Worker battery low (%s%%), skipping remote dispatch.", battery)
                _unavailable_reason = f"battery low ({battery}%)"
                return False
            _unavailable_reason = None
            return True
        err = errors[0] if len(errors) == 1 else errors
        if attempt == 0:
            log_fail("Worker health check failed: %r. Retrying...", err)
            time.sleep(1.0)
        else:
            log_fail("Worker health check failed: %r", err)
            _last_worker_battery = None
            _unavailable_reason = "offline"
            _set_worker_power_state("offline")
            try_wol_if_needed()
            return False
    return False


def _record_health(ok: bool) -> None:
    """Store a health result in the cache and log online/offline transitions."""
    global _last_health_time, _last_health_ok, _wol_attempts_since_online
    was_ok = _last_health_ok
    _last_health_ok = ok
    _last_health_time = time.monotonic()
    if ok:
        _wol_attempts_since_online = 0
    if was_ok and not ok:
        logger.warning("Worker became unavailable (%s).", _unavailable_reason or "unknown")
    elif not was_ok and ok:
        logger.info("Worker is online (%s).", _active_worker_url)


def worker_available(log_failures: bool = True) -> bool:
    """Cached health check. Re-checks at most every WORKER_HEALTH_CACHE_SECONDS."""
    now = time.monotonic()
    if now - _last_health_time < WORKER_HEALTH_CACHE_SECONDS:
        return _last_health_ok
    _record_health(_check_worker_health(log_failures))
    return _last_health_ok


def _wol_wait_remaining() -> float:
    """Seconds left in the post-WOL boot window (0 if not waking / not worth waiting)."""
    if WORKER_WOL_WAIT_SECONDS <= 0 or _last_wol_ts <= 0:
        return 0.0
    if _wol_attempts_since_online > WORKER_WOL_WAIT_MAX_ATTEMPTS:
        return 0.0
    return max(0.0, _last_wol_ts + WORKER_WOL_WAIT_SECONDS - time.monotonic())


async def wait_for_worker_wake(label: str = "") -> bool:
    """If a WOL packet was sent recently, wait (async) for the worker to come online.

    Returns True as soon as the worker answers /health, False if no wake is in progress
    or the boot window expires. Never raises — any error just means "don't wait".
    """
    try:
        remaining = _wol_wait_remaining()
        if remaining <= 0:
            return False
        prefix = f"[{label}] " if label else ""
        logger.info(
            "%sWorker wake-up in progress (WOL sent %.0fs ago), waiting up to %.0fs before local fallback.",
            prefix, time.monotonic() - _last_wol_ts, remaining,
        )
        t0 = time.monotonic()
        deadline = t0 + remaining
        while time.monotonic() < deadline:
            await asyncio.sleep(min(5.0, max(0.0, deadline - time.monotonic())))
            if _last_health_ok:  # another waiter / the monitor already saw it come up
                ok = True
            else:
                ok = await asyncio.get_running_loop().run_in_executor(None, _check_worker_health, False)
            if ok:
                _record_health(True)
                logger.info("%sWorker woke up after %.0fs.", prefix, time.monotonic() - t0)
                return True
        logger.warning("%sWorker did not wake within %.0fs.", prefix, remaining)
        return False
    except Exception as e:
        logger.warning("wait_for_worker_wake failed: %r", e)
        return False


async def worker_monitor_loop(stop_event: asyncio.Event) -> None:
    """Periodically re-check worker health so WOL is sent even when no videos arrive.

    Uses the normal health-check path (and therefore the existing WOL logic, master-on-AC
    check and 5-minute cooldown). Failures are logged at DEBUG; online/offline transitions
    are still logged. Runs forever; per-iteration errors are swallowed.
    """
    if not WORKER_ENABLED or WORKER_MONITOR_INTERVAL <= 0:
        return
    logger.info("Worker monitor started (interval %.0fs, routes: %s).",
                WORKER_MONITOR_INTERVAL, ", ".join(_candidate_urls()))
    while not stop_event.is_set():
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=WORKER_MONITOR_INTERVAL)
            break  # stop_event set
        except asyncio.TimeoutError:
            pass
        try:
            ok = await asyncio.get_running_loop().run_in_executor(None, _check_worker_health, False)
            _record_health(ok)
        except Exception as e:
            logger.warning("Worker monitor iteration failed: %r", e)


def invalidate_worker_health():
    """Reset health cache so the next call re-checks immediately."""
    global _last_health_time
    _last_health_time = 0.0


_WORKER_TAG_RE = re.compile(
    r"^(?P<head>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} - [A-Z]+ -)(?: (?P<bracket>\[[^\]]+\]))? (?P<tail>.*)$"
)


def _replay_worker_logs(logs):
    """Replay pre-formatted log lines from worker directly into master's log handlers.

    Inserts [W] after the [filename] bracket (or after the level if no bracket) to keep lines sortable by timestamp.
    Bypasses the master's formatter to preserve the worker's original timestamps and levels.
    """
    if not logs:
        return
    for line in logs:
        m = _WORKER_TAG_RE.match(line)
        if m:
            bracket = m.group('bracket')
            if bracket:
                prefixed = f"{m.group('head')} {bracket} [W] {m.group('tail')}\n"
            else:
                prefixed = f"{m.group('head')} [W] {m.group('tail')}\n"
        else:
            prefixed = f"[W] {line}\n"
        for handler in logger.handlers:
            try:
                if hasattr(handler, "stream"):
                    handler.stream.write(prefixed)
                    handler.stream.flush()
                else:
                    logger.info("[W] %s", line)
            except Exception:
                pass


def _keepalive_socket_options():
    """TCP keep-alive tuning for the dispatch connection. The socket sits idle while
    the worker processes (video/artifacts move over SMB, not this socket), so keep-alive
    probes keep the link warm — defeating NIC idle power-down — and surface a dropped
    peer quickly. The TCP_KEEP* constants vary by platform/Python, hence the hasattr guards."""
    opts = [(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)]
    if hasattr(socket, "TCP_KEEPIDLE"):
        opts.append((socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, WORKER_TCP_KEEPALIVE_IDLE))
    if hasattr(socket, "TCP_KEEPINTVL"):
        opts.append((socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, 5))
    if hasattr(socket, "TCP_KEEPCNT"):
        opts.append((socket.IPPROTO_TCP, socket.TCP_KEEPCNT, 3))
    return opts


def _new_worker_client():
    """AsyncClient with TCP keep-alive enabled. Falls back to a default client if the
    installed httpx predates `socket_options` support (added in httpx 0.26)."""
    try:
        transport = httpx.AsyncHTTPTransport(socket_options=_keepalive_socket_options())
        return httpx.AsyncClient(transport=transport)
    except TypeError:
        return httpx.AsyncClient()


async def detect_motion_remote_async(file_path, output_dir, fast_processing=False):
    """
    Async dispatch of detect_motion to the remote worker via HTTP.

    Sends master-perspective paths; worker handles translation, local copy,
    processing, and copying results back to CIFS mount.

    Transient transport errors (a link flap dropping the idle connection, connect
    failures) are retried up to WORKER_DISPATCH_ATTEMPTS times with a
    WORKER_DISPATCH_BACKOFF pause between tries — long enough for a flapped NIC link
    to re-establish. The connection uses TCP keep-alive to stay warm during the
    worker's idle processing window. A duplicate worker run is cheaper than the local
    fallback. HTTP status errors and read timeouts are not retried (real failures /
    genuinely-slow processing → fall back to local).

    Returns the same dict as detect_motion() with master-perspective paths.
    Raises on any failure (caller should catch and fall back to local).
    """
    payload = {
        "video_path": file_path,
        "output_dir": output_dir,
        "fast_processing": fast_processing,
    }
    file_basename = os.path.basename(file_path)
    # Retry only transport-level failures (link flap / connect drop). NOT ReadTimeout
    # (worker genuinely too slow) or HTTPStatusError (real processing error) — those
    # propagate so the caller falls back to local.
    retryable = (
        httpx.ConnectError,
        httpx.ConnectTimeout,
        httpx.ReadError,
        httpx.WriteError,
        httpx.RemoteProtocolError,
    )
    for attempt in range(WORKER_DISPATCH_ATTEMPTS):
        try:
            async with _new_worker_client() as client:
                resp = await client.post(
                    f"{get_worker_url()}/detect-motion",
                    json=payload,
                    timeout=httpx.Timeout(WORKER_TIMEOUT, connect=WORKER_CONNECT_TIMEOUT),
                )
            resp.raise_for_status()
            data = resp.json()
            _replay_worker_logs(data.get("logs"))
            return data["result"]
        except retryable as e:
            if attempt < WORKER_DISPATCH_ATTEMPTS - 1:
                logger.warning(
                    "[%s] Worker transport error on attempt %d/%d, retrying in %.0fs: %r",
                    file_basename, attempt + 1, WORKER_DISPATCH_ATTEMPTS,
                    WORKER_DISPATCH_BACKOFF, e,
                )
                await asyncio.sleep(WORKER_DISPATCH_BACKOFF)
                if WORKER_URL_FALLBACK:
                    # Re-pick the route: if the direct link is still down, the retry goes
                    # over the fallback route instead of hitting the dead one again.
                    try:
                        await asyncio.get_running_loop().run_in_executor(None, _check_worker_health, False)
                    except Exception:
                        pass
            else:
                logger.warning(
                    "[%s] Worker dispatch failed after %d attempts: %r",
                    file_basename, WORKER_DISPATCH_ATTEMPTS, e,
                )
                raise
