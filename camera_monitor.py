"""Camera availability monitor (stdlib only — no extra dependencies).

Every CAMERA_CHECK_INTERVAL seconds the master probes the camera on its LAN address with a TCP
connect + TLS handshake (default ``CAMERA_PROBE=tls`` on port 443). The handshake matters: a hung
Reolink still answers TCP SYNs from its kernel while the web server (userspace) is dead. No login
is made — Reolink cameras have few session slots and lock out after failed logins.

When the camera fails, the router is probed too (TCP to the ROUTER_URL host). If the router does
not answer either, the problem is on the master's side (cable/LAN, router rebooting), so the
camera is not judged: status becomes ``unknown`` and the offline clock restarts.

The camera is declared ``offline`` after CAMERA_OFFLINE_AFTER_SECONDS of continuous failures and
``online`` again on the first successful probe. Each transition queues a Telegram alert; alerts
that cannot be sent (internet down) stay queued in the state file and are retried every cycle.

State (status, failure streak, recent outages, queued alerts) persists in CAMERA_STATE_FILE so a
restart neither re-alerts nor loses "offline since". The dashboard reads ``get_status()`` from the
same process (falls back to the state file).

CLI:
    python camera_monitor.py --check [host]   # one probe of the camera and the router

Config (env): CAMERA_HOST (empty = monitor disabled), CAMERA_PORT (443), CAMERA_PROBE (tls|tcp),
CAMERA_PROBE_TIMEOUT (5), CAMERA_CHECK_INTERVAL (60), CAMERA_OFFLINE_AFTER_SECONDS (300),
CAMERA_LAN_CHECK (host[:port] probed to rule out a master-side LAN fault; default: the ROUTER_URL
host; "off" disables), CAMERA_STATE_FILE (default temp/camera_status.json).
"""

import asyncio
import json
import logging
import os
import socket
import ssl
import threading
import time
import urllib.parse
import warnings
from datetime import datetime

logger = logging.getLogger(__name__)

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

CAMERA_HOST = os.getenv("CAMERA_HOST", "").strip()
CAMERA_PORT = int(os.getenv("CAMERA_PORT", "443"))
CAMERA_PROBE = os.getenv("CAMERA_PROBE", "tls").strip().lower()
CAMERA_PROBE_TIMEOUT = float(os.getenv("CAMERA_PROBE_TIMEOUT", "5"))
CAMERA_CHECK_INTERVAL = float(os.getenv("CAMERA_CHECK_INTERVAL", "60"))
CAMERA_OFFLINE_AFTER_SECONDS = float(os.getenv("CAMERA_OFFLINE_AFTER_SECONDS", "300"))
CAMERA_LAN_CHECK = os.getenv("CAMERA_LAN_CHECK", "").strip()
CAMERA_STATE_FILE = os.getenv("CAMERA_STATE_FILE", "") or os.path.join(_SCRIPT_DIR, "temp", "camera_status.json")

OUTAGE_KEEP_SECONDS = 48 * 3600   # outage history kept in the state file
ALERT_MAX_AGE_SECONDS = 24 * 3600  # undeliverable alerts older than this are dropped

_lock = threading.RLock()
_state = None          # persisted part, see _default_state()
_live = {}             # in-memory only: last_check_ts, latency_ms, lan_ok, detail
_running = False


def enabled() -> bool:
    return bool(CAMERA_HOST) and CAMERA_CHECK_INTERVAL > 0


def _default_state() -> dict:
    return {
        "status": "unknown",     # online | offline | unknown
        "since_ts": None,        # when the current status began
        "fail_since_ts": None,   # first failed probe of the current streak (None = last probe ok)
        "last_ok_ts": None,
        "outages": [],           # [{"start": ts, "end": ts|None}], every failure streak (incl. short blips)
        "pending_alerts": [],    # [{"text": str, "ts": ts, "attempts": n}]
    }


# --- Probing -----------------------------------------------------------------------------------
def _tls_context() -> ssl.SSLContext:
    # Self-signed, possibly old/weak cert on the camera: we only care that the handshake completes.
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            ctx.minimum_version = ssl.TLSVersion.TLSv1
        ctx.set_ciphers("DEFAULT:@SECLEVEL=0")
    except Exception:
        pass
    return ctx


def probe(host: str, port: int, tls: bool, timeout: float):
    """One probe. Returns (ok, latency_ms, detail). Never raises."""
    t0 = time.monotonic()
    stage = "tcp"
    try:
        with socket.create_connection((host, port), timeout=timeout) as sock:
            if tls:
                stage = "tls"
                sock.settimeout(timeout)
                with _tls_context().wrap_socket(sock, server_hostname=host):  # Python sends no SNI for IPs
                    pass
        return True, round((time.monotonic() - t0) * 1000), None
    except Exception as e:
        return False, None, f"{stage}: {e.__class__.__name__}: {e}"[:200]


def _lan_target():
    """(host, port) probed to rule out a master-side fault, or None."""
    spec = CAMERA_LAN_CHECK
    if spec.lower() in ("off", "none", "0", "false"):
        return None
    if not spec:
        url = urllib.parse.urlparse(os.getenv("ROUTER_URL", "http://192.168.1.1"))
        if not url.hostname:
            return None
        return url.hostname, url.port or (443 if url.scheme == "https" else 80)
    host, _, port = spec.partition(":")
    return host, int(port) if port else 80


def _probe_cycle():
    """Blocking: probe the camera, and the router only when the camera fails."""
    ok, latency, detail = probe(CAMERA_HOST, CAMERA_PORT, CAMERA_PROBE == "tls", CAMERA_PROBE_TIMEOUT)
    lan_ok = None
    if not ok:
        target = _lan_target()
        if target:
            lan_ok, _, _ = probe(target[0], target[1], False, CAMERA_PROBE_TIMEOUT)
    return ok, latency, detail, lan_ok


# --- State -------------------------------------------------------------------------------------
def _load_state() -> dict:
    state = _default_state()
    try:
        with open(CAMERA_STATE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            for k in state:
                if k in data:
                    state[k] = data[k]
    except FileNotFoundError:
        pass
    except Exception as e:
        logger.warning(f"Camera state unreadable ({e!r}); starting fresh.")
    return state


def _save_state() -> None:
    try:
        os.makedirs(os.path.dirname(CAMERA_STATE_FILE), exist_ok=True)
        tmp = CAMERA_STATE_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(_state, f, ensure_ascii=False)
        os.replace(tmp, CAMERA_STATE_FILE)
    except Exception as e:
        logger.warning(f"Failed to save camera state: {e!r}")


def _fmt_hhmm(ts: float) -> str:
    return datetime.fromtimestamp(ts).strftime("%H:%M")


def _fmt_duration_uk(seconds: float) -> str:
    minutes = max(1, int(round(seconds / 60)))
    days, rem = divmod(minutes, 1440)
    hours, mins = divmod(rem, 60)
    parts = []
    if days:
        parts.append(f"{days} д")
    if hours:
        parts.append(f"{hours} год")
    if mins and not days:
        parts.append(f"{mins} хв")
    return " ".join(parts) or "1 хв"


def _queue_alert(text: str, now: float) -> None:
    _state["pending_alerts"].append({"text": text, "ts": now, "attempts": 0})


def _apply_result(ok: bool, latency, detail, lan_ok, now: float) -> None:
    """Advance the state machine with one probe result (called under _lock)."""
    s = _state
    _live.update({"last_check_ts": now, "latency_ms": latency, "detail": detail, "lan_ok": lan_ok})
    dirty = False
    if ok:
        s["last_ok_ts"] = now
        if s["fail_since_ts"] is not None:
            # Close the outage segment of this failure streak.
            for o in reversed(s["outages"]):
                if o.get("end") is None:
                    o["end"] = now
                    break
            if s["status"] == "offline":
                down = now - s["fail_since_ts"]
                _queue_alert(f"✅ Камера ожила! (валялась {_fmt_duration_uk(down)})", now)
                logger.info(f"Camera {CAMERA_HOST} is back online after {down / 60:.0f} min.")
            else:
                logger.info(f"Camera {CAMERA_HOST} answered again after "
                            f"{(now - s['fail_since_ts']) / 60:.1f} min of failed probes (no alert).")
            s["fail_since_ts"] = None
            dirty = True
        if s["status"] != "online":
            if s["status"] == "unknown":
                logger.info(f"Camera {CAMERA_HOST} is online ({latency} ms).")
            s["status"] = "online"
            s["since_ts"] = now
            dirty = True
    elif lan_ok is False and s["status"] != "offline":
        # The router doesn't answer either: master-side fault, can't judge the camera.
        if s["fail_since_ts"] is not None:
            for o in reversed(s["outages"]):
                if o.get("end") is None:
                    s["outages"].remove(o)  # not a camera outage after all (unknown)
                    break
            s["fail_since_ts"] = None
            dirty = True
        if s["status"] != "unknown":
            logger.warning(f"Camera {CAMERA_HOST} and the router are both unreachable — LAN problem on the master side?")
            s["status"] = "unknown"
            s["since_ts"] = now
            dirty = True
    else:
        if s["fail_since_ts"] is None:
            s["fail_since_ts"] = now
            s["outages"].append({"start": now, "end": None})
            logger.info(f"Camera {CAMERA_HOST} probe failed ({detail}).")
            dirty = True
        if s["status"] != "offline" and now - s["fail_since_ts"] >= CAMERA_OFFLINE_AFTER_SECONDS:
            s["status"] = "offline"
            s["since_ts"] = s["fail_since_ts"]
            _queue_alert(f"⚠️ Камера відпала о {_fmt_hhmm(s['fail_since_ts'])} :(", now)
            logger.warning(f"Camera {CAMERA_HOST} is OFFLINE (failing since "
                           f"{_fmt_hhmm(s['fail_since_ts'])}: {detail}).")
            dirty = True
    cutoff = now - OUTAGE_KEEP_SECONDS
    kept = [o for o in s["outages"] if o.get("end") is None or o["end"] >= cutoff]
    if len(kept) != len(s["outages"]):
        s["outages"] = kept
        dirty = True
    if dirty:
        _save_state()


async def _flush_alerts(send_text) -> None:
    """Send queued alerts oldest-first; stop at the first failure (still offline)."""
    while True:
        with _lock:
            pending = _state["pending_alerts"]
            if not pending:
                return
            alert = pending[0]
            if time.time() - alert.get("ts", 0) > ALERT_MAX_AGE_SECONDS:
                logger.warning(f"Dropping undelivered camera alert: {alert.get('text')!r}")
                pending.pop(0)
                _save_state()
                continue
        text = alert["text"] + (" ⏳" if alert.get("attempts") else "")  # ⏳ = late delivery
        try:
            await asyncio.wait_for(send_text(text), timeout=30)
        except Exception as e:
            with _lock:
                alert["attempts"] = alert.get("attempts", 0) + 1
                _save_state()
            if alert["attempts"] == 1:
                logger.warning(f"Camera alert not sent, will retry: {e!r}")
            return
        with _lock:
            if _state["pending_alerts"] and _state["pending_alerts"][0] is alert:
                _state["pending_alerts"].pop(0)
            _save_state()
        logger.info(f"Sent camera alert: {text}")


async def camera_monitor_loop(stop_event: asyncio.Event, send_text) -> None:
    """Periodic camera probe + Telegram alerts via ``send_text(text)`` (async). Never raises."""
    global _state, _running
    if not enabled():
        return
    with _lock:
        _state = _load_state()
    _running = True
    logger.info(f"Camera monitor: {CAMERA_PROBE}:{CAMERA_HOST}:{CAMERA_PORT} every {CAMERA_CHECK_INTERVAL:.0f}s, "
                f"offline after {CAMERA_OFFLINE_AFTER_SECONDS:.0f}s (status at start: {_state['status']}).")
    try:
        while not stop_event.is_set():
            try:
                ok, latency, detail, lan_ok = await asyncio.to_thread(_probe_cycle)
                with _lock:
                    _apply_result(ok, latency, detail, lan_ok, time.time())
                await _flush_alerts(send_text)
            except Exception as e:
                logger.warning(f"Camera monitor cycle failed: {e!r}")
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=CAMERA_CHECK_INTERVAL)
            except asyncio.TimeoutError:
                pass
    finally:
        _running = False


def get_status():
    """Snapshot for the dashboard API; None when the monitor is disabled. Never raises."""
    if not enabled():
        return None
    try:
        with _lock:
            state = _state if _state is not None else _load_state()
            live = dict(_live)
            now = time.time()
            cutoff = now - 86400
            outages = [{"start": max(o["start"], cutoff), "end": o.get("end")}
                       for o in state.get("outages", [])
                       if o.get("end") is None or o["end"] >= cutoff]
            return {
                "status": state.get("status", "unknown"),
                "since_ts": state.get("since_ts"),
                "failing_since_ts": state.get("fail_since_ts"),
                "last_ok_ts": state.get("last_ok_ts"),
                "last_check_ts": live.get("last_check_ts"),
                "latency_ms": live.get("latency_ms"),
                "lan_ok": live.get("lan_ok"),
                "detail": live.get("detail"),
                "host": CAMERA_HOST,
                "probe": f"{CAMERA_PROBE}:{CAMERA_PORT}",
                "check_interval_s": CAMERA_CHECK_INTERVAL,
                "offline_after_s": CAMERA_OFFLINE_AFTER_SECONDS,
                "monitor_running": _running,
                "outages_24h": outages,
            }
    except Exception as e:
        logger.warning(f"Camera status snapshot failed: {e!r}")
        return None


if __name__ == "__main__":
    import argparse
    import sys

    try:
        from dotenv import load_dotenv
        load_dotenv(os.path.join(_SCRIPT_DIR, ".env"))
    except Exception:
        pass
    parser = argparse.ArgumentParser(description="Probe camera availability once.")
    parser.add_argument("--check", action="store_true", help="probe the camera and the router once")
    parser.add_argument("host", nargs="?", help="camera host (default: CAMERA_HOST)")
    args = parser.parse_args()
    host = args.host or os.getenv("CAMERA_HOST", "").strip()
    if not host:
        sys.exit("No camera host: pass it or set CAMERA_HOST.")
    port = int(os.getenv("CAMERA_PORT", "443"))
    timeout = float(os.getenv("CAMERA_PROBE_TIMEOUT", "5"))
    for tls in (False, True):
        ok, ms, detail = probe(host, port, tls, timeout)
        print(f"camera {'tls' if tls else 'tcp'}:{host}:{port}: {'OK ' + str(ms) + ' ms' if ok else 'FAIL ' + str(detail)}")
    CAMERA_LAN_CHECK = os.getenv("CAMERA_LAN_CHECK", "").strip()
    target = _lan_target()
    if target:
        ok, ms, detail = probe(target[0], target[1], False, timeout)
        print(f"router tcp:{target[0]}:{target[1]}: {'OK ' + str(ms) + ' ms' if ok else 'FAIL ' + str(detail)}")
