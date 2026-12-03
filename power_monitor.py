"""Mains power monitor (stdlib + psutil only).

Master and worker are laptops on the same power grid, so the master switching to battery means a
blackout. Every POWER_CHECK_INTERVAL seconds the master reads its own ``psutil.sensors_battery()``
(a cheap OS call) and samples the worker state that ``worker.client`` already caches from its
periodic /health check — no extra network traffic.

Alerts (Telegram, via ``send_text``; main.py appends the USERNAME mention):
  - "Світло усьо о 14:05 😢" once the master has been on battery for POWER_OUTAGE_CONFIRM_SECONDS
    (time = the moment it switched to battery; short flickers send nothing);
  - "Світло знову тут! 🎉\\nНе було 2 години 5 хвилин." when it is plugged in again.
Undeliverable alerts (the router is likely down too) stay queued in the state file and are retried
every cycle, like the camera monitor's.

History for the dashboard strips: per node ("master", "worker") a list of non-online segments
``{"start", "end"|None, "kind": "battery"|"off"|"unknown"}`` over the last 48 h.
  - master "off": the master itself was down — from its last heartbeat to the next boot
    (``psutil.boot_time()`` after the last heartbeat = it lost power / was shut down), or a gap in
    this loop while running (sleep/hibernate on low battery).
  - worker "off": the worker's /health did not answer; "unknown": the master was off itself.
The heartbeat (``last_seen_ts``) is persisted every cycle on battery and every
POWER_HEARTBEAT_SECONDS on AC, so a power loss is dated to within one interval.

Config (env): POWER_MONITOR_ENABLED (true), POWER_CHECK_INTERVAL (60), POWER_OUTAGE_CONFIRM_SECONDS
(120), POWER_HEARTBEAT_SECONDS (300, on AC), POWER_WORKER_STALE_SECONDS (300, older worker samples
are ignored), POWER_STATE_FILE (default temp/power_status.json).
"""

import asyncio
import json
import logging
import os
import threading
import time
from datetime import datetime

import psutil

logger = logging.getLogger(__name__)

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

POWER_MONITOR_ENABLED = os.getenv("POWER_MONITOR_ENABLED", "true").strip().lower() in ("true", "1", "yes")
POWER_CHECK_INTERVAL = float(os.getenv("POWER_CHECK_INTERVAL", "60"))
POWER_OUTAGE_CONFIRM_SECONDS = float(os.getenv("POWER_OUTAGE_CONFIRM_SECONDS", "120"))
POWER_HEARTBEAT_SECONDS = float(os.getenv("POWER_HEARTBEAT_SECONDS", "300"))
POWER_WORKER_STALE_SECONDS = float(os.getenv("POWER_WORKER_STALE_SECONDS", "300"))
POWER_STATE_FILE = os.getenv("POWER_STATE_FILE", "") or os.path.join(_SCRIPT_DIR, "temp", "power_status.json")

SEGMENT_KEEP_SECONDS = 48 * 3600
ALERT_MAX_AGE_SECONDS = 24 * 3600
# A loop iteration this late means the process was frozen (sleep/hibernate), not just busy.
_SUSPEND_GAP_SECONDS = max(300.0, 5 * POWER_CHECK_INTERVAL)

# node status -> segment kind drawn on the strip (online draws nothing)
_KIND = {"on_battery": "battery", "offline": "off", "off": "off", "unknown": "unknown"}

_lock = threading.RLock()
_state = None
_running = False
_unsupported = False   # no battery sensor on this machine (desktop) -> monitor off


def enabled() -> bool:
    return POWER_MONITOR_ENABLED and POWER_CHECK_INTERVAL > 0 and not _unsupported


def _new_node() -> dict:
    return {"status": "unknown", "since_ts": None, "segments": []}


def _default_state() -> dict:
    return {
        "master": _new_node(),     # online | on_battery | off (historical) | unknown
        "worker": _new_node(),     # online | on_battery | offline | unknown
        "outage": None,            # {"start_ts": ts, "alerted": bool} while the grid is down
        "last_seen_ts": None,      # heartbeat: the master was up at this time
        "pending_alerts": [],      # [{"text": str, "ts": ts, "attempts": n}]
    }


# --- State -------------------------------------------------------------------------------------
def _load_state() -> dict:
    state = _default_state()
    try:
        with open(POWER_STATE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            for k in state:
                if k in data:
                    state[k] = data[k]
    except FileNotFoundError:
        pass
    except Exception as e:
        logger.warning(f"Power state unreadable ({e!r}); starting fresh.")
    for k in ("master", "worker"):
        if not isinstance(state.get(k), dict):
            state[k] = _new_node()
        state[k].setdefault("segments", [])
        state[k].setdefault("status", "unknown")
        state[k].setdefault("since_ts", None)
    return state


def _save_state() -> None:
    try:
        os.makedirs(os.path.dirname(POWER_STATE_FILE), exist_ok=True)
        tmp = POWER_STATE_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(_state, f, ensure_ascii=False)
        os.replace(tmp, POWER_STATE_FILE)
    except Exception as e:
        logger.warning(f"Failed to save power state: {e!r}")


def _set_node(node: dict, status: str, ts: float) -> bool:
    """Move a node to `status` at `ts`: close the open segment, open one for the new status."""
    if node.get("status") == status:
        return False
    for seg in reversed(node["segments"]):
        if seg.get("end") is None:
            if ts - seg["start"] < 1:
                node["segments"].remove(seg)   # zero-length: would draw as a phantom blip
            else:
                seg["end"] = ts
            break
    kind = _KIND.get(status)
    if kind:
        node["segments"].append({"start": ts, "end": None, "kind": kind})
    node["status"] = status
    node["since_ts"] = ts
    return True


def _prune(node: dict, now: float) -> bool:
    cutoff = now - SEGMENT_KEEP_SECONDS
    kept = [s for s in node["segments"] if s.get("end") is None or s["end"] >= cutoff]
    if len(kept) != len(node["segments"]):
        node["segments"] = kept
        return True
    return False


# --- Alert texts -------------------------------------------------------------------------------
def _plural_uk(n: int, one: str, few: str, many: str) -> str:
    if n % 10 == 1 and n % 100 != 11:
        return one
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return few
    return many


def _fmt_duration_uk(seconds: float) -> str:
    """"2 години 5 хвилин", "45 хвилин", "26 годин" (accusative: «не було …»)."""
    minutes = max(1, int(round(seconds / 60)))
    hours, mins = divmod(minutes, 60)
    parts = []
    if hours:
        parts.append(f"{hours} {_plural_uk(hours, 'годину', 'години', 'годин')}")
    if mins:
        parts.append(f"{mins} {_plural_uk(mins, 'хвилину', 'хвилини', 'хвилин')}")
    return " ".join(parts)


def _down_text(start_ts: float) -> str:
    return f"Світло усьо о {datetime.fromtimestamp(start_ts).strftime('%H:%M')} 😢"


def _back_text(duration_s: float) -> str:
    return f"Світло знову тут! 🎉\nНе було {_fmt_duration_uk(duration_s)}."


def _queue_alert(text: str, now: float) -> None:
    _state["pending_alerts"].append({"text": text, "ts": now, "attempts": 0})


# --- State machine -----------------------------------------------------------------------------
def _end_outage(back_ts: float, now: float) -> None:
    o = _state["outage"]
    _state["outage"] = None
    duration = max(0.0, back_ts - o["start_ts"])
    if o.get("alerted"):
        _queue_alert(_back_text(duration), now)
        logger.info(f"Power is back after {duration / 60:.0f} min.")
    elif duration >= POWER_OUTAGE_CONFIRM_SECONDS:
        # Long outage that was never announced (e.g. the app wasn't running when it started).
        _queue_alert(_down_text(o["start_ts"]), now)
        _queue_alert(_back_text(duration), now)
        logger.info(f"Power is back after {duration / 60:.0f} min (outage not announced earlier).")
    else:
        logger.info(f"Short power flicker ({duration:.0f}s on battery), no alert.")


def _apply_master(plugged: bool, ts: float, now: float) -> bool:
    """One master reading valid from `ts` (the transition time: boot time after a power-off)."""
    s = _state
    dirty = False
    if plugged:
        dirty |= _set_node(s["master"], "online", ts)
        if s["outage"] is not None:
            _end_outage(ts, now)
            dirty = True
    else:
        dirty |= _set_node(s["master"], "on_battery", ts)
        if s["outage"] is None:
            s["outage"] = {"start_ts": ts, "alerted": False}
            logger.warning("Master is on battery — power outage?")
            dirty = True
        o = s["outage"]
        if not o.get("alerted") and now - o["start_ts"] >= POWER_OUTAGE_CONFIRM_SECONDS:
            o["alerted"] = True
            _queue_alert(_down_text(o["start_ts"]), now)
            logger.warning(f"Power outage since {datetime.fromtimestamp(o['start_ts']).strftime('%H:%M')} (master on battery).")
            dirty = True
    return dirty


def _master_was_off(off_ts: float) -> None:
    """The master itself was down from `off_ts` (until the next reading)."""
    _set_node(_state["master"], "off", off_ts)
    _set_node(_state["worker"], "unknown", off_ts)


def _sample_worker():
    """(status, ts) from worker.client's cached health, or None when not tracked / stale."""
    try:
        from worker.client import WORKER_ENABLED, get_worker_power_state
    except Exception:
        return None
    if not WORKER_ENABLED:
        return None
    status, ts = get_worker_power_state()
    if status is None or not ts or time.time() - ts > POWER_WORKER_STALE_SECONDS:
        return None
    return status, ts


def _cycle(plugged, worker, now: float, gap_from=None) -> None:
    """Advance the state with one reading (under _lock). `gap_from`: master down since then."""
    s = _state
    dirty = False
    if gap_from is not None:
        _master_was_off(gap_from)
        dirty = True
    if plugged is not None:
        dirty |= _apply_master(plugged, now, now)
    if worker is not None:
        status, ts = worker
        if ts >= (s["worker"].get("since_ts") or 0):  # never rewrite history with an older sample
            dirty |= _set_node(s["worker"], status, ts)
    dirty |= _prune(s["master"], now) | _prune(s["worker"], now)
    on_battery = s["master"]["status"] == "on_battery"
    last = s.get("last_seen_ts") or 0
    s["last_seen_ts"] = now
    if dirty or on_battery or now - last >= POWER_HEARTBEAT_SECONDS:
        _save_state()


def _startup(plugged, now: float) -> None:
    """Account for the time the app was not running (under _lock)."""
    s = _state
    last = s.get("last_seen_ts")
    try:
        boot = psutil.boot_time()
    except Exception:
        boot = None
    if last and boot and boot > last:
        # The machine booted after our last heartbeat: it was off (power loss or shutdown).
        logger.info(f"Master was off from ~{datetime.fromtimestamp(last).strftime('%d.%m %H:%M')} "
                    f"to {datetime.fromtimestamp(boot).strftime('%d.%m %H:%M')} (boot).")
        _master_was_off(last)
        if plugged is not None:
            _apply_master(plugged, boot, now)   # power returned ~ when it booted
    _cycle(plugged, None, now)


async def _flush_alerts(send_text) -> None:
    """Send queued alerts oldest-first; stop at the first failure (still offline)."""
    while True:
        with _lock:
            pending = _state["pending_alerts"]
            if not pending:
                return
            alert = pending[0]
            if time.time() - alert.get("ts", 0) > ALERT_MAX_AGE_SECONDS:
                logger.warning(f"Dropping undelivered power alert: {alert.get('text')!r}")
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
                logger.warning(f"Power alert not sent, will retry: {e!r}")
            return
        with _lock:
            if _state["pending_alerts"] and _state["pending_alerts"][0] is alert:
                _state["pending_alerts"].pop(0)
            _save_state()
        logger.info(f"Sent power alert: {text!r}")


def _read_plugged():
    b = psutil.sensors_battery()
    return None if b is None or b.power_plugged is None else bool(b.power_plugged)


async def power_monitor_loop(stop_event: asyncio.Event, send_text) -> None:
    """Periodic power check + Telegram alerts via ``send_text(text)`` (async). Never raises."""
    global _state, _running, _unsupported
    if not enabled():
        return
    try:
        plugged = await asyncio.to_thread(_read_plugged)
    except Exception as e:
        plugged = None
        logger.warning(f"Power monitor: battery read failed: {e!r}")
    if plugged is None:
        _unsupported = True
        logger.info("Power monitor: no battery sensor on this machine; disabled.")
        return
    _running = True
    try:
        with _lock:
            _state = _load_state()
            _startup(plugged, time.time())
        logger.info(f"Power monitor: every {POWER_CHECK_INTERVAL:.0f}s, outage alert after "
                    f"{POWER_OUTAGE_CONFIRM_SECONDS:.0f}s on battery (master: {_state['master']['status']}).")
        prev = time.time()
        while not stop_event.is_set():
            try:
                await _flush_alerts(send_text)
            except Exception as e:
                logger.warning(f"Power alert flush failed: {e!r}")
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=POWER_CHECK_INTERVAL)
                break
            except asyncio.TimeoutError:
                pass
            try:
                plugged = await asyncio.to_thread(_read_plugged)
                now = time.time()
                gap_from = prev if now - prev > _SUSPEND_GAP_SECONDS else None
                if gap_from is not None:
                    logger.info(f"Power monitor: no cycle for {(now - prev) / 60:.0f} min — master was asleep/off.")
                prev = now
                with _lock:
                    _cycle(plugged, _sample_worker(), now, gap_from)
            except Exception as e:
                logger.warning(f"Power monitor cycle failed: {e!r}")
    except Exception as e:
        logger.warning(f"Power monitor stopped: {e!r}")
    finally:
        _running = False


def _node_snapshot(node: dict, now: float) -> dict:
    cutoff = now - 86400
    return {
        "status": node.get("status", "unknown"),
        "since_ts": node.get("since_ts"),
        "segments_24h": [{"start": max(s["start"], cutoff), "end": s.get("end"), "kind": s.get("kind")}
                         for s in node.get("segments", [])
                         if s.get("end") is None or s["end"] >= cutoff],
    }


def get_status():
    """Snapshot for the dashboard API; None when the monitor is disabled. Never raises."""
    if not enabled():
        return None
    try:
        with _lock:
            state = _state if _state is not None else _load_state()
            now = time.time()
            master = state["master"].get("status")
            outage = state.get("outage")
            worker = None
            try:
                from worker.client import WORKER_ENABLED
                if WORKER_ENABLED:
                    worker = _node_snapshot(state["worker"], now)
            except Exception:
                pass
            return {
                "grid": "off" if master == "on_battery" else "on" if master == "online" else "unknown",
                "outage_since_ts": outage.get("start_ts") if outage else None,
                "master": _node_snapshot(state["master"], now),
                "worker": worker,
                "check_interval_s": POWER_CHECK_INTERVAL,
                "monitor_running": _running,
            }
    except Exception as e:
        logger.warning(f"Power status snapshot failed: {e!r}")
        return None
