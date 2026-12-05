# Worker

Remote motion detection worker for Споглядайко.

Runs on a separate machine (e.g. a laptop with a GPU) and exposes an HTTP API that the master calls to offload `detect_motion`. The master falls back to local processing if the worker is unavailable.

---

## How It Works

1. Master sends a POST `/detect-motion` with the master-perspective paths to the video and output directory.
2. Worker translates the paths from master format (`C:\NAS\...`) to its own CIFS mount (`/mnt/nas/...`).
3. Worker copies the video to a local temp directory (avoids slow CIFS I/O during processing).
4. `detect_motion` runs locally on the worker hardware.
5. Output files are copied back to the CIFS mount.
6. Result paths are translated back to master-perspective and returned as JSON, along with captured log lines.
7. Master replays the log lines into its own log file, inserting `[W]` after the `[filename]` bracket.

The worker runs up to `WORKER_MAX_CONCURRENT` (default: 2) videos in parallel using a thread pool. The master dispatches asynchronously (no blocking executor), so it can saturate all worker slots.

---

## Setup

### 1. Clone the repository on the worker machine

The worker needs the same `analyze-video` directory since it imports `detect_motion` directly:

```bash
git clone https://github.com/alivespirit/analyze-video.git
cd analyze-video
python3 -m venv .venv && source .venv/bin/activate
pip install -r worker/requirements.txt
```

### 2. Mount the NAS

The worker must have the shared NAS accessible, e.g. via CIFS:

```bash
# /etc/fstab or systemd automount — mount at /mnt/nas
```

### 3. Create a `.env` in the worker's `analyze-video` directory

```env
MASTER_PATH_PREFIX=C:\NAS\
WORKER_PATH_PREFIX=/mnt/nas/

# Worker settings
WORKER_PORT=8741
WORKER_MAX_CONCURRENT=2

# Detection config (different from master)
OBJECT_DETECTION_MODEL_PATH=models/yolo12s.engine
CONF_THRESHOLD=0.35
TRACKER_CONFIG=tracker-yolo12s.yaml
IOU_THRESHOLD=0.5
TRACK_ROI_ENABLED=false
IMGSZ=640

# ReID config
REID_GALLERY_PATH=/mnt/nas/analyze-video/person_of_interest
REID_NEGATIVE_GALLERY_PATH=/mnt/nas/analyze-video/person_of_interest_negative
REID_MODEL_PATH=models/reid/intel/person-reidentification-retail-0286/FP16/person-reidentification-retail-0286.xml
REID_THRESHOLD=0.5

# Read Tesla SoC cache from NAS (written by master)
TESLA_SOC_FILE=/mnt/nas/analyze-video/temp/tesla_soc.txt
```

> **Tip:** Point `REID_GALLERY_PATH`, `REID_NEGATIVE_GALLERY_PATH`, and `TESLA_SOC_FILE` to the NAS paths so the worker always uses the same data as the master without duplication. For the ReID embedding cache, either set `REID_CACHE_DIR` to the master's `temp/` on CIFS to reuse prebuilt NPZ files, or leave it unset so the worker builds its own local cache (takes ~35 s on first run with a large gallery). After that, gallery changes are applied incrementally — only new/changed images are read and embedded, removed ones are dropped — so a change costs seconds even when the gallery is on the NAS.

### 4. Install the systemd service

```bash
sudo cp worker/worker.service /etc/systemd/system/analyze-video-worker.service
# Edit User= and WorkingDirectory= if they differ from the defaults in the file
sudo systemctl daemon-reload
sudo systemctl enable --now analyze-video-worker.service
```

The worker does **not** restart itself when its code changes (unlike the master) — after updating files run `sudo systemctl restart analyze-video-worker`.

### 5. Configure the master

Add to the master's `.env`:

```env
WORKER_ENABLED=true
WORKER_URL=http://10.0.0.2:8741
WORKER_TIMEOUT=120
WORKER_HEALTH_CACHE_SECONDS=30
WORKER_MIN_BATTERY=5       # skip worker if its battery is below this %

# Wake-on-LAN (optional) — wake worker when it's offline and master is plugged in
WORKER_WAKE_ON_LAN=true
WORKER_WAKE_ON_LAN_MAC=XX:XX:XX:XX:XX:XX
WORKER_WAKE_ON_LAN_IFACE_IP=YYY.YYY.YYY.YYY
# WORKER_WAKE_ON_LAN_MIN_MASTER_BATTERY=30   # also require master battery >= this %
# WORKER_MONITOR_INTERVAL=60                 # background health check / WOL period (s)
# WORKER_WOL_WAIT_SECONDS=120                # a video waits this long for a waking worker

# Second route to the worker (optional) — see "Dual-route failover" below
# WORKER_URL_FALLBACK=http://<worker-wifi-ip>:8741
```

---

## Starting Manually

Run from the `analyze-video` directory:

```bash
uvicorn worker.server:app --host 0.0.0.0 --port 8741 --timeout-keep-alive 120
```

`--timeout-keep-alive 120` raises the idle connection timeout from uvicorn's default of 5s, preventing TCP resets on long-running detection jobs.

---

## API

### `GET /health`

Returns worker status. Used by master for availability checks and by the Android dashboard for the Monitoring tab.

```json
{
  "status": "ok",
  "active_tasks": 1,
  "max_tasks": 2,
  "battery_percent": 87.0,
  "battery_plugged": false,
  "battery_time_left_s": 7200,
  "load_avg_1m": 1.2,
  "load_avg_5m": 0.8,
  "load_avg_15m": 0.5,
  "memory_percent": 45.0,
  "memory_used_mb": 3200,
  "memory_total_mb": 7892,
  "cpu_temp_c": 44.0,
  "nas_route": "primary",
  "nas_source": "//10.0.0.1/NAS",
  "gpu_status": "ok",
  "gpu_error": null,
  "gpu_checked_ts": 1796460000.0,
  "gpu_fail_since_ts": null,
  "gpu_reboot_at_ts": null,
  "gpu_reboot_blocked": null,
  "gpu_last_reboot_ts": null,
  "gpu_reboots_24h": 0,
  "gpu_pstate": "P8",
  "gpu_power_w": 1.04
}
```

- `gpu_status`: `ok` / `error` / `rebooting` / `unknown` (not probed yet) / `absent` (no `libcuda`) / `disabled` — see [GPU self-heal](#gpu-self-heal-cuda-error-804). `status` stays `"ok"` while the GPU is broken; the master reads `gpu_status` to stop dispatching.
- `gpu_pstate` / `gpu_power_w`: live performance state (P0 = full clocks … P8 = idle) and power draw from `nvidia-smi` (cached `WORKER_GPU_PERF_CACHE_SECONDS`, default 10 s); `null` when unavailable. Idle should settle at P8 / ~1 W within ~30 s of the last video (this GPU has no runtime D3, so it never powers off completely).
- `gpu_reboot_blocked`: why a broken GPU is *not* being fixed by a reboot: `disabled` / `cooldown` / `daily_limit` / `command_failed`.

- `nas_route`: `"primary"` or `"fallback"` — whether `nas-failover` has switched the NAS mount to the master's Wi-Fi IP (from its runtime drop-in, path overridable via `NAS_FAILOVER_DROPIN`).
- `nas_source`: CIFS source currently mounted at the NAS mount point (`null` when not mounted at the moment, e.g. automount idle). Read from `/proc/mounts`, never by touching the mount.

- Master skips the worker if `battery_percent` is below `WORKER_MIN_BATTERY`.
- `battery_plugged`: whether AC power is connected (null if no battery sensor).
- `battery_time_left_s`: estimated seconds remaining on battery (null if plugged in or unavailable).
- `load_avg_*`: from `os.getloadavg()` (Linux only, null on unsupported platforms).
- `cpu_temp_c`: Package id 0 from `psutil.sensors_temperatures()` coretemp (null if unavailable).

### `POST /detect-motion`

Request body:

```json
{
  "video_path": "C:\\NAS\\videos\\2025\\01\\01\\video.mp4",
  "output_dir": "C:\\NAS\\videos\\2025\\01\\01\\output",
  "fast_processing": false
}
```

Response:

```json
{
  "result": { ... },
  "logs": ["2025-01-01 12:00:00 - INFO - [video.mp4] ..."]
}
```

`result` has the same shape as `detect_motion()` return value, with all paths translated back to master-perspective (Windows format).

While the GPU is broken it answers **503** `{"detail": "gpu_unavailable: <error>"}` at once instead of running detection (the master doesn't retry a 503 and processes locally).

---

## Configuration Reference

| Variable | Default | Description |
|---|---|---|
| `MASTER_PATH_PREFIX` | `C:\NAS\` | NAS path prefix on the master (Windows) |
| `WORKER_PATH_PREFIX` | `/mnt/nas/` | NAS mount point on the worker |
| `WORKER_MAX_CONCURRENT` | `2` | Max simultaneous videos processed |
| `GALLERY_PRECHECK_INTERVAL` | `60` | Worker: periodic ReID gallery cache check (s); always runs once at startup, skipped while on battery. `0` = startup only (recommended — videos refresh the cache incrementally anyway) |
| `REID_CACHE_DIR` | `temp/` (relative to script) | Directory for ReID embedding cache; point to master's `temp/` on CIFS to reuse prebuilt cache |
| `WORKER_WAKE_ON_LAN` | `false` | Send WOL magic packet when worker health check fails and master is plugged in |
| `WORKER_WAKE_ON_LAN_MAC` | (empty) | Worker's ethernet MAC address for WOL |
| `WORKER_WAKE_ON_LAN_IFACE_IP` | `10.0.0.1` | Local IP of the network interface to send WOL packets from |
| `WORKER_WAKE_ON_LAN_BROADCAST_IP` | `10.0.0.255` | Broadcast address the WOL packet is sent to |
| `WORKER_WAKE_ON_LAN_MIN_MASTER_BATTERY` | `30` | Master: WOL is sent only when the master is on AC **and** its battery is at least this % (avoids waking a drained worker right after a blackout). `0` = AC only |
| `WORKER_ROUTE_ALERT_DELAY_SECONDS` | `120` | Master: a link/NAS route switch is announced in Telegram (with USERNAME mention) only if it still holds after this delay |
| `WORKER_URL_FALLBACK` | (empty) | Master: second route to the same worker (e.g. `http://<worker-wifi-ip>:8741`). Health checks try `WORKER_URL` first, then this; dispatch and the dashboard use whichever answered. Empty = single route |
| `WORKER_MONITOR_INTERVAL` | `60` | Master: background health check period (s) — sends WOL even when no videos arrive. `0` disables |
| `WORKER_WOL_WAIT_SECONDS` | `120` | Master: after a WOL packet, a new video waits up to this long for the worker to boot before processing locally. `0` = never wait |
| `WORKER_WOL_WAIT_MAX_ATTEMPTS` | `3` | Master: only wait during the first N WOL attempts of an outage (a worker that never wakes stops delaying videos) |
| `WORKER_GPU_CHECK_INTERVAL` | `300` | Worker: CUDA probe period (s); also probed on demand before a detection when the last result is older. `0` = GPU checks, gate and reboot all off |
| `WORKER_GPU_CONFIRM_SECONDS` | `30` | Worker: a failed probe is repeated after this delay; two failures in a row = confirmed |
| `WORKER_GPU_PROBE_TIMEOUT` | `30` | Worker: a probe still running after this counts as a failure |
| `WORKER_GPU_REBOOT` | `true` | Worker: reboot the machine on a confirmed GPU failure |
| `WORKER_GPU_REBOOT_DELAY_SECONDS` | `90` | Worker: `rebooting` is reported this long before the reboot (lets the master alert); the reboot also waits for running tasks |
| `WORKER_GPU_REBOOT_COOLDOWN_SECONDS` | `21600` | Worker: no second automatic reboot within 6 h — a GPU a reboot didn't fix needs a human |
| `WORKER_GPU_REBOOT_MAX_PER_DAY` | `2` | Worker: at most this many automatic reboots per rolling 24 h |
| `WORKER_GPU_REBOOT_COMMAND` | `sudo -n /usr/bin/systemctl reboot` | Worker: the reboot command (the service user needs passwordless sudo for it) |
| `WORKER_GPU_STATE_FILE` | `temp/gpu_reboot.json` | Worker: reboot history (survives restarts/reboots, so the limits hold) |

All `detect_motion` env vars work on the worker the same way as on the master (`CONF_THRESHOLD`, `IOU_THRESHOLD`, `IMGSZ`, `TRACKER_CONFIG`, `OBJECT_DETECTION_MODEL_PATH`, `REID_*`, etc).

WOL packets are sent via the configured interface (`WORKER_WAKE_ON_LAN_IFACE_IP`) with a 5-minute cooldown. The worker must have Wake-on-LAN enabled in BIOS and via `ethtool -s <iface> wol g`.

The master re-checks worker health every `WORKER_MONITOR_INTERVAL` seconds in the background, so after a blackout the worker is woken within ~1 minute of power returning (WOL is only sent while the master is on AC with ≥ `WORKER_WAKE_ON_LAN_MIN_MASTER_BATTERY`% battery, at most every 5 minutes) — not at the first video. A video that arrives while a wake is in progress waits up to `WORKER_WOL_WAIT_SECONDS` for the worker instead of falling back to local immediately.

---

## Dual-route failover (direct ethernet + Wi-Fi)

The master and worker are linked both directly (ethernet, `10.0.0.x`) and via the router (Wi-Fi). If the direct link drops:

- **Master → worker HTTP:** set `WORKER_URL_FALLBACK=http://<worker-wifi-ip>:8741` in the master `.env`. Health checks fall through to it and dispatch follows; traffic returns to `WORKER_URL` as soon as it answers again. (WOL still goes over the direct link only.)
- **Worker → NAS:** `nas_failover.sh` (run as the `nas-failover` service) watches the master's SMB port on both IPs and, when the primary is unreachable but the fallback is up, re-points `mnt-nas.mount` at the Wi-Fi IP via a runtime drop-in (`/run/systemd/system/mnt-nas.mount.d/50-nas-failover.conf`) and lazily remounts. The mount point stays `/mnt/nas`, so no worker config changes. It fails back after the primary is reachable for `FAILBACK_STABLE_CHECKS` consecutive checks **and** the worker is idle. `/run` is cleared on reboot, so a boot always starts from the stock unit.

Install (worker):

```bash
sudo install -m 755 worker/nas_failover.sh /usr/local/sbin/nas-failover
sudo tee /etc/default/nas-failover >/dev/null <<'CONF'
MOUNT_POINT=/mnt/nas
MOUNT_UNIT=mnt-nas.mount
PRIMARY_WHAT=//10.0.0.1/NAS          # must equal What= in mnt-nas.mount
FALLBACK_WHAT=//<master-wifi-ip>/NAS
CHECK_INTERVAL=20
FAILBACK_STABLE_CHECKS=3
CONF
sudo nas-failover status
# Test while both links are up (fallback works anyway):
sudo nas-failover fallback && findmnt /mnt/nas && ls /mnt/nas >/dev/null && echo OK
sudo nas-failover primary  && findmnt /mnt/nas
sudo cp worker/nas-failover.service /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now nas-failover.service
journalctl -u nas-failover -f
```

Both master IPs should be static (or DHCP-reserved on the router).

Power use is negligible: one TCP connect to the master's SMB port every `CHECK_INTERVAL` (20 s) on AC, and every `CHECK_INTERVAL_ON_BATTERY` (120 s) on battery. "Both unreachable" is logged once per outage.

**Wi-Fi on battery.** TLP turns Wi-Fi off when the worker unplugs (`DEVICES_TO_DISABLE_ON_BAT="bluetooth wifi"` in `/etc/tlp.conf`), which made failover impossible on battery. `nas-failover` now overrides that only when needed: on battery, if the direct link is down (checked twice, 3 s apart) and Wi-Fi is blocked, it runs `rfkill unblock wifi`, waits up to `WIFI_UP_TIMEOUT` (90 s) for the fallback to answer and fails over as usual. Once the direct link is back and the NAS has failed back to the primary route, it runs `rfkill block wifi` again (polling every `CHECK_INTERVAL` meanwhile, so Wi-Fi isn't on longer than needed). If the fallback never answers (router down too, or the master dead), Wi-Fi goes off again and the next try waits `WIFI_RETRY_BACKOFF` (600 s). It only ever turns off a Wi-Fi it turned on itself (marker `/run/nas-failover.wifi-on`), and never while the NAS uses the Wi-Fi route; on AC it leaves Wi-Fi to TLP. TLP config stays unchanged (TLP only acts on power-source changes and `tlp start`, so it doesn't fight this). `WIFI_ON_BATTERY_FAILOVER=0` in `/etc/default/nas-failover` restores the old behaviour. `nas-failover status` shows the Wi-Fi state. Update by reinstalling the script (`sudo install -m 755 worker/nas_failover.sh /usr/local/sbin/nas-failover && sudo systemctl restart nas-failover`).

---

## GPU self-heal (CUDA error 804)

When unattended-upgrades updates the NVIDIA driver, the new userspace `libcuda` no longer matches the kernel module that stays loaded until a reboot, and every CUDA init fails with **error 804** (`CUDA_ERROR_COMPAT_NOT_SUPPORTED_ON_DEVICE`, "forward compatibility was attempted on non supported HW"). TensorRT then segfaults the whole worker on the first video with motion. systemd restarts it and the next video crashes it again, while `/health` keeps answering, so the master used to pay 3 failed dispatch attempts per video before processing locally.

`worker/gpu_health.py`:

- **Probe** at startup, every `WORKER_GPU_CHECK_INTERVAL` (skipped on battery while healthy, so the dGPU isn't woken) and on demand before a detection when the last result is stale. The probe runs a tiny subprocess that calls `cuInit` + `cuDeviceGetCount` via ctypes (~0.2 s, no CUDA context, no VRAM). It runs in a subprocess because a broken driver can crash or poison the calling process, and a fresh process loads the libcuda currently on disk. On failure the error says whether the loaded kernel module and libcuda versions differ (`driver mismatch: kernel module 580.178.04, libcuda 580.196.07`).
- **Gate:** while broken, `/detect-motion` returns 503 at once (no segfault) and `/health` reports `gpu_status`. The master stops dispatching without sending WOL and processes locally.
- **Self-heal:** a confirmed failure (two probes `WORKER_GPU_CONFIRM_SECONDS` apart) switches to `rebooting`. After `WORKER_GPU_REBOOT_DELAY_SECONDS`, once no task is running, the worker runs `WORKER_GPU_REBOOT_COMMAND`. Each attempt is recorded in `WORKER_GPU_STATE_FILE` *before* it runs. The cooldown and daily cap stop a reboot loop when a reboot doesn't help (then `gpu_reboot_blocked` says why).
- **Master alerts** (Telegram, plain text + `USERNAME` mention): "🔄 Воркер: GPU не працює (…). Перезавантажую воркер, а поки обробляю відео сам." → "✅ Воркер: GPU знову працює після перезавантаження (не працювала 4 хвилини)."; if no reboot is possible: "⚠️ … — треба глянути вручну." An unconfirmed single failure isn't announced. The per-video log says `Worker unavailable (GPU error: …), processing locally.` The Android Monitoring tab shows a GPU row on the Worker card.

The reboot needs passwordless sudo for the service user (`ghost` on the production worker already has it). For a narrower rule: `echo 'ghost ALL=(root) NOPASSWD: /usr/bin/systemctl reboot' | sudo tee /etc/sudoers.d/worker-reboot`. Check with `sudo -n -l /usr/bin/systemctl reboot`. Without it, the GPU still gets gated and alerted, with `gpu_reboot_blocked: command_failed`.

---

## Files

| File | Description |
|---|---|
| `server.py` | FastAPI server — path translation, log capture, result copy |
| `client.py` | Master-side client — health check, async dispatch, log replay, local fallback |
| `gpu_health.py` | Worker CUDA probe, dispatch gate and self-healing reboot (see GPU self-heal) |
| `worker.service` | systemd service unit |
| `nas_failover.sh` / `nas-failover.service` | NAS mount failover between direct-ethernet and Wi-Fi master IPs |
| `requirements.txt` | Worker-only Python dependencies |
