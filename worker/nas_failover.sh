#!/bin/bash
# nas-failover — keep the worker's NAS mount working when the direct ethernet link to
# the master drops, by switching the CIFS source of the systemd mount unit between the
# master's direct-ethernet IP (primary) and its Wi-Fi IP (fallback).
#
# The mount POINT never changes (/mnt/nas), so the worker code, REID_GALLERY_PATH,
# TESLA_SOC_FILE etc. keep working unchanged. The switch is done with a runtime drop-in
# under /run/systemd/system/<unit>.d/ — /run is wiped on reboot, so every boot starts
# from the stock (primary) mount config; this script can never leave a persistent change.
#
# Usage (as root):
#   nas-failover loop       # run forever, checking every CHECK_INTERVAL s (systemd service)
#   nas-failover check      # one check (+ switch if needed)
#   nas-failover status     # show current route / mount source / reachability
#   nas-failover fallback   # force switch to fallback (testing)
#   nas-failover primary    # force switch back to primary
#
# Config: /etc/default/nas-failover (shell vars, see worker/README.md).
#
# Wi-Fi on battery: TLP turns Wi-Fi off when the worker unplugs (DEVICES_TO_DISABLE_ON_BAT),
# which would make failover impossible exactly when it may be needed. So on battery this script
# turns Wi-Fi back on (rfkill) only while the direct link is down, waits for the fallback to
# answer, and turns it off again once the direct link is back and the NAS is on the primary
# route. If the fallback doesn't come up (router down too), Wi-Fi goes off again and the next
# attempt waits WIFI_RETRY_BACKOFF. On AC nothing changes (TLP turns Wi-Fi on).

set -u

CONF=${NAS_FAILOVER_CONF:-/etc/default/nas-failover}
# shellcheck disable=SC1090
[ -r "$CONF" ] && . "$CONF"

MOUNT_POINT=${MOUNT_POINT:-/mnt/nas}
MOUNT_UNIT=${MOUNT_UNIT:-mnt-nas.mount}
PRIMARY_WHAT=${PRIMARY_WHAT:-}        # e.g. //10.0.0.1/NAS   (must match the unit's What=)
FALLBACK_WHAT=${FALLBACK_WHAT:-}      # e.g. //192.168.1.10/NAS
CHECK_INTERVAL=${CHECK_INTERVAL:-20}
# On battery (TLP turns Wi-Fi off) the primary link is checked every CHECK_INTERVAL_ON_BATTERY;
# Wi-Fi is turned on only while it is down (see "Wi-Fi on battery" above).
CHECK_INTERVAL_ON_BATTERY=${CHECK_INTERVAL_ON_BATTERY:-120}
POWER_SUPPLY_DIR=${POWER_SUPPLY_DIR:-/sys/class/power_supply}   # overridable for testing only
FAILBACK_STABLE_CHECKS=${FAILBACK_STABLE_CHECKS:-3}   # primary must be up this many checks in a row
WORKER_HEALTH_URL=${WORKER_HEALTH_URL:-http://127.0.0.1:8741/health}
SMB_PORT=${SMB_PORT:-445}
WIFI_ON_BATTERY_FAILOVER=${WIFI_ON_BATTERY_FAILOVER:-1}  # 0 = never touch Wi-Fi (old behaviour)
WIFI_UP_TIMEOUT=${WIFI_UP_TIMEOUT:-90}         # s to wait for the fallback after unblocking Wi-Fi
WIFI_RETRY_BACKOFF=${WIFI_RETRY_BACKOFF:-600}  # s before the next try when the fallback stayed down
RFKILL_DIR=${RFKILL_DIR:-/sys/class/rfkill}    # overridable for testing only

RUN_DIR=${RUN_DIR:-/run}          # overridable for testing only
MOUNTS_FILE=${MOUNTS_FILE:-/proc/mounts}
DROPIN_DIR="${RUN_DIR}/systemd/system/${MOUNT_UNIT}.d"
DROPIN="${DROPIN_DIR}/50-nas-failover.conf"
OK_COUNTER="${RUN_DIR}/nas-failover.primary-ok"
WIFI_MARK="${RUN_DIR}/nas-failover.wifi-on"   # we turned Wi-Fi on while on battery
WIFI_NEXT_TRY=0

log() { echo "nas-failover: $*"; }

host_of() { local w=${1#//}; echo "${w%%/*}"; }

if [ -z "$PRIMARY_WHAT" ] || [ -z "$FALLBACK_WHAT" ]; then
    log "PRIMARY_WHAT and FALLBACK_WHAT must be set in $CONF"; exit 2
fi
PRIMARY_HOST=$(host_of "$PRIMARY_WHAT")
FALLBACK_HOST=$(host_of "$FALLBACK_WHAT")

reachable() {  # TCP connect to the SMB port; never touches the (possibly hung) mount
    timeout 3 bash -c ">/dev/tcp/$1/$SMB_PORT" 2>/dev/null
}

current_route() { [ -f "$DROPIN" ] && echo fallback || echo primary; }

on_ac() {  # true on mains power, or if no Mains supply is reported (e.g. a desktop)
    local d t o found=0
    for d in "$POWER_SUPPLY_DIR"/*; do
        read -r t < "$d/type" 2>/dev/null || continue
        [ "$t" = Mains ] || continue
        found=1
        read -r o < "$d/online" 2>/dev/null && [ "$o" = 1 ] && return 0
    done
    [ "$found" = 0 ]
}

wifi_blocked() {  # true if a wlan radio exists and is soft/hard blocked (sysfs read, no rfkill call)
    local d t sb hb
    for d in "$RFKILL_DIR"/rfkill*; do
        read -r t < "$d/type" 2>/dev/null || continue
        [ "$t" = wlan ] || continue
        sb=0; hb=0
        read -r sb < "$d/soft" 2>/dev/null; read -r hb < "$d/hard" 2>/dev/null
        if [ "$sb" = 1 ] || [ "$hb" = 1 ]; then return 0; fi
    done
    return 1
}

wifi_off_again() {  # undo wifi_on_for_failover (battery only; never while the NAS uses Wi-Fi)
    [ -f "$WIFI_MARK" ] || return 0
    [ "$(current_route)" = fallback ] && return 0
    rfkill block wifi && log "Wi-Fi off again (on battery)"
    rm -f "$WIFI_MARK"
}

wifi_on_for_failover() {  # battery + primary down + Wi-Fi off: unblock and wait for the fallback
    local waited=0
    [ "$(date +%s)" -lt "$WIFI_NEXT_TRY" ] && return 1
    log "on battery, primary $PRIMARY_HOST down: turning Wi-Fi on for failover"
    rfkill unblock wifi || { log "rfkill unblock failed"; return 1; }
    touch "$WIFI_MARK"
    while [ "$waited" -lt "$WIFI_UP_TIMEOUT" ]; do
        sleep 5; waited=$((waited + 5))
        if reachable "$PRIMARY_HOST"; then log "primary back while Wi-Fi was coming up"; wifi_off_again; return 1; fi
        if reachable "$FALLBACK_HOST"; then log "fallback $FALLBACK_HOST reachable over Wi-Fi after ${waited}s"; return 0; fi
    done
    log "fallback $FALLBACK_HOST not reachable within ${WIFI_UP_TIMEOUT}s; Wi-Fi off, retry in ${WIFI_RETRY_BACKOFF}s"
    wifi_off_again
    WIFI_NEXT_TRY=$(( $(date +%s) + WIFI_RETRY_BACKOFF ))
    return 1
}

battery_check() {  # one loop iteration on battery
    if [ "$(current_route)" = fallback ]; then
        check                                   # may fail back to primary
        [ "$(current_route)" = primary ] && wifi_off_again
        return 0
    fi
    if reachable "$PRIMARY_HOST"; then wifi_off_again; return 0; fi
    sleep 3
    if reachable "$PRIMARY_HOST"; then wifi_off_again; return 0; fi
    [ "$WIFI_ON_BATTERY_FAILOVER" = 1 ] || return 0
    if wifi_blocked; then
        wifi_on_for_failover || return 0
    fi
    check                                       # Wi-Fi is on: normal failover
}

BOTH_DOWN_LOGGED=0

# Read the mounted CIFS source from /proc/mounts (findmnt/stat could block on a dead mount).
mounted_source() { awk -v mp="$MOUNT_POINT" '$2==mp && $3=="cifs" {print $1}' "$MOUNTS_FILE" | tail -n1; }

worker_busy() {  # true if the worker reports active tasks; unknown/unreachable = idle
    local out
    out=$(curl -s --max-time 2 "$WORKER_HEALTH_URL" 2>/dev/null) || return 1
    case "$out" in
        *'"active_tasks":0'*) return 1 ;;
        *'"active_tasks":'*) return 0 ;;
    esac
    return 1
}

switch_to() {
    local target=$1 what
    if [ "$target" = fallback ]; then what=$FALLBACK_WHAT; else what=$PRIMARY_WHAT; fi
    log "switching $MOUNT_POINT -> $target ($what)"
    # 1. Point the unit at the new source first, so any automount re-trigger after the
    #    unmount below already uses it.
    if [ "$target" = fallback ]; then
        mkdir -p "$DROPIN_DIR"
        printf '# Written by nas-failover (runtime only; removed on reboot)\n[Mount]\nWhat=%s\n' \
            "$FALLBACK_WHAT" > "$DROPIN"
    else
        rm -f "$DROPIN"
    fi
    systemctl daemon-reload
    # 2. Lazily detach the current CIFS mount (only the cifs layer — never the autofs
    #    trigger underneath). Open files keep working on the old mount until closed.
    if [ -n "$(mounted_source)" ]; then
        timeout 15 umount -l -c "$MOUNT_POINT" || log "umount -l failed (rc=$?)"
    fi
    systemctl reset-failed "$MOUNT_UNIT" 2>/dev/null
    # 3. Remount now (the automount would also do it on next access).
    timeout 30 ls "$MOUNT_POINT" >/dev/null 2>&1 || timeout 30 systemctl start "$MOUNT_UNIT"
    log "now mounted from: $(mounted_source || true)"
    rm -f "$OK_COUNTER"
}

check() {
    local route; route=$(current_route)
    if [ "$route" = primary ]; then
        if reachable "$PRIMARY_HOST"; then BOTH_DOWN_LOGGED=0; return 0; fi
        sleep 3
        if reachable "$PRIMARY_HOST"; then BOTH_DOWN_LOGGED=0; return 0; fi   # transient blip
        if ! reachable "$FALLBACK_HOST"; then
            # Log once per outage (master off / blackout), not every CHECK_INTERVAL.
            [ "$BOTH_DOWN_LOGGED" = 1 ] || log "primary $PRIMARY_HOST and fallback $FALLBACK_HOST both unreachable; not switching"
            BOTH_DOWN_LOGGED=1
            return 0
        fi
        BOTH_DOWN_LOGGED=0
        log "primary $PRIMARY_HOST unreachable, fallback $FALLBACK_HOST reachable"
        switch_to fallback
    else
        local f=$OK_COUNTER n=0
        if ! reachable "$PRIMARY_HOST"; then rm -f "$f"; return 0; fi
        n=$(( $(cat "$f" 2>/dev/null || echo 0) + 1 )); echo "$n" > "$f"
        [ "$n" -lt "$FAILBACK_STABLE_CHECKS" ] && return 0
        if worker_busy; then log "primary back; waiting for worker to go idle before failback"; return 0; fi
        log "primary $PRIMARY_HOST reachable for $n checks"
        switch_to primary
    fi
}

case "${1:-check}" in
    loop)
        log "started: $MOUNT_POINT ($MOUNT_UNIT) primary=$PRIMARY_WHAT fallback=$FALLBACK_WHAT route=$(current_route)"
        while true; do
            if on_ac; then
                rm -f "$WIFI_MARK"; WIFI_NEXT_TRY=0   # TLP owns Wi-Fi on AC
                check
                sleep "$CHECK_INTERVAL"
            else
                battery_check
                # Poll faster while Wi-Fi is on for failover, so it goes off again sooner.
                if [ -f "$WIFI_MARK" ]; then sleep "$CHECK_INTERVAL"; else sleep "$CHECK_INTERVAL_ON_BATTERY"; fi
            fi
        done ;;
    check)    check ;;
    fallback) switch_to fallback ;;
    primary)  switch_to primary ;;
    status)
        echo "route:     $(current_route)"
        on_ac && echo "power:     AC" || echo "power:     battery (Wi-Fi on only while the direct link is down)"
        wifi_blocked && echo "wifi:      off" || echo "wifi:      on"
        [ -f "$WIFI_MARK" ] && echo "wifi-mark: turned on by nas-failover (battery failover)"
        echo "mounted:   $(mounted_source)"
        reachable "$PRIMARY_HOST"  && echo "primary:   $PRIMARY_HOST up"  || echo "primary:   $PRIMARY_HOST DOWN"
        reachable "$FALLBACK_HOST" && echo "fallback:  $FALLBACK_HOST up" || echo "fallback:  $FALLBACK_HOST DOWN" ;;
    *) echo "usage: $0 loop|check|status|fallback|primary"; exit 2 ;;
esac
