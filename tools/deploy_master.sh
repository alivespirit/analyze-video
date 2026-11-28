#!/bin/bash
# Deploy files from this clone (on the worker) to the master's workdir over the NAS.
#
#   bash tools/deploy_master.sh person_id.py worker/client.py main.py ...
#
# Safe against the master's file-watch auto-restart:
#   1. compile-checks every .py file locally
#   2. backs up the master's current copies (+ .env) to ~/deploy_backups/<ts>/
#   3. stages each file as <file>.new (no .py suffix -> no restart), verifies byte-for-byte
#   4. renames them into place with main.py LAST (new modules work with the old main.py)
#   5. verifies again, then rewrites main.py in place (same bytes) to trigger ONE restart
#      (NO_RESTART=1 skips it)
# Any failure aborts before the swap and removes the staged .new files.
set -euo pipefail

M=${MASTER_DIR:-/mnt/nas/analyze-video}
cd "$(dirname "$0")/.."

[ $# -gt 0 ] || { echo "usage: $0 <file>..."; exit 2; }

ordered=()
for f in "$@"; do [ "$f" = main.py ] || ordered+=("$f"); done
for f in "$@"; do [ "$f" = main.py ] && ordered+=("$f"); done

for f in "${ordered[@]}"; do
    [ -f "$f" ] || { echo "ERROR: $f not found in $(pwd)"; exit 1; }
done
[ -d "$M" ] || { echo "ERROR: master dir $M not accessible"; exit 1; }

py=()
for f in "${ordered[@]}"; do [[ $f == *.py ]] && py+=("$f"); done
if [ ${#py[@]} -gt 0 ]; then
    .venv/bin/python -m py_compile "${py[@]}"
    echo "compile OK (${#py[@]} files)"
fi

B=~/deploy_backups/$(date +%Y%m%d_%H%M%S)
mkdir -p "$B"
for f in "${ordered[@]}"; do
    if [ -f "$M/$f" ]; then mkdir -p "$B/$(dirname "$f")"; cp -p "$M/$f" "$B/$f"; fi
done
[ -f "$M/.env" ] && cp -p "$M/.env" "$B/.env"
echo "backup: $B"

cleanup_staged() { for g in "${ordered[@]}"; do rm -f "$M/$g.new"; done; }
trap 'echo "ABORTED before swap; removing staged files"; cleanup_staged' ERR
for f in "${ordered[@]}"; do cp "$f" "$M/$f.new"; done
for f in "${ordered[@]}"; do
    cmp -s "$f" "$M/$f.new" || { echo "ERROR: staged copy of $f differs"; false; }
done
trap - ERR
echo "staged + verified: ${ordered[*]}"

for f in "${ordered[@]}"; do mv -f "$M/$f.new" "$M/$f"; echo "deployed $f"; done
for f in "${ordered[@]}"; do
    cmp -s "$f" "$M/$f" || { echo "ERROR: $M/$f differs after swap"; exit 1; }
done
echo "all files verified on master"

if [ "${NO_RESTART:-0}" != 1 ]; then
    # The master's self-watcher is watchdog's PollingObserver (5 s snapshots). A renamed-in
    # file has a new file ID, so the snapshot diff reports it as deleted+created — never
    # "modified", which is the only event that triggers a restart. So: wait until the watcher
    # has snapshotted the new file IDs, then rewrite main.py in place (same file ID, identical
    # bytes — verified above), which shows up as "modified".
    sleep "${RESTART_TRIGGER_DELAY:-15}"
    cat main.py > "$M/main.py"
    cmp -s main.py "$M/main.py" || { echo "ERROR: main.py differs after restart trigger"; exit 1; }
    echo "restart triggered — watch: tail -f \"/mnt/nas/logs/\$(ls -t /mnt/nas/logs | head -1)\""
else
    echo "NO_RESTART=1: not touching main.py"
fi
