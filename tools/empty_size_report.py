"""List the smallest recordings seen in the master logs with their final status.

Use it to calibrate EMPTY_VIDEO_MAX_BYTES: broken uploads show up as tiny files with
status no_motion; legit low-res (640x360 / 896x512) clips can also be small.

    python3 tools/empty_size_report.py /mnt/nas/logs [N]
"""
import glob
import gzip
import os
import re
import sys

LINE_RE = re.compile(
    r"\[([^\]]+\.mp4)\] (?:\[W\] )?(?:File considered stable at (\d+) bytes"
    r"|.*?Status: ([a-z_]+)|.*?(Unsupported clip resolution: \d+x\d+|Low-res mode))"
)


def main():
    log_dir = sys.argv[1] if len(sys.argv) > 1 else "logs"
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    size, status, note = {}, {}, {}
    for path in sorted(glob.glob(os.path.join(log_dir, "*"))):
        if not os.path.isfile(path):
            continue
        opener = gzip.open if path.endswith(".gz") else open
        try:
            with opener(path, "rt", errors="ignore") as f:
                for line in f:
                    m = LINE_RE.search(line)
                    if not m:
                        continue
                    vid = m.group(1)
                    if m.group(2):
                        size[vid] = int(m.group(2))
                    elif m.group(3) and m.group(3) != "error":
                        status[vid] = m.group(3)
                    elif m.group(4):
                        note[vid] = m.group(4)
        except OSError:
            continue
    rows = sorted(size.items(), key=lambda kv: kv[1])[:limit]
    print(f"{len(size)} files with a size in logs; smallest {len(rows)}:")
    for vid, sz in rows:
        print(f"{sz:>12,d}  {status.get(vid, '?'):<22} {vid}  {note.get(vid, '')}")


if __name__ == "__main__":
    main()
