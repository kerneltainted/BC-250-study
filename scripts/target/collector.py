#!/usr/bin/env python3
"""1 Hz telemetry collector -> wide CSV. Read-only. Run as root (for /dev/kmsg).

Usage: collector.py OUT_CSV
Columns: t_unix, sensors..., od_sclk_mhz, od_vddc_mv, cpu_mhz_mean, cpu_mhz_max,
load1, mem_avail_mib, kmsg_warn (count of new kernel warn+ lines in the interval).
"""
import csv
import os
import select
import signal
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sensors import Sensors, cpu_mhz  # noqa: E402

stop = False


def _stop(*_):
    global stop
    stop = True


def open_kmsg():
    try:
        fd = os.open("/dev/kmsg", os.O_RDONLY | os.O_NONBLOCK)
        os.lseek(fd, 0, os.SEEK_END)
        return fd
    except OSError:
        return None


def drain_kmsg(fd):
    """Return count of new records with priority <= 4 (warning or worse)."""
    n = 0
    if fd is None:
        return -1
    while True:
        r, _, _ = select.select([fd], [], [], 0)
        if not r:
            break
        try:
            rec = os.read(fd, 8192).decode(errors="replace")
        except BlockingIOError:
            break
        except OSError:  # EPIPE when overrun: continue
            continue
        try:
            prio = int(rec.split(",", 1)[0]) & 7
        except ValueError:
            continue
        if prio <= 4 and "Unsupported clock type" not in rec:
            n += 1
    return n


def main():
    out = sys.argv[1]
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    s = Sensors()
    keys = list(s.paths)
    cols = ["t_unix"] + keys + ["od_sclk_mhz", "od_vddc_mv", "cpu_mhz_mean", "cpu_mhz_max",
                                "load1", "mem_avail_mib", "kmsg_warn"]
    kfd = open_kmsg()
    new = not os.path.exists(out)
    with open(out, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(cols)
        nxt = time.time()
        while not stop:
            row = s.read()
            od = s.od_state()
            mhz = cpu_mhz()
            with open("/proc/loadavg") as lf:
                load1 = float(lf.read().split()[0])
            with open("/proc/meminfo") as mf:
                avail = next(int(l.split()[1]) for l in mf if l.startswith("MemAvailable")) // 1024
            w.writerow([round(time.time(), 3)] + [row.get(k) for k in keys] +
                       [od[0], od[1], round(sum(mhz) / len(mhz), 1) if mhz else None,
                        round(max(mhz), 1) if mhz else None, load1, avail, drain_kmsg(kfd)])
            f.flush()
            os.fsync(f.fileno())   # rows must survive a SoC lock-up (RCA 2026-11-13: ~10 rows lost per hang)
            nxt += 1.0
            time.sleep(max(0.0, nxt - time.time()))


if __name__ == "__main__":
    main()
