#!/usr/bin/env python3
"""Independent safety watchdog. Run as root, as its own systemd unit. Never stop it during load.

Every 0.5 s:
  * reads CPU Tctl and GPU edge (+ Super I/O CPU / VRM MOS if present); abort if >= THRESHOLD_C or if a critical sensor
    fails to read for 3 consecutive polls (stale/unreadable sensors);
  * scans new /dev/kmsg records for GPU reset / ring timeout / MCE / oops / lockup;
  * writes a heartbeat file the runner must see fresh (< 2 s) to start and keep running.
On abort: SIGTERM then SIGKILL to every process group listed in RUN_DIR/bench.pgids,
writes RUN_DIR/abort.json (reason) and keeps running (abort is latched until cleared
by `watchdog.py --clear`).
"""
import json
import os
import re
import select
import signal
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sensors import RUN_DIR, THRESHOLD_C, Sensors, kill_session  # noqa: E402

HB = os.path.join(RUN_DIR, "watchdog.hb")
ABORT = os.path.join(RUN_DIR, "abort.json")
PERSIST_DIR = "/var/lib/bc250-atlas"    # survives power cycles
PGIDS = os.path.join(RUN_DIR, "bench.pgids")
LOG = os.path.join(RUN_DIR, "watchdog.log")

KMSG_FATAL = re.compile(
    r"(GPU reset|gpu reset|ring \S+ timeout|Ring \S+ timeout|amdgpu.*(hang|page fault|VM_L2_PROTECTION)|"
    r"Machine check|mce: |Hardware Error|BUG: |Oops|general protection|soft lockup|hard LOCKUP|"
    r"rcu_.*stall|watchdog: BUG|kernel BUG|Call Trace|segfault at .* in (stress-ng|llama|vkpeak))")


def log(msg):
    with open(LOG, "a") as f:
        f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {msg}\n")


def kill_bench():
    try:
        pgids = [int(x) for x in open(PGIDS).read().split()]
    except (OSError, ValueError):
        pgids = []
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for g in pgids:
            kill_session(g, sig)        # whole session: `timeout` runs in its own process group (S57)
        if sig == signal.SIGTERM:
            time.sleep(2)
    return pgids


def abort(reason, data):
    if os.path.exists(ABORT):
        kill_bench()  # latched: keep killing anything that starts
        return
    rec = {"t_unix": time.time(), "reason": reason, "data": data}
    with open(ABORT, "w") as f:
        json.dump(rec, f)
    # persistent copy (RUN_DIR is tmpfs): the reason of the S69/S74 aborts was lost with the power cycle
    try:
        os.makedirs(PERSIST_DIR, exist_ok=True)
        with open(os.path.join(PERSIST_DIR, "aborts.jsonl"), "a") as f:
            f.write(json.dumps(rec) + "\n")
            f.flush()
            os.fsync(f.fileno())
    except OSError:
        pass
    killed = kill_bench()
    log(f"ABORT {reason} {data} killed_pgids={killed}")


def main():
    os.makedirs(RUN_DIR, exist_ok=True)
    if "--clear" in sys.argv:
        if os.path.exists(ABORT):
            os.rename(ABORT, ABORT + f".{int(time.time())}")
        print("abort cleared")
        return
    s = Sensors()
    if len(s.critical) < 2:
        print(f"missing critical sensors: {s.critical}", file=sys.stderr)
        sys.exit(2)
    try:
        kfd = os.open("/dev/kmsg", os.O_RDONLY | os.O_NONBLOCK)
        os.lseek(kfd, 0, os.SEEK_END)
    except OSError as e:
        print(f"cannot open /dev/kmsg: {e}", file=sys.stderr)
        sys.exit(2)
    fails = {k: 0 for k in s.critical}
    # extra, non-critical sensors (Super I/O "CPU" and "VRM MOS"): over-temperature aborts, a missing read does not
    extra = [k for k in ("board_t1_c", "board_t3_c") if k in s.paths]
    log(f"start threshold={THRESHOLD_C} sensors={s.critical} extra={extra}")
    while True:
        vals = s.read(s.critical + extra)
        for k in extra:
            v = vals.get(k)
            if v is not None and v >= THRESHOLD_C:
                abort("over_temperature", {k: v})
        for k in s.critical:
            v = vals.get(k)
            if v is None:
                fails[k] += 1
                if fails[k] >= 3:
                    abort("sensor_unreadable", {k: None})
            else:
                fails[k] = 0
                if v >= THRESHOLD_C:
                    abort("over_temperature", {k: v})
        while select.select([kfd], [], [], 0)[0]:
            try:
                rec = os.read(kfd, 8192).decode(errors="replace")
            except BlockingIOError:
                break
            except OSError:
                continue
            msg = rec.split(";", 1)[-1].strip()
            if KMSG_FATAL.search(msg):
                abort("kernel_message", {"msg": msg[:300]})
        with open(HB + ".tmp", "w") as f:
            json.dump({"t_unix": time.time(), **vals}, f)
        os.replace(HB + ".tmp", HB)
        time.sleep(0.5)


if __name__ == "__main__":
    main()
