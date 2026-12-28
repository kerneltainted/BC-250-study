#!/usr/bin/env python3
"""Phase 2.2 — GPU minimum stable voltage per frequency and governor restarted, with readback;
  * per frequency: start from a known-stable voltage, step DOWN 25 mV until the first validation
    failure (or 700 mV), then final = last_good + 25 mV margin, then a 15 min soak at final.
    If the start point itself fails, step UP (<= 1085 mV) until it passes: that is the minimum.
  * frequencies above 1850 MHz only if the 1850 soak peak stayed below 70 °C (10 °C margin).
Validation of a step: memtest_vulkan 120 s PASS + vkpeak runs + llama-bench runs + no fatal kmsg
(the watchdog aborts on GPU reset / ring timeout and kills the step).
"""
import csv
import json
import math
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import runner  # noqa: E402
from sensors import Sensors, find_card  # noqa: E402
import cu_test  # noqa: E402  (CU routing helpers)

VMIN, VMAX, STEP = 725, 1085, 25
# Policy floor is 700 mV ACTUAL (CLAUDE.md rule 5). The SMU quantizes requests downward (700 -> 693 read back,
# 687 under load: S10, 2026-11-06), so the lowest allowed REQUEST is 725 (-> ~718 actual).
V_ACTUAL_MIN = 700
MODEL = "/home/user/bc250-tools/models/llama-2-7b.Q4_0.gguf"
# Known-stable starting points on THIS board: governor curve exercised for ~20 h in Phase 1
# (1000@800, 1850@930 read back 924) and firmware default 1500@831 (factory baseline, 9.5 h).
# Rounded UP to the 25 mV grid.
START = {1000: 800, 1250: 875, 1500: 850, 1750: 925, 1850: 950, 2000: 975, 2100: 1025, 2200: 1075}


def grid_up(mv):
    return int(math.ceil(mv / STEP) * STEP)


class OD:
    def __init__(self, log):
        self.path = find_card() + "/pp_od_clk_voltage"
        self.log = log

    def read(self):
        return open(self.path).read()

    def set(self, mhz, mv):
        assert VMIN <= mv <= VMAX and mv % STEP == 0, f"voltage {mv} outside policy"
        for cmd in (f"vc 0 {mhz} {mv}", "c"):
            with open(self.path, "w") as f:
                f.write(cmd + "\n")
        time.sleep(1)
        rb = self.read()
        # SMU applies the request lower, growing with voltage (850->843, 800->793/787, 950->937, 975->962):
        # accept readback in [mv-20, mv]; never above the request, never below the 700 mV actual floor.
        m = re.search(r"0: (\d+)mV", rb)
        actual = int(m.group(1)) if m else -1
        ok = f"0: {mhz}Mhz" in rb and mv - 20 <= actual <= mv and actual >= V_ACTUAL_MIN
        if actual < V_ACTUAL_MIN:
            self.log(f"set {mhz}@{mv}: actual {actual} mV below policy floor -> reset")
            self.reset()
        self.log(f"set {mhz}@{mv} readback_ok={ok} :: {' '.join(rb.split())}")
        return ok

    def reset(self):
        for cmd in ("r", "c"):
            try:
                with open(self.path, "w") as f:
                    f.write(cmd + "\n")
            except OSError as e:
                self.log(f"reset write '{cmd}' failed: {e}")
        time.sleep(1)
        self.log(f"reset readback :: {' '.join(self.read().split())}")


def ts_peak(sess, t0, t1):
    """Max gpu_edge_c in the session collector timeseries over [t0, t1] (S13: end-of-cell reads missed 80 C)."""
    peak = 0.0
    try:
        with open(os.path.join(sess, "timeseries.csv")) as f:
            r = csv.reader(f)
            col = next(r).index("gpu_edge_c")
            for row in r:
                try:
                    if t0 <= float(row[0]) <= t1 + 1:
                        peak = max(peak, float(row[col]))
                except (ValueError, IndexError):
                    continue
    except (OSError, StopIteration, ValueError):
        pass
    return peak


def governor_active():
    return subprocess.run(["systemctl", "is-active", "--quiet", "cyan-skillfish-governor-smu"]).returncode == 0


def main():
    sess = sys.argv[1]
    args = sys.argv[2:]
    freqs = [int(x) for x in (args[args.index("--freqs") + 1] if "--freqs" in args else
                              "1000,1250,1500,1750,1850,2000").split(",")]
    extra = [int(x) for x in args[args.index("--extra") + 1].split(",")] if "--extra" in args else []
    dry = "--dry-run" in args
    cus = int(args[args.index("--cus") + 1]) if "--cus" in args else 24
    assert cus in (24, 40), "only 24 (stock routing) or 40 (all WGPs, validated in S08) supported"
    # extra start margin for more CUs (higher current / droop); 0 at 24 CU
    off = int(args[args.index("--start-offset") + 1]) if "--start-offset" in args else (50 if cus == 40 else 0)
    pfx = "F2g" if cus == 24 else f"F2g{cus}"
    os.makedirs(os.path.join(sess, "runs"), exist_ok=True)
    logf = open(os.path.join(sess, "gpu_vf.log"), "a")

    def log(msg):
        logf.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {msg}\n")
        logf.flush()

    if governor_active():
        log("REFUSED: GPU governor is active (stop it first; single SMU user rule)")
        sys.exit(2)
    if not runner.hb_fresh() or runner.aborted():
        log("REFUSED: watchdog heartbeat stale or abort latched")
        # a chained caller may have stopped the governor for us (S13): give the GPU back to it
        subprocess.run(["systemctl", "start", "cyan-skillfish-governor-smu"])
        log(f"restore: governor_active={governor_active()}")
        sys.exit(2)
    od = OD(log)
    sens = Sensors()
    res_path = os.path.join(sess, "results.csv")
    new = not os.path.exists(res_path) or os.path.getsize(res_path) == 0
    rf = open(res_path, "a", newline="")
    w = csv.DictWriter(rf, fieldnames=runner.FIELDS)
    if new:
        w.writeheader()
        rf.flush()
    sh = runner.script_hash()
    order = [0]
    summary = {}

    def validate(mhz, mv, tag, soak=False):
        """Run the validation suite at the current set point. Returns True if every check passes."""
        cells = ([("memtest", {"seconds": 900 if soak else 120})] if soak else
                 [("memtest", {"seconds": 120}), ("vkpeak", {}), ("llama", {"model": MODEL, "reps": 2})])
        all_ok = True
        peak = 0.0
        for bench, a in cells:
            if runner.aborted() or not runner.hb_fresh():
                return False, peak
            if not runner.cooldown(sens, {"min_s": 10, "tctl_c": 50, "gpu_c": 50, "max_wait_s": 600}, logf):
                return False, peak
            cell = {"run_id": f"{pfx}-{mhz}-{mv}-{tag}-{bench}", "bench": bench, "parametro": f"gpu_vf_{cus}cu",
                    "livello": f"{mhz}MHz@{mv}mV", "rep": 1, "args": a}
            t0 = time.time()
            ok, metrics, note = runner.execute(cell, sess, "F2g", order[0], 17, sh, w, True)
            rf.flush()
            order[0] += 1
            peak = max(peak, ts_peak(sess, t0, time.time()))
            log(f"  {cell['run_id']} ok={ok} dt={time.time() - t0:.0f}s {note} "
                f"{[(m, round(v, 2)) for m, v in metrics][:4]}")
            all_ok = all_ok and ok
            if not ok:
                break
        return all_ok, peak

    def search(mhz):
        v = min(grid_up(START.get(mhz, 975) + off), VMAX)
        if not od.set(mhz, v):
            log(f"{mhz}: readback mismatch at start -> skip")
            return None
        ok, _ = validate(mhz, v, "start")
        last_good = None
        if ok:
            last_good = v
            while v - STEP >= VMIN and not runner.aborted():
                v -= STEP
                if not od.set(mhz, v):
                    break
                ok, _ = validate(mhz, v, "down")
                if not ok:
                    log(f"{mhz}: FIRST FAILURE at {v} mV")
                    break
                last_good = v
        else:
            log(f"{mhz}: start {v} mV failed -> stepping up")
            if runner.aborted():
                log(f"{mhz}: start failed by watchdog abort -> no step up")
                return {"min_stable_mv": None, "aborted": True}
            while v + STEP <= VMAX and not runner.aborted():
                v += STEP
                if not od.set(mhz, v):
                    break
                ok, _ = validate(mhz, v, "up")
                if ok:
                    last_good = v
                    break
        if last_good is None:
            log(f"{mhz}: no stable point found <= {VMAX} mV")
            return None
        if runner.aborted():
            log(f"{mhz}: watchdog abort during search -> last_good={last_good}, no final/soak")
            return {"min_stable_mv": last_good, "aborted": True}
        final = min(last_good + STEP, VMAX)
        od.set(mhz, final)
        ok, peak = validate(mhz, final, "soak", soak=True)
        log(f"{mhz}: min_stable={last_good} final={final} soak_ok={ok} soak_gpu_peak={peak}")
        return {"min_stable_mv": last_good, "final_mv": final, "soak_ok": ok, "soak_peak_c": peak}

    try:
        log(f"start freqs={freqs} extra={extra} dry={dry}")
        log(f"initial OD :: {' '.join(od.read().split())}")
        if dry:
            od.set(1500, 850)
            od.reset()
            return
        if cus != 24:
            rc, out = cu_test.mgr("enable", "all")
            n, spi = cu_test.routed_cus()
            log(f"route {cus} CU: rc={rc} readback={n} spi={spi}")
            if n != cus:
                log("REFUSED: CU routing readback mismatch")
                return
        for mhz in freqs:
            if runner.aborted():
                break
            if mhz > 1850 and 1850 in freqs:
                s1850 = summary.get(1850) or {}
                if not (s1850.get("soak_ok") and s1850.get("soak_peak_c", 99) < 70):
                    log(f"{mhz}: skipped, needs a passed 1850 soak below 70 C in this run (got {s1850})")
                    continue
            if cus != 24 and cu_test.routed_cus()[0] != cus:
                log(f"{mhz}: CU routing lost -> stop")
                break
            summary[mhz] = search(mhz)
            json.dump(summary, open(os.path.join(sess, "gpu_vf_summary.json"), "w"), indent=1)
        s1850 = summary.get(1850)
        if extra and s1850 and s1850.get("soak_ok") and s1850.get("soak_peak_c", 99) < 70 and not runner.aborted():
            for mhz in extra:
                summary[mhz] = search(mhz)
                json.dump(summary, open(os.path.join(sess, "gpu_vf_summary.json"), "w"), indent=1)
        elif extra:
            log(f"extra freqs skipped: 1850 soak={s1850}")
    finally:
        od.reset()
        if cus != 24:
            rc, _ = cu_test.mgr("stock-dispatch")
            log(f"restore CU: stock-dispatch rc={rc} readback={cu_test.routed_cus()}")
        subprocess.run(["systemctl", "start", "cyan-skillfish-governor-smu"])
        time.sleep(5)
        log(f"restore: governor_active={governor_active()} OD :: {' '.join(od.read().split())}")
        json.dump({"finished": True, "aborted": runner.aborted(), "summary": summary},
                  open(os.path.join(sess, "runner_status.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
