#!/usr/bin/env python3
"""Phase 2.2c — GPU minimum stable voltage ABOVE 2000 MHz on the 8c platform. OPERATOR PRESENT: a failing step can hang the GPU / board (power cycle).

Usage (root, inside a systemd unit, watchdog active, collector running, community governor and every other SMU
tool STOPPED):
    gpu_vf_hi.py SESSION_DIR [--points 2100:975,2200:1050] [--floor 2100:900,2200:950] [--final 2200:975]
    (--final F:V: no search, only the 15-min memtest soak at F@V, e.g. after a soak skipped by a false negative)

Why a new tool: on 8c the pp_od_clk_voltage path no longer sets the clock (gpu_state.py docstring) and the Arch
kernel caps OD_RANGE at 2000 MHz (the CachyOS bc250 kernel showed 350-2230, S19). Points are applied like
gpu_state.py: a transient instance of the community governor binary (unit bc250-govfixed, SMU set-method) with a
generated config, frequency-range 1000..F and a FLAT curve (every safe point at V: the VID never changes during
DVFS). Whether the SMU accepts F > 2000 is itself a result: the clock reached under vkpeak is read from the 1 Hz
collector (gpu_sclk_mhz median inside the run window); if it stays below F - 15 MHz the frequency is reported as
"not reachable" and the ascent stops.

Per frequency (ascending): start at START mV, step DOWN 25 mV until the first validation failure or FLOOR, final =
last pass + 25 mV, then a 15-min memtest_vulkan soak at final. If the start fails the ascent stops (no step up:
starts are already well above the 2000 MHz curve, 875 mV minimum at 2000). Validation of a step = gpu_vf.py's:
memtest_vulkan 120 s PASS + vkpeak + llama-bench 2 reps + no fatal kmsg; plus the clock check above.
Policy (CLAUDE.md 4.5): 25 mV grid, never > 1085 mV (cap 1129 never touched), >= 700 mV. 40 CU (all WGPs, S08).
On exit (any path): fixed instance stopped, stock CU dispatch, community governor restarted, readback logged.
"""
import csv
import json
import os
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cu_test  # noqa: E402
import gpu_state  # noqa: E402
import runner  # noqa: E402
from gpu_vf import MODEL, ts_peak  # noqa: E402
from sensors import Sensors  # noqa: E402

VMAX, STEP = 1085, 25
CLOCK_TOL = 15
OTHER_SMU_UNITS = ("cyan-skillfish-governor-smu", "bc250-ocmap", "bc250-runner")


def ts_median(sess, t0, t1, col):
    vals = []
    try:
        with open(os.path.join(sess, "timeseries.csv")) as f:
            r = csv.reader(f)
            c = next(r).index(col)
            for row in r:
                try:
                    if t0 <= float(row[0]) <= t1:
                        vals.append(float(row[c]))
                except (ValueError, IndexError):
                    continue
    except (OSError, StopIteration, ValueError):
        pass
    return statistics.median(vals) if vals else float("nan")


def parse_pairs(s):
    return {int(a): int(b) for a, b in (p.split(":") for p in s.split(","))}


def main():
    if os.geteuid() != 0:
        sys.exit("needs root")
    sess = sys.argv[1]
    args = sys.argv[2:]
    points = parse_pairs(args[args.index("--points") + 1]) if "--points" in args else {2100: 975, 2200: 1050}
    floor = parse_pairs(args[args.index("--floor") + 1]) if "--floor" in args else {}
    final_only = parse_pairs(args[args.index("--final") + 1]) if "--final" in args else {}
    if final_only:
        points = dict(final_only)
    os.makedirs(os.path.join(sess, "runs"), exist_ok=True)
    logf = open(os.path.join(sess, "gpu_vf_hi.log"), "a")

    def log(msg):
        line = f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {msg}"
        logf.write(line + "\n")
        logf.flush()
        print(line, flush=True)

    for f, v in points.items():
        assert 2000 < f <= 2400 and v % STEP == 0 and 700 <= v <= VMAX, f"point {f}@{v} outside policy"
    busy = [u for u in OTHER_SMU_UNITS if gpu_state.active(u)]
    if busy:
        log(f"REFUSED: SMU users active {busy} (one SMU tool at a time)")
        sys.exit(2)
    if not runner.hb_fresh() or runner.aborted():
        log("REFUSED: watchdog heartbeat stale or abort latched")
        sys.exit(2)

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

    def apply(mhz, mv):
        gpu_state.stop_fixed()
        pts = "".join(f"\n[[safe-points]]\nfrequency = {f}\nvoltage = {mv}\n"
                      for f in (1000, 1250, 1500, 1750, 1850, 2000, mhz))
        with open(gpu_state.CFG, "w") as fh:
            fh.write(gpu_state.TEMPLATE.format(mhz=mhz, mv=mv, points=pts, thr=85, rec=75)   # search: as in S57
                     .replace("(validated curve S09-S14)", "(gpu_vf_hi search point, NOT validated)"))
        subprocess.run(["systemctl", "reset-failed", gpu_state.UNIT], stderr=subprocess.DEVNULL)
        r = subprocess.run(["systemd-run", f"--unit={gpu_state.UNIT}", "--collect", gpu_state.GOV_BIN,
                            gpu_state.CFG], capture_output=True, text=True)
        time.sleep(4)
        # wait for idle (1000 MHz): right after a killed validation the GPU can still run at F under load, where
        # VDDGFX reads up to ~26 mV below the command (2200@975 read 949, S57) -> false "apply failed"
        for _ in range(15):
            f_now, v_now = gpu_state.hwmon()
            if f_now == 1000:
                break
            time.sleep(1)
        droop = gpu_state.DROOP_MV if f_now <= 1000 else 35
        ok = r.returncode == 0 and gpu_state.active(gpu_state.UNIT) and 1000 <= f_now <= mhz and \
            mv - droop <= v_now <= mv + 10
        log(f"apply {mhz}@{mv} flat: unit rc={r.returncode} active={gpu_state.active(gpu_state.UNIT)} "
            f"idle hwmon {f_now} MHz {v_now} mV ok={ok}")
        return ok

    def validate(mhz, mv, tag, soak=False):
        """Returns (ok, reason, vkpeak_sclk_median, gpu_edge_peak)."""
        cells = ([("memtest", {"seconds": 900})] if soak else
                 [("memtest", {"seconds": 120}), ("vkpeak", {}), ("llama", {"model": MODEL, "reps": 2})])
        peak, sclk = 0.0, float("nan")
        for bench, a in cells:
            if runner.aborted() or not runner.hb_fresh():
                return False, "watchdog", sclk, peak
            if not runner.cooldown(sens, {"min_s": 10, "tctl_c": 50, "gpu_c": 50, "max_wait_s": 600}, logf):
                return False, "cooldown", sclk, peak
            cell = {"run_id": f"F2g40hi-{mhz}-{mv}-{tag}-{bench}", "bench": bench, "parametro": "gpu_vf_hi_40cu",
                    "livello": f"{mhz}MHz@{mv}mV", "rep": 1, "args": a}
            t0 = time.time()
            ok, metrics, note = runner.execute(cell, sess, "F2g", order[0], 17, sh, w, True)
            t1 = time.time()
            rf.flush()
            order[0] += 1
            peak = max(peak, ts_peak(sess, t0, t1))
            lo, hi = (t0 + 5, t1 - 2) if t1 - t0 > 20 else (t0 + 1, t1)   # short llama cells: whole window
            med = ts_median(sess, lo, hi, "gpu_sclk_mhz")
            vdd = ts_median(sess, lo, hi, "gpu_vddgfx_mv")
            if bench == "vkpeak":
                sclk = med
            log(f"  {cell['run_id']} ok={ok} dt={t1 - t0:.0f}s sclk_med={med:.0f} vdd_med={vdd:.0f} "
                f"gpu_peak={peak:.0f} {note} {[(m, round(v, 2)) for m, v in metrics][:4]}")
            if not ok:
                return False, f"{bench} failed", sclk, peak
            if bench == "vkpeak" and not med >= mhz - CLOCK_TOL:
                return False, f"clock not reached ({med:.0f} < {mhz - CLOCK_TOL})", sclk, peak
        return True, "", sclk, peak

    def search(mhz, start):
        v = start
        last_good, res = None, {"start_mv": start}
        while True:
            if not apply(mhz, v):
                res["stop"] = f"apply readback failed at {v}"
                break
            ok, why, sclk, peak = validate(mhz, v, "down" if last_good else "start")
            res.setdefault("steps", []).append({"mv": v, "ok": ok, "why": why, "sclk": sclk, "peak_c": peak})
            if not ok:
                log(f"{mhz}: FAIL at {v} mV ({why})")
                res["first_fail_mv"] = v
                if why.startswith("clock not reached"):
                    res["not_reachable"] = True
                break
            last_good = v
            if runner.aborted() or v - STEP < floor.get(mhz, 700):
                res["stop"] = "floor" if not runner.aborted() else "abort"
                break
            v -= STEP
        res["min_stable_mv"] = last_good
        if last_good is None or runner.aborted() or res.get("not_reachable"):
            return res
        final = min(last_good + STEP, VMAX)
        gpu_state.stop_fixed()          # leave the failed point before the soak
        if not apply(mhz, final):
            res["soak_ok"] = False
            return res
        ok, why, _, peak = validate(mhz, final, "soak", soak=True)
        res.update({"final_mv": final, "soak_ok": ok, "soak_why": why, "soak_peak_c": peak})
        log(f"{mhz}: min_stable={last_good} final={final} soak_ok={ok} soak_gpu_peak={peak:.0f}")
        return res

    try:
        log(f"start points={points} floor={floor} threshold watchdog via sensors")
        rc, _ = cu_test.mgr("enable", "all")
        n, spi = cu_test.routed_cus()
        log(f"route 40 CU: rc={rc} readback={n} spi={spi}")
        if n != 40:
            log("REFUSED: CU routing readback mismatch")
            return
        for mhz in sorted(points):
            if runner.aborted():
                break
            if final_only:
                ok = apply(mhz, points[mhz])
                ok, why, _, peak = validate(mhz, points[mhz], "soak", soak=True) if ok else (False, "apply", 0, 0)
                summary[mhz] = {"final_mv": points[mhz], "soak_ok": ok, "soak_why": why, "soak_peak_c": peak,
                                "mode": "final-only"}
                log(f"{mhz}: final-only soak at {points[mhz]} ok={ok} {why} peak={peak:.0f}")
            else:
                summary[mhz] = search(mhz, points[mhz])
            json.dump(summary, open(os.path.join(sess, "gpu_vf_hi_summary.json"), "w"), indent=1)
            s = summary[mhz]
            if s.get("min_stable_mv") is None or s.get("not_reachable") or not s.get("soak_ok"):
                log(f"{mhz}: no validated point -> stop the ascent")
                break
    finally:
        gpu_state.stop_fixed()
        rc, _ = cu_test.mgr("stock-dispatch")
        n_after = cu_test.routed_cus()[0]
        subprocess.run(["systemctl", "start", "cyan-skillfish-governor-smu"])
        time.sleep(5)
        log(f"restore: fixed stopped, stock-dispatch rc={rc} CU={n_after}, "
            f"governor_active={gpu_state.active('cyan-skillfish-governor-smu')} hwmon={gpu_state.hwmon()}")
        json.dump({"finished": True, "aborted": runner.aborted(), "summary": summary},
                  open(os.path.join(sess, "gpu_vf_hi_status.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
