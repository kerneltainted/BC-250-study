#!/usr/bin/env python3
"""Step-curve check under a fluctuating graphics load (after the S48 hang, 2026-11-10). OPERATOR PRESENT ONLY.

Usage (root, watchdog active, community governor STOPPED, fixed state applied with gpu_state.py apply):
    gpu_curve_check.py OUT_DIR [SECONDS=120] [LOAD=vkmark]
LOAD: vkmark (headless, no X needed; the S48 hang happened at the start of vkmark), glmark2 (needs the runner's
Xauthority copy at /run/bc250-atlas/xauth_user), or memstep (load-step validation, review 11/11: SECONDS // 30
cycles of memtest_vulkan 10 s + 20 s idle, so the board goes through repeated idle -> full-load -> idle transitions;
any memtest_vulkan "Error found" -> MEMSTEP_ERROR, exit 3).
Samples hwmon (clock, VDDGFX) at 10 Hz while the load runs and checks every sample against the generated step curve:
  ok   if 1000 <= f <= cap and v >= vstep - TOL, vstep = validated voltage of the next validated point at or above f
       (flat mode: the cap voltage);
  BAD  if a sample stays below vstep - TOL for >= LAG samples in a row at the same clock (the VDDGFX reading lags
       the commanded VID by a few hundred ms during up-ramps, so single low samples right after a clock change are
       expected and counted separately as 'lag'); ABORT when >= LAG samples in a row are below vstep - ABORT_MV.
Clocks between validated points are the ones the governor visits during DVFS ramps (S48: 1500 -> 1800 MHz at
737 -> 812 mV under the old linear curve). Output: OUT_DIR/curvecheck.csv (t, f, v, vstep, ok) + a summary line
CURVE_OK / CURVE_BAD with the visited clock histogram (100 MHz bins) and the minimum margin v - vstep per bin.
"""
import csv
import os
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gpu_state  # noqa: E402
from sensors import kill_session  # noqa: E402

TOL = 25        # mV below the step voltage still counted as ok (hwmon reads ~19 mV under the command at load)
ABORT_MV = 45   # sustained this far below the step voltage stops the test
# flat caps with a measured envelope: minimum VDDGFX read at the validated minimum step (S57; 2100@900 llama 856,
# 2200@950 llama 899). Other caps keep TOL/ABORT_MV relative to the cap voltage.
FLAT_FLOOR = {2100: 856, 2200: 899}
LAG = 3         # consecutive 10 Hz samples (0.3 s) before a low reading counts


def vstep(f, flat_mv=None):
    if flat_mv:
        return flat_mv if 1000 <= f else None
    above = [mv for fq, mv in gpu_state.VALIDATED.items() if fq >= f]
    return min(above) if above else None


def main():
    if os.geteuid() != 0:
        sys.exit("needs root")
    out = sys.argv[1]
    secs = int(sys.argv[2]) if len(sys.argv) > 2 else 120
    load = sys.argv[3] if len(sys.argv) > 3 else "vkmark"
    if gpu_state.active(gpu_state.MAIN):
        sys.exit("GOV_ACTIVE_ABORT: community governor must be stopped")
    if not gpu_state.active(gpu_state.UNIT) or not os.path.exists(gpu_state.STATE):
        sys.exit("no fixed state: run gpu_state.py apply first")
    import json
    st = json.load(open(gpu_state.STATE))
    cap, flat_mv = st["mhz"], (st["mv"] if st.get("flat") else None)
    global TOL, ABORT_MV
    if flat_mv and cap in FLAT_FLOOR:
        # Flat curve: the commanded VID never changes, so a low reading is load-line droop. Review 2026-11-11 I5: the
        # envelope is the LOWEST VDDGFX read at the validated minimum-voltage step for this cap (any load, S57):
        # below it the board would run under anything validated -> BAD; 15 mV further down -> abort.
        TOL, ABORT_MV = flat_mv - FLAT_FLOOR[cap], flat_mv - FLAT_FLOOR[cap] + 15
    env = ["runuser", "-u", "user", "--", "env", "XDG_RUNTIME_DIR=/run/user/1000", "HOME=/home/user"]
    if load == "vkmark":
        cmd = env + ["vkmark", "--winsys", "headless", "-s", "1920x1080"]
    elif load == "glmark2":
        if not os.path.exists("/run/bc250-atlas/xauth_user"):   # gone after every reboot (S58): recreate
            import runner
            runner.find_xauthority()
        cmd = env + ["DISPLAY=:0", "XAUTHORITY=/run/bc250-atlas/xauth_user", "glmark2", "--off-screen",
                     "-s", "1920x1080"]
    elif load == "memstep":
        n_cyc = max(1, secs // 30)
        secs += 30   # margin: the loop ends when the load script ends
        cmd = env + ["bash", "-c", f"for i in $(seq {n_cyc}); do echo cycle $i; "
                     "timeout -s INT 10 /home/user/bc250-tools/bin/memtest_vulkan < /dev/null; r=$?; "
                     "[ $r = 0 ] || [ $r = 124 ] || [ $r = 130 ] || exit $r; sleep 20; done"]
    else:
        sys.exit("LOAD must be vkmark, glmark2 or memstep")
    os.makedirs(out, exist_ok=True)
    p = subprocess.Popen(cmd, stdout=open(os.path.join(out, f"curvecheck_{load}.log"), "w"),
                         stderr=subprocess.STDOUT, start_new_session=True)
    rows, bad, lag, aborted = [], 0, 0, False
    run_low = run_abort = 0
    prev_f = None
    t0 = time.time()
    while time.time() - t0 < secs and p.poll() is None:
        f, v = gpu_state.hwmon()
        if f < 0:   # unreadable sample (empty sysfs read on the 8c platform): logged, not judged
            rows.append((round(time.time() - t0, 2), f, v, None, "noread"))
            time.sleep(0.1)
            continue
        vs = vstep(f, flat_mv) if f > 0 else None
        low = not (vs is not None and 1000 <= f <= cap and v >= vs - TOL)
        same = f == prev_f
        run_low = run_low + 1 if (low and same) else (1 if low else 0)
        run_abort = run_abort + 1 if (vs is not None and v < vs - ABORT_MV and same) else (
            1 if (vs is not None and v < vs - ABORT_MV) else 0)
        state = "ok" if not low else ("bad" if run_low >= LAG else "lag")
        rows.append((round(time.time() - t0, 2), f, v, vs, state))
        bad += state == "bad"
        lag += state == "lag"
        prev_f = f
        if run_abort >= LAG:
            aborted = True
            break
        time.sleep(0.1)
    if p.poll() is None:
        kill_session(p.pid, signal.SIGTERM)
        try:
            p.wait(10)
        except subprocess.TimeoutExpired:
            kill_session(p.pid, signal.SIGKILL)
    with open(os.path.join(out, "curvecheck.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["t_s", "sclk_mhz", "vddgfx_mv", "vstep_mv", "state"])
        w.writerows(rows)
    bins = {}
    for _, f, v, vs, _ok in rows:
        if vs is None:
            continue
        b = (f // 100) * 100
        n, m = bins.get(b, (0, 1e9))
        bins[b] = (n + 1, min(m, v - vs))
    hist = " ".join(f"{b}:{n}/{m:+d}" for b, (n, m) in sorted(bins.items()))
    if aborted:
        n_arm, n = gpu_state.restore()
        print(f"CURVE_BAD aborted (sample {ABORT_MV}+ mV under the step) -> restored CU {n_arm}->{n}; {hist}")
        sys.exit(2)
    if load == "memstep":
        txt = open(os.path.join(out, f"curvecheck_{load}.log"), errors="replace").read()
        cyc, errs = txt.count("cycle "), txt.count("Error found")
        print(f"memstep cycles={cyc} memtest_errors={errs} rc={p.returncode}")
        if errs or p.returncode not in (0, None):
            print("MEMSTEP_ERROR")
            sys.exit(3)
    print(f"{'CURVE_OK' if bad == 0 else 'CURVE_BAD'} load={load} samples={len(rows)} bad={bad} lag={lag} cap={cap} "
          f"flat={flat_mv} "
          f"rc={p.returncode} bins(MHz:n/min v-vstep mV) {hist}")
    sys.exit(0 if bad == 0 else 1)


if __name__ == "__main__":
    main()
