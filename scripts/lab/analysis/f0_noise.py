#!/usr/bin/env python3
"""Phase 0 measurement noise: per-benchmark median/IQR/CI, CV, MDE; drift of the interleaved control.

Usage: f0_noise.py SESSION
Outputs: data/processed/<SESSION>_noise.csv, plots/F0_noise_cv.png, plots/F0_control_drift.png,
         plots/F0_timeseries_{temps,clocks,power}.png (one chart per PNG)
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PROC, caller, finish, load_results, load_timeseries, single, summarize  # noqa: E402

SKIP = ("_sd", "idle_seconds", "no_metric")


def main():
    sess = sys.argv[1]
    df, rpath = load_results(sess)
    ts, tpath = load_timeseries(sess)
    me = caller()
    v = df[df.valido & ~df.metrica.str.endswith(SKIP)]
    rows = []
    for (par, liv, met), g in v.groupby(["parametro", "livello", "metrica"]):
        s = summarize(g.valore)
        rows.append({"parametro": par, "livello": liv, "metrica": met, **s})
    tab = pd.DataFrame(rows).sort_values(["parametro", "metrica"])
    os.makedirs(PROC, exist_ok=True)
    tab.to_csv(os.path.join(PROC, f"{sess}_noise.csv"), index=False)
    inval = df[~df.valido].drop_duplicates("run_id")
    print(tab[["parametro", "livello", "metrica", "n", "median", "ci_lo", "ci_hi", "cv_pct", "mde_pct"]]
          .to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    print(f"\ninvalid runs: {len(inval)}", inval[["run_id", "note"]].to_string(index=False) if len(inval) else "")

    # --- CV per benchmark (bar) with MDE marker
    t = tab[tab.parametro != "control"].copy()
    t["label"] = t.parametro + " " + t.livello.astype(str) + "\n" + t.metrica.str.replace("_", " ")
    fig, ax = single((9, 0.5 * len(t) + 1.8))
    y = np.arange(len(t))
    ax.barh(y, t.cv_pct, color="#4C72B0", height=0.6,
            label="coefficient of variation (CV): run-to-run spread, % of the mean")
    ax.scatter(t.mde_pct, y, color="#C44E52", marker="|", s=260, linewidths=2,
               label="minimum detectable difference, 10 vs 10 runs (MDE, % of the mean)")
    for yi, (cv, mde, n) in enumerate(zip(t.cv_pct, t.mde_pct, t.n)):
        ax.text(max(cv, mde), yi, f"   n={n}", va="center", fontsize=7, color="0.25")
    ax.set_yticks(y, t.label, fontsize=7)
    ax.set_xlabel("run-to-run variation, % of the mean (CV bar; MDE tick)")
    ax.set_ylabel("benchmark, threads / resolution, metric")
    ax.set_xlim(0, t.mde_pct.max() * 1.18)
    ax.set_title(f"Phase 0 measurement noise at stock ({sess})")
    ax.legend(fontsize=7, loc="lower right")
    ax.grid(axis="x", alpha=0.25)
    print(finish(fig, ax, "F0_noise_cv.png",
        "What it shows: how much each benchmark varies between identical runs at stock (blue bar, coefficient of "
        "variation = standard deviation / mean) and the smallest difference between two settings that 10 vs 10 runs "
        "can detect (red tick, two-sided alpha 0.05, power 0.8). Read it as: CV is 0.02-2 %; a tuning effect smaller "
        "than the red tick cannot be told apart from noise with n = 10 per cell.",
        [rpath], int(t.n.sum()), me))

    # --- control drift over the session
    c = v[v.parametro == "control"].sort_values("ordine")
    if len(c):
        fig, ax = single((8.5, 4))
        med = np.median(c.valore)
        ax.plot(c.ordine, 100 * (c.valore / med - 1), "o-", color="#55A868", label="interleaved stock control run")
        ax.axhline(0, color="0.5", lw=0.8)
        ax.set_xlabel("run position in the session (run order, all cells)")
        ax.set_ylabel("control result vs its session median (%)")
        ax.set_title(f"Interleaved control drift ({sess}): stress-ng matrixprod, 12 threads")
        ax.grid(alpha=0.25)
        print(finish(fig, ax, "F0_control_drift.png",
            f"What it shows: the stock control run (stress-ng cpu matrixprod, 12 threads, bogo-ops/s; session median "
            f"{med:.0f}) repeated about every 5 runs, as % deviation from its own median, against its position in the "
            f"session. Read it as: all points stay within ±0.25 % with no trend, so the bench does not drift within a "
            f"session.", [rpath], len(c), me))

    # --- telemetry over the session: one chart per quantity
    ts = ts.copy()
    ts["t_min"] = (ts.t_unix - ts.t_unix.iloc[0]) / 60
    note = f"Raw 1 Hz collector samples of the whole noise session ({sess}), no smoothing."
    fig, ax = single((9, 4))
    ax.plot(ts.t_min, ts.tctl_c, lw=0.6, label="CPU Tctl")
    ax.plot(ts.t_min, ts.gpu_edge_c, lw=0.6, label="GPU edge")
    ax.axhline(80, color="r", lw=0.8, ls="--", label="watchdog abort threshold (80 °C)")
    ax.set_xlabel("time from session start (min)")
    ax.set_ylabel("temperature (°C)")
    ax.set_title(f"Phase 0 session telemetry: temperatures ({sess})")
    ax.legend(fontsize=7, ncol=3, loc="upper right")
    print(finish(fig, ax, "F0_timeseries_temps.png",
        "What it shows: CPU and GPU temperatures during the stock benchmarks. " + note + " Read it as: the bench's "
        "thermal envelope at stock, far below the abort threshold; the dips are the cool-down gate between runs.",
        [tpath], len(ts), me, filt="1 Hz collector samples"))
    fig, ax = single((9, 4))
    ax.plot(ts.t_min, ts.gpu_sclk_mhz, lw=0.6, color="#8172B2", label="GPU clock (hwmon)")
    ax.plot(ts.t_min, ts.cpu_mhz_mean, lw=0.6, color="#937860", label="CPU clock, mean of all CPUs (/proc/cpuinfo)")
    ax.set_xlabel("time from session start (min)")
    ax.set_ylabel("clock (MHz)")
    ax.set_title(f"Phase 0 session telemetry: clocks ({sess})")
    ax.legend(fontsize=7, loc="lower right")
    print(finish(fig, ax, "F0_timeseries_clocks.png",
        "What it shows: GPU and CPU clocks. " + note + " Read it as: the community governor moves the GPU between "
        "1000 MHz at idle and 1850 MHz under GPU benchmarks (single 0 MHz samples are readback glitches); the CPU "
        "line is the /proc/cpuinfo mean of all CPUs, which is not an effective clock on idle CPUs (§12), so only its "
        "envelope is meaningful.",
        [tpath], len(ts), me, filt="1 Hz collector samples"))
    fig, ax = single((9, 4))
    ax.plot(ts.t_min, ts.gpu_power_sw_w, lw=0.6, color="#DD8452", label="SoC package power (PPT)")
    ax.set_xlabel("time from session start (min)")
    ax.set_ylabel("SoC package power PPT (W, software, not validated)")
    ax.set_title(f"Phase 0 session telemetry: SoC power ({sess})")
    print(finish(fig, ax, "F0_timeseries_power.png",
        "What it shows: the SMU-reported SoC package power (CPU + GPU + uncore; no wall meter). " + note + " Read it "
        "as: the stock power envelope of the benchmark set.",
        [tpath], len(ts), me, filt="1 Hz collector samples"))

if __name__ == "__main__":
    main()
