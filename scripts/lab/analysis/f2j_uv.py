#!/usr/bin/env python3
"""Phase 2.4a — CPU undervolt descent at stock clock (3500 MHz), one board, one pass per step.

Usage: f2j_uv.py [SESSION]   (default S25-F2j-cpuuv)
Inputs: data/raw/SESSION/uv/smu.jsonl (SMU apply/status/restore records), uv/steps.log (PASS/FAIL),
        uv/f*_s*/readback_load.json (VID + core clocks under 12-thread matrixprod), uv/f*_s*/7z.txt,
        timeseries.csv (collector 1 Hz: Tctl, CPU MHz).
Outputs: plots/F2j_uv_descent.png, data/processed/F2j_uv_steps.csv
Each step = 1 validation pass (~5 min: stress-ng cpu all --verify 180 s, matrix --verify 60 s, 7z b, STREAM):
a PASS is a screening result, not a stability proof (Phase 4 soak pending).
"""
import glob
import json
import os
import re
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import multi, save_multi, PROC, RAW, caller, footer, save  # noqa: E402


def main():
    me = caller()
    sess = sys.argv[1] if len(sys.argv) > 1 else "S25-F2j-cpuuv"
    d = os.path.join(RAW, sess, "uv")
    recs = [json.loads(x) for x in open(os.path.join(d, "smu.jsonl"))]
    applies = [r for r in recs if r["cmd"] == "apply"]
    verdict = {}
    for line in open(os.path.join(d, "steps.log")):
        m = re.search(r"(f\d+_s-?\d+) (PASS|FAIL)(.*)", line)
        if m:
            verdict[m[1]] = (m[2], m[3].strip(" :()"))
    ts = pd.read_csv(os.path.join(RAW, sess, "timeseries.csv"))
    for c in ("t_unix", "tctl_c", "cpu_mhz_mean"):
        ts[c] = pd.to_numeric(ts[c], errors="coerce")
    rows = []
    for i, a in enumerate(applies):
        f, sc = int(a["args"][0]), int(a["args"][1])
        tag = f"f{f}_s{sc}"
        t0 = a["t"]
        t1 = applies[i + 1]["t"] if i + 1 < len(applies) else t0 + 330
        w = ts[(ts.t_unix >= t0) & (ts.t_unix < t1)]
        rb = json.load(open(os.path.join(d, tag, "readback_load.json")))["before"]
        z = os.path.join(d, tag, "7z.txt")
        tot = re.search(r"^Tot:\s+\d+\s+\d+\s+(\d+)", open(z).read(), re.M) if os.path.exists(z) else None
        v, why = verdict.get(tag, ("?", ""))
        rows.append({"freq_mhz": f, "scale": sc, "est_vid_mv": a["est_vid_mv"], "vid_load_mv": rb["cpu_vid_mv"],
                     "active_core_mhz": sorted(rb["core_mhz"])[-1], "verdict": v, "fail_reason": why,
                     "tctl_max_c": w.tctl_c.max(), "tctl_p95_c": w.tctl_c.quantile(0.95),
                     "7z_total_mips": float(tot[1]) if tot else np.nan})
    t = pd.DataFrame(rows)
    os.makedirs(PROC, exist_ok=True)
    t.to_csv(os.path.join(PROC, "F2j_uv_steps.csv"), index=False)
    print(t.to_string(index=False))

    figs, axs = multi(3, (7.5, 4.8))
    ax = axs[0]
    ok, ko = t[t.verdict == "PASS"], t[t.verdict == "FAIL"]
    ax.plot(t.scale, t.est_vid_mv, ":", color="0.6", lw=1.2, label="upstream VID model (bc250_detect)")
    ax.plot(ok.scale, ok.vid_load_mv, "o-", color="#4C72B0", ms=6, lw=1.6, label="measured VID under load, PASS")
    ax.plot(ko.scale, ko.vid_load_mv, "X", color="#C44E52", ms=10, label="FAIL (" + "; ".join(ko.fail_reason) + ")")
    for _, r in t.iterrows():
        ax.annotate(f"{r.vid_load_mv:.0f}", (r.scale, r.vid_load_mv), xytext=(0, 6), textcoords="offset points",
                    ha="center", fontsize=7, color="0.3")
    ax.set_xlabel("F-VID curve scale (SMU msg 0x50), 3500 MHz boost cap")
    ax.set_ylabel("CPU VID (mV, SMU readback, 12-thread load)")
    ax.set_title("CPU undervolt descent at stock clock (1 pass per step)", fontsize=10)
    ax.invert_xaxis()
    ax.grid(color="0.92", lw=0.6)
    ax.legend(fontsize=7, frameon=False, loc="lower left")
    ax = axs[1]
    ax.plot(t.scale, t.tctl_max_c, "o-", color="#DD8452", ms=5, lw=1.6, label="Tctl max in step window")
    ax.set_xlabel("F-VID curve scale")
    ax.set_ylabel("Tctl (°C, collector 1 Hz)")
    ax.invert_xaxis()
    ax.grid(color="0.92", lw=0.6)
    ax.legend(fontsize=7, frameon=False, loc="lower left")
    ax.set_title("Tctl per step", fontsize=10)
    ax = axs[2]
    ax.plot(t.scale, t["7z_total_mips"] / 1e3, "s-", color="0.4", ms=5, lw=1.4)
    ax.set_xlabel("F-VID curve scale")
    ax.set_ylabel("7z total rating (k MIPS, 1 run per step)")
    ax.set_ylim(0, 60)
    ax.invert_xaxis()
    ax.grid(color="0.92", lw=0.6)
    ax.set_title("throughput per step (screening, n=1)", fontsize=10)
    save_multi(figs, axs, ['F2j_uv_descent_vid.png', 'F2j_uv_descent_tctl.png', 'F2j_uv_descent_7z.png'], [os.path.join(d, "smu.jsonl"), os.path.join(d, "steps.log"), os.path.join(RAW, sess, "timeseries.csv")],
           len(t), me, context="CPU undervolt descent at 3500 MHz (GPU governor stopped)")


if __name__ == "__main__":
    main()
