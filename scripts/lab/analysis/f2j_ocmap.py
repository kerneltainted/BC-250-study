#!/usr/bin/env python3
"""Phase 2.4b — CPU frequency x minimum-VID map (6 cores), from the per-step screening logs.

Usage: f2j_ocmap.py [UV_SESSION] [OC_SESSIONS comma-separated]   (default S25-F2j-cpuuv S28-F2j-cpuoc)
Inputs per session: uv/smu.jsonl, uv/steps.log, uv/f*_s*/readback_load.json, uv/f*_s*/7z.txt, timeseries.csv
Outputs: plots/F2j_cpu_vf_map.png, data/processed/F2j_cpu_vf_steps.csv
Each step = one validation pass (stress-ng cpu all --verify 180 s, matrix --verify 60 s, 7z b, STREAM, kernel log):
"minimum passing VID" is a screening result per frequency, not a stability proof (Phase 4 soak pending).
VID = SMU readback under a 12-thread matrixprod load (extra voltage disabled, F-VID scale applied). It is the
COMMANDED VID code (SVI2 6.25 mV grid), not a measured die voltage (load-line droop unknown). The collector column
gpu_vddnb_mv (amdgpu hwmon in1) tracks the same CPU VID: its median / min over the step window are reported as
vid_hw_med_mv / vid_hw_min_mv (review 2026-11-08 I2).
Stock reference: ~1140 mV at 3500 MHz with extra voltage enabled (S26/S27 readback).
"""
import json
import os
import re
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import multi, save_multi, PROC, RAW, caller, footer, save  # noqa: E402

STOCK_MV = 1140


def steps(sess):
    d = os.path.join(RAW, sess, "uv")
    recs = [json.loads(x) for x in open(os.path.join(d, "smu.jsonl"))]
    applies = [r for r in recs if r["cmd"] == "apply"]
    verdict = {}
    log_txt = open(os.path.join(d, "steps.log")).read()
    for line in log_txt.splitlines():
        m = re.search(r"(f\d+_s-?\d+) (PASS|FAIL)(.*)", line)
        if m:
            verdict[m[1]] = (m[2], m[3].strip(" :()"))
    ts = pd.read_csv(os.path.join(RAW, sess, "timeseries.csv"), low_memory=False)
    for c in ("t_unix", "tctl_c", "board_t3_c", "gpu_vddnb_mv"):
        ts[c] = pd.to_numeric(ts[c], errors="coerce")
    rows = []
    for i, a in enumerate(applies):
        f, sc = int(a["args"][0]), int(a["args"][1])
        tag = f"f{f}_s{sc}"
        t0 = a["t"]
        t1 = applies[i + 1]["t"] if i + 1 < len(applies) else t0 + 330
        w = ts[(ts.t_unix >= t0) & (ts.t_unix < t1)]
        p = os.path.join(d, tag, "readback_load.json")
        rb = json.load(open(p))["before"] if os.path.exists(p) else {"cpu_vid_mv": np.nan, "core_mhz": [np.nan]}
        z = os.path.join(d, tag, "7z.txt")
        tot = re.search(r"^Tot:\s+\d+\s+\d+\s+(\d+)", open(z).read(), re.M) if os.path.exists(z) else None
        v, why = verdict.get(tag, ("?", ""))
        if v == "?" and i == len(applies) - 1 and "finished" not in log_txt:
            v, why = "HANG", "board hang, no verdict (power cycle)"
        rows.append({"session": sess, "freq_mhz": f, "scale": sc, "est_vid_mv": a.get("est_vid_mv"),
                     "vid_load_mv": rb["cpu_vid_mv"], "min_active_core_mhz": sorted(rb["core_mhz"])[-6]
                     if len(rb["core_mhz"]) >= 6 else np.nan, "verdict": v, "fail_reason": why,
                     "vid_hw_med_mv": w.gpu_vddnb_mv[w.gpu_vddnb_mv > 900].median(),
                     "vid_hw_min_mv": w.gpu_vddnb_mv[w.gpu_vddnb_mv > 900].min(),
                     "tctl_max_c": w.tctl_c.max(), "vrm_max_c": w.board_t3_c.max(),
                     "7z_total_mips": float(tot[1]) if tot else np.nan})
    return pd.DataFrame(rows)


def main():
    me = caller()
    uv = sys.argv[1] if len(sys.argv) > 1 else "S25-F2j-cpuuv"
    oc = sys.argv[2] if len(sys.argv) > 2 else "S28-F2j-cpuoc"
    t = pd.concat([steps(s) for s in [uv] + oc.split(",")], ignore_index=True)
    os.makedirs(PROC, exist_ok=True)
    t.to_csv(os.path.join(PROC, "F2j_cpu_vf_steps.csv"), index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(t.drop(columns=["session", "est_vid_mv"]).to_string(index=False))
    ok = t[t.verdict == "PASS"]
    best = ok.loc[ok.groupby("freq_mhz").vid_load_mv.idxmin()].sort_values("freq_mhz")
    # edge searched = a failing step exists at this frequency; otherwise the descent was stopped by a bound
    # (VID floor / predicted edge + margin / SMIN) and the point is only an upper bound of the minimum VID
    failed = set(t[t.verdict.isin(["FAIL", "HANG"])].freq_mhz)
    best["edge_searched"] = best.freq_mhz.isin(failed)
    print("minimum passing VID per frequency:\n", best[["freq_mhz", "scale", "vid_load_mv", "edge_searched",
                                                         "tctl_max_c", "7z_total_mips"]].to_string(index=False))

    figs, axs = multi(3, (7.5, 4.8))
    ax = axs[0]
    for f, g in t.groupby("freq_mhz"):
        gp, gf, gh = g[g.verdict == "PASS"], g[g.verdict == "FAIL"], g[g.verdict == "HANG"]
        ax.scatter(np.full(len(gp), f), gp.vid_load_mv, s=14, color="0.7", zorder=2)
        ax.scatter(np.full(len(gf), f), gf.vid_load_mv, marker="x", s=40, color="#C44E52", zorder=3)
        ax.scatter(np.full(len(gh), f), gh.vid_load_mv, marker="v", s=46, color="#C44E52", zorder=3)
    be, bb = best[best.edge_searched], best[~best.edge_searched]
    ax.plot(be.freq_mhz, be.vid_load_mv, "-", color="#4C72B0", lw=1.8, zorder=4)  # line only through searched edges
    ax.scatter(be.freq_mhz, be.vid_load_mv, s=40, color="#4C72B0", zorder=5,
               label="minimum passing VID, next step failed (1 pass/step)")
    ax.scatter(bb.freq_mhz, bb.vid_load_mv, s=40, facecolor="white", edgecolor="#4C72B0", lw=1.5, zorder=5,
               label="lowest VID tested (descent stopped by a safety bound)")
    for _, r in best.iterrows():
        ax.annotate(f"{r.vid_load_mv:.0f}", (r.freq_mhz, r.vid_load_mv), xytext=(-8, 3), textcoords="offset points",
                    ha="right", fontsize=7, color="0.3")
    ax.scatter([3500], [STOCK_MV], marker="D", s=40, color="0.2", zorder=5, label=f"stock 3500 MHz (~{STOCK_MV} mV, extra voltage ON: not comparable)")
    ax.scatter([], [], s=14, color="0.7", label="other passing steps")
    ax.scatter([], [], marker="x", s=40, color="#C44E52", label="failed step: verify / checksum error")
    ax.scatter([], [], marker="v", s=46, color="#C44E52", label="failed step: total board hang (power cycle)")
    ax.axhline(1250, color="0.5", ls=":", lw=0.9)
    ax.text(t.freq_mhz.max(), 1244, "VCAP 1250 mV (project)", fontsize=7, color="0.4", va="top", ha="right")
    ax.set_ylim(top=1430)
    ax.set_xlabel("CPU max boost clock (MHz)")
    ax.set_ylabel("commanded CPU VID under 12-thread load (mV)")
    ax.set_title("minimum stable VID per boost clock (screening, 1 pass per step)", fontsize=10)
    ax.grid(color="0.92", lw=0.6)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    ax.set_xlim(t.freq_mhz.min() - 70, t.freq_mhz.max() + 40)
    ax = axs[1]
    tm = ok.groupby("freq_mhz")[["tctl_max_c", "vrm_max_c"]].max().reset_index()
    ax.plot(tm.freq_mhz, tm.tctl_max_c, "o-", color="#DD8452", lw=1.6, ms=5, label="Tctl max, any passing step")
    ax.plot(best.freq_mhz, best.tctl_max_c, "o", mfc="white", color="#DD8452", ms=5, label="Tctl max at minimum-VID step")
    ax.plot(tm.freq_mhz, tm.vrm_max_c, "s--", color="0.45", lw=1.2, ms=4, label="VRM MOS max (Super I/O)")
    ax.axhline(75, color="#C44E52", ls=":", lw=0.9)
    ax.text(best.freq_mhz.max(), 74.5, "watchdog abort 75 °C", fontsize=7, color="#C44E52", ha="right", va="top")
    ax.set_xlabel("CPU max boost clock (MHz)")
    ax.set_ylabel("°C (collector 1 Hz, step window)")
    ax.set_title("temperature during validation (collector 1 Hz)", fontsize=10)
    ax.grid(color="0.92", lw=0.6)
    ax.legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(0, 0.92))
    ax = axs[2]
    ax.plot(best.freq_mhz, best["7z_total_mips"] / 1e3, "o-", color="0.3", lw=1.6, ms=5)
    ax.set_xlabel("CPU max boost clock (MHz)")
    ax.set_ylabel("7z total rating (k MIPS)")
    ax.set_title("7z at the minimum-VID point (n=1 per point, screening)", fontsize=10)
    ax.grid(color="0.92", lw=0.6)
    save_multi(figs, axs, ['F2j_cpu_vf_map_vid.png', 'F2j_cpu_vf_map_temp.png', 'F2j_cpu_vf_map_7z.png'], [os.path.join(RAW, s, "uv/steps.log") for s in [uv] + oc.split(",")], len(t), me, context="CPU frequency x minimum VID, 6 cores (GPU governor stopped, extra voltage off)")


if __name__ == "__main__":
    main()
