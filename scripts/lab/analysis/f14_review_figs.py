#!/usr/bin/env python3
"""Figures added for the revision of 2026-11-16 (short paper and technical report). No new measurement: every figure
is drawn from tables that other scripts regenerate from data/raw.

Usage: f14_review_figs.py        (run after f2b_vf_map.py, f2g_gpu_hi.py, f7_gpusweep.py and f10_gfxqual.py)
Input: data/processed/F2b_vf_steps.csv, F2g_gpu_hi_steps.csv, F7_gpusweep_points.csv, F10_gfxqual.csv
Outputs: plots/F14a_gpu_vf_screening.png, plots/F14b_gpusweep_indexed.png, plots/F14c_gfx_hang_cp.png,
         data/processed/F14a_gpu_vf_screening.csv, data/processed/F14b_gpusweep_indexed.csv
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PROC, RAW, caller, finish, single  # noqa: E402

C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]


def raw(*sessions):
    return [os.path.join(RAW, s, "results.csv") for s in sessions]


def vf_screening():
    lo = pd.read_csv(os.path.join(PROC, "F2b_vf_steps.csv"))
    lo = lo[lo["cu"] == 40]
    hi = pd.read_csv(os.path.join(PROC, "F2g_gpu_hi_steps.csv"))
    rows = []
    for mhz, g in lo.groupby("mhz"):
        ok = g[g["valid"] & ~g["memtest_fail"]]["mv"]
        bad = g[g["memtest_fail"]]["mv"]
        rows.append({"mhz": int(mhz), "lowest_pass_mv": int(ok.min()),
                     "highest_fail_mv": int(bad.max()) if len(bad) else np.nan, "sessions": "S13/S14", "path": "pp_od"})
    for mhz, g in hi.groupby("mhz"):
        step = g.groupby("mv")["valid"].all()
        fails = [mv for mv, v in step.items() if not v and mv < step[step].index.min()]
        rows.append({"mhz": int(mhz), "lowest_pass_mv": int(step[step].index.min()),
                     "highest_fail_mv": max(fails) if fails else np.nan, "sessions": "S57", "path": "SMU"})
    t = pd.DataFrame(rows).sort_values("mhz")
    t["operating_mv"] = t["lowest_pass_mv"] + 25
    t.to_csv(os.path.join(PROC, "F14a_gpu_vf_screening.csv"), index=False)
    print(t.to_string(index=False))
    fig, ax = single()
    ax.plot(t["mhz"], t["operating_mv"], "o-", color=C[0], lw=2, label="operating point (lowest pass + 25 mV)")
    ax.plot(t["mhz"], t["lowest_pass_mv"], "s--", color=C[2], lw=1.5, label="lowest passing step (single pass)")
    f = t.dropna(subset=["highest_fail_mv"])
    ax.plot(f["mhz"], f["highest_fail_mv"], "x", color=C[1], ms=9, mew=2, ls="none",
            label="highest failing step (memtest_vulkan error)")
    ax.axvline(2000, color="0.5", ls=":", lw=1)
    ax.text(2005, 705, "driver limit\n2000 MHz", fontsize=8, color="0.3", va="bottom")
    ax.axhline(725, color="0.75", lw=1)
    ax.text(1005, 728, "lowest voltage tested at 40 CU (725 mV)", fontsize=7.5, color="0.4")
    ax.set_xlabel("GPU clock, SCLK (MHz)")
    ax.set_ylabel("requested GPU voltage, VDDGFX (mV)")
    ax.set_title("GPU voltage-frequency screening edges at 40 CU, 1000-2200 MHz")
    ax.set_ylim(700, 1000)
    ax.legend(fontsize=8, loc="upper left")
    finish(fig, ax, "F14a_gpu_vf_screening.png",
           "What it shows: for each GPU clock at 40 CU, the lowest voltage step that passed the compute screening "
           "sequence (memtest_vulkan, vkpeak, llama-bench), the highest step that failed it, and the operating point "
           "used afterwards (lowest pass + 25 mV). 25 mV steps, one pass per step.\n"
           "Read it as: these are screening edges, not stability limits: a step that passes once can fail later, and "
           "graphics was not part of the sequence. Up to 1500 MHz no failing step exists (725 mV was the lowest "
           "voltage tested). Points up to 2000 MHz: S13/S14 through the driver; 2100 and 2200 MHz: S57 through the SMU.",
           raw("S13-F2b-vf40", "S14-F2b-vf", "S57-F2g-gpuhi"), int(lo["runs"].sum()) + len(hi), caller(),
           filt="all steps, valid and failed")


def sweep_indexed():
    p = pd.read_csv(os.path.join(PROC, "F7_gpusweep_points.csv")).sort_values("mhz")
    ref = p[p["mhz"] == 1500].iloc[0]
    cols = [("vkpeak_med", "vkpeak fp32 vec4 (throughput)", "o-", C[0]),
            ("llama_pp_med", "llama pp512 (throughput)", "s-", C[2]),
            ("llama_tg_med", "llama tg128 (throughput)", "^-", C[4]),
            ("vkpeak_ppt", "SoC PPT under vkpeak (SMU-reported)", "o--", C[1]),
            ("llama_tg_ppt", "SoC PPT in the tg128 phase (SMU-reported)", "^--", C[3])]
    out = pd.DataFrame({"mhz": p["mhz"], "mv": p["mv"]})
    fig, ax = single()
    for col, lab, st, c in cols:
        out[col + "_idx"] = 100 * p[col] / ref[col]
        ax.plot(p["mhz"], out[col + "_idx"], st, color=c, lw=1.8, label=lab)
    out.to_csv(os.path.join(PROC, "F14b_gpusweep_indexed.csv"), index=False)
    print(out.round(1).to_string(index=False))
    ax.axvline(2000, color="0.5", ls=":", lw=1)
    ax.text(2005, 62, "driver limit", fontsize=8, color="0.3")
    ax.axhline(100, color="0.8", lw=1)
    ax.set_xlabel("GPU clock cap (MHz), each point at its own screened voltage")
    ax.set_ylabel("value relative to the 1500 MHz point (%)")
    ax.set_title("Throughput and SMU-reported power against the GPU clock cap (S63, 40 CU)")
    ax.legend(fontsize=8, loc="upper left")
    finish(fig, ax, "F14b_gpusweep_indexed.png",
           "What it shows: medians of the GPU sweep S63 (n = 5 per point and workload, one boot), each series divided "
           "by its value at 1500 MHz. Solid lines are throughput, dashed lines are SoC package power.\n"
           "Read it as: above 1500 MHz the power lines rise faster than the throughput lines, and tg128 flattens. "
           "Power is SMU-reported SoC package power (PPT), not validated against a wall meter.",
           raw("S63-F7-gpusweep"), int(p["vkpeak_n"].sum() + p["llama_tg_n"].sum()), caller())


def hang_cp():
    t = pd.read_csv(os.path.join(PROC, "F10_gfxqual.csv"))
    order = ["stock_community", "graphics_point", "e1_gpu2200_cpu3500", "e1_gpu2000_cpu3700", "max_sustained"]
    name = {"stock_community": "Stock-community", "graphics_point": "CPU 3500/-25 + GPU 2000@900",
            "e1_gpu2200_cpu3500": "CPU 3500/-25 + GPU 2200@975", "e1_gpu2000_cpu3700": "CPU 3700/-30 + GPU 2000@900",
            "max_sustained": "CPU 3700/-30 + GPU 2200@975"}
    t = t.set_index("profile").loc[order]
    fig, ax = single((8, 4.2))
    y = np.arange(len(t))[::-1]
    p = 100 * t["hangs"] / t["runs"]
    ax.errorbar(p, y, xerr=[p - 100 * t["cp95_lo"], 100 * t["cp95_hi"] - p], fmt="o", color=C[0], capsize=4, lw=1.8,
                label="observed share of runs that hung, with 95 % Clopper-Pearson interval")
    for yi, r in zip(y, t.itertuples()):
        ax.text(100 * r.cp95_hi + 0.5, yi, f"{r.hangs}/{r.runs} runs, upper bound {100 * r.cp95_hi:.1f} %",
                va="center", fontsize=8)
    ax.set_yticks(y, [name[i] for i in t.index], fontsize=8.5)
    ax.set_xlim(-0.5, 40)
    ax.set_ylim(-0.6, len(t) - 0.4)
    ax.set_xlabel("total hangs per vkmark run (%)")
    ax.set_ylabel("CPU point + GPU point (flat curve)")
    ax.set_title("Total hangs in vkmark runs, by configuration (S57-S85)")
    ax.legend(fontsize=8, loc="upper right")
    finish(fig, ax, "F14c_gfx_hang_cp.png",
           "What it shows: for each configuration, the number of vkmark runs that ended in a total hang over the "
           "number of runs, with the exact 95 % Clopper-Pearson interval of the per-run hang probability.\n"
           "Read it as: the intervals overlap, so the counts do not separate the configurations. The intervals "
           "assume independent runs; the runs came from a few boots (2 to 4 proven boot epochs per configuration), so they are "
           "optimistic. The cause of the hangs is unresolved.",
           raw("S57-F2g-gpuhi", "S60-F5-best", "S69-F9-burn", "S73-F10-gfxhang-a", "S74-F10-gfxhang-b",
               "S77-F10-gfxqual60", "S79-F10-gfxqual60", "S80-F9d-burn-gfxpoint", "S81-F10-e1-cpugpu",
               "S84-F10-e1b-cpugpu", "S85-F9d-burn-gfxpoint2"), int(t["runs"].sum()), caller(),
           filt="completed vkmark runs plus the runs in progress at a hang")


if __name__ == "__main__":
    vf_screening()
    sweep_indexed()
    hang_cp()
