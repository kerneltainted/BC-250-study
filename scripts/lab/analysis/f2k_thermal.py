#!/usr/bin/env python3
"""8c CPU thermal envelope: sustained vs burst limit per
operating point, from cpu_thermal_probe.sh.

Usage: f2k_thermal.py SESSION [SOFT_C=78] [ABORT_C=80]
Input: data/raw/<SESSION>/thermal/<tag>/probe.csv (t_s, tctl_c, ppt_w; 1 Hz; tag = f<MHz>_s<scale>_t<smu temp>),
       readback_load.json (commanded VID under load), stress.log (stress-ng --verify verdict).
Each point: all-core stress-ng matrixprod (16 threads, --verify) from Tctl <= 45 C for up to SECONDS; the probe
stops itself at SOFT_C. Per point: completed?, time to 70 / 75 / SOFT C, plateau (median of the last 60 s if
completed), max, PPT (median of the last 60 s), verify.
'Sustained' = completes the window with plateau <= 75 C (5 C under the 80 C abort); 'burst' = time to SOFT_C.
Outputs: data/processed/F2k_thermal_points.csv, plots/F2k_thermal_envelope.png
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
from common import PROC, RAW, caller, footer, multi, save, save_multi  # noqa: E402

CMAP = plt.get_cmap("viridis")


def t_to(t, T, lim):
    hit = np.nonzero(T >= lim)[0]
    return float(t[hit[0]]) if len(hit) else np.nan


def main():
    me = caller()
    s = sys.argv[1]
    soft = float(sys.argv[2]) if len(sys.argv) > 2 else 78.0
    abort_c = float(sys.argv[3]) if len(sys.argv) > 3 else 80.0
    rows, traces = [], {}
    for d in sorted(glob.glob(os.path.join(RAW, s, "thermal", "f*_s*_t*"))):
        tag = os.path.basename(d)
        m = re.match(r"f(\d+)_s(-?\d+)_t(\d+)", tag)
        f, sc, st = int(m[1]), int(m[2]), int(m[3])
        p = pd.read_csv(os.path.join(d, "probe.csv"))
        if len(p) < 10:
            continue
        t, T = p.t_s.to_numpy(float), p.tctl_c.to_numpy(float)
        ppt = pd.to_numeric(p.ppt_w, errors="coerce").to_numpy()
        try:
            vid = json.load(open(os.path.join(d, "readback_load.json"))).get("before", {}).get("cpu_vid_mv")
        except (OSError, ValueError):
            vid = None
        log = open(os.path.join(d, "stress.log"), errors="replace").read() if os.path.exists(
            os.path.join(d, "stress.log")) else ""
        verify = "ok" if "failed: 0" in log and "fail:" not in log.lower() else "FAIL/none"
        dur = t[-1]
        last = t >= dur - 60
        stopped = T.max() >= soft
        r = {"tag": tag, "mhz": f, "scale": sc, "smu_temp": st, "vid_mv": vid, "dur_s": dur, "soft_stop": stopped,
             "t_to_70": t_to(t, T, 70), "t_to_75": t_to(t, T, 75), "t_to_soft": t_to(t, T, soft),
             "tctl_max": T.max(), "plateau_last60": np.median(T[last]) if not stopped else np.nan,
             "ppt_last60": np.nanmedian(ppt[last]), "verify": verify}
        r["class"] = ("sustained" if not stopped and r["plateau_last60"] <= abort_c - 5 else
                      "burst-only" if stopped else "sustained>75")
        rows.append(r)
        traces[tag] = (f, sc, vid, t, T)
    tab = pd.DataFrame(rows).sort_values(["mhz", "scale"])
    os.makedirs(PROC, exist_ok=True)
    tab.to_csv(os.path.join(PROC, "F2k_thermal_points.csv"), index=False)
    with pd.option_context("display.width", 220):
        print(tab.to_string(index=False, float_format=lambda v: f"{v:.4g}"))

    figs, axs = multi(2, (8, 5))
    a1, a2 = axs
    keys = list(tab.tag)
    for i, k in enumerate(keys):
        f, sc, vid, t, T = traces[k]
        col = CMAP(i / max(1, len(keys) - 1) * 0.9)
        a1.plot(t / 60, T, color=col, lw=1.3, label=f"{f} MHz / scale {sc} (VID {vid} mV)")
    a1.axhline(abort_c, color="#C44E52", lw=0.9)
    a1.axhline(abort_c - 5, color="0.5", ls="--", lw=0.8)
    a1.axhline(soft, color="#DD8452", ls=":", lw=0.9)
    a1.text(0.01, abort_c + 0.3, f"watchdog abort {abort_c:.0f} °C", color="#C44E52", fontsize=7,
            transform=a1.get_yaxis_transform())
    a1.text(0.01, abort_c - 4.7, f"sustained limit {abort_c - 5:.0f} °C", color="0.4", fontsize=7,
            transform=a1.get_yaxis_transform())
    a1.text(0.55, soft + 0.3, f"probe soft stop {soft:.0f} °C", color="#DD8452", fontsize=7,
            transform=a1.get_yaxis_transform())
    a1.set_xlabel("time under all-core matrixprod, 16 threads (min)")
    a1.set_ylabel("CPU Tctl (°C, 1 Hz)")
    a1.set_title("A — Tctl from cold (≤ 45 °C) per operating point", fontsize=9)
    a1.legend(fontsize=6.8, frameon=False, loc="lower right")
    a1.grid(color="0.92", lw=0.6)
    # B: plateau (or max at soft stop) vs PPT
    for i, r in enumerate(tab.itertuples()):
        col = CMAP(i / max(1, len(keys) - 1) * 0.9)
        if r.soft_stop:
            a2.scatter(r.ppt_last60, r.tctl_max, marker="^", s=50, color=col, zorder=3)
            a2.annotate(f"{r.mhz}/{r.scale}: {soft:.0f} °C in {r.t_to_soft:.0f} s", (r.ppt_last60, r.tctl_max),
                        textcoords="offset points", xytext=(-6, 6), fontsize=6.5, ha="right")
        else:
            a2.scatter(r.ppt_last60, r.plateau_last60, s=44, color=col, zorder=3)
            a2.annotate(f"{r.mhz}/{r.scale}", (r.ppt_last60, r.plateau_last60), textcoords="offset points",
                        xytext=(5, -3), fontsize=6.5)
    a2.axhline(abort_c - 5, color="0.5", ls="--", lw=0.8)
    a2.axhline(abort_c, color="#C44E52", lw=0.9)
    a2.set_xlabel("SoC package PPT, last 60 s (W, software, not validated)")
    a2.set_ylabel("Tctl plateau, last 60 s (●) or max at soft stop (▲) (°C)")
    a2.set_title("B — sustained (●) vs burst-only (▲) points", fontsize=9)
    a2.grid(color="0.92", lw=0.6)
    for a in axs:
        a.set_title(a.get_title()[4:] if a.get_title()[1:4] == " — " else a.get_title(), fontsize=9)
    print("\n".join(save_multi(figs, axs, ["F2k_thermal_tctl_time.png", "F2k_thermal_plateau_vs_power.png"],
                               [os.path.join(RAW, s, "thermal")], len(tab), me,
                               filt="one run per point (n = 1); stress-ng --verify verdict per point in the CSV",
                               context=f"8-core CPU thermal envelope, AIO cooler, ambient ~17 °C not measured ({s})")))


if __name__ == "__main__":
    main()
