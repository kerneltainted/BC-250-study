#!/usr/bin/env python3
"""Between-boot replication of the same cell (review: n = 10 in one boot estimates the within-session variance only).

The same condition and benchmark were measured in several sessions. Sessions are grouped in *boot epochs*: an epoch
starts at a reboot that the raw data prove (core-unlock sessions, the cold-boot session, a change of the online CPU
count, the power cycle after a hang; `data/raw/<S>/env.json`, session registry). Two sessions in different epochs
ran on different boots for certain; two sessions in the same epoch may share a boot (no boot id was recorded).

Usage: f13_crossboot.py
Input: data/raw/<S>/results.csv (valido == true)
Outputs: data/processed/F13_crossboot_sessions.csv (one row per cell, metric and session),
         data/processed/F13_crossboot.csv (one row per cell and metric: spread of the session medians between
         epochs against the within-session spread), plots/F13_crossboot_range.png
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PROC, caller, finish, load_results, single  # noqa: E402

# Boot epochs proven by the raw data (see the docstring). S85 spans two boots (operator power cycle, 1.5 h gap).
EPOCH = {"S39": "E2", "S42": "E2", "S45": "E2", "S46": "E2", "S50": "E3", "S51a": "E4", "S60": "E6", "S62": "E6",
         "S63": "E6", "S67": "E6", "S68": "E7", "S72": "E7", "S73": "E7", "S79": "E8", "S80": "E8",
         "S85a": "E10", "S85b": "E11"}
VK, PP, TG = "vkpeak_fp32_vec4_G", "llama_pp512_tok_s", "llama_tg128_tok_s"
MP, Z7, VM, GL = "cpu_bogo_ops_s", "7z_total_mips", "vkmark_score", "glmark2_score"
# cell -> metric -> [(session dir, run-id prefix, part)]; part "a"/"b" splits S85 at its power cycle
S85 = "S85-F9d-burn-gfxpoint2"
CELLS = {
    "Stock-community, 8c": {
        VK: [("S42-F3-gpu8g", "F3-base-vkpeak"), ("S46-F3-profiles", "F3-base-vkpeak"), ("S60-F5-best", "F5-base-vkpeak")],
        PP: [("S42-F3-gpu8g", "F3-base-llama"), ("S46-F3-profiles", "F3-base-llama"), ("S60-F5-best", "F5-base-llama"),
             ("S62-F6-contend", "F6-llama-none"), ("S68-F8b-llamabuild", "F8b-base-b12111")],
        TG: [("S42-F3-gpu8g", "F3-base-llama"), ("S46-F3-profiles", "F3-base-llama"), ("S60-F5-best", "F5-base-llama"),
             ("S62-F6-contend", "F6-llama-none"), ("S68-F8b-llamabuild", "F8b-base-b12111")],
        MP: [("S39-F2k-8cbase", "F2k-base8c-mpall"), ("S45-F2k-8cuvmeas", "F2k-base-mpall"),
             ("S46-F3-profiles", "F3-base-mpall"), ("S60-F5-best", "F5-base-cpu-mp-16")],
        Z7: [("S39-F2k-8cbase", "F2k-base8c-7zall"), ("S45-F2k-8cuvmeas", "F2k-base-7zall"),
             ("S46-F3-profiles", "F3-base-7zall"), ("S60-F5-best", "F5-base-7z-16")],
        VM: [("S60-F5-best", "F5-base-vkmark"), ("S73-F10-gfxhang-a", "F10-vkmark-base")],
    },
    "GPU 1500@750, 40 CU": {
        VK: [("S42-F3-gpu8g", "F3-g1500_40-vkpeak"), ("S46-F3-profiles", "F3-eff-vkpeak"), ("S63-F7-gpusweep", "F7-g1500-vkpeak")],
        PP: [("S42-F3-gpu8g", "F3-g1500_40-llama"), ("S46-F3-profiles", "F3-eff-llama"), ("S63-F7-gpusweep", "F7-g1500-llama")],
        TG: [("S42-F3-gpu8g", "F3-g1500_40-llama"), ("S46-F3-profiles", "F3-eff-llama"), ("S63-F7-gpusweep", "F7-g1500-llama")],
    },
    "GPU 1850@850, 40 CU": {
        VK: [("S42-F3-gpu8g", "F3-g1850_40-vkpeak"), ("S46-F3-profiles", "F3-bal-vkpeak"),
             ("S63-F7-gpusweep", "F7-g1850-vkpeak"), ("S72-F9c-burn-balanced", "F9c-vkpeak")],
        PP: [("S42-F3-gpu8g", "F3-g1850_40-llama"), ("S46-F3-profiles", "F3-bal-llama"),
             ("S63-F7-gpusweep", "F7-g1850-llama"), ("S72-F9c-burn-balanced", "F9c-llama")],
        TG: [("S42-F3-gpu8g", "F3-g1850_40-llama"), ("S46-F3-profiles", "F3-bal-llama"),
             ("S63-F7-gpusweep", "F7-g1850-llama"), ("S72-F9c-burn-balanced", "F9c-llama")],
    },
    "GPU 2000@900, 40 CU": {
        VK: [("S42-F3-gpu8g", "F3-g2000_40-vkpeak"), ("S63-F7-gpusweep", "F7-g2000-vkpeak"),
             ("S80-F9d-burn-gfxpoint", "F9d-vkpeak"), (S85, "F9d-vkpeak", "a"), (S85, "F9d-vkpeak", "b")],
        PP: [("S42-F3-gpu8g", "F3-g2000_40-llama"), ("S63-F7-gpusweep", "F7-g2000-llama"),
             ("S80-F9d-burn-gfxpoint", "F9d-llama"), (S85, "F9d-llama", "a"), (S85, "F9d-llama", "b")],
        TG: [("S42-F3-gpu8g", "F3-g2000_40-llama"), ("S63-F7-gpusweep", "F7-g2000-llama"),
             ("S80-F9d-burn-gfxpoint", "F9d-llama"), (S85, "F9d-llama", "a"), (S85, "F9d-llama", "b")],
        VM: [("S73-F10-gfxhang-a", "F10-vkmark-gfx2000"), ("S79-F10-gfxqual60", "F10-vkmark-gfx2000"),
             ("S80-F9d-burn-gfxpoint", "F9d-vkmark"), (S85, "F9d-vkmark", "a"), (S85, "F9d-vkmark", "b")],
    },
    "GPU 2200@975, 40 CU": {
        VK: [("S60-F5-best", "F5-best-vkpeak"), ("S63-F7-gpusweep", "F7-g2200-vkpeak")],
        PP: [("S60-F5-best", "F5-best-llama"), ("S63-F7-gpusweep", "F7-g2200-llama"),
             ("S67-F8-llamaopt", "F8-fa-auto"), ("S68-F8b-llamabuild", "F8b-best-b12111")],
        TG: [("S60-F5-best", "F5-best-llama"), ("S63-F7-gpusweep", "F7-g2200-llama"),
             ("S67-F8-llamaopt", "F8-fa-auto"), ("S68-F8b-llamabuild", "F8b-best-b12111")],
    },
    "CPU 3500/-25, 8c": {
        MP: [("S45-F2k-8cuvmeas", "F2k-uv25-mpall"), ("S46-F3-profiles", "F3-bal-mpall")],
        Z7: [("S45-F2k-8cuvmeas", "F2k-uv25-7zall"), ("S46-F3-profiles", "F3-bal-7zall"),
             ("S72-F9c-burn-balanced", "F9c-7z"), ("S80-F9d-burn-gfxpoint", "F9d-7z"), (S85, "F9d-7z", "a"),
             (S85, "F9d-7z", "b")],
    },
    "Community, 6c, greeter": {
        VM: [("S50-F1b-baselines8g", "F1b-comm-vkmark"), ("S51a-F1c-xs-greeter", "F1c-gree-vkmark")],
        GL: [("S50-F1b-baselines8g", "F1b-comm-glmark2"), ("S51a-F1c-xs-greeter", "F1c-gree-glmark2")],
    },
}
SHORT = {VK: "vkpeak fp32", PP: "llama pp512", TG: "llama tg128", MP: "matrixprod 16 t", Z7: "7-Zip 16 t",
         VM: "vkmark", GL: "glmark2"}


def main():
    cache, raw_files, rows = {}, set(), []
    for cell, metrics in CELLS.items():
        for metric, sources in metrics.items():
            for src in sources:
                sdir, prefix, part = (src + (None,))[:3]
                if sdir not in cache:
                    cache[sdir] = load_results(sdir)
                df, path = cache[sdir]
                raw_files.add(path)
                d = df[df["valido"] & (df["metrica"] == metric)
                       & (df["run_id"].str.replace(r"-r\d+$", "", regex=True) == prefix)].sort_values("t_start")
                if part:  # split at the largest gap between consecutive runs of the whole session (the power cycle)
                    t = np.sort(df["t_start"].dropna().unique())
                    cut = t[np.argmax(np.diff(t)) + 1]
                    d = d[d["t_start"] < cut] if part == "a" else d[d["t_start"] >= cut]
                x = d["valore"].astype(float).to_numpy()
                tag = sdir.split("-")[0] + (part or "")
                q1, med, q3 = np.percentile(x, [25, 50, 75])
                rows.append({"cell": cell, "metric": metric, "session": tag, "epoch": EPOCH[tag], "n": len(x),
                             "median": med, "q1": q1, "q3": q3, "iqr_pct": 100 * (q3 - q1) / med})
    ses = pd.DataFrame(rows)
    out = []
    for (cell, metric), g in ses.groupby(["cell", "metric"], sort=False):
        ep = g.groupby("epoch")["median"].median()  # one value per boot epoch
        mid = g["median"].median()
        out.append({"cell": cell, "metric": metric, "sessions": " ".join(f"{s}:{n}" for s, n in zip(g["session"], g["n"])),
                    "n_sessions": len(g), "n_epochs": len(ep), "median_of_medians": mid,
                    "session_min": g["median"].min(), "session_max": g["median"].max(),
                    "range_sessions_pct": 100 * (g["median"].max() - g["median"].min()) / mid,
                    "range_epochs_pct": 100 * (ep.max() - ep.min()) / mid,
                    "within_iqr_pct_median": g["iqr_pct"].median(), "within_iqr_pct_max": g["iqr_pct"].max()})
    tab = pd.DataFrame(out)
    ses["dev_pct"] = ses.apply(lambda r: 100 * (r["median"] / tab[(tab.cell == r.cell) & (tab.metric == r.metric)]
                                                ["median_of_medians"].iloc[0] - 1), axis=1)
    os.makedirs(PROC, exist_ok=True)
    ses.to_csv(os.path.join(PROC, "F13_crossboot_sessions.csv"), index=False)
    tab.to_csv(os.path.join(PROC, "F13_crossboot.csv"), index=False)
    print(tab.round(3).to_string(index=False))

    full = tab
    tab = tab[tab["n_epochs"] >= 2].reset_index(drop=True)  # the figure needs at least two boot epochs
    fig, ax = single((8, 7.2))
    labels = [f"{c}: {SHORT[m]}" for c, m in zip(tab["cell"], tab["metric"])]
    y = np.arange(len(tab))[::-1]
    ax.barh(y, tab["range_epochs_pct"], height=0.38, align="edge", color="#2a78d6",
            label="between boot epochs: range of the per-epoch medians")
    ax.barh(y - 0.38, tab["within_iqr_pct_median"], height=0.38, align="edge", color="#eb6834",
            label="within one session: IQR of the runs (median over sessions)")
    for yi, r in zip(y, tab.itertuples()):
        ax.text(max(r.range_epochs_pct, r.within_iqr_pct_median) + 0.05, yi,
                f"{r.range_epochs_pct:.2f} / {r.within_iqr_pct_median:.2f} %  ({r.n_epochs} epochs)",
                va="center", fontsize=7)
    ax.set_yticks(y, labels, fontsize=7.5)
    ax.set_xlabel("spread as a share of the cell median (%)")
    ax.set_ylabel("condition: benchmark")
    ax.set_title("Same cell measured on different boots: spread between boots against spread within a session")
    ax.set_xlim(0, max(tab["range_epochs_pct"].max(), tab["within_iqr_pct_median"].max()) * 1.45)
    ax.legend(fontsize=8, loc="upper right")
    finish(fig, ax, "F13_crossboot_range.png",
           "What it shows: for each condition and benchmark that was measured in more than one boot epoch, the range "
           "of the per-epoch medians (blue) and the interquartile range of the runs inside one session (orange), both "
           "as a percentage of the cell median.\n"
           "Read it as: where the blue bar is longer than the orange one, a confidence interval computed from the "
           "runs of a single boot is narrower than the difference between boots. An epoch starts at a reboot proven "
           "by the raw data; 2 to 5 epochs per cell, so the ranges are descriptive.",
           sorted(raw_files), int(ses["n"].sum()), caller())
    assert len(full) >= len(tab)


if __name__ == "__main__":
    main()
