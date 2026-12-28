#!/usr/bin/env python3
"""Review 10/11 B1/E3 — X-session confounder of glmark2/vkmark: greeter-only vs logged-in LXQt desktop, A/B/A blocks.

Usage: f1c_xsession.py GREETER1 DESKTOP [GREETER2] [S50=S50-F1b-baselines8g] [S02=S02-F1c]
       e.g. f1c_xsession.py S51a-F1c-xs-greeter S51b-F1c-xs-desktop S51c-F1c-xs-greeter
Same boot, 6c/12t + 8 GB, community GPU governor, n=10 per cell per block. Greeter blocks pooled as A
(A1 vs A2 = within-boot drift). Desktop vs A: ratio of medians, bootstrap 95 % CI, MWU, Holm over the 2 metrics.
Cross-session context (descriptive): S50 community (greeter) and S02 community (LXQt desktop, 512 MiB).
Per run, 1 Hz collector: GPU sclk median and % of samples at <= 1000 MHz (the governor minimum), SoC PPT median.
Outputs: data/processed/F1c_xsession_table.csv, F1c_xsession_runs.csv, plots/F1c_xsession.png
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import multi, save_multi, PROC, caller, compare_two, footer, holm, load_results, load_timeseries, save, summarize  # noqa: E402

METS = ["glmark2_score", "vkmark_score"]


def block(sess, label):
    df, path = load_results(sess)
    ts, _ = load_timeseries(sess)
    v = df[df.valido & df.metrica.isin(METS)].copy()
    v["block"] = label
    rows = []
    for r in v.drop_duplicates("run_id").itertuples():
        w = ts[(ts.t_unix >= float(r.t_start) + 2) & (ts.t_unix <= float(r.t_end) - 1)]
        rows.append({"run_id": r.run_id, "block": label, "metrica": r.metrica, "valore": r.valore,
                     "sclk_med": w.gpu_sclk_mhz.median(), "pct_at_min": 100 * (w.gpu_sclk_mhz <= 1000).mean(),
                     "ppt_med": w.gpu_power_sw_w.median(), "n_s": len(w)})
    return v, pd.DataFrame(rows), path


def main():
    me = caller()
    a = sys.argv[1:]
    if len(a) < 2:
        sys.exit(__doc__)
    g1, dk = a[0], a[1]
    g2 = a[2] if len(a) > 2 and not a[2].startswith("S50") else None
    rest = a[3:] if g2 else a[2:]
    s50 = rest[0] if len(rest) > 0 else "S50-F1b-baselines8g"
    s02 = rest[1] if len(rest) > 1 else "S02-F1c"
    parts = [block(g1, "greeter1"), block(dk, "desktop")] + ([block(g2, "greeter2")] if g2 else [])
    v = pd.concat([p[0] for p in parts])
    rr = pd.concat([p[1] for p in parts])
    paths = [p[2] for p in parts]
    v["arm"] = np.where(v.block == "desktop", "desktop", "greeter")
    rows = []
    for m in METS:
        xa = v[(v.arm == "greeter") & (v.metrica == m)].valore
        xb = v[(v.arm == "desktop") & (v.metrica == m)].valore
        r = {"metrica": m, "greeter_n": len(xa), "greeter_median": xa.median(), "desktop_n": len(xb),
             "desktop_median": xb.median(), **compare_two(xa, xb)}
        if g2:
            c = compare_two(v[(v.block == "greeter1") & (v.metrica == m)].valore,
                            v[(v.block == "greeter2") & (v.metrica == m)].valore)
            r["A2_vs_A1_pct"], r["A2_vs_A1_p"] = c.get("delta_pct"), c.get("p_mwu")
        for lab, sess, pref in (("S50_comm", s50, "F1b-comm-"), ("S02_comm", s02, "F1c-")):
            try:
                d, _ = load_results(sess)
                x = d[d.valido & (d.metrica == m) & d.run_id.str.startswith(pref)].valore
                r[f"{lab}_median"] = x.median()
            except Exception:  # noqa: BLE001
                pass
        rows.append(r)
    tab = pd.DataFrame(rows)
    tab["p_holm"] = holm(tab.p_mwu.to_numpy()) if "p_mwu" in tab else np.nan
    os.makedirs(PROC, exist_ok=True)
    tab.to_csv(os.path.join(PROC, "F1c_xsession_table.csv"), index=False)
    rr.to_csv(os.path.join(PROC, "F1c_xsession_runs.csv"), index=False)
    with pd.option_context("display.width", 220):
        print(tab.to_string(index=False, float_format=lambda f: f"{f:.4g}"))
        print(rr.groupby(["block", "metrica"])[["valore", "sclk_med", "pct_at_min", "ppt_med"]].median().round(1))

    figs, axs = multi(2, (7.5, 4.8))
    cols = {"greeter1": "0.45", "desktop": "#DD8452", "greeter2": "0.7"}
    for ax, m in zip(axs, METS):
        for i, b in enumerate([p for p in ("greeter1", "desktop", "greeter2") if p in set(v.block)]):
            x = v[(v.block == b) & (v.metrica == m)].valore
            ax.scatter(np.full(len(x), i) + np.linspace(-.12, .12, len(x)), x, s=14, color=cols[b])
            ax.hlines(x.median(), i - .25, i + .25, color=cols[b], lw=2)
        r = tab[tab.metrica == m].iloc[0]
        for lab, ls in (("S50_comm", "--"), ("S02_comm", ":")):
            if np.isfinite(r.get(f"{lab}_median", np.nan)):
                ax.axhline(r[f"{lab}_median"], color="0.3", ls=ls, lw=.8, label=f"{lab.replace('_', ' ')} median")
        ax.set_xticks(range(len(set(v.block))), [p for p in ("greeter1", "desktop", "greeter2") if p in set(v.block)])
        ax.set_ylabel(m.replace("_", " ") + " (score)")
        ax.set_xlabel("block in the same boot (dots = runs, bar = median)")
        ax.set_title(f"{m}: desktop vs greeter {r.get('delta_pct', np.nan):+.1f} % "
                     f"[{r.get('delta_ci_lo', np.nan):+.1f}, {r.get('delta_ci_hi', np.nan):+.1f}]", fontsize=9)
        ax.legend(fontsize=7, frameon=False)
        ax.grid(axis="y", color="0.92", lw=.6)
    save_multi(figs, axs, [f"F1c_xsession_{m}.png" for m in METS], paths, len(rr), me, context="X session vs glmark2/vkmark, same boot (6c/12t, 8 GB, community governor); dots = runs, bar = median")


if __name__ == "__main__":
    main()
