#!/usr/bin/env python3
"""cyclictest under load as a bimodal distribution (review 2026-11-07, finding L1).

The cyclictest histograms (runs/*-cyclic-*.art, --histogram=2000, 1 us bins, all threads)
show a main mode at 2-7 us and a slow mode at 12-15 us carrying 1-28 % of the samples.
p99/p99.9 therefore report the position/mass of the slow mode, not a tail. This script
replaces them with per-run descriptors:
  main_mode_us  argmax of the histogram (all threads pooled)
  p50_us        median latency
  slow_pct      % of samples > SLOW_US (overflow > 2000 us included)
  slow_mode_us  argmax of the histogram above SLOW_US
  p9999_us      99.99th percentile
  max_us        max over threads (extreme-value statistic, depends on #threads)

Usage: cyclic_modes.py
Outputs: data/processed/cyclic_modes_runs.csv, data/processed/cyclic_modes_table.csv,
         plots/P11_cyclictest_modes.png
Comparisons: Mann-Whitney U (exact when no ties, else asymptotic) and Hodges-Lehmann shift
vs the base of the same family; p-values Holm-adjusted within each family.
"""
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PROC, RAW, caller, footer, load_results, multi, save, save_multi, summarize  # noqa: E402

SLOW_US = 9
# family -> list of (session, level, label); base first
FAMILIES = {
    "F2a OS knobs (S07)": [("S07-F2a-os", lv, lv) for lv in
                          ["base", "smt_off", "thp_never", "thp_madvise", "gov_perf", "scx_lavd", "scx_bpfland"]],
    "F2d preempt (S15)": [("S15-F2d-preempt", "base", "full (base)"), ("S15-F2d-preempt", "preempt_lazy", "lazy")],
    "F2e mitigations (S16-S18)": [("S16-F2e-A1", None, "A1 base"), ("S17-F2e-mitoff", None, "mitoff"),
                                  ("S18-F2e-A2", None, "A2 base")],
    "F2f kernel (S18-S20)": [("S18-F2e-A2", None, "A arch"), ("S19-F2f-cachy", None, "cachyos"),
                             ("S20-F2f-A2", None, "A2 arch")],
    "F2g sched/mem (S21)": [("S21-F2g-topo", lv, lab) for lv, lab in
                            [("base", "base (S21)"), ("slice_10ms", "slice_10ms"),
                             ("migcost_5ms", "migcost_5ms"), ("thp_defrag_always", "thp_defrag_always")]],
    "F2h interval (S22)": [("S22-F2h-diag", "int1000", "1000 µs (base)"), ("S22-F2h-diag", "int1013", "1013 µs")],
}
BASE_LABELS = {"base", "base (S21)", "1000 µs (base)", "full (base)", "A1 base", "A2 base", "A arch", "A2 arch"}
GREY = "0.35"
CAT = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B2", "#937860"]


def colour(labs, lab):
    """Base arms grey (first solid, repeated base dashed); treatments take CAT in fixed order."""
    if lab in BASE_LABELS:
        return GREY, "-" if lab == labs[0] else "--"
    treat = [x for x in labs if x not in BASE_LABELS]
    return CAT[treat.index(lab)], "-"


def run_stats(path):
    d = json.load(open(path))
    hist = np.zeros(2001)
    cycles, mx, overflow = 0, 0, 0
    for t in d["thread"].values():
        for k, v in t["histogram"].items():
            hist[int(k)] += v
        cycles += t["cycles"]
        mx = max(mx, t["max"])
    overflow = cycles - hist.sum()
    tot = hist.sum() + overflow
    cdf = np.cumsum(hist) / tot

    def pct(q):
        i = int(np.searchsorted(cdf, q))
        return float(i) if i <= 2000 else np.nan

    above = hist.copy()
    above[: SLOW_US + 1] = 0
    return hist, {
        "threads": int(d["num_threads"]), "samples": int(tot),
        "main_mode_us": float(np.argmax(hist)), "p50_us": pct(0.5),
        "slow_pct": 100 * (above.sum() + overflow) / tot,
        "slow_mode_us": float(np.argmax(above)) if above.sum() else np.nan,
        "p99_us": pct(0.99), "p9999_us": pct(0.9999), "max_us": float(mx), "overflow": int(overflow)}


def hodges_lehmann(a, b):
    return float(np.median(np.subtract.outer(np.asarray(a), np.asarray(b))))


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def main():
    rows, hists, raw_files = [], {}, set()
    for fam, cells in FAMILIES.items():
        for sess, lv, lab in cells:
            res, rpath = load_results(sess)
            raw_files.add(rpath)
            cy = res[(res.parametro == "cyclictest_load") & res.valido]
            if lv is not None:
                cy = cy[cy.livello == lv]
            for rid in sorted(cy.run_id.unique()):
                art = os.path.join(RAW, sess, "runs", f"{rid}.art")
                h, st = run_stats(art)
                hists.setdefault((fam, lab), []).append(h)
                rows.append({"family": fam, "label": lab, "session": sess, "run_id": rid, **st})
    runs = pd.DataFrame(rows)
    os.makedirs(PROC, exist_ok=True)
    runs.to_csv(os.path.join(PROC, "cyclic_modes_runs.csv"), index=False)

    metrics = ["main_mode_us", "p50_us", "slow_pct", "slow_mode_us", "p99_us", "p9999_us", "max_us"]
    table = []
    for fam, cells in FAMILIES.items():
        f = runs[runs.family == fam]
        base_lab = cells[0][2]
        fam_rows = []
        for _, _, lab in cells:
            for m in metrics:
                x = f[f.label == lab][m].dropna().to_numpy()
                r = {"family": fam, "label": lab, "metric": m, **summarize(x)}
                if lab != base_lab:
                    b = f[f.label == base_lab][m].dropna().to_numpy()
                    if len(x) and len(b):
                        r["hl_shift_vs_base"] = hodges_lehmann(x, b)
                        r["p_mwu"] = float(mannwhitneyu(x, b, alternative="two-sided").pvalue)
                fam_rows.append(r)
        fr = pd.DataFrame(fam_rows)
        if "p_mwu" in fr:
            mask = fr.p_mwu.notna()
            fr.loc[mask, "p_holm_family"] = holm(fr.loc[mask, "p_mwu"].to_numpy())
        table.append(fr)
    table = pd.concat(table, ignore_index=True)
    table.to_csv(os.path.join(PROC, "cyclic_modes_table.csv"), index=False)

    # ---- figure: top row pooled histograms (log y), bottom row slow-mode mass per run
    fams = list(FAMILIES)
    figs, axs = multi((2, len(fams)), (7.5, 4.8))
    for j, fam in enumerate(fams):
        ax = axs[0, j]
        labs = [c[2] for c in FAMILIES[fam]]
        for i, lab in enumerate(labs):
            hs = np.array(hists[(fam, lab)])
            frac = hs.sum(0) / hs.sum()
            col, ls = colour(labs, lab)
            ax.step(np.arange(31), 100 * frac[:31], where="mid", lw=1.6, color=col, ls=ls,
                    label=f"{lab} (n={len(hs)})")
        ax.axvline(SLOW_US + 0.5, color="0.7", lw=0.8, ls=":")
        ax.set_yscale("log")
        ax.set_ylim(1e-4, 100)
        ax.set_xlim(0, 30)
        ax.set_xlabel("wake-up latency (µs, 1 µs bins; dotted line: slow-mode threshold)")
        ax.set_ylabel("% of samples, all threads pooled (log scale)")
        ax.set_title(f"{fam}: latency distribution", fontsize=10)
        ax.legend(fontsize=7, frameon=False, loc="upper right")
        ax.grid(axis="y", color="0.9", lw=0.6)

        ax = axs[1, j]
        f = runs[runs.family == fam]
        for i, lab in enumerate(labs):
            x = f[f.label == lab].slow_pct.to_numpy()
            s = summarize(x)
            col, _ = colour(labs, lab)
            jit = (np.random.default_rng(i).random(len(x)) - 0.5) * 0.25
            ax.scatter(i + jit, x, s=14, color=col, alpha=0.6, lw=0)
            ax.errorbar(i, s["median"], yerr=[[s["median"] - s["ci_lo"]], [s["ci_hi"] - s["median"]]],
                        fmt="_", color="k", ms=14, capsize=3, lw=1)
        ax.set_xticks(range(len(labs)))
        ax.set_xticklabels(labs, rotation=30, ha="right", fontsize=8)
        ax.set_ylabel(f"slow-mode mass: % of samples > {SLOW_US} µs")
        ax.set_xlabel("condition (dots = runs, black bar = median with bootstrap 95 % CI)")
        ax.set_title(f"{fam}: slow-mode mass per run", fontsize=10)
        ax.grid(axis="y", color="0.9", lw=0.6)
        ax.set_ylim(bottom=0)
    tags = [fam.split()[0].lower() for fam in fams]
    names = [f"P11_{t}_latency_hist.png" for t in tags] + [f"P11_{t}_slow_mass.png" for t in tags]
    print("\n".join(save_multi(figs, axs, names, sorted(raw_files) + [os.path.join(RAW, "S*/runs/*-cyclic-*.art")],
                               len(runs), caller(),
                               context="cyclictest under full CPU load (SCHED_FIFO 90, 1 ms interval, 60 s)")))

    show = table[table.metric.isin(["main_mode_us", "slow_pct", "slow_mode_us", "p99_us", "max_us"])]
    cols = ["family", "label", "metric", "n", "median", "ci_lo", "ci_hi", "hl_shift_vs_base", "p_holm_family"]
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(show[[c for c in cols if c in show]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
