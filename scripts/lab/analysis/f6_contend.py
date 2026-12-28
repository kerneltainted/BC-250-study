#!/usr/bin/env python3
"""Memory contention on the shared GDDR6 (F6): foreground alone vs with a background load on the other side.

Usage: f6_contend.py [SESSION=S62-F6-contend]
CPU and GPU of the BC-250 share one memory controller and one GDDR6 pool. Bench 'contend' (runner.py) runs a
foreground benchmark while a background load runs:
  fg STREAM 16t (CPU bandwidth)      bg: none | memtest_vulkan (GPU memory-bound) | vkpeak (GPU compute-bound control)
  fg memtest_vulkan 60 s (GPU bw)    bg: none | STREAM 14t loop | stress-ng matrixprod 14t (CPU-busy control)
  fg llama-bench pp512 / tg128       bg: none | STREAM 14t loop | stress-ng matrixprod 14t
  (CPU backgrounds pinned to CPUs 0-13; fg STREAM = median of 5 runs; review 2026-11-11 I6)
Stock-community 8c, 8 GB VRAM, n = 8 per cell, random order. Effect = median of fg metric with bg vs alone:
delta % with bootstrap 95 % CI, exact Mann-Whitney p, Holm over the primary metrics (STREAM triad x 2 bg,
memtest write/check x 2 bg, llama pp512/tg128 x 2 bg = 10 tests). The vkpeak background separates bandwidth contention from
shared power/thermal budget effects (vkpeak uses little memory bandwidth).
Outputs: data/processed/F6_contend_table.csv, plots/F6_contend.png
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PROC, caller, compare_two, footer, holm, load_results, save  # noqa: E402

PRIMARY = {("stream", "stream_triad_MBps"), ("memtest", "memtest_write_GBps"), ("memtest", "memtest_check_GBps"),
           ("llama", "llama_pp512_tok_s"), ("llama", "llama_tg128_tok_s")}
LABEL = {"stream_copy_MBps": "STREAM copy", "stream_scale_MBps": "STREAM scale", "stream_add_MBps": "STREAM add",
         "stream_triad_MBps": "STREAM triad", "memtest_write_GBps": "memtest_vulkan write",
         "memtest_check_GBps": "memtest_vulkan check", "llama_pp512_tok_s": "llama pp512",
         "llama_tg128_tok_s": "llama tg128"}
BGCOL = {"memtest": "#C44E52", "vkpeak": "#8172B3", "stream": "#4C72B0", "cpu": "#937860"}
BGNAME = {"memtest": "GPU memtest_vulkan (memory-bound)", "vkpeak": "GPU vkpeak (compute-bound control)",
          "stream": "CPU STREAM 14t loop (CPUs 0-13)", "cpu": "CPU stress-ng matrixprod 14t (busy, low bandwidth)"}


def main():
    me = caller()
    s = sys.argv[1] if len(sys.argv) > 1 else "S62-F6-contend"
    df, path = load_results(s)
    df = df[(df.bench == "contend") & df.valido.astype(str).str.lower().eq("true")].copy()
    df["fg"] = df.parametro.str.replace("contend_", "", regex=False)
    df["bg"] = df.livello.str.replace("bg_", "", regex=False)
    df = df[~df.metrica.str.endswith("_sd") & (df.metrica != "memtest_errors_found")]
    df["valore"] = pd.to_numeric(df.valore, errors="coerce")
    rows = []
    for (fg, met), g in df.groupby(["fg", "metrica"]):
        ref = g[g.bg == "none"].valore.to_numpy()
        for bg in sorted(set(g.bg) - {"none"}):
            x = g[g.bg == bg].valore.to_numpy()
            r = {"fg": fg, "metrica": met, "bg": bg, "n_ref": len(ref), "n": len(x), "median_ref": np.median(ref),
                 "median_bg": np.median(x), "primary": (fg, met) in PRIMARY}
            r.update(compare_two(ref, x))
            rows.append(r)
    tab = pd.DataFrame(rows)
    pm = tab.primary & tab.p_mwu.notna()
    tab.loc[pm, "p_holm"] = holm(tab.loc[pm, "p_mwu"].to_numpy())
    os.makedirs(PROC, exist_ok=True)
    tab.to_csv(os.path.join(PROC, "F6_contend_table.csv"), index=False)
    with pd.option_context("display.width", 220):
        print(tab.to_string(index=False, float_format=lambda f: f"{f:.4g}"))

    order = [("stream", "stream_copy_MBps"), ("stream", "stream_scale_MBps"), ("stream", "stream_add_MBps"),
             ("stream", "stream_triad_MBps"), ("memtest", "memtest_write_GBps"), ("memtest", "memtest_check_GBps"),
             ("llama", "llama_pp512_tok_s"), ("llama", "llama_tg128_tok_s")]
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    y, ticks, labs, seen = 0, [], [], set()
    for fg, met in order:
        sub = tab[(tab.fg == fg) & (tab.metrica == met)]
        if sub.empty:
            continue
        for bg in ("memtest", "vkpeak", "stream", "cpu"):
            r = sub[sub.bg == bg]
            if r.empty:
                continue
            r = r.iloc[0]
            lab = BGNAME[bg] if bg not in seen else None
            seen.add(bg)
            ax.barh(y, r.delta_pct, height=0.7, color=BGCOL[bg], label=lab)
            ax.errorbar(r.delta_pct, y, xerr=[[r.delta_pct - r.delta_ci_lo], [r.delta_ci_hi - r.delta_pct]],
                        color="0.2", lw=1, capsize=2)
            ph = r.get("p_holm", np.nan)
            ax.text(min(r.delta_ci_lo, 0) - 1, y, f"{r.delta_pct:+.1f} %" + (f"  (Holm p {ph:.1g})" if np.isfinite(ph) else ""),
                    va="center", ha="right", fontsize=7)
            ticks.append(y)
            labs.append(f"{LABEL.get(met, met)}  [alone {r.median_ref:,.0f}]".replace(",", " "))
            y += 1
        y += 0.6
    ax.set_yticks(ticks)
    ax.set_yticklabels(labs, fontsize=7.5)
    ax.set_ylabel("foreground benchmark metric [its median when run alone]")
    ax.invert_yaxis()
    ax.axvline(0, color="0.3", lw=0.8)
    ax.set_xlabel("change of the foreground metric with the background load (% of median alone, bootstrap 95 % CI)")
    ax.grid(axis="x", color="0.92", lw=0.6)
    lo = np.nanmin(tab.delta_ci_lo) if len(tab) else -10
    ax.set_xlim(min(lo * 1.6, -5), max(5, np.nanmax(tab.delta_ci_hi) * 1.3 if len(tab) else 5))
    ax.legend(fontsize=7, frameon=False, loc="lower left", title="background load", title_fontsize=7)
    ax.set_title(f"Shared-memory contention CPU <-> GPU, Stock-community 8c, {s} (n = 8 per cell)", fontsize=9.5)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    footer(fig, [path], int(df.run_id.nunique()), me,
           filt="valid runs; units: STREAM MB/s, memtest GB/s, llama tok/s; Holm over the primary metrics")
    print(save(fig, "F6_contend.png"))


if __name__ == "__main__":
    main()
