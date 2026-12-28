#!/usr/bin/env python3
"""Phase 2.1b — boot/kernel knobs: condition(s) vs a reference, across one or more sessions.

Usage:
  f2b_boot.py NAME REF SESSION [SESSION ...] [--pool NEW=a,b] [--pair x:y ...]
    NAME   output prefix (e.g. F2d_preempt, F2e_mitigations)
    REF    reference condition (livello), e.g. base or A
    --pool NEW=a,b   merge livelli a and b into NEW (e.g. A=A1,A2 for an A/B/A design)
    --pair x:y       extra comparisons y vs x on the unpooled livelli (e.g. A1:A2 = reboot effect)
    --relabel SESSION=label   override livello for every row of SESSION (sessions sharing a label)
Examples:
  f2b_boot.py F2d_preempt base S15-F2d-preempt
  f2b_boot.py F2e_mitigations A S16-F2e-A1 S17-F2e-mitoff S18-F2e-A2 --pool A=A1,A2 --pair A1:A2
Outputs: data/processed/NAME_table.csv, NAME_sessions.csv, plots/NAME_effects.png,
         plots/NAME_control_drift.png
Statistics: median, IQR, bootstrap 95 % CI; delta of medians with bootstrap CI of the ratio, Hodges-Lehmann,\nMann-Whitney U; Holm within each comparison (primary metrics), BH over the table.
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (PROC, RNG, adjust, caller, compare_two, effects_figure, footer, load_results,  # noqa: E402
                    save, summarize)
from f2a_os import THROUGHPUT  # noqa: E402

PALETTE = ["0.3", "#C44E52", "#4C72B0", "#55A868", "#DD8452", "#8172B2", "#937860"]


def parse(argv):
    pos, pool, pairs, rel, i = [], {}, [], {}, 0
    while i < len(argv):
        if argv[i] == "--pool":
            new, olds = argv[i + 1].split("=")
            for o in olds.split(","):
                pool[o] = new
            i += 2
        elif argv[i] == "--relabel":
            k, lab = argv[i + 1].split("=")
            rel[k] = lab
            i += 2
        elif argv[i] == "--pair":
            pairs.append(tuple(argv[i + 1].split(":")))
            i += 2
        else:
            pos.append(argv[i])
            i += 1
    return pos[0], pos[1], pos[2:], pool, pairs, rel


def compare(v, col, ref, conds):
    rows = []
    for (par, met), g in v.groupby(["parametro", "metrica"]):
        base = g[g[col] == ref].valore
        for c in conds:
            x = g[g[col] == c].valore
            if not len(x):
                continue
            r = {"parametro": par, "metrica": met, "cond": c, "ref": ref, **summarize(x)}
            if c != ref:
                r.update(compare_two(base, x))
            rows.append(r)
    return rows


def main():
    me = caller()
    name, ref, sessions, pool, pairs, rel = parse(sys.argv[1:])
    dfs, paths = [], []
    for s in sessions:
        d, p = load_results(s)
        d["session"] = s
        if s in rel:
            d.loc[d.parametro != "control", "livello"] = rel[s]
        dfs.append(d)
        paths.append(p)
    df = pd.concat(dfs, ignore_index=True)
    for s in sessions:
        sub = df[df.session == s]
        inval = sub[~sub.valido].drop_duplicates("run_id")
        print(f"{s}: valid runs {sub[sub.valido].run_id.nunique()}  invalid {len(inval)}")
        if len(inval):
            print(inval[["run_id", "note"]].to_string(index=False))
    v = df[df.valido & (df.parametro != "control") & ~df.metrica.str.endswith("_sd")].copy()
    v["raw"] = v.livello.astype(str)
    v["cond"] = v.raw.map(lambda x: pool.get(x, x))
    conds = [ref] + sorted(c for c in v.cond.unique() if c != ref)
    rows = compare(v, "cond", ref, conds)
    for a, b in pairs:
        for r in compare(v, "raw", a, [b]):
            if r["cond"] == b:
                r["cond"] = f"{b} vs {a}"
                rows.append(r)
    # Holm family = one comparison (cond) x its primary metrics
    tab = adjust(pd.DataFrame(rows))
    os.makedirs(PROC, exist_ok=True)
    tab.to_csv(os.path.join(PROC, f"{name}_table.csv"), index=False)
    show = tab[(tab.cond != tab.ref) & tab.primary][["parametro", "metrica", "ref", "cond", "n", "median", "delta_pct",
                                                     "delta_ci_lo", "delta_ci_hi", "p_mwu", "p_holm", "q_bh",
                                                     "relevant"]]
    print(show.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    # Per-session (= per-boot) medians: the boot, not the run, is the experimental unit for
    # boot-time knobs (review finding D1). Between-session SD of the base sessions = reproducibility floor.
    ses = (v.groupby(["parametro", "metrica", "session", "raw"]).valore.median().rename("median")
           .reset_index())
    ses.to_csv(os.path.join(PROC, f"{name}_sessions.csv"), index=False)

    col = dict(zip(conds, PALETTE))
    # ---- throughput effects, % vs ref, plus the --pair comparisons (e.g. A2 vs A1 = reboot alone)
    keys = (tab[tab.metrica.isin(THROUGHPUT + ["7z_compress_rating_mips"])][["parametro", "metrica"]]
            .drop_duplicates().values.tolist())
    series = [(c, f"{c} vs {ref}", col[c]) for c in conds if c != ref]
    series += [(f"{b} vs {a}", f"{b} vs {a} (reboot only)", "0.55") for a, b in pairs]
    fig, ntot = effects_figure(tab, keys, series, f"Phase 2.1b — {name}, throughput",
                               f"% vs reference (median); per-run test, boot = 1 unit per arm "
                               f"(see {name}_sessions.csv)")
    footer(fig, paths, ntot, me)
    save(fig, f"{name}_effects.png")
    # cyclictest: see cyclic_modes.py (bimodal; p99 is not a tail) -> plots/P11_cyclictest_modes.png

    # ---- interleaved control, per session
    c = df[df.valido & (df.parametro == "control")]
    if len(c):
        fig, ax = plt.subplots(figsize=(8, 3.2))
        med = np.median(c.valore)
        for k, s in enumerate(sessions):
            cs = c[c.session == s].sort_values("ordine")
            ax.plot(cs.ordine, 100 * (cs.valore / med - 1), "o-", ms=3, color=PALETTE[(k + 1) % len(PALETTE)],
                    label=f"{s} (n={len(cs)})")
        ax.axhline(0, color="0.5", lw=.8)
        ax.set_xlabel("run order within session")
        ax.set_ylabel("control vs pooled median (%)")
        ax.set_title(f"{name} interleaved control, pooled median {med:.0f}")
        ax.legend(fontsize=7)
        footer(fig, paths, len(c), me)
        save(fig, f"{name}_control_drift.png")


if __name__ == "__main__":
    main()
