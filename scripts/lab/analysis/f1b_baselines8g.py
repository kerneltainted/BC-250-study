#!/usr/bin/env python3
"""Phase 1b — factory vs community baselines on 6c/12t + 8 GB VRAM, interleaved in one session (S50).

Usage: f1b_baselines8g.py [SESSION=S50-F1b-baselines8g] [REF_COMM=S02-F1c+S04-F1c-lat] [REF_FACT=S03-F1f+S05-F1f-lat]
Same 23 cells as S02-S05 (run_id prefix F1b-comm-/F1b-fact-), n=10, random order, stock control (matrixprod 12 t,
community state) every ~5 runs. Factory = governor stopped (GPU 1500 MHz fixed, 24 CU); community = governor default.
Within S50: community vs factory, ratio of medians + bootstrap CI, MWU. Families declared (review 10/11 I3): Holm over
the HEAD metrics (one family); BH over the remaining metrics, lat_mem_rd sizes as a separate BH family. vkpeak
matrix types that report 0 GFLOPS (unsupported on gfx1013) are dropped (review M7).
Cross-session (descriptive, confounded by session/boot and by the UMA split): S50 (8 GB VRAM) vs S02/S03 (512 MiB)
per baseline, ratio of medians + bootstrap CI.
Idle SoC PPT (software, not validated) per baseline: median over t_start-15..t_start-3 s before each run.
Outputs: data/processed/F1b_baselines8g_table.csv, F1b_baselines8g_xsession.csv, plots/F1b_baselines8g_effects.png,
         plots/F1b_control_drift.png
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (multi, save_multi, PROC, bh, caller, compare_two, footer, holm, load_results, load_timeseries,  # noqa: E402
                    save, summarize)

DROP = ("_sd", "no_metric", "idle_seconds")
COL = {"community": "#4C72B0", "factory": "#DD8452"}
# headline metrics for the figure (parametro, livello or None, metrica)
HEAD = [("cpu_matrixprod_threads", "1", "cpu_bogo_ops_s"), ("cpu_matrixprod_threads", "12", "cpu_bogo_ops_s"),
        ("sysbench_cpu_threads", "6", "sysbench_cpu_events_s"), ("7z_threads", "12", "7z_total_mips"),
        ("stream_threads", "6", "stream_triad_MBps"), ("stream_threads", "12", "stream_triad_MBps"),
        ("openssl_aes256gcm", "12t", "openssl_AES-256-GCM_maxblock_MBps"),
        ("vkpeak", None, "vkpeak_fp32_vec4_G"), ("vkpeak", None, "vkpeak_fp16_vec4_G"),
        ("llama_bench", None, "llama_pp512_tok_s"), ("llama_bench", None, "llama_tg128_tok_s"),
        ("glmark2", None, "glmark2_score"), ("vkmark", None, "vkmark_score")]


def load_multi(spec):
    frames, paths = [], []
    for s in spec.split("+"):
        try:
            d, p = load_results(s)
        except Exception as e:  # noqa: BLE001
            print(f"  ref {s} not loaded: {e}")
            continue
        frames.append(d)
        paths.append(p)
    return (pd.concat(frames) if frames else pd.DataFrame()), paths


def clean(d):
    return d[d.valido & ~d.metrica.str.endswith(DROP)].copy()


def main():
    me = caller()
    a = sys.argv[1:]
    s = a[0] if len(a) > 0 else "S50-F1b-baselines8g"
    ref = {"community": a[1] if len(a) > 1 else "S02-F1c+S04-F1c-lat",
           "factory": a[2] if len(a) > 2 else "S03-F1f+S05-F1f-lat"}
    df, path = load_results(s)
    df["baseline"] = df.run_id.str.extract(r"^F1b-([a-z]+)-")[0].map(
        {"comm": "community", "fact": "factory", "ctrl": "control"})
    inval = df[~df.valido].drop_duplicates("run_id")
    print(f"runs: {df.run_id.nunique()}  invalid: {len(inval)}")
    if len(inval):
        print(inval[["run_id", "note"]].to_string(index=False))
    v = clean(df)
    v["livello"] = v.livello.astype(str)
    zero = v[v.bench.eq("vkpeak")].groupby("metrica").valore.max()
    v = v[~v.metrica.isin(zero[zero <= 0].index)]          # unsupported vkpeak types (0 GFLOPS), not zero throughput

    # ---- within-session table, community vs factory (factory = reference, as in F1_baseline_table)
    rows = []
    for (par, liv, met), g in v[v.baseline.isin(["community", "factory"])].groupby(["parametro", "livello", "metrica"]):
        row = {"session": s, "parametro": par, "livello": liv, "metrica": met}
        for lab in ("factory", "community"):
            sm = summarize(g[g.baseline == lab].valore)
            for k in ("n", "median", "q1", "q3", "ci_lo", "ci_hi", "cv_pct"):
                row[f"{lab}_{k}"] = sm.get(k, np.nan)
        cmp = compare_two(g[g.baseline == "factory"].valore, g[g.baseline == "community"].valore)
        if cmp:
            row["delta_comm_vs_fact_pct"] = cmp.get("delta_pct", np.nan)
            row.update({k: cmp.get(k, np.nan) for k in ("delta_ci_lo", "delta_ci_hi", "hl_shift", "p_mwu")})
        rows.append(row)
    tab = pd.DataFrame(rows)
    if "p_mwu" in tab:
        ok = tab.p_mwu.notna()
        head = pd.Series(False, index=tab.index)
        for par, liv, met in HEAD:
            head |= (tab.parametro == par) & (tab.metrica == met) & ((tab.livello == liv) if liv else True)
        tab["family"] = np.where(head, "holm_head", np.where(tab.parametro == "lat_mem_rd", "bh_latmem", "bh_other"))
        m = ok & head
        tab.loc[m, "p_holm"] = holm(tab.loc[m, "p_mwu"].to_numpy())
        for fam in ("holm_head", "bh_latmem", "bh_other"):
            m = ok & (tab.family == fam)
            tab.loc[m, "q_bh"] = bh(tab.loc[m, "p_mwu"].to_numpy())

    # ---- idle SoC PPT before each run, per baseline (descriptive)
    try:
        ts, tpath = load_timeseries(s)
    except Exception:  # noqa: BLE001
        ts, tpath = None, None
    if ts is not None:
        idle = []
        for r in df[df.valido].drop_duplicates("run_id").itertuples():
            pre = ts[(ts.t_unix >= float(r.t_start) - 15) & (ts.t_unix <= float(r.t_start) - 3)]
            if len(pre) >= 5:
                idle.append({"baseline": r.baseline, "ppt": pre.gpu_power_sw_w.median(),
                             "sclk": pre.gpu_sclk_mhz.median(), "vdd": pre.gpu_vddgfx_mv.median()})
        idle = pd.DataFrame(idle)
        for lab in ("factory", "community"):
            g = idle[idle.baseline == lab]
            if len(g):
                sm = summarize(g.ppt)
                tab = pd.concat([tab, pd.DataFrame([{
                    "session": s, "parametro": "idle_pre_run", "livello": "t-15..t-3 s", "metrica": "soc_ppt_w",
                    f"{lab}_n": sm["n"], f"{lab}_median": sm["median"], f"{lab}_q1": sm["q1"], f"{lab}_q3": sm["q3"],
                    "note": f"sclk {g.sclk.median():.0f} MHz, vddgfx {g.vdd.median():.0f} mV"}])], ignore_index=True)
        print(idle.groupby("baseline")[["ppt", "sclk", "vdd"]].median().round(1).to_string())
    os.makedirs(PROC, exist_ok=True)
    tab.to_csv(os.path.join(PROC, "F1b_baselines8g_table.csv"), index=False)
    with pd.option_context("display.width", 240, "display.max_rows", 300):
        cols = ["parametro", "livello", "metrica", "factory_n", "factory_median", "community_n", "community_median",
                "delta_comm_vs_fact_pct", "delta_ci_lo", "delta_ci_hi", "p_holm"]
        print(tab[tab.parametro != "lat_mem_rd"].reindex(columns=cols)
              .to_string(index=False, float_format=lambda f: f"{f:.4g}"))

    # ---- cross-session: S50 (8 GB) vs S02/S03 (512 MiB), per baseline
    xrows, rpaths = [], []
    for lab, spec in ref.items():
        r, ps = load_multi(spec)
        rpaths += ps
        if not len(r):
            continue
        r = clean(r)
        r["livello"] = r.livello.astype(str)
        cur = v[v.baseline == lab]
        for (par, liv, met), g in cur.groupby(["parametro", "livello", "metrica"]):
            x0 = r[(r.parametro == par) & (r.livello == liv) & (r.metrica == met)].valore
            if not len(x0) or par == "lat_mem_rd":
                continue
            cmp = compare_two(x0, g.valore)
            xrows.append({"baseline": lab, "parametro": par, "livello": liv, "metrica": met, "ref": spec,
                          "n_ref": len(x0), "median_ref": np.median(x0), "n": len(g), "median": g.valore.median(),
                          **{k: cmp.get(k, np.nan) for k in ("delta_pct", "delta_ci_lo", "delta_ci_hi", "p_mwu")}})
    xt = pd.DataFrame(xrows)
    xt.to_csv(os.path.join(PROC, "F1b_baselines8g_xsession.csv"), index=False)
    if len(xt):
        with pd.option_context("display.width", 240, "display.max_rows", 300):
            print("cross-session S50 (8 GB) vs 512 MiB refs (descriptive):")
            print(xt.drop(columns=["ref"]).to_string(index=False, float_format=lambda f: f"{f:.4g}"))

    # ---- figure: headline metrics, community vs factory within S50 (left), and 8 GB vs 512 MiB per baseline (right)
    def pick(t, par, liv, met):
        q = t[(t.parametro == par) & (t.metrica == met)]
        return q if liv is None else q[q.livello == liv]

    if "delta_comm_vs_fact_pct" not in tab:
        tab["delta_comm_vs_fact_pct"] = np.nan
    keys = [k for k in HEAD if len(pick(tab, *k)) and pick(tab, *k).delta_comm_vs_fact_pct.notna().any()]
    if keys:
        figs, axs = multi(2, (8.5, 0.42 * len(keys) + 2.2))
        y = np.arange(len(keys))
        lab_y = [f"{m.replace('_', ' ')}" + (f" [{l}]" if l else "") for p, l, m in keys]
        ntot = 0
        runs_used = set()
        for i, k in enumerate(keys):
            q = pick(tab, *k).iloc[0]
            par, liv, met = k
            sel = v[(v.parametro == par) & (v.metrica == met) & v.baseline.isin(["community", "factory"])]
            runs_used |= set((sel if liv is None else sel[sel.livello == liv]).run_id)
            sig = np.isfinite(q.get("p_holm", np.nan)) and q.p_holm < 0.05
            axs[0].errorbar(q.delta_comm_vs_fact_pct, i, xerr=[[q.delta_comm_vs_fact_pct - q.delta_ci_lo],
                                                                [q.delta_ci_hi - q.delta_comm_vs_fact_pct]],
                            fmt="o", capsize=3, color=COL["community"], mfc=COL["community"] if sig else "white",
                            mew=1.2)
        ntot = len(runs_used)
        axs[0].axvline(0, color="0.5", lw=.8)
        axs[0].set_yticks(y, lab_y, fontsize=7)
        axs[1].set_yticks(range(len(keys)), lab_y, fontsize=7)
        for ax in axs:
            ax.set_ylabel("metric [benchmark setting]")
        axs[0].set_xlabel("community vs factory, S50 [%] (bootstrap 95 % CI; filled = Holm p < 0.05, "
                          "family = these metrics)", fontsize=8)
        axs[0].set_title("within S50 (interleaved)", fontsize=9)
        if len(xt):
            for j, lab in enumerate(("factory", "community")):
                for i, k in enumerate(keys):
                    q = pick(xt[xt.baseline == lab], *k)
                    if len(q):
                        q = q.iloc[0]
                        axs[1].errorbar(q.delta_pct, i + (j - .5) * .25, xerr=[[q.delta_pct - q.delta_ci_lo],
                                                                                [q.delta_ci_hi - q.delta_pct]],
                                        fmt="o", capsize=3, color=COL[lab], label=lab if i == 0 else None)
            axs[1].axvline(0, color="0.5", lw=.8)
            axs[1].set_xlabel("S50 vs S02/S03 [%], across sessions (descriptive)", fontsize=8)
            axs[1].set_title("S50 vs S02/S03: UMA split (8 GB vs 512 MiB) + X session + boot differ", fontsize=9)
            axs[1].legend(fontsize=7, frameon=False)
        for ax in axs:
            ax.tick_params(labelsize=7)
            ax.grid(axis="x", color="0.92", lw=.6)
        save_multi(figs, axs, ['F1b_baselines8g_effects_within_s50.png', 'F1b_baselines8g_effects_vs_s02s03.png'], [path] + rpaths, f"{ntot} runs (left panel)", me, context=f"{s}: factory vs community baselines, 6c/12t + 8 GB, n=10 per cell")

    cc = v[v.parametro == "control"].sort_values("ordine")
    if len(cc):
        fig, ax = plt.subplots(figsize=(8, 3.3))
        ax.plot(cc.ordine, 100 * (cc.valore / cc.valore.median() - 1), "o-", ms=3, color="0.3",
                label=f"control, community state (median {cc.valore.median():.0f})")
        ax.axhline(0, color="0.5", lw=.8)
        ax.set_xlabel("run order in session")
        ax.set_ylabel("control vs own median (%)")
        ax.set_title(f"{s}: interleaved stock control, matrixprod 12 t", fontsize=9)
        ax.legend(fontsize=7)
        footer(fig, [path], len(cc), me)
        print(save(fig, "F1b_control_drift.png"))


if __name__ == "__main__":
    main()
