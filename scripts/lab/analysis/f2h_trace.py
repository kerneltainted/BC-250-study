#!/usr/bin/env python3
"""Phase 2.1d tracing (S23-F2h-trace) + per-thread view of S22 cyclictest: where the slow mode comes from.

Usage: f2h_trace.py [TRACE_SESSION] [DIAG_SESSION]   (default S23-F2h-trace S22-F2h-diag)
Outputs: plots/F2h_trace_cyclic.png, data/processed/F2h_trace_{percpu,timerlat,threads}.csv

Panels
  (a) S22: per-thread slow-mode mass (> 9 us), threads sorted within each run, interval 1000 vs 1013 us.
      CONFIG_HZ=1000: at 1000 us each cyclictest thread keeps a fixed phase to its CPU tick.
  (b) S23 sched_cpu: per-CPU slow mass vs context switches of the GPU governor on that CPU (bpftrace).
  (c) S23 timerlat (in-kernel 1 ms timer, 20 s, full load): thread latency histogram per CPU group,
      and gap to the previous local-timer interrupt on the same CPU for slow vs fast samples.
hwlat (10 min idle) and pipe placement are printed as tables.
"""
import collections
import glob
import json
import lzma
import os
import re
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import multi, save_multi, PROC, RAW, caller, footer, save  # noqa: E402

SLOW_US = 9
GREY, C1, C2 = "0.35", "#4C72B0", "#DD8452"
RX = re.compile(r"^\s*(.+?)-(\d+)\s+\[(\d+)\]\s+(\S+)\s+([\d.]+):\s+(\w+):\s+(.*)$")


def thread_slow(t):
    fast = sum(v for b, v in t["histogram"].items() if int(b) <= SLOW_US)
    return 100 * (t["cycles"] - fast) / t["cycles"]


def s22_threads(sess):
    rows = []
    for lv in ["int1000", "int1013"]:
        for f in sorted(glob.glob(os.path.join(RAW, sess, "runs", f"*cyclic-{lv}-r*.art"))):
            d = json.load(open(f))
            p = sorted(thread_slow(t) for t in d["thread"].values())
            for rank, x in enumerate(p):
                rows.append({"interval": lv, "run": os.path.basename(f), "rank": rank, "slow_pct": x})
    return pd.DataFrame(rows)


def s23_percpu(sess):
    rows = []
    for cond in ["base", "slice_10ms"]:
        d = json.load(open(os.path.join(RAW, sess, "sched_cpu", f"cyc-{cond}.json")))
        sw = collections.defaultdict(collections.Counter)
        for line in open(os.path.join(RAW, sess, "sched_cpu", f"bpf-{cond}.txt")):
            m = re.match(r"@sw\[(\d+), (.*)\]: (\d+)", line)
            if m:
                sw[int(m[1])][m[2]] += int(m[3])
        for t in d["thread"].values():
            c = t["cpu"]
            other = sum(v for n, v in sw[c].items()
                        if n not in ("cyclictest", "stress-ng-cpu", "cyan-skillfish-", f"swapper/{c}"))
            rows.append({"cond": cond, "cpu": c, "slow_pct": thread_slow(t), "max_us": t["max"],
                         "gov_switches": sw[c]["cyan-skillfish-"], "other_switches": other,
                         "stressng_switches": sw[c]["stress-ng-cpu"]})
    return pd.DataFrame(rows)


def s23_timerlat(sess):
    lte = collections.defaultdict(list)
    irq, rows = {}, []
    with lzma.open(os.path.join(RAW, sess, "timerlat", "report.txt.xz"), "rt") as f:
        for line in f:
            m = RX.match(line)
            if not m:
                continue
            _, _, cpu, _, ts, ev, rest = m.groups()
            cpu, ts = int(cpu), float(ts)
            if ev == "local_timer_entry":
                lte[cpu].append(ts)
            elif ev == "timerlat":
                seq = int(re.search(r"seq:(\d+)", rest)[1])
                ctx = int(re.search(r"context:(\d)", rest)[1])
                lat = int(re.search(r"timer_latency:(\d+)", rest)[1])
                if ctx == 0:
                    irq[(cpu, seq)] = (ts, lat)
                elif (cpu, seq) in irq:
                    rows.append((cpu, *irq[(cpu, seq)], lat))
    s = pd.DataFrame(rows, columns=["cpu", "irq_ts", "irq_ns", "thread_ns"])
    gaps = []
    for c, g in s.groupby("cpu"):
        L = np.array(sorted(lte[c]))
        i = np.searchsorted(L, g.irq_ts.to_numpy(), side="right") - 1   # own interrupt entry
        prev = L[np.maximum(i - 1, 0)]
        gaps.append(pd.Series((L[i] - prev) * 1e6, index=g.index))
    s["gap_prev_irq_us"] = pd.concat(gaps)
    s["thread_us"], s["irq_us"] = s.thread_ns / 1e3, s.irq_ns / 1e3
    s["slow"] = s.thread_us > SLOW_US
    return s.drop(columns=["irq_ts"])


def main():
    me = caller()
    tr = sys.argv[1] if len(sys.argv) > 1 else "S23-F2h-trace"
    dg = sys.argv[2] if len(sys.argv) > 2 else "S22-F2h-diag"
    os.makedirs(PROC, exist_ok=True)
    th = s22_threads(dg)
    pc = s23_percpu(tr)
    tl = s23_timerlat(tr)
    th.to_csv(os.path.join(PROC, "F2h_trace_threads.csv"), index=False)
    pc.to_csv(os.path.join(PROC, "F2h_trace_percpu.csv"), index=False)
    tl.to_csv(os.path.join(PROC, "F2h_trace_timerlat.csv.gz"), index=False)

    # ---- tables
    with pd.option_context("display.width", 200):
        for lv, g in th.groupby("interval"):
            per = g.groupby("run").slow_pct
            cv = (per.std(ddof=0) / per.mean()).median()
            print(f"S22 {lv}: runs={per.ngroups} median per-rank slow%: "
                  f"{np.round(g.groupby('rank').slow_pct.median().to_numpy(), 2)}  "
                  f"threads>5%: {(g.slow_pct > 5).mean():.2f}  median CV across threads: {cv:.2f}")
        print(pc.round(2).to_string(index=False))
        for cond, g in pc.groupby("cond"):
            r = np.corrcoef(g.gov_switches, g.slow_pct)[0, 1]
            print(f"{cond}: Pearson r(gov switches, slow%) = {r:.2f} (n=12 CPUs, descriptive)")
        per = tl.groupby("cpu").agg(n=("slow", "size"), slow_pct=("slow", lambda x: 100 * x.mean()),
                                    irq_med=("irq_us", "median"), thread_med=("thread_us", "median"),
                                    gap_med_slow=("gap_prev_irq_us", lambda x: np.nan),
                                    )
        per["gap_med_slow"] = tl[tl.slow].groupby("cpu").gap_prev_irq_us.median()
        per["gap_med_fast"] = tl[~tl.slow].groupby("cpu").gap_prev_irq_us.median()
        print("timerlat per CPU:\n", per.round(2).to_string())
        sl = tl[tl.slow]
        print(f"timerlat: {len(tl)} samples, slow {100 * tl.slow.mean():.2f} %, "
              f"slow with previous timer irq < 20 us before: {100 * (sl.gap_prev_irq_us < 20).mean():.1f} % "
              f"(fast: {100 * (tl[~tl.slow].gap_prev_irq_us < 20).mean():.1f} %)")
    hw = open(os.path.join(RAW, tr, "hwlat", "trace.txt")).read()
    ev = re.findall(r"inner/outer\(us\):\s+(\d+)/(\d+).*nmi-total:(\d+) nmi-count:(\d+)", hw)
    print(f"hwlat (10 min, thresh 10 us): {len(ev)} events, inner/outer/nmi_total(us): {ev}")
    for lab in ["smt", "same_ccx", "cross_ccx"]:
        txt = open(os.path.join(RAW, tr, "pipe", f"stressng-{lab}.txt")).read()
        ops = float(re.search(r"pipe\s+\d+\s+[\d.]+\s+[\d.]+\s+[\d.]+\s+([\d.]+)", txt)[1])
        sw = re.findall(r"@\[(\d+), stress-ng-pipe\]: (\d+)", open(os.path.join(RAW, tr, "pipe", f"bpf-{lab}.txt")).read())
        print(f"pipe {lab}: {ops / 1e6:.2f} M bogo-ops/s, switches-in per CPU {dict(sw)}")

    # ---- figure
    figs, axs = multi(3, (7.5, 4.8))
    ax = axs[0]
    for lv, col, lab in [("int1000", GREY, "1000 µs (= tick period)"), ("int1013", C2, "1013 µs")]:
        g = th[th.interval == lv]
        for _, r in g.groupby("run"):
            ax.plot(r["rank"], r.slow_pct, "-", color=col, lw=0.6, alpha=0.35)
        med = g.groupby("rank").slow_pct.median()
        ax.plot(med.index, med.to_numpy(), "o-", color=col, lw=1.8, ms=4,
                label=f"{lab}, n={g.run.nunique()} runs")
    ax.set_xlabel("cyclictest thread, sorted by slow mass within run")
    ax.set_ylabel(f"% samples > {SLOW_US} µs (per thread)")
    ax.set_title(f"S22: slow mass per thread (n={th.run.nunique()} runs)", fontsize=10)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    ax.grid(color="0.92", lw=0.6)

    ax = axs[1]
    for cond, col, mk in [("base", GREY, "o"), ("slice_10ms", C1, "s")]:
        g = pc[pc.cond == cond]
        ax.scatter(g.gov_switches, g.slow_pct, color=col, marker=mk, s=28, label=f"{cond} (12 CPUs, 1 run)")
        for _, r in g[g.slow_pct > 5].iterrows():
            ax.annotate(f"CPU {r.cpu}", (r.gov_switches, r.slow_pct), fontsize=6, xytext=(3, 2),
                        textcoords="offset points", color="0.3")
    ax.set_xlabel("GPU-governor context switches on that CPU in 60 s")
    ax.set_ylabel(f"% samples > {SLOW_US} µs (cyclictest thread on that CPU)")
    ax.set_title("S23: slow mass vs governor activity\n(n=12 CPUs x 1 run per condition)", fontsize=10)
    ax.legend(fontsize=7, frameon=False)
    ax.grid(color="0.92", lw=0.6)

    ax = axs[2]
    # review 2026-11-08 M4: slow samples stratified by CPU (83 % come from CPU 0 and 8)
    strata = [("fast samples, all CPUs", ~tl.slow, GREY, "-"),
              ("slow, CPU 0", tl.slow & (tl.cpu == 0), "#C44E52", "-"),
              ("slow, CPU 8", tl.slow & (tl.cpu == 8), "#DD8452", "-"),
              ("slow, CPU 9", tl.slow & (tl.cpu == 9), "#8172B3", "--"),
              ("slow, other CPUs", tl.slow & ~tl.cpu.isin([0, 8, 9]), "#4C72B0", ":")]
    for lab, sel, col, ls in strata:
        g = np.sort(tl[sel].gap_prev_irq_us.to_numpy())
        if len(g) < 5:
            continue
        y = np.arange(1, len(g) + 1) / len(g)
        f20 = 100 * (g < 20).mean()
        ax.step(np.clip(g, 1, None), y, where="post", lw=1.6, ls=ls, color=col,
                label=f"{lab}, n={len(g)}: {f20:.0f} % < 20 µs")
    ax.axvline(20, color="0.6", lw=0.8, ls=":")
    ax.set_xscale("log")
    ax.set_xlim(1, 1100)
    ax.set_ylim(0, 1)
    ax.set_xlabel("time since previous local-timer interrupt on same CPU (µs, log)")
    ax.set_ylabel("cumulative fraction of samples")
    ax.set_title(f"S23 timerlat, 1 capture of 20 s (n={len(tl)} samples): slow samples\nfollow another timer irq on CPU 0 and 8, NOT on CPU 9 / others", fontsize=10)
    ax.legend(fontsize=6.5, frameon=False, loc="upper left")
    ax.grid(color="0.92", lw=0.6)
    save_multi(figs, axs, ['F2h_trace_slow_per_thread.png', 'F2h_trace_slow_vs_governor.png', 'F2h_trace_timer_gap.png'], [os.path.join(RAW, dg, "runs/*cyclic-int10*.art"), os.path.join(RAW, tr, "sched_cpu"),
                 os.path.join(RAW, tr, "timerlat/report.txt.xz")], len(th.run.unique()) + 2 + len(tl), me, context="Origin of the cyclictest slow mode (full CPU load, FIFO 90, CONFIG_HZ=1000)")


if __name__ == "__main__":
    main()
