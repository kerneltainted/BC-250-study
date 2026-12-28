#!/usr/bin/env python3
"""Phase 2.1d / review 2026-11-08 I4 — owner of the extra local timer interrupts (S34-F2h-trace2, timerlat2).

Usage: f2h_trace2.py SESSION   (S34-F2h-trace2)
Input: data/raw/SESSION/timerlat2/capK/report.txt.xz (trace-cmd report; tracer timerlat 1000 us, 12-thread
       stress-ng FULL load (trace_21d.sh LOAD 40 = 40 s timeout; stress-ng holds ~99.3 % of CPU time), events
       local_timer_entry/exit, hrtimer_expire_entry, hrtimer_start, sched_*).
Review 2026-11-08 (I1-I3): governor sleep pattern (requested 250 us + 50 us timer slack, bursts every ~100 ms) and
same-IRQ coalescing: a timerlat sample whose timer expired in the same local-timer IRQ as a governor
hrtimer_wakeup, vs all other samples, on the governor's host CPU. Slow sample = thread latency > SLOW_US.
Per capture and CPU: local timer interrupts/s, hrtimer expiries/s by callback ("function=" field), and the
task that armed each hrtimer_wakeup timer (comm of the hrtimer_start event).
Outputs: data/processed/F2h_trace2_{owners,armers,coalesce}.csv, plots/F2h_trace2_owners.png, plots/F2h_trace2_coalesce.png
Three captures of 20 s = three independent samples of placement, not replications of a rate per CPU.
"""
import collections
import lzma
import os
import re
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import multi, save_multi, PROC, RAW, caller, footer, save  # noqa: E402

PAT = re.compile(r"^\s*(.+?)-(\d+)\s+\[(\d+)\] \S+\s+([\d.]+): (\w+):\s+(.*)$")
GROUPS = [("tick_nohz_handler", "scheduler tick (1000 Hz)", "0.55"),
          ("timerlat_irq", "timerlat tracer (1000 us)", "0.8"),
          ("hrtimer_wakeup", "hrtimer_wakeup (sleeps)", "#DD8452"),
          ("other", "other hrtimers (hrtick, watchdog, ...)", "#4C72B0")]


def parse(path):
    exp, armers, lt = collections.Counter(), collections.Counter(), collections.Counter()
    t0 = t1 = None
    with lzma.open(path, "rt", errors="replace") as fh:
        for line in fh:
            m = PAT.match(line)
            if not m:
                continue
            comm, cpu, ts, ev, rest = m[1].strip(), int(m[3]), float(m[4]), m[5], m[6]
            t0 = ts if t0 is None else t0
            t1 = ts
            if ev == "local_timer_entry":
                lt[cpu] += 1
            elif ev in ("hrtimer_expire_entry", "hrtimer_start"):
                f = re.search(r"function=(\S+)", rest)
                fn = f[1] if f else "?"
                if ev == "hrtimer_expire_entry":
                    exp[(cpu, fn)] += 1
                elif fn == "hrtimer_wakeup":
                    armers[(comm, cpu)] += 1
    return exp, armers, lt, t1 - t0


SLOW_US = 9.0
GOV = "cyan-skillfish-"


def parse_coalesce(path):
    """Per CPU: local-timer IRQs with the hrtimers they expired; governor arm times and requested sleeps;
    timerlat irq/thread pairs. hrtimer owner = comm of the last hrtimer_start on that hrtimer address."""
    owner, irq_open, irq_id = {}, {}, collections.Counter()
    gov_arm, gov_req, gov_in_irq = collections.defaultdict(list), [], set()
    tl_irq, samples = {}, []
    with lzma.open(path, "rt", errors="replace") as fh:
        for line in fh:
            m = PAT.match(line)
            if not m:
                continue
            comm, cpu, ts, ev, rest = m[1].strip(), int(m[3]), float(m[4]), m[5], m[6]
            if ev == "local_timer_entry":
                irq_id[cpu] += 1
                irq_open[cpu] = irq_id[cpu]
            elif ev == "local_timer_exit":
                irq_open.pop(cpu, None)
            elif ev == "hrtimer_start":
                a = re.search(r"hrtimer=(\S+)", rest)[1]
                owner[a] = comm
                if comm.startswith(GOV) and "hrtimer_wakeup" in rest:
                    gov_arm[cpu].append(ts)
                    se, nw = re.search(r"softexpires=(\d+)", rest), re.search(r"expires=(\d+)", rest)
                    if se and nw:
                        gov_req.append((cpu, ts, int(se[1]), int(nw[1])))
            elif ev == "hrtimer_expire_entry" and cpu in irq_open:
                a = re.search(r"hrtimer=(\S+)", rest)[1]
                if "hrtimer_wakeup" in rest and owner.get(a, "").startswith(GOV):
                    gov_in_irq.add((cpu, irq_open[cpu]))
            elif ev == "timerlat":
                seq = int(re.search(r"seq:(\d+)", rest)[1])
                ctx = int(re.search(r"context:(\d)", rest)[1])
                lat = int(re.search(r"timer_latency:(\d+)", rest)[1])
                if ctx == 0:
                    tl_irq[(cpu, seq)] = (ts, irq_open.get(cpu), lat)
                elif (cpu, seq) in tl_irq:
                    t0, iid, ilat = tl_irq.pop((cpu, seq))
                    samples.append((cpu, t0, iid, ilat / 1e3, lat / 1e3))
    s = pd.DataFrame(samples, columns=["cpu", "ts", "irq", "irq_us", "thread_us"])
    s["coalesced"] = [(c, i) in gov_in_irq for c, i in zip(s.cpu, s.irq)]
    s["slow"] = s.thread_us > SLOW_US
    return s, gov_arm


def coalesce(files, me):
    rows, tl_panels = [], []
    for f in files:
        cap = os.path.basename(os.path.dirname(f))
        s, arms = parse_coalesce(f)
        host = max(arms, key=lambda c: len(arms[c]))
        for cpu, g in s.groupby("cpu"):
            na = len(arms.get(cpu, []))
            if na < 200:   # governor host CPUs only (>= 10 arms/s)
                continue
            co, nc = g[g.coalesced], g[~g.coalesced]
            rows.append({"capture": cap, "cpu": cpu, "gov_arms": na, "samples": len(g),
                         "slow_pct_all": 100 * g.slow.mean(), "n_coalesced": len(co),
                         "slow_pct_coalesced": 100 * co.slow.mean() if len(co) else np.nan,
                         "slow_pct_not_coalesced": 100 * nc.slow.mean(),
                         "share_of_cpu_slow_from_coalesced": (co.slow.sum() / g.slow.sum()) if g.slow.sum() else np.nan,
                         "share_of_all_slow_in_capture": co.slow.sum() / max(1, s.slow.sum())})
        a = np.array(sorted(arms[host]))
        tl_panels.append((cap, host, a))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(PROC, "F2h_trace2_coalesce.csv"), index=False)
    with pd.option_context("display.width", 200):
        print(t.round(3).to_string(index=False))
    figs, axs = multi(2, (7.5, 4.8))
    cap, host, a = tl_panels[0]
    t0 = a[len(a) // 2]
    w = a[(a >= t0) & (a <= t0 + 0.3)]
    axs[0].eventplot((w - t0) * 1e3, lineoffsets=0, linelengths=0.8, color="#DD8452", lw=0.6)
    axs[0].set_xlabel("time within a 300 ms window (ms)")
    axs[0].set_ylabel("governor sleep-timer arms (one tick each)")
    axs[0].set_yticks([])
    d = np.diff(a) * 1e6
    axs[0].set_title(f"{cap} CPU {host}: governor sleep arms (median spacing {np.median(d):.0f} µs,\n"
                     f"bursts every ~100 ms = config adjust 100 ms; sample 250 µs + 50 µs slack)", fontsize=8.5)
    x = np.arange(len(t))
    axs[1].bar(x - 0.2, t.slow_pct_coalesced, 0.4, color="#C44E52", label="timerlat timer expired in the same IRQ "
               "as a governor sleep timer")
    axs[1].bar(x + 0.2, t.slow_pct_not_coalesced, 0.4, color="0.6", label="all other samples on that CPU")
    for i, r in t.reset_index(drop=True).iterrows():
        axs[1].text(i - 0.2, (r.slow_pct_coalesced or 0) + 1, f"n={r.n_coalesced}", ha="center", fontsize=6)
    axs[1].set_xticks(x, [f"{r.capture}\nCPU {r.cpu}" for _, r in t.iterrows()], fontsize=7)
    axs[1].set_ylabel(f"% of timerlat samples > {SLOW_US:g} µs")
    axs[1].set_xlabel("capture and governor host CPU")
    axs[1].set_title("slow timerlat samples on governor host CPUs: coalesced vs not", fontsize=8.5)
    axs[1].legend(fontsize=6.5, frameon=False, loc="center right")
    for ax in axs:
        ax.grid(axis="y", color="0.92", lw=0.6)
    save_multi(figs, axs, ['F2h_trace2_governor_timer.png', 'F2h_trace2_coalesced_slow.png'], files, f"{len(files)} captures x 20 s", me, filt="trace captures (no validity flag)", context="GPU governor timer pattern and same-IRQ coalescing (S34, full CPU load, timerlat 1000 µs)")


def main():
    me = caller()
    sess = sys.argv[1]
    base = os.path.join(RAW, sess, "timerlat2")
    caps = sorted(d for d in os.listdir(base) if d.startswith("cap"))
    rows, arows, files = [], [], []
    for cap in caps:
        f = os.path.join(base, cap, "report.txt.xz")
        files.append(f)
        exp, armers, lt, dur = parse(f)
        for cpu in sorted(lt):
            r = {"capture": cap, "cpu": cpu, "dur_s": dur, "local_timer_per_s": lt[cpu] / dur}
            for (c, fn), n in exp.items():
                if c == cpu:
                    key = fn if fn in [g[0] for g in GROUPS[:3]] else "other"
                    r[key] = r.get(key, 0) + n / dur
            rows.append(r)
        for (comm, cpu), n in armers.items():
            arows.append({"capture": cap, "comm": comm, "cpu": cpu, "armed_per_s": n / dur})
    tab = pd.DataFrame(rows).fillna(0)
    arm = pd.DataFrame(arows).sort_values(["capture", "armed_per_s"], ascending=[True, False])
    os.makedirs(PROC, exist_ok=True)
    tab.to_csv(os.path.join(PROC, "F2h_trace2_owners.csv"), index=False)
    arm.to_csv(os.path.join(PROC, "F2h_trace2_armers.csv"), index=False)
    with pd.option_context("display.width", 200):
        print(tab.round(1).to_string(index=False))
        top = arm.groupby(["capture", "comm"]).armed_per_s.sum().reset_index()
        tot = arm.groupby("capture").armed_per_s.sum()
        top["share"] = top.apply(lambda r: r.armed_per_s / tot[r.capture], axis=1)
        print(top.sort_values(["capture", "armed_per_s"], ascending=[True, False]).groupby("capture").head(3)
              .round(3).to_string(index=False))

    figs, axs = multi(len(caps), (7.5, 4.8))
    for ax, cap in zip(np.atleast_1d(axs), caps):
        g = tab[tab.capture == cap].sort_values("cpu")
        bottom = np.zeros(len(g))
        for key, lab, col in GROUPS:
            y = g[key].to_numpy() if key in g else np.zeros(len(g))
            ax.bar(g.cpu, y, bottom=bottom, color=col, width=0.8, edgecolor="white", lw=0.5,
                   label=lab if cap == caps[0] else None)
            bottom += y
        ax.plot(g.cpu, g.local_timer_per_s, "k_", ms=9, mew=1.2,
                label="local timer interrupts (measured)" if cap == caps[0] else None)
        ax.set_title(f"hrtimer expiries per CPU, capture {cap} (20 s)", fontsize=9)
        ax.set_ylabel("expiries per second")
        ax.set_xticks(range(12))
        ax.tick_params(labelsize=7)
        ax.set_xlabel("CPU", fontsize=8)
        ax.grid(axis="y", color="0.92", lw=0.6)
    np.atleast_1d(axs)[0].set_ylabel("expiries per second")
    np.atleast_1d(axs)[0].legend(fontsize=7, frameon=False)
    save_multi(figs, axs, [f"F2h_trace2_owners_{c}.png" for c in caps], files, f"{len(caps)} captures x 20 s", me, shared_legend=True, filt="trace captures (no validity flag)", context="Who owns the extra local timer interrupts? hrtimer callbacks per CPU, 12 threads at full load")
    coalesce(files, me)


if __name__ == "__main__":
    main()
