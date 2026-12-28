#!/usr/bin/env python3
"""Per-phase software power of llama-bench runs (review 10/11 I2 / E5): pp512 and tg128 separately.

Usage: llama_phase_power.py [SESSION ...]   (default S42-F3-gpu8g S46-F3-profiles S50-F1b-baselines8g)
llama-bench (-p 512 -n 128 -r 5 -o json) runs the pp512 test, then the tg128 test; each JSON entry carries its
test_time (UTC start, 1 s resolution) and samples_ns (the 5 timed repetitions). Phase windows from the run's
.art JSON: pp = [test_time_pp, test_time_tg), tg = [test_time_tg, test_time_tg + 1 s + sum(samples_ns_tg) + 1 s
warm-up allowance] clipped to t_end; 1 s trimmed at each edge. SoC PPT = 1 Hz collector gpu_power_sw_w (software,
not validated). Efficiency = tok/s / median phase PPT (descriptive), and over the pre-run idle (t_start-15..-3 s).
Condition = run_id with the -llama-rNN suffix removed.
Outputs: data/processed/llama_phase_power_runs.csv, llama_phase_power_table.csv
"""
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PROC, RAW, load_results, load_timeseries  # noqa: E402


def entries(art):
    txt = open(art).read()
    i = txt.find("[")
    return json.loads(txt[i:txt.rfind("]") + 1])


def ts_of(e):
    return datetime.strptime(e["test_time"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()


def main():
    sessions = sys.argv[1:] or ["S42-F3-gpu8g", "S46-F3-profiles", "S50-F1b-baselines8g"]
    rows = []
    for s in sessions:
        df, _ = load_results(s)
        ts, _ = load_timeseries(s)
        runs = df[df.valido & df.metrica.eq("llama_tg128_tok_s")].drop_duplicates("run_id")
        for r in runs.itertuples():
            art = os.path.join(RAW, s, "runs", f"{r.run_id}.art")
            if not os.path.exists(art):
                continue
            try:
                es = entries(art)
            except Exception:  # noqa: BLE001
                continue
            pp = next((e for e in es if e.get("n_prompt") == 512 and e.get("n_gen") == 0), None)
            tg = next((e for e in es if e.get("n_gen") == 128 and e.get("n_prompt") == 0), None)
            if not (pp and tg):
                continue
            t_pp, t_tg = ts_of(pp), ts_of(tg)
            t_tg_end = min(float(r.t_end), t_tg + 2 + sum(tg["samples_ns"]) / 1e9)
            w_pp = ts[(ts.t_unix >= t_pp + 1) & (ts.t_unix < t_tg - 1)]
            w_tg = ts[(ts.t_unix >= t_tg + 1) & (ts.t_unix <= t_tg_end - 1)]
            pre = ts[(ts.t_unix >= float(r.t_start) - 15) & (ts.t_unix <= float(r.t_start) - 3)]
            idle = pre.gpu_power_sw_w.median()
            row = {"session": s, "cond": r.run_id.rsplit("-llama-", 1)[0], "run_id": r.run_id,
                   "pp_tok_s": pp["avg_ts"], "tg_tok_s": tg["avg_ts"], "n_pp": len(w_pp), "n_tg": len(w_tg),
                   "ppt_pp_w": w_pp.gpu_power_sw_w.median(), "ppt_tg_w": w_tg.gpu_power_sw_w.median(),
                   "ppt_idle_w": idle, "sclk_tg": w_tg.gpu_sclk_mhz.median()}
            row["pp_per_w"] = row["pp_tok_s"] / row["ppt_pp_w"]
            row["tg_per_w"] = row["tg_tok_s"] / row["ppt_tg_w"]
            row["tg_per_w_over_idle"] = row["tg_tok_s"] / (row["ppt_tg_w"] - idle)
            rows.append(row)
    rr = pd.DataFrame(rows)
    os.makedirs(PROC, exist_ok=True)
    rr.to_csv(os.path.join(PROC, "llama_phase_power_runs.csv"), index=False)
    tab = rr.groupby(["session", "cond"]).agg(
        n=("run_id", "size"), n_tg_samples=("n_tg", "median"), pp_tok_s=("pp_tok_s", "median"),
        tg_tok_s=("tg_tok_s", "median"), ppt_pp_w=("ppt_pp_w", "median"), ppt_tg_w=("ppt_tg_w", "median"),
        ppt_idle_w=("ppt_idle_w", "median"), pp_per_w=("pp_per_w", "median"), tg_per_w=("tg_per_w", "median"),
        tg_per_w_iqr=("tg_per_w", lambda x: np.subtract(*np.percentile(x, [75, 25]))),
        tg_per_w_over_idle=("tg_per_w_over_idle", "median"), sclk_tg=("sclk_tg", "median")).reset_index()
    tab.to_csv(os.path.join(PROC, "llama_phase_power_table.csv"), index=False)
    with pd.option_context("display.width", 230):
        print(tab.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
