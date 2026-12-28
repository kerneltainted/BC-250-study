"""Shared analysis helpers: load raw CSVs, robust statistics, plot footer.

Rules (CLAUDE.md §5): read ONLY data/raw, filter valido == true, show n and error bars,
footer with raw file, n, date, script hash. No undeclared smoothing.
"""
import glob
import hashlib
import os
import sys
import textwrap
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
RAW = os.path.join(ROOT, "data", "raw")
PROC = os.path.join(ROOT, "data", "processed")
PLOTS = os.path.join(ROOT, "plots")
# Compact variant for a paper with its own captions (paper/short): BC250_FIG_DIR redirects the PNGs and
# BC250_FIG_EXPLAIN=0 omits the explanation block drawn under the chart. The provenance footer is always kept.
if os.environ.get("BC250_FIG_DIR"):
    PLOTS = os.path.abspath(os.environ["BC250_FIG_DIR"])
EXPLAIN = os.environ.get("BC250_FIG_EXPLAIN", "1") != "0"
RNG = np.random.default_rng(20261104)
FIELDS = ["run_id", "fase", "parametro", "livello", "ripetizione", "ordine", "ambiente_c",
          "metrica", "valore", "valido", "note", "hash_script", "bench", "t_start", "t_end"]


def load_results(session):
    path = os.path.join(RAW, session, "results.csv")
    with open(path) as f:
        has_header = f.readline().startswith("run_id,")
    # S02-F1c lacks the header row (runner stopped before flushing it on the first attempt);
    # raw files are immutable, so the schema is supplied here instead.
    df = pd.read_csv(path) if has_header else pd.read_csv(path, header=None, names=FIELDS)
    df["valido"] = df["valido"].astype(str).str.lower() == "true"
    return _reextract_7z(df, session), path


def _reextract_7z(df, session):
    """Review finding T1: 7z_compress_mips / 7z_decompress_mips in the raw CSVs are the R/U column
    (rating per 100 % CPU usage), not the rating. Raw files are immutable, so every 7z field is
    re-extracted here from runs/<run_id>.log with the runner's fixed parser (single source)."""
    old = df.metrica.isin(["7z_compress_mips", "7z_decompress_mips"])
    tot = df[df.metrica == "7z_total_mips"]
    if not len(tot):
        return df
    sys.path.insert(0, os.path.join(ROOT, "scripts", "target"))
    from runner import parse_7z  # noqa: E402
    new = []
    for _, r in tot.iterrows():
        log = os.path.join(RAW, session, "runs", f"{r.run_id}.log")
        if not os.path.exists(log):
            continue
        res, _ = parse_7z(open(log, errors="replace").read())
        for met, val in res:
            if met == "7z_total_mips" or ((df.run_id == r.run_id) & (df.metrica == met)).any():
                continue
            row = r.copy()
            row["metrica"], row["valore"] = met, val
            row["note"] = "re-extracted from runs log (review T1)"
            new.append(row)
    return pd.concat([df[~old], pd.DataFrame(new)], ignore_index=True) if new else df[~old]


def load_timeseries(session):
    path = os.path.join(RAW, session, "timeseries.csv")
    return pd.read_csv(path), path


def boot_ci(x, stat=np.median, n=10000, alpha=0.05):
    x = np.asarray(x, float)
    if len(x) < 2:
        return (np.nan, np.nan)
    idx = RNG.integers(0, len(x), (n, len(x)))
    s = stat(x[idx], axis=1)
    return tuple(np.quantile(s, [alpha / 2, 1 - alpha / 2]))


def summarize(x):
    """Median, IQR, bootstrap 95 % CI of the median, robust CV and two-sample MDE (n vs n)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n == 0:
        return {}
    med = float(np.median(x))
    q1, q3 = np.quantile(x, [0.25, 0.75])
    lo, hi = boot_ci(x)
    cv = float(np.std(x, ddof=1) / np.mean(x)) if n > 1 else np.nan
    rcv = float((q3 - q1) / 1.349 / med) if med else np.nan
    # Minimum detectable relative difference, two-sided alpha=.05, power=.8, equal n per arm.
    mde = 2.8016 * np.sqrt(2.0 / n) * cv if n > 1 else np.nan
    return {"n": n, "median": med, "q1": float(q1), "q3": float(q3), "ci_lo": float(lo), "ci_hi": float(hi),
            "mean": float(np.mean(x)), "sd": float(np.std(x, ddof=1)) if n > 1 else np.nan,
            "cv_pct": 100 * cv, "robust_cv_pct": 100 * rcv, "mde_pct": 100 * mde,
            "min": float(x.min()), "max": float(x.max())}


def script_hash(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:12]


def local_code_hash(script):
    """Entry script + every loaded module from scripts/lab/analysis (common.py, f2a_os.py, ...)."""
    here = os.path.dirname(os.path.abspath(__file__))
    mods = [getattr(m, "__file__", None) for m in list(sys.modules.values())]
    local = [os.path.abspath(f) for f in mods if f and os.path.dirname(os.path.abspath(f)) == here]
    return code_hash(script, *local)


def footer(fig, raw_files, n, script, filt="valido==true only"):
    raw = ", ".join(os.path.relpath(r, ROOT) for r in raw_files)
    # Place the footer below everything already drawn (rotated tick labels included),
    # so it is never covered (review 2026-11-07, finding P1).
    renderer = fig.canvas.get_renderer()
    bottom = fig.get_tightbbox(renderer).y0 / fig.get_figheight()  # inches -> figure fraction
    y = min(0.0, bottom) - 0.005
    txt = (f"raw: {raw} | n={n} | {time.strftime('%Y-%m-%d')} | "
           f"script {os.path.relpath(script, ROOT)}@{local_code_hash(script)} | {filt}")
    # wrapped to the figure width so a long list of raw files does not widen the PNG
    txt = textwrap.fill(txt, max(80, int(fig.get_figwidth() * 21)), break_on_hyphens=False)
    fig.text(0.01, y, txt, fontsize=6, color="0.35", ha="left", va="top")


def multi(n_or_shape, figsize=(8, 4.8)):
    """Drop-in replacement for plt.subplots(r, c): one separate figure per panel. Returns (figs, axs) with axs
    shaped like subplots' (1-D for one row/column), so existing axs[i] drawing code works unchanged."""
    shape = (n_or_shape,) if isinstance(n_or_shape, int) else tuple(n_or_shape)
    pairs = [plt.subplots(figsize=figsize) for _ in range(int(np.prod(shape)))]
    figs = np.array([f for f, _ in pairs], dtype=object)
    axs = np.array([a for _, a in pairs], dtype=object)
    if len(shape) == 2 and 1 in shape:
        shape = (max(shape),)
    return figs.reshape(shape), axs.reshape(shape)


def save_multi(figs, axs, names, raw_files, n, script, filt="valido==true only", context=None, same_y=False, shared_legend=False):
    """Save each panel of multi() as its own PNG (names in panel order). context: line prepended to every title
    (the old suptitle). Missing Y labels are taken from the first panel; shared_legend: panels without a legend get
    the first legend found (only for figures whose panels share series); same_y: common Y limits. Each PNG then goes through the one-chart check and gets its
    FIGURES.md explanation."""
    figs, axs = list(np.ravel(figs)), list(np.ravel(axs))
    if len(names) != len(axs):
        raise ValueError(f"save_multi: {len(axs)} panels but {len(names)} names")
    ylab = next((a.get_ylabel() for a in axs if a.get_ylabel()), "")
    leg = next((a.get_legend() for a in axs if a.get_legend() is not None), None)
    if same_y:
        lo = min(a.get_ylim()[0] for a in axs)
        hi = max(a.get_ylim()[1] for a in axs)
    out = []
    for f, a, nm in zip(figs, axs, names):
        if nm is None:
            plt.close(f)
            continue
        if not a.get_ylabel():
            a.set_ylabel(ylab)
        if same_y:
            a.set_ylim(lo, hi)
        if context:
            a.set_title(f"{context}\n{a.get_title()}" if a.get_title() else context, fontsize=9.5)
        src = leg.axes if leg is not None else next((b for b in axs if b.get_legend_handles_labels()[1]), None)
        if shared_legend and a.get_legend() is None and src is not None and a is not src:
            h, lab = src.get_legend_handles_labels()
            if lab:
                a.legend(h, lab, fontsize=7)
        f.tight_layout()
        footer(f, raw_files, n, script, filt)
        out.append(save(f, nm))
    return out


FIGURES_MD = os.path.join(ROOT, "paper", "atlas", "FIGURES.md")


def figures_entry(name):
    """'What it shows' + 'Read it as' of plots/<name> from paper/atlas/FIGURES.md (single source of captions)."""
    import re
    txt = open(FIGURES_MD).read()
    m = re.search(r"^### " + re.escape(name) + r"\s*$(.*?)(?=^### |^## |\Z)", txt, re.S | re.M)
    if not m:
        return None
    parts = []
    for key in ("What it shows", "Read it as"):
        k = re.search(r"\*\*" + key + r":\*\*(.*?)(?=\n- \*\*|\n\n|\Z)", m.group(1), re.S)
        if k:
            body = re.sub(r"\n\s*-\s+", " ", k.group(1)).replace("**", "").replace("`", "")
            parts.append(f"{key}: " + re.sub(r"\s+", " ", body).strip())
    return " ".join(parts) or None


def _enforce(fig, name):
    """One-chart rule for figures saved without finish(): check the chart, add the FIGURES.md explanation above the
    footer. Multi-panel figures are reported (they must be split)."""
    axes = [a for a in fig.axes if a.get_label() != "<colorbar>"]
    if getattr(fig, "_explained", False):
        return
    if len(axes) != 1:
        raise ValueError(f"{name} has {len(axes)} panels: one chart per PNG (split it with multi()/save_multi())")
    check_chart(axes[0], name)
    text = figures_entry(name)
    if not text:
        raise ValueError(f"{name}: no entry in paper/atlas/FIGURES.md (one-chart rule needs an explanation)")
    feet = [t for t in fig.texts if t.get_text().startswith("raw: ")]
    for t in feet:
        t.remove()
    explain(fig, text)
    for t in feet:
        fig.text(0.01, _below(fig) - 0.005, t.get_text(), fontsize=6, color="0.35", ha="left", va="top")


def save(fig, name):
    _enforce(fig, name)
    os.makedirs(PLOTS, exist_ok=True)
    out = os.path.join(PLOTS, name)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# One chart per PNG (user rule, 2026-11-14): every PNG is a single chart with a title, an explanation drawn in
# the image, a legend naming every series when there are >= 2, and X and Y axis labels with units.
# ---------------------------------------------------------------------------
def single(figsize=(8, 4.8)):
    """New one-chart figure."""
    return plt.subplots(figsize=figsize)


def _below(fig):
    renderer = fig.canvas.get_renderer()
    return min(0.0, fig.get_tightbbox(renderer).y0 / fig.get_figheight())


def explain(fig, text):
    """Explanation block under the chart (what it shows, how to read it). Paragraphs separated by newlines."""
    if not EXPLAIN:
        return
    width = max(60, int(fig.get_figwidth() * 15))
    body = "\n".join(textwrap.fill(par, width) for par in text.strip().split("\n"))
    fig.text(0.01, _below(fig) - 0.012, body, fontsize=7.5, color="0.15", ha="left", va="top", linespacing=1.3)


def check_chart(ax, name):
    """Enforce the figure rule: title, X and Y labels, legend when >= 2 labelled series."""
    missing = [k for k, v in (("title", ax.get_title()), ("xlabel", ax.get_xlabel()), ("ylabel", ax.get_ylabel()))
               if not v.strip()]
    if missing:
        raise ValueError(f"{name}: missing {', '.join(missing)} (one-chart rule)")
    labels = [lab for lab in ax.get_legend_handles_labels()[1] if not lab.startswith("_")]
    if len(labels) >= 2 and ax.get_legend() is None:
        ax.legend(fontsize=8)


def finish(fig, ax, name, explanation, raw_files, n, script, filt="valido==true only"):
    """Check the chart, lay it out, add explanation and footer, save plots/<name>. Returns the path."""
    check_chart(ax, name)
    fig.tight_layout()
    explain(fig, explanation)
    footer(fig, raw_files, n, script, filt)
    fig._explained = True
    return save(fig, name)


def caller():
    return os.path.abspath(sys.argv[0])


# ---------------------------------------------------------------------------
# Two-sample comparison (review 2026-11-07, findings S1-S4)
# Primary test: Mann-Whitney U (exact when no ties) + Hodges-Lehmann shift.
# Effect size: ratio of medians with bootstrap 95 % CI of the RATIO (not of each arm).
# Multiplicity: Holm within a family (one knob x its primary metrics), BH over the whole
# table as secondary analysis. Practical relevance threshold declared a priori.
# ---------------------------------------------------------------------------
PRIMARY = ["cpu_bogo_ops_s", "sysbench_cpu_events_s", "7z_total_mips", "stream_triad_MBps",
           "llama_pp512_tok_s", "llama_tg128_tok_s", "pipe_bogo_ops_s"]
PRACTICAL_PCT = 1.0   # |delta| >= 1 % on throughput is "relevant"
PRACTICAL_US = 1.0    # |shift| >= 1 us on latency is "relevant"


def compare_two(ref, x, n_boot=10000):
    """x vs ref: delta % of medians + bootstrap CI of the ratio, HL shift, exact/asymptotic MWU p."""
    from scipy.stats import mannwhitneyu
    ref, x = np.asarray(ref, float), np.asarray(x, float)
    ref, x = ref[np.isfinite(ref)], x[np.isfinite(x)]
    out = {}
    if len(ref) < 3 or len(x) < 3:
        return out
    mr = np.median(ref)
    if mr:
        out["delta_pct"] = 100 * (np.median(x) / mr - 1)
        br = np.median(ref[RNG.integers(0, len(ref), (n_boot, len(ref)))], axis=1)
        bx = np.median(x[RNG.integers(0, len(x), (n_boot, len(x)))], axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = 100 * (bx / br - 1)
        out["delta_ci_lo"], out["delta_ci_hi"] = (float(v) for v in np.nanquantile(ratio, [0.025, 0.975]))
    out["hl_shift"] = float(np.median(np.subtract.outer(x, ref)))
    method = "exact" if len(np.unique(np.concatenate([ref, x]))) == len(ref) + len(x) else "asymptotic"
    out["p_mwu"] = float(mannwhitneyu(x, ref, alternative="two-sided", method=method).pvalue)
    return out


def holm(p):
    p = np.asarray(p, float)
    adj = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    q = p[ok]
    o = np.argsort(q)
    res = np.empty_like(q)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, (len(q) - r) * q[i])
        res[i] = min(1.0, run)
    adj[ok] = res
    return adj


def bh(p):
    p = np.asarray(p, float)
    adj = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    q = p[ok]
    m = len(q)
    o = np.argsort(q)
    res = np.empty_like(q)
    prev = 1.0
    for r in range(m - 1, -1, -1):
        i = o[r]
        prev = min(prev, q[i] * m / (r + 1))
        res[i] = prev
    adj[ok] = res
    return adj


def adjust(tab, family_col="cond", metric_col="metrica", primary=None):
    """Add p_holm (within family, primary metrics only), q_bh (all primary tests) and 'relevant'.
    primary: metrics declared primary for this analysis (default PRIMARY); family_col None = one family."""
    tab = tab.copy()
    tab["primary"] = tab[metric_col].isin(PRIMARY if primary is None else primary)
    if family_col is None:
        tab["_fam"] = 0
        family_col = "_fam"
    tab["p_holm"] = np.nan
    if "p_mwu" not in tab:
        return tab
    test = tab.p_mwu.notna() & tab.primary
    for _, idx in tab[test].groupby(family_col).groups.items():
        tab.loc[idx, "p_holm"] = holm(tab.loc[idx, "p_mwu"].to_numpy())
    tab["q_bh"] = np.nan
    tab.loc[test, "q_bh"] = bh(tab.loc[test, "p_mwu"].to_numpy())
    lat = tab[metric_col].str.endswith("_us")
    rel = np.where(lat, tab["hl_shift"].abs() >= PRACTICAL_US, tab["delta_pct"].abs() >= PRACTICAL_PCT)
    tab["relevant"] = pd.Series(rel, index=tab.index, dtype="object").where(tab.p_mwu.notna(), None)
    return tab.drop(columns=["_fam"], errors="ignore")


def code_hash(*paths):
    """Hash of the entry script plus the local modules it imports (review finding N6)."""
    h = hashlib.sha256()
    for p in sorted(set(paths)):
        with open(p, "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:12]


def effects_figure(tab, keys, series, title, xlabel, primary=None):
    """Forest plot of effects: one row per (parametro, metrica), one point per series.

    tab    table with columns parametro, metrica, cond, n, delta_pct, delta_ci_lo/hi, p_holm
    series list of (cond, label, colour); points filled when Holm-adjusted p < 0.05 (primary
           metrics) - hollow otherwise; bars = bootstrap 95 % CI of the ratio of medians;
           grey band = practical threshold +-PRACTICAL_PCT.
    """
    fig, ax = plt.subplots(figsize=(9, 0.62 * len(keys) + 2.2))
    ax.axvspan(-PRACTICAL_PCT, PRACTICAL_PCT, color="0.93", zorder=0)
    ax.axvline(0, color="0.5", lw=0.8)
    ntot, k_n = 0, len(series)
    prim = PRIMARY if primary is None else primary
    for yi, (par, met) in enumerate(keys):
        for k, (cond, lab, colr) in enumerate(series):
            r = tab[(tab.parametro == par) & (tab.metrica == met) & (tab.cond == cond)]
            if not len(r) or not np.isfinite(r.iloc[0].get("delta_pct", np.nan)):
                continue
            r = r.iloc[0]
            ntot += int(r["n"])
            y = yi + (k - (k_n - 1) / 2) * 0.13
            sig = np.isfinite(r.get("p_holm", np.nan)) and r["p_holm"] < 0.05
            ax.errorbar(r.delta_pct, y, xerr=[[r.delta_pct - r.delta_ci_lo], [r.delta_ci_hi - r.delta_pct]],
                        fmt="o" if met in prim else "D", ms=5 if met in prim else 4, capsize=2, color=colr,
                        mfc=colr if sig else "white", mew=1.2,
                        label=f"{lab} (n/cell={int(r['n'])})" if yi == 0 else None)
    ax.set_yticks(range(len(keys)),
                  [f"{p}\n{m.replace('_', ' ')}{'' if m in prim else ' (not in Holm family)'}" for p, m in keys],
                  fontsize=7)
    ax.invert_yaxis()
    ax.set_ylabel("setting compared (knob) and metric")
    ax.set_xlabel(xlabel + f"\nbars = bootstrap 95 % CI of the ratio of medians; filled = Holm p < 0.05 "
                  f"(Holm family, MWU); diamond = not in the Holm family; grey band = ±{PRACTICAL_PCT:g} % practical threshold", fontsize=8)
    ax.legend(fontsize=7, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.01))
    ax.set_title(title, pad=12 + 13 * int(np.ceil(len(series) / 4)))
    return fig, ntot
