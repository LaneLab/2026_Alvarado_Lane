#!/usr/bin/env python
# coding: utf-8

# ### code to test sensitivity analysis
# ### part of code was generated with AI and verified by authors
# ### run on 20261204

import numpy as np
import pandas as pd
from scipy import stats

def scaled_thresholds(scale=1.0, which=None, base=TH):
    """Scale all continuous boundaries, or only one named in which."""
    th = dict(base)
    keys = [which] if which else [k for k in base if k != "spots_low"]
    for k in keys:
        th[k] = base[k] * scale
    return th

def classify(area, intensity, spots, th=TH):
    """assigns cells to uninf/L/M/H and uses same order as original test"""
    area = np.asarray(area, float)
    intensity = np.asarray(intensity, float)
    spots = np.asarray(spots, float)

    out = np.full(area.shape, "Not Classified", dtype=object)

    uninf = area == 0
    low = (~uninf
           & (area <= th["area_low"])
           & (intensity <= th["int_low"])
           & (spots <= th["spots_low"]))
    med = (~uninf & ~low
           & (((th["area_low"] < area) & (area < th["area_high"]))
              | ((intensity > th["int_low"]) & (area < th["area_high"]))))
    high = (~uninf & ~low & ~med
            & ((area >= th["area_high"]) | (intensity >= th["int_high"])))

    out[uninf] = "Uninfected"
    out[low] = "Low"
    out[med] = "Medium"
    out[high] = "High"
    return out

def loop_version(df):
    """The original loop, for verification."""
    res = []
    for _, row in df.iterrows():
        area = row["Total Bacterial Area"]
        spots = row["# of Bacterial Spots"]
        inten = row["Total Bacterial Intensity"]
        if area == 0:
            res.append("Uninfected")
        elif area <= 25 and inten <= 200000 and spots <= 2:
            res.append("Low")
        elif (25 < area < 150) or (inten > 200000 and area < 150):
            res.append("Medium")
        elif area >= 150 or inten >= 1500000:
            res.append("High")
        else:
            res.append("Not Classified")
    return np.array(res, dtype=object)

def evaluate(df, th, gene, expr_high_q=0.95):
    """
    Re-classify and recompute the quantities the original thresholds gave, for one
    threshold set and one gene. Returns a dict of summary numbers including cell numbers
    mean expression for each group, fraction of high-expressing cells, and Mann-Whitney
    test and a Spearman trend across classes and whether low < medium < high
    """
    d = df[df.gene == gene].copy()
    d["load"] = classify(d.total_area, d.total_intensity, d.n_objects, th)
    d["load"] = pd.Categorical(d["load"], categories=ORDER, ordered=True)

    cut = d["count"].quantile(expr_high_q)
    d["expr_high"] = d["count"] > cut

    res = {"gene": gene}
    for cls in ORDER:
        sub = d[d.load == cls]
        res[f"n_{cls}"] = len(sub)
        res[f"mean_{cls}"] = sub["count"].mean() if len(sub) else np.nan
        res[f"fracHigh_{cls}"] = sub.expr_high.mean() if len(sub) else np.nan

    # low vs high: distribution comparison and effect size
    lo, hi = d.loc[d.load == "Low", "count"], d.loc[d.load == "High", "count"]
    if len(lo) > 5 and len(hi) > 5:
        res["p_low_vs_high"] = stats.mannwhitneyu(lo, hi, alternative="two-sided").pvalue
        res["ratio_high_over_low"] = hi.mean() / lo.mean() if lo.mean() > 0 else np.nan
    else:
        res["p_low_vs_high"] = np.nan
        res["ratio_high_over_low"] = np.nan

    # monotonic trend across the three ordered classes (per cell)
    codes = d["load"].cat.codes.to_numpy(float)
    ok = codes >= 0
    if ok.sum() > 10:
        rho, p = stats.spearmanr(codes[ok], d["count"].to_numpy()[ok])
        res["trend_rho"] = rho
        res["trend_p"] = p
    else:
        res["trend_rho"] = res["trend_p"] = np.nan

    # replicate-level: is the ordering low < medium < high in every experiment?
    per_rep = (d.groupby(["experiment", "load"], observed=True)["count"]
                 .mean().unstack("load"))
    if set(ORDER) <= set(per_rep.columns):
        res["monotonic_in_all_reps"] = bool(
            (per_rep[ORDER].diff(axis=1).iloc[:, 1:] > 0).all(axis=None))
    else:
        res["monotonic_in_all_reps"] = False
    return res

def global_sweep(df, genes, scales=(0.80, 0.90, 0.95, 1.00, 1.05, 1.10, 1.20)):
    """ this runs evaluate with all boundaries scaled together, 80% to 120%"""
    rows = []
    for s in scales:
        th = scaled_thresholds(s)
        for g in genes:
            r = evaluate(df, th, g)
            r["scale"] = s
            rows.append(r)
    return pd.DataFrame(rows)

def one_at_a_time(df, genes, scales=(0.90, 0.95, 1.05, 1.10),
                  keys=("area_low", "int_low", "area_high")):
    """ this runs evaluate changing one boundary value at a time """
    rows = []
    for k in keys:
        for s in scales:
            th = scaled_thresholds(s, which=k)
            for g in genes:
                r = evaluate(df, th, g)
                r.update({"threshold": k, "scale": s})
                rows.append(r)
    # unperturbed reference
    for g in genes:
        r = evaluate(df, TH, g)
        r.update({"threshold": "none", "scale": 1.0})
        rows.append(r)
    return pd.DataFrame(rows)

def plot_sweep(sweep, genes, outfile=None):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))

    for g in genes:
        s = sweep[sweep.gene == g].sort_values("scale")
        axes[0].plot(s.scale * 100, s.ratio_high_over_low, "o-", label=g)
        axes[1].plot(s.scale * 100, -np.log10(s.p_low_vs_high), "o-", label=g)
        axes[2].plot(s.scale * 100, s.trend_rho, "o-", label=g)

    for ax, lab in zip(axes, ["mean expression, high / low",
                              "-log10 P (low vs high)",
                              "Spearman rho across load classes"]):
        ax.set_xlabel("threshold scaling (% of published value)")
        ax.set_ylabel(lab, fontsize=9)
        ax.axvline(100, color="k", lw=0.8, ls=":")
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].axhline(-np.log10(0.05), color="r", lw=0.8, ls="--")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    if outfile:
        fig.savefig(outfile, dpi=300, bbox_inches="tight", transparent=True)
    return fig

def sweep_high_boundary(df, gene, scales=np.linspace(0.4, 2.5, 30), th=TH,
                        min_n=20):
    """
    Hold the low threshold fixed (calibrated on single-bacterium cells) and
    slide the medium/high boundary. At each position, compare mean expression
    in the resulting medium and high groups.

    Shows whether the separation depends on where the boundary is drawn.
    """
    d = df[df.gene == gene].copy()
    rows = []
    for s in scales:
        t = dict(th)
        t["area_high"] = th["area_high"] * s
        # t["high_int"] = th["high_int"] * s
        cls = classify(d.total_area, d.total_intensity, d.n_objects, t)
        med = d.loc[cls == "Medium", "count"]
        hi = d.loc[cls == "High", "count"]
        if len(med) < min_n or len(hi) < min_n:
            continue
        u = stats.mannwhitneyu(med, hi, alternative="two-sided")
        # per-replicate difference, so the effect is not driven by one experiment
        rep = []
        for e, sub in d.assign(cls=cls).groupby("experiment"):
            m_, h_ = sub.loc[sub.cls == "Medium", "count"], sub.loc[sub.cls == "High", "count"]
            if len(m_) >= 10 and len(h_) >= 10 and m_.mean() > 0:
                rep.append(h_.mean() / m_.mean())
        rows.append({
            "gene": gene, "scale": s,
            "area_high_cutoff": t["area_high"],
            "n_medium": len(med), "n_high": len(hi),
            "mean_medium": med.mean(), "mean_high": hi.mean(),
            "ratio_high_over_medium": hi.mean() / med.mean() if med.mean() > 0 else np.nan,
            "p_medium_vs_high": u.pvalue,
            "ratio_per_replicate": np.round(rep, 2).tolist(),
            "consistent_across_reps": bool(len(rep) and all(r > 1 for r in rep)),
        })
    return pd.DataFrame(rows)

def plot_high_boundary(sweeps, published_scale=1.0, outfile=None):
    """sweeps: dict of gene -> dataframe from sweep_high_boundary."""
    import matplotlib.pyplot as plt
    n = len(sweeps)
    fig, axes = plt.subplots(2, n, figsize=(4.4 * n, 6.4), squeeze=False,
                             sharex="col")
    for j, (gene, s) in enumerate(sweeps.items()):
        a = axes[0, j]
        a.plot(s.scale * 100, s.mean_medium, "o-", color="#f6ad55", label="medium")
        a.plot(s.scale * 100, s.mean_high, "o-", color="#c53030", label="high")
        a.set_ylabel("mean mRNA per cell")
        a.set_title(gene, fontsize=10, style="italic")
        a.legend(frameon=False, fontsize=8)

        b = axes[1, j]
        b.plot(s.scale * 100, s.ratio_high_over_medium, "o-", color="#2b6cb0")
        b.axhline(1, color="k", lw=0.9, ls="--")
        b.set_ylabel("mean expression, high / medium")
        b.set_xlabel("medium/high boundary\n(% of published value)")

        for ax in (a, b):
            ax.axvline(published_scale * 100, color="k", lw=0.8, ls=":")
            ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    if outfile:
        fig.savefig(outfile, dpi=300, bbox_inches="tight", transparent=True)
    return fig


