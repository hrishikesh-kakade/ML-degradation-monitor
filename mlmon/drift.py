"""Drift tests: KS / chi-square + PSI + effect sizes, Benjamini-Hochberg FDR, effect-size gating.

With tens of thousands of rows nearly every feature is 'significant'; a feature is therefore only
flagged as drifted when it is FDR-significant AND PSI >= psi_moderate."""
import warnings

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore", message="ks_2samp")

from .config import CAT_FEATURES, NUM_FEATURES, THRESHOLDS


def bh_adjust(p):
    p = np.nan_to_num(np.asarray(p, float), nan=1.0)
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    ranked = np.minimum.accumulate((p[order] * n / np.arange(1, n + 1))[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(ranked, 0, 1)
    return out


def _psi(r, c, eps=1e-4):
    r, c = np.clip(r, eps, None), np.clip(c, eps, None)
    return float(np.sum((c - r) * np.log(c / r)))


def psi_numeric(ref, cur, bins=10):
    ref, cur = np.asarray(ref, float), np.asarray(cur, float)
    ref, cur = ref[~np.isnan(ref)], cur[~np.isnan(cur)]
    if len(ref) == 0 or len(cur) == 0:
        return float("nan")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges = np.array([-np.inf, np.inf]) if len(edges) < 2 else edges
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / len(cur)
    return _psi(r, c)


def psi_categorical(ref, cur):
    cats = sorted(set(ref.dropna()) | set(cur.dropna()))
    r = ref.value_counts(normalize=True).reindex(cats).fillna(0).to_numpy()
    c = cur.value_counts(normalize=True).reindex(cats).fillna(0).to_numpy()
    return _psi(r, c)


def _severity(psi):
    t = THRESHOLDS
    return "high" if psi >= t["psi_high"] else "moderate" if psi >= t["psi_moderate"] else "none"


def drift_report(ref: pd.DataFrame, cur: pd.DataFrame, num=NUM_FEATURES, cat=CAT_FEATURES) -> pd.DataFrame:
    rows = []
    for c in num:
        a, b = ref[c].dropna(), cur[c].dropna()
        if len(a) < 20 or len(b) < 20:
            continue
        ks = stats.ks_2samp(a, b)
        sd = np.sqrt((a.var() + b.var()) / 2) or np.nan
        rows.append({"feature": c, "type": "numerical", "test": "KS", "statistic": ks.statistic,
                     "p_value": ks.pvalue, "effect": ks.statistic, "ref_mean": a.mean(), "cur_mean": b.mean(),
                     "std_mean_diff": abs(a.mean() - b.mean()) / sd if sd == sd else 0.0,
                     "psi": psi_numeric(a, b)})
    for c in cat:
        a, b = ref[c].dropna(), cur[c].dropna()
        if len(a) < 20 or len(b) < 20:
            continue
        cats = sorted(set(a) | set(b))
        tab = np.array([a.value_counts().reindex(cats).fillna(0), b.value_counts().reindex(cats).fillna(0)])
        tab = tab[:, tab.sum(0) > 0]
        if tab.shape[1] < 2:
            chi, p, v = 0.0, 1.0, 0.0
        else:
            chi, p, _, _ = stats.chi2_contingency(tab)
            v = float(np.sqrt(chi / tab.sum()))
        rows.append({"feature": c, "type": "categorical", "test": "chi2", "statistic": chi, "p_value": p,
                     "effect": v, "ref_mean": np.nan, "cur_mean": np.nan, "std_mean_diff": np.nan,
                     "psi": psi_categorical(a, b)})
    r = pd.DataFrame(rows)
    if r.empty:
        return r
    r["p_adj"] = bh_adjust(r["p_value"])
    r["raw_significant"] = r["p_value"] < THRESHOLDS["alpha"]
    r["fdr_significant"] = r["p_adj"] < THRESHOLDS["alpha"]
    r["severity"] = r["psi"].map(_severity)
    r["drifted"] = r["fdr_significant"] & (r["psi"] >= THRESHOLDS["psi_moderate"])
    return r.sort_values("psi", ascending=False).reset_index(drop=True)


def summarize(r: pd.DataFrame) -> dict:
    n = max(len(r), 1)
    return {"features": len(r), "raw_significant": int(r.raw_significant.sum()),
            "fdr_significant": int(r.fdr_significant.sum()), "drifted": int(r.drifted.sum()),
            "drift_share": float(r.drifted.sum() / n), "mean_psi": float(r.psi.mean()),
            "high_severity": int((r.severity == "high").sum())}
