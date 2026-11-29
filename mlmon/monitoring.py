"""Monthly performance, drift-aware alerts, prediction drift, data quality, retraining simulation."""
import numpy as np
import pandas as pd
from sklearn.base import clone

from .config import CAT_FEATURES, CLASSES, FEATURES, NUM_FEATURES, TARGET, THRESHOLDS
from .drift import drift_report, psi_numeric, summarize, _psi
from .metrics import bootstrap_f1_ci, evaluate


def score_months(model, mon: pd.DataFrame):
    """Return (per-month metrics DataFrame, dict month_idx -> proba)."""
    rows, probas = [], {}
    for m, g in mon.groupby("Month_idx"):
        proba = model.predict_proba(g[FEATURES])
        met = evaluate(g[TARGET], proba)
        lo, hi = bootstrap_f1_ci(g[TARGET], proba.argmax(1), THRESHOLDS["bootstrap"])
        rows.append({"month_idx": int(m), "month": g["Month"].iloc[0], **met, "f1_ci_low": lo, "f1_ci_high": hi})
        probas[int(m)] = proba
    return pd.DataFrame(rows), probas


def monthly_drift(ref: pd.DataFrame, mon: pd.DataFrame):
    detail, summ = [], []
    for m, g in mon.groupby("Month_idx"):
        r = drift_report(ref, g)
        r.insert(0, "month", g["Month"].iloc[0])
        r.insert(0, "month_idx", int(m))
        detail.append(r)
        summ.append({"month_idx": int(m), "month": g["Month"].iloc[0], **summarize(r)})
    return pd.concat(detail, ignore_index=True), pd.DataFrame(summ)


def build_alerts(perf: pd.DataFrame, base: dict, drift_summ: pd.DataFrame) -> pd.DataFrame:
    t = THRESHOLDS
    out = []
    for _, r in perf.iterrows():
        ds = drift_summ[drift_summ.month_idx == r.month_idx].iloc[0]
        d_f1, d_auc = r.macro_f1 - base["macro_f1"], r.roc_auc - base["roc_auc"]
        significant = r.f1_ci_high < base["macro_f1"]  # drop unlikely to be sampling noise
        breach = d_f1 < -t["f1_drop"] or d_auc < -t["auc_drop"]
        crit = d_f1 <= -t["critical_mult"] * t["f1_drop"] or d_auc <= -t["critical_mult"] * t["auc_drop"]
        if breach and significant:
            status, reason = ("Critical", "large significant performance drop") if crit else ("Warning", "significant performance drop")
        elif breach:
            status, reason = "Watch", "drop exceeds threshold but is within sampling noise"
        elif ds.drift_share >= t["drift_share_watch"]:
            status, reason = "Watch", "input drift without performance loss"
        else:
            status, reason = "Stable", "within thresholds"
        out.append({"month_idx": int(r.month_idx), "month": r.month, "n": int(r.n), "macro_f1": r.macro_f1,
                    "delta_f1": d_f1, "roc_auc": r.roc_auc, "delta_auc": d_auc, "f1_ci_low": r.f1_ci_low,
                    "f1_ci_high": r.f1_ci_high, "drifted_features": int(ds.drifted), "drift_share": ds.drift_share,
                    "status": status, "reason": reason})
    return pd.DataFrame(out)


def prediction_drift(ref_proba, ref_y, month_probas, mon: pd.DataFrame) -> pd.DataFrame:
    ref_pred = ref_proba.argmax(1)
    ref_cnt = np.bincount(ref_pred, minlength=len(CLASSES)) / len(ref_pred)
    ref_conf = ref_proba.max(1)
    rows = []
    for m, proba in month_probas.items():
        g = mon[mon.Month_idx == m]
        pred = proba.argmax(1)
        cnt = np.bincount(pred, minlength=len(CLASSES)) / len(pred)
        true = np.bincount(g[TARGET], minlength=len(CLASSES)) / len(g)
        ref_true = np.bincount(ref_y, minlength=len(CLASSES)) / len(ref_y)
        rows.append({"month_idx": m, "month": g["Month"].iloc[0], "pred_class_psi": _psi(ref_cnt, cnt),
                     "confidence_psi": psi_numeric(ref_conf, proba.max(1)), "mean_confidence": float(proba.max(1).mean()),
                     "label_psi": _psi(ref_true, true),
                     **{f"pred_share_{c}": float(cnt[i]) for i, c in enumerate(CLASSES)},
                     **{f"true_share_{c}": float(true[i]) for i, c in enumerate(CLASSES)}})
    return pd.DataFrame(rows)


def quality_report(mon: pd.DataFrame, flags: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for m, g in mon.groupby("Month_idx"):
        f = flags.loc[g.index]
        for col in f.columns:
            rows.append({"month_idx": int(m), "month": g["Month"].iloc[0], "feature": col,
                         "kind": "invalid_or_missing_raw", "rate": float(f[col].mean())})
        for col in CAT_FEATURES:
            seen = set(train[col].unique())
            rows.append({"month_idx": int(m), "month": g["Month"].iloc[0], "feature": col,
                         "kind": "unseen_category", "rate": float((~g[col].isin(seen)).mean())})
    return pd.DataFrame(rows)


def retrain_simulation(kind, build, df: pd.DataFrame, perf: pd.DataFrame, first_mon: int) -> pd.DataFrame:
    """Static model vs. model retrained on all months before each monitored month."""
    rows = []
    for _, r in perf.iterrows():
        m = int(r.month_idx)
        past, cur = df[df.Month_idx < m], df[df.Month_idx == m]
        model = build(kind, past)
        met = evaluate(cur[TARGET], model.predict_proba(cur[FEATURES]))
        rows.append({"month_idx": m, "month": r.month, "static_macro_f1": r.macro_f1, "retrained_macro_f1": met["macro_f1"],
                     "gain_macro_f1": met["macro_f1"] - r.macro_f1, "static_roc_auc": r.roc_auc,
                     "retrained_roc_auc": met["roc_auc"], "train_rows": int(len(past))})
    return pd.DataFrame(rows)


def evaluate_batch(model, base: dict, ref: pd.DataFrame, batch: pd.DataFrame) -> dict:
    """Score a labelled production batch (already cleaned) against baseline + reference sample."""
    proba = model.predict_proba(batch[FEATURES])
    met = evaluate(batch[TARGET], proba)
    lo, hi = bootstrap_f1_ci(batch[TARGET], proba.argmax(1), THRESHOLDS["bootstrap"])
    dr = drift_report(ref, batch)
    summ = summarize(dr)
    t = THRESHOLDS
    d_f1, d_auc = met["macro_f1"] - base["macro_f1"], met["roc_auc"] - base["roc_auc"]
    breach = d_f1 < -t["f1_drop"] or d_auc < -t["auc_drop"]
    status = ("Warning" if hi < base["macro_f1"] else "Watch") if breach else ("Watch" if summ["drift_share"] >= t["drift_share_watch"] else "Stable")
    return {"metrics": met, "f1_ci": [lo, hi], "delta_f1": d_f1, "delta_auc": d_auc, "status": status,
            "drift_summary": summ, "drifted_features": dr[dr.drifted].feature.tolist(),
            "drift_detail": dr.round(5).to_dict("records")}
