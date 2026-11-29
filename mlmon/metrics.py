import numpy as np
from sklearn.metrics import log_loss, roc_auc_score

from .config import CLASSES

K = len(CLASSES)


def _cm(y, p):
    return np.bincount(np.asarray(y) * K + np.asarray(p), minlength=K * K).reshape(K, K)


def _macro_f1(cm):
    tp = np.diag(cm).astype(float)
    prec = tp / np.maximum(cm.sum(0), 1)
    rec = tp / np.maximum(cm.sum(1), 1)
    return float(np.mean(2 * prec * rec / np.maximum(prec + rec, 1e-12)))


def evaluate(y, proba) -> dict:
    y = np.asarray(y)
    p = proba.argmax(1)
    cm = _cm(y, p)
    tp = np.diag(cm).astype(float)
    rec = tp / np.maximum(cm.sum(1), 1)
    prec = tp / np.maximum(cm.sum(0), 1)
    try:
        auc = float(roc_auc_score(y, proba, multi_class="ovr", average="macro", labels=list(range(K))))
    except ValueError:
        auc = float("nan")
    out = {"n": int(len(y)), "accuracy": float(tp.sum() / cm.sum()), "macro_f1": _macro_f1(cm),
           "balanced_accuracy": float(rec.mean()), "roc_auc": auc,
           "log_loss": float(log_loss(y, proba, labels=list(range(K))))}
    for i, c in enumerate(CLASSES):
        out[f"recall_{c}"] = float(rec[i])
        out[f"precision_{c}"] = float(prec[i])
    return out


def bootstrap_f1_ci(y, pred, n_boot=200, seed=0, level=0.95):
    """Percentile bootstrap CI of macro-F1 (fast, confusion-matrix based)."""
    rng = np.random.default_rng(seed)
    y, pred = np.asarray(y), np.asarray(pred)
    n = len(y)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        vals[b] = _macro_f1(_cm(y[idx], pred[idx]))
    a = (1 - level) / 2
    return float(np.quantile(vals, a)), float(np.quantile(vals, 1 - a))
