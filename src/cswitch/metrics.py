"""Anticipatory F1, duration accuracy, per-cs_type macro average, and σ_universality."""
from __future__ import annotations

import statistics

import numpy as np


def prf(gold, pred) -> dict:
    """Precision / recall / F1 of the SWITCH class (label 1)."""
    g = np.asarray(gold, dtype=bool)
    p = np.asarray(pred, dtype=bool)
    tp = int((g & p).sum())
    fp = int((~g & p).sum())
    fn = int((g & ~p).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"precision": prec, "recall": rec, "f1": f1}


def best_threshold(gold, score) -> float:
    """Threshold maximizing SWITCH-class F1 (tuned on dev, applied to test).

    Exact sweep: sort scores high to low, then predicting 1 for the top i points has
    TP = cumsum(gold)[i] and F1 = 2TP / (#predicted + #gold positives). Only the last index of a
    run of equal scores is a valid cut, because the rule is score >= threshold.
    """
    g = np.asarray(gold, dtype=np.int64)
    s = np.asarray(score, dtype=np.float64)
    if len(s) == 0:
        return 0.5
    order = np.argsort(-s, kind="stable")
    s_sorted = s[order]
    tp = np.cumsum(g[order])
    n_pred = np.arange(1, len(s) + 1)
    f1 = 2 * tp / (n_pred + g.sum())
    valid_cut = np.append(s_sorted[1:] != s_sorted[:-1], True)
    f1 = np.where(valid_cut, f1, -1.0)
    return float(s_sorted[int(np.argmax(f1))])


def accuracy(gold, pred) -> float:
    if len(gold) == 0:
        return 0.0
    return float((np.asarray(gold) == np.asarray(pred)).mean())


def macro_f1_by_group(gold, pred, groups) -> tuple[float, dict]:
    gold = np.asarray(gold)
    pred = np.asarray(pred)
    groups = np.asarray(groups)
    per = {}
    for grp in sorted(set(groups.tolist())):
        m = groups == grp
        per[grp] = prf(gold[m], pred[m])["f1"]
    return sum(per.values()) / len(per), per


def universality(per_pair_f1: dict[str, float]) -> dict:
    """Mean over pairs and σ_universality = population std of the per-pair scores."""
    v = list(per_pair_f1.values())
    return {"mean_f1": statistics.mean(v), "sigma_universality": statistics.pstdev(v)}


def mean_sd(values) -> dict:
    """Mean and sample std over seeds (sd = 0 when there is only one run)."""
    v = list(values)
    return {"mean": statistics.mean(v), "sd": statistics.stdev(v) if len(v) > 1 else 0.0, "n": len(v)}
