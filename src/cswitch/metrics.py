"""Anticipatory F1, duration accuracy, per-cs_type macro average, and σ_universality."""
from __future__ import annotations

import statistics


def prf(gold: list[int], pred: list[int]) -> dict:
    tp = sum(g and p for g, p in zip(gold, pred))
    fp = sum((not g) and p for g, p in zip(gold, pred))
    fn = sum(g and not p for g, p in zip(gold, pred))
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}


def best_threshold(gold: list[int], score: list[float]) -> float:
    """Threshold maximizing SWITCH-class F1 (tuned on dev, applied to test)."""
    cands = sorted(set(round(s, 4) for s in score))
    if len(cands) > 400:
        cands = [cands[int(i * (len(cands) - 1) / 399)] for i in range(400)]
    return max(cands, key=lambda t: prf(gold, [int(s >= t) for s in score])["f1"])


def accuracy(gold: list[int], pred: list[int]) -> float:
    return sum(g == p for g, p in zip(gold, pred)) / len(gold) if gold else 0.0


def macro_f1_by_group(gold, pred, groups) -> tuple[float, dict]:
    per = {}
    for g in sorted(set(groups)):
        idx = [i for i, x in enumerate(groups) if x == g]
        per[g] = prf([gold[i] for i in idx], [pred[i] for i in idx])["f1"]
    return sum(per.values()) / len(per), per


def universality(per_pair_f1: dict[str, float]) -> dict:
    v = list(per_pair_f1.values())
    return {"mean_f1": statistics.mean(v), "sigma_universality": statistics.pstdev(v)}
