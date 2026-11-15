"""Naive (non-neural) baselines that only see the *current* token.

B0 predicts a switch everywhere. B1-B3 estimate P(switch | feature of the current token) on train
with m-estimate smoothing, then pick the threshold that maximizes switch F1 on dev.
D0/D1 are the duration baselines, scored at gold switch points only.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

from .data import read_processed
from .metrics import accuracy, best_threshold, macro_f1_by_group, prf, universality

M = 5.0  # m-estimate smoothing toward the pair prior

BASELINES = {
    "B1 current-LID": lambda x: x["cur_lid"],
    "B2 current-LID + is-punct": lambda x: (x["cur_lid"], x["is_punct"]),
    "B3 current-token identity": lambda x: (x["cur_lid"], x["tok"]),
}


def points(processed_dir: Path, pair: str, split: str, keys: set | None = None):
    """One record per word-level decision point. keys: optional set of (pair, row, turn, k) to keep."""
    for u in read_processed(Path(processed_dir) / f"{pair}.jsonl", split):
        for k, (pos, cur_lid, _, y_sw, y_dur, direction) in enumerate(u["decisions"]):
            key = (pair, u["row"], u["turn"], k)
            if keys is not None and key not in keys:
                continue
            tok, _, _, tok_lid = u["tokens"][pos]
            yield {
                "key": key, "tok": tok.lower(), "cur_lid": cur_lid, "is_punct": tok_lid is None,
                "y_sw": y_sw, "y_dur": y_dur, "dir": direction, "cs_type": u["cs_type"],
            }


def fit_rate(train, key):
    n, k = Counter(), Counter()
    for x in train:
        n[key(x)] += 1
        k[key(x)] += x["y_sw"]
    prior = sum(k.values()) / sum(n.values())
    return lambda x: (k[key(x)] + M * prior) / (n[key(x)] + M), prior


def run_baselines(processed_dir: Path, pairs, dev_keys: set | None = None, test_keys: set | None = None,
                  verbose: bool = True) -> dict:
    """Fit on all train points, tune thresholds on dev, score on test (optionally restricted to key sets)."""
    results = defaultdict(dict)
    for pair in pairs:
        train = list(points(processed_dir, pair, "train"))
        dev = list(points(processed_dir, pair, "dev", dev_keys))
        test = list(points(processed_dir, pair, "test", test_keys))
        g_dev = [x["y_sw"] for x in dev]
        g_test = [x["y_sw"] for x in test]
        pos_rate = sum(g_test) / len(g_test)
        results["B0 all-switch"][pair] = {"f1": prf(g_test, [1] * len(g_test))["f1"], "pos_rate": pos_rate}

        for name, key in BASELINES.items():
            rate, _ = fit_rate(train, key)
            thr = best_threshold(g_dev, [rate(x) for x in dev])
            pred = [int(rate(x) >= thr) for x in test]
            macro, per_type = macro_f1_by_group(g_test, pred, [x["cs_type"] for x in test])
            results[name][pair] = {**prf(g_test, pred), "threshold": thr, "macro_f1_cs_type": macro,
                                   "f1_by_cs_type": per_type}

        # duration: majority bin overall / per switch direction
        by_dir = defaultdict(Counter)
        for x in train:
            if x["y_sw"]:
                by_dir[x["dir"]][x["y_dur"]] += 1
        gold_sw = [x for x in test if x["y_sw"]]
        global_major = Counter(x["y_dur"] for x in train if x["y_sw"]).most_common(1)[0][0]
        results["D0 duration majority"][pair] = {
            "acc": accuracy([x["y_dur"] for x in gold_sw], [global_major] * len(gold_sw))}
        results["D1 duration majority | direction"][pair] = {"acc": accuracy(
            [x["y_dur"] for x in gold_sw], [by_dir[x["dir"]].most_common(1)[0][0] for x in gold_sw])}
        if verbose:
            print(pair, "done", f"test decisions={len(test)} pos_rate={pos_rate:.3f}")

    summary = {}
    for name, per in results.items():
        metric = "acc" if name.startswith("D") else "f1"
        summary[name] = universality({k: v[metric] for k, v in per.items()})
        if verbose:
            print(f"{name:34s}", " ".join(f"{k}={v[metric]:.3f}" for k, v in per.items()),
                  f"| mean={summary[name]['mean_f1']:.3f} σ={summary[name]['sigma_universality']:.3f}")
    return {"per_pair": dict(results), "summary": summary}
