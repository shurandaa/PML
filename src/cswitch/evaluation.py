"""Shared scoring code: per-decision prediction files, the common decision set, per-pair metrics.

A decision point is identified by its key (pair, row, turn, k): conversation row, turn index inside the
conversation, and index k of the decision inside the utterance (see data.make_decisions).

Each backbone's tokenizer drops a slightly different set of decision points during alignment
(collisions inside one sub-word, truncation). To compare backbones fairly, all of them (and the
baselines) are scored on the *common* set: the decisions kept by every tokenizer.
"""
from __future__ import annotations

import csv
import gzip
from pathlib import Path

from .data import read_processed
from .metrics import accuracy, macro_f1_by_group, prf
from .streaming import aligned_split

PRED_FIELDS = ["pair", "row", "turn", "k", "y_sw", "p_sw", "y_dur", "dur_pred", "p_dur0", "p_dur1", "p_dur2"]


def write_predictions(path: Path, records: list[dict]):
    """One row per decision: gold labels, P(switch), predicted duration bin and the 3 duration probabilities."""
    with gzip.open(path, "wt", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(PRED_FIELDS)
        for r in records:
            w.writerow([r["pair"], r["row"], r["turn"], r["k"], r["y_sw"], f"{r['p_sw']:.5f}", r["y_dur"], r["dur_pred"]]
                       + [f"{p:.4f}" for p in r["p_dur"]])


def read_predictions(path: Path) -> dict:
    """key -> {y_sw, p_sw, y_dur, dur_pred, p_dur}"""
    out = {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            key = (r["pair"], int(r["row"]), int(r["turn"]), int(r["k"]))
            rec = {"y_sw": int(r["y_sw"]), "p_sw": float(r["p_sw"]),
                   "y_dur": int(r["y_dur"]), "dur_pred": int(r["dur_pred"])}
            if "p_dur0" in r:
                rec["p_dur"] = [float(r["p_dur0"]), float(r["p_dur1"]), float(r["p_dur2"])]
            out[key] = rec
    return out


def cs_type_map(processed_dir: Path, pairs, split: str) -> dict:
    """(pair, row, turn) -> SwitchLingua cs_type, for the per-switch-type breakdown."""
    out = {}
    for p in pairs:
        for u in read_processed(Path(processed_dir) / f"{p}.jsonl", split):
            out[(p, u["row"], u["turn"])] = u["cs_type"]
    return out


def kept_keys(processed_dir: Path, pair: str, split: str, tokenizer, max_len: int, cache_dir=None) -> set:
    items, _ = aligned_split(Path(processed_dir) / f"{pair}.jsonl", split, tokenizer, max_len, cache_dir)
    keys = set()
    for x in items:
        for k in x["kept"]:
            keys.add((pair, x["row"], x["turn"], k))
    return keys


def common_keys(processed_dir: Path, pairs, split: str, backbones, max_len: int = 128, cache_dir=None) -> set:
    """Decision points that survive sub-word alignment for every backbone in `backbones`."""
    from transformers import AutoTokenizer

    common = None
    for b in backbones:
        tok = AutoTokenizer.from_pretrained(b)
        keys = set()
        for p in pairs:
            keys |= kept_keys(processed_dir, p, split, tok, max_len, cache_dir)
        common = keys if common is None else common & keys
    return common if common is not None else set()


def score_pair(recs: list[dict], threshold: float, cs_types: list[str]) -> dict:
    """Metrics for one language pair. recs: prediction dicts; cs_types: the cs_type of each rec."""
    gold = [r["y_sw"] for r in recs]
    pred = [int(r["p_sw"] >= threshold) for r in recs]
    macro, per_type = macro_f1_by_group(gold, pred, cs_types)
    sw = [r for r in recs if r["y_sw"] == 1]
    dur_acc = accuracy([r["y_dur"] for r in sw], [r["dur_pred"] for r in sw])
    return {**prf(gold, pred), "threshold": threshold, "macro_f1_cs_type": macro, "f1_by_cs_type": per_type,
            "duration_acc": dur_acc, "n_test_decisions": len(recs)}


def score_predictions(preds: dict, thresholds: dict, cs_type_of: dict, keys: set | None = None) -> dict:
    """Per-pair metrics from a predictions dict, optionally restricted to a set of keys."""
    by_pair = {}
    for key, r in preds.items():
        if keys is not None and key not in keys:
            continue
        by_pair.setdefault(key[0], []).append((key, r))
    out = {}
    for pair in sorted(by_pair):
        rows = by_pair[pair]
        recs = [r for _, r in rows]
        types = [cs_type_of[(k[0], k[1], k[2])] for k, _ in rows]
        out[pair] = score_pair(recs, thresholds[pair], types)
    return out
