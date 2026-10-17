"""Naive (non-neural) baselines on word-level decision points -> results/baselines.json.

All baselines see only the *current* token, which is the point of the Update-1 question
"how does a naive model perform when predicting a switch based only on the current token?".
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cswitch.data import PAIRS, read_processed  # noqa: E402
from cswitch.streaming import align  # noqa: E402
from cswitch.metrics import accuracy, best_threshold, macro_f1_by_group, prf, universality  # noqa: E402

M = 5.0  # m-estimate smoothing toward the pair prior


def points(pair, split, keep_only=None):
    """One record per decision point: (current token, features, gold labels, cs_type).

    keep_only: optional tokenizer; restrict to decisions that survive sub-word alignment for it, so that
    baselines and that model are scored on exactly the same points.
    """
    for u in read_processed(ROOT / "data" / "processed" / f"{pair}.jsonl", split):
        kept = set(align(u, keep_only, 128)["kept"]) if keep_only else None
        for k, (pos, cur_lid, _, y_sw, y_dur, direction) in enumerate(u["decisions"]):
            if kept is not None and k not in kept:
                continue
            tok, _, _, tok_lid = u["tokens"][pos]
            yield {
                "tok": tok.lower(), "cur_lid": cur_lid, "is_punct": tok_lid is None,
                "y_sw": y_sw, "y_dur": y_dur, "dir": direction, "cs_type": u["cs_type"],
            }


def fit_rate(train, key):
    n, k = Counter(), Counter()
    for x in train:
        n[key(x)] += 1
        k[key(x)] += x["y_sw"]
    prior = sum(k.values()) / sum(n.values())
    return lambda x: (k[key(x)] + M * prior) / (n[key(x)] + M), prior


BASELINES = {
    "B1 current-LID": lambda x: x["cur_lid"],
    "B2 current-LID + is-punct": lambda x: (x["cur_lid"], x["is_punct"]),
    "B3 current-token identity": lambda x: (x["cur_lid"], x["tok"]),
}

ALIGN_TO = None
if "--align-to" in sys.argv:  # e.g. --align-to FacebookAI/xlm-roberta-base
    from transformers import AutoTokenizer
    ALIGN_TO = AutoTokenizer.from_pretrained(sys.argv[sys.argv.index("--align-to") + 1])
OUT = "baselines.json" if ALIGN_TO is None else f"baselines_aligned_{ALIGN_TO.name_or_path.split('/')[-1]}.json"

results = defaultdict(dict)
for pair, *_ in PAIRS.values():
    train = list(points(pair, "train"))
    dev, test = (list(points(pair, s, ALIGN_TO)) for s in ("dev", "test"))
    g_dev, g_test = [x["y_sw"] for x in dev], [x["y_sw"] for x in test]
    p = sum(g_test) / len(g_test)
    results["B0 all-switch"][pair] = {"f1": prf(g_test, [1] * len(g_test))["f1"], "pos_rate": p}

    for name, key in BASELINES.items():
        rate, _ = fit_rate(train, key)
        thr = best_threshold(g_dev, [rate(x) for x in dev])
        pred = [int(rate(x) >= thr) for x in test]
        macro, per_type = macro_f1_by_group(g_test, pred, [x["cs_type"] for x in test])
        results[name][pair] = {**prf(g_test, pred), "threshold": thr, "macro_f1_cs_type": macro, "f1_by_cs_type": per_type}

    # duration: majority bin per switch direction, scored at gold switch points only
    by_dir = defaultdict(Counter)
    for x in train:
        if x["y_sw"]:
            by_dir[x["dir"]][x["y_dur"]] += 1
    gold_sw = [x for x in test if x["y_sw"]]
    global_major = Counter(x["y_dur"] for x in train if x["y_sw"]).most_common(1)[0][0]
    results["D0 duration majority"][pair] = {"acc": accuracy([x["y_dur"] for x in gold_sw], [global_major] * len(gold_sw))}
    results["D1 duration majority | direction"][pair] = {"acc": accuracy(
        [x["y_dur"] for x in gold_sw], [by_dir[x["dir"]].most_common(1)[0][0] for x in gold_sw])}
    print(pair, "done", f"test decisions={len(test)} pos_rate={p:.3f}")

summary = {}
for name, per in results.items():
    key = "acc" if name.startswith("D") else "f1"
    summary[name] = universality({k: v[key] for k, v in per.items()})
    print(f"{name:34s}", " ".join(f"{k}={v[key]:.3f}" for k, v in per.items()),
          f"| mean={summary[name]['mean_f1']:.3f} σ={summary[name]['sigma_universality']:.3f}")

json.dump({"per_pair": results, "summary": summary}, open(ROOT / "results" / OUT, "w"), indent=1)
