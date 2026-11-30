"""Error analysis: why some pairs (Russian) lag and others (Japanese) don't.

Works on the common test decision set and the saved per-decision predictions of every run.

Model side (per backbone, averaged over seeds):
  - recall by switch direction (L1->en vs en->L1)
  - recall with / without a punctuation cue right before the switch
  - recall by the length bin of the upcoming burst
  - false-alarm rate at punctuation vs at a word
Data side (per pair, no model):
  - switch rate, share of switches after punctuation, share of en->L1 switches, burst-length mix
  - share of 1-2 word English insertions that start with a capital letter (names, titles)
  - sub-word fragmentation (pieces per word) of L1 and English words for every tokenizer
  - Pearson r between model F1 and each data factor across the 5 pairs (only 5 points: descriptive)
Plus the most frequent missed-switch and false-alarm contexts for Russian and Japanese.

    python scripts/error_analysis.py   # -> results/update2/error_analysis.json + error_analysis.md
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from aggregate import MODEL_LABEL, MODEL_ORDER, load_runs, run_pairs  # noqa: E402
from cswitch.data import PAIRS, read_processed  # noqa: E402
from cswitch.evaluation import common_keys  # noqa: E402

PAIR_IDS = [p for p, *_ in PAIRS.values()]
PROCESSED = ROOT / "data" / "processed"
DUR_NAMES = ["Small", "Medium", "Large"]


def decision_features(keys):
    """key -> features of the decision point (from the processed test split)."""
    feats = {}
    for pair in PAIR_IDS:
        for u in read_processed(PROCESSED / f"{pair}.jsonl", "test"):
            toks = u["tokens"]
            for k, (pos, cur_lid, _, y_sw, y_dur, direction) in enumerate(u["decisions"]):
                key = (pair, u["row"], u["turn"], k)
                if key not in keys:
                    continue
                # the next lexical word is the first token after pos with a language
                nxt = next(t for t in toks[pos + 1:] if t[3] is not None)
                feats[key] = {
                    "pair": pair, "y_sw": y_sw, "y_dur": y_dur,
                    "is_punct": toks[pos][3] is None,
                    "to_en": y_sw == 1 and nxt[3] == "en",
                    "cur_tok": toks[pos][0].lower(),
                    "next_tok": nxt[0],
                    "cap_insertion": y_sw == 1 and nxt[3] == "en" and y_dur == 0 and nxt[0][:1].isupper(),
                }
    return feats


def rate(values):
    return float(np.mean(values)) if len(values) else float("nan")


def model_breakdown(run, keys, feats):
    """Recall / false-alarm rates by group for one run, per pair."""
    out = {}
    for pair in PAIR_IDS:
        hits = defaultdict(list)
        thr = run["thresholds"][pair]
        for key in keys:
            if key[0] != pair:
                continue
            f = feats[key]
            pred = run["preds"][key]["p_sw"] >= thr
            if f["y_sw"] == 1:
                hits["recall: L1->en" if f["to_en"] else "recall: en->L1"].append(pred)
                hits["recall: after punctuation" if f["is_punct"] else "recall: no punctuation cue"].append(pred)
                hits[f"recall: {DUR_NAMES[f['y_dur']]} burst"].append(pred)
            else:
                hits["false alarm: at punctuation" if f["is_punct"] else "false alarm: at a word"].append(pred)
        out[pair] = {g: rate(v) for g, v in hits.items()}
    return out


def data_factors(keys, feats, backbones):
    out = {}
    for pair in PAIR_IDS:
        fs = [feats[k] for k in keys if k[0] == pair]
        sw = [f for f in fs if f["y_sw"] == 1]
        out[pair] = {
            "switch rate": rate([f["y_sw"] for f in fs]),
            "switches after punctuation": rate([f["is_punct"] for f in sw]),
            "en->L1 share of switches": rate([not f["to_en"] for f in sw]),
            "Small / Medium / Large": [rate([f["y_dur"] == b for f in sw]) for b in range(3)],
            "capitalized 1-2 word en insertions": rate([f["cap_insertion"] for f in sw]),
        }
    # fragmentation: sub-word pieces per lexical word, split by language
    for b in backbones:
        tok = AutoTokenizer.from_pretrained(b)
        short = b.split("/")[-1]
        for pair, l1, _ in PAIRS.values():
            if pair not in PAIR_IDS:
                continue
            words = {"L1": [], "en": []}
            for u in read_processed(PROCESSED / f"{pair}.jsonl", "test"):
                for t in u["tokens"]:
                    if t[3] == l1:
                        words["L1"].append(t[0])
                    elif t[3] == "en":
                        words["en"].append(t[0])
            for lang, ws in words.items():
                enc = tok(ws, add_special_tokens=False)["input_ids"]
                out[pair][f"pieces/word {lang} ({short})"] = float(np.mean([len(x) for x in enc])) if ws else float("nan")
    return out


def top_contexts(run, keys, feats, pair, n=12):
    """Most frequent current tokens at missed switches and at false alarms."""
    thr = run["thresholds"][pair]
    miss, miss_total, fa, fa_total = Counter(), Counter(), Counter(), Counter()
    for key in sorted(k for k in keys if k[0] == pair):  # sorted: ties in most_common follow insertion order
        f = feats[key]
        pred = run["preds"][key]["p_sw"] >= thr
        if f["y_sw"] == 1:
            miss_total[f["cur_tok"]] += 1
            if not pred:
                miss[f["cur_tok"]] += 1
        else:
            fa_total[f["cur_tok"]] += 1
            if pred:
                fa[f["cur_tok"]] += 1
    return {
        "missed switches (current token, misses, of total switches there)":
            [[t, c, miss_total[t]] for t, c in miss.most_common(n)],
        "false alarms (current token, false alarms, of total non-switch there)":
            [[t, c, fa_total[t]] for t, c in fa.most_common(n)],
    }


def pearson(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(ROOT / "results" / "runs" / "update2"))
    ap.add_argument("--out", default=str(ROOT / "results" / "update2"))
    ap.add_argument("--max-len", type=int, default=128)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    runs = load_runs(args.runs)
    global PAIR_IDS
    PAIR_IDS = run_pairs(runs)
    models = [m for m in MODEL_ORDER if m in runs] + [m for m in runs if m not in MODEL_ORDER]
    backbones = sorted({r["backbone"] for m in models for r in runs[m]})
    keys = common_keys(PROCESSED, PAIR_IDS, "test", backbones, args.max_len, ROOT / "data" / "cache")
    for m in models:
        for r in runs[m]:
            keys &= r["preds"].keys()
    feats = decision_features(keys)

    result = {"data": data_factors(keys, feats, backbones), "models": {}, "contexts": {}, "correlation": {}}
    for m in models:
        per_seed = [model_breakdown(r, keys, feats) for r in runs[m]]
        groups = sorted({g for x in per_seed for p in PAIR_IDS for g in x[p]})
        result["models"][m] = {p: {g: float(np.nanmean([x[p].get(g, np.nan) for x in per_seed])) for g in groups}
                               for p in PAIR_IDS}
        first = min(runs[m], key=lambda r: r["seed"])
        result["contexts"][m] = {p: top_contexts(first, keys, feats, p) for p in ("ru-en", "ja-en")}

    # correlation of each model's per-pair F1 (from summary.json) with the data factors
    summary_path = out / "summary.json"
    if summary_path.exists():
        summary = json.load(open(summary_path))
        for m in models:
            f1 = [summary["models"][m]["per_pair"][p]["f1"]["mean"] for p in PAIR_IDS]
            result["correlation"][m] = {}
            for factor, v in result["data"][PAIR_IDS[0]].items():
                if isinstance(v, list):
                    continue
                result["correlation"][m][factor] = pearson(f1, [result["data"][p][factor] for p in PAIR_IDS])

    json.dump(result, open(out / "error_analysis.json", "w"), indent=1, ensure_ascii=False)
    write_markdown(result, models, out / "error_analysis.md")
    print("wrote", out / "error_analysis.json", "and", out / "error_analysis.md")


def write_markdown(r, models, path):
    L = ["# Error analysis (common test decision set)\n", "## Data factors per pair\n"]
    factors = list(r["data"][PAIR_IDS[0]].keys())
    L.append("| Factor | " + " | ".join(PAIR_IDS) + " |")
    L.append("|---" * (len(PAIR_IDS) + 1) + "|")
    for f in factors:
        cells = []
        for p in PAIR_IDS:
            v = r["data"][p][f]
            cells.append(" / ".join(f"{x:.2f}" for x in v) if isinstance(v, list) else f"{v:.3f}")
        L.append(f"| {f} | " + " | ".join(cells) + " |")
    for m in models:
        L.append(f"\n## {MODEL_LABEL.get(m, m)}: recall and false-alarm rate by group\n")
        groups = sorted({g for p in PAIR_IDS for g in r["models"][m][p]})
        L.append("| Group | " + " | ".join(PAIR_IDS) + " |")
        L.append("|---" * (len(PAIR_IDS) + 1) + "|")
        for g in groups:
            L.append(f"| {g} | " + " | ".join(f"{r['models'][m][p].get(g, float('nan')):.3f}" for p in PAIR_IDS) + " |")
        if r["correlation"].get(m):
            L.append("\nPearson r between per-pair F1 and data factor (5 pairs, descriptive only): " +
                     "; ".join(f"{k}: {v:+.2f}" for k, v in r["correlation"][m].items()))
        for p, ctx in r["contexts"][m].items():
            for title, rows in ctx.items():
                L.append(f"\n{p}, {title}: " + ", ".join(f"`{t}` {c}/{n}" for t, c, n in rows))
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
