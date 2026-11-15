"""Naive (non-neural) baselines on word-level decision points -> results/baselines*.json.

All baselines see only the *current* token (the Update-1 question: how well does a naive model do
when predicting a switch from the current token alone?).

    python scripts/run_baselines.py                                   # all word-level decision points
    python scripts/run_baselines.py --align-to FacebookAI/xlm-roberta-base
    python scripts/run_baselines.py --align-to FacebookAI/xlm-roberta-base,google-bert/bert-base-multilingual-cased,Qwen/Qwen2.5-0.5B

With --align-to, dev and test are restricted to the decisions that survive sub-word alignment for every
listed tokenizer, so baselines and models are scored on exactly the same points.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cswitch.baselines import run_baselines  # noqa: E402
from cswitch.data import PAIRS  # noqa: E402
from cswitch.evaluation import common_keys  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--align-to", default=None, help="comma-separated tokenizer names")
ap.add_argument("--max-len", type=int, default=128)
args = ap.parse_args()

processed = ROOT / "data" / "processed"
pairs = [p for p, *_ in PAIRS.values()]
dev_keys = test_keys = None
out_name = "baselines.json"
if args.align_to:
    backbones = args.align_to.split(",")
    cache = ROOT / "data" / "cache"
    dev_keys = common_keys(processed, pairs, "dev", backbones, args.max_len, cache)
    test_keys = common_keys(processed, pairs, "test", backbones, args.max_len, cache)
    if len(backbones) == 1:
        out_name = f"baselines_aligned_{backbones[0].split('/')[-1]}.json"
    else:
        out_name = "baselines_common.json"

res = run_baselines(processed, pairs, dev_keys, test_keys)
if args.align_to:
    res["aligned_to"] = args.align_to.split(",")
json.dump(res, open(ROOT / "results" / out_name, "w"), indent=1)
print("wrote", ROOT / "results" / out_name)
