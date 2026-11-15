"""The linear-time align() must give the same result as the Update-1 version; the exact threshold sweep
must match brute force."""
import random
from collections import Counter
from pathlib import Path

import pytest
from transformers import AutoTokenizer

from cswitch.data import IGNORE, PAIRS, read_processed
from cswitch.metrics import best_threshold, prf
from cswitch.streaming import align

PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed"
TOKENIZERS = ["FacebookAI/xlm-roberta-base", "google-bert/bert-base-multilingual-cased", "Qwen/Qwen2.5-0.5B",
              "bigscience/bloom-560m"]


def align_update1(utt, tokenizer, max_len, stats):
    """Update-1 implementation (scans all sub-words for every decision), kept here as the reference."""
    enc = tokenizer(utt["text"], return_offsets_mapping=True, truncation=True, max_length=max_len)
    offs = enc["offset_mapping"]
    special = set(tokenizer.all_special_ids)
    sw = [IGNORE] * len(offs)
    dur = [IGNORE] * len(offs)
    text = utt["text"]
    kept = []
    for k, (_, _, next_start, y_sw, y_dur, _) in enumerate(utt["decisions"]):
        stats["decisions"] += 1
        j = None
        for i, (s, e) in enumerate(offs):
            if enc["input_ids"][i] in special or e == s:
                continue
            if e <= next_start:
                j = i
            else:
                if s < next_start and text[s:next_start].strip():
                    stats["shifted_straddle"] += 1
                break
        else:
            stats["dropped_truncated"] += 1
            continue
        if j is None:
            continue
        if sw[j] != IGNORE:
            stats["dropped_collision"] += 1
            continue
        sw[j], dur[j] = y_sw, y_dur
        kept.append(k)
        stats["aligned"] += 1
    return {"kept": kept, "y_sw": sw, "y_dur": dur}


@pytest.mark.skipif(not PROCESSED.exists(), reason="run scripts/build_dataset.py first")
@pytest.mark.parametrize("name", TOKENIZERS)
def test_fast_align_matches_update1(name):
    tok = AutoTokenizer.from_pretrained(name)
    for pair, *_ in PAIRS.values():
        utts = list(read_processed(PROCESSED / f"{pair}.jsonl", "dev"))
        random.Random(0).shuffle(utts)
        for u in utts[:150]:
            for max_len in (128, 16):  # 16 forces truncation
                s_new, s_old = Counter(), Counter()
                new = align(u, tok, max_len, s_new)
                old = align_update1(u, tok, max_len, s_old)
                assert new["kept"] == old["kept"] and new["y_sw"] == old["y_sw"] and new["y_dur"] == old["y_dur"]
                assert s_new == s_old


def test_best_threshold_matches_brute_force():
    rng = random.Random(1)
    for _ in range(30):
        n = rng.randint(5, 200)
        gold = [int(rng.random() < 0.2) for _ in range(n)]
        score = [round(rng.random(), 2) for _ in range(n)]  # rounding creates ties
        best = max(prf(gold, [int(s >= t) for s in score])["f1"] for t in set(score))
        t = best_threshold(gold, score)
        assert abs(prf(gold, [int(s >= t) for s in score])["f1"] - best) < 1e-12
