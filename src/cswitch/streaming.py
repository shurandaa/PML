"""Sub-word alignment of word-level decision points + streaming data loading.

Training uses one causal forward pass per utterance: with a look-ahead mask, the hidden state at
sub-word t equals what a model fed only the prefix [x_1..x_t] would compute, so all prefix
predictions come out at once. `stream_windows` reproduces the literal [x_{t-N}..x_t] view used
at inference time (and in the equivalence test).
"""
from __future__ import annotations

import random
from collections import Counter

import torch
from torch.utils.data import Dataset

from .data import IGNORE


def align(utt: dict, tokenizer, max_len: int, stats: Counter | None = None) -> dict:
    """Encode text and move each word-level decision onto the last sub-word before the next word."""
    enc = tokenizer(utt["text"], return_offsets_mapping=True, truncation=True, max_length=max_len)
    offs = enc["offset_mapping"]
    special = set(tokenizer.all_special_ids)
    sw = [IGNORE] * len(offs)
    dur = [IGNORE] * len(offs)
    text = utt["text"]
    stats = stats if stats is not None else Counter()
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
                # piece i straddles the word boundary (e.g. "部剧" vs jieba "这部|剧"): keep the decision on the
                # last piece fully before it -- still prefix-only, just with a slightly shorter prefix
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
    return {"input_ids": enc["input_ids"], "kept": kept, "y_sw": sw, "y_dur": dur, "pair": utt["pair"], "cs_type": utt["cs_type"]}


class SwitchDataset(Dataset):
    def __init__(self, utts, tokenizer, max_len=128):
        self.stats = Counter()
        self.items = [align(u, tokenizer, max_len, self.stats) for u in utts]
        self.items = [x for x in self.items if any(y != IGNORE for y in x["y_sw"])]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def collate(batch, pad_id: int):
    n = max(len(x["input_ids"]) for x in batch)

    def pad(key, v):
        return torch.tensor([x[key] + [v] * (n - len(x[key])) for x in batch])

    return {
        "input_ids": pad("input_ids", pad_id),
        "attention_mask": torch.tensor([[1] * len(x["input_ids"]) + [0] * (n - len(x["input_ids"])) for x in batch]),
        "y_sw": pad("y_sw", IGNORE),
        "y_dur": pad("y_dur", IGNORE),
        "pair": [x["pair"] for x in batch],
        "cs_type": [x["cs_type"] for x in batch],
    }


def length_bucketed_batches(ds: SwitchDataset, batch_size: int, seed: int):
    """Shuffle, then sort within chunks by length to cut padding."""
    idx = list(range(len(ds)))
    random.Random(seed).shuffle(idx)
    chunks = [sorted(idx[i:i + batch_size * 50], key=lambda k: len(ds[k]["input_ids"]))
              for i in range(0, len(idx), batch_size * 50)]
    batches = [c[i:i + batch_size] for c in chunks for i in range(0, len(c), batch_size)]
    random.Random(seed + 1).shuffle(batches)
    return batches


def stream_windows(input_ids: list[int], window: int):
    """Yield (t, context window [x_{t-N+1}..x_t]) exactly as a streaming client would see it."""
    for t in range(len(input_ids)):
        yield t, input_ids[max(0, t - window + 1): t + 1]
