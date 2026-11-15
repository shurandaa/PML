"""Sub-word alignment of word-level decision points + streaming data loading.

Training uses one causal forward pass per utterance: with a look-ahead mask, the hidden state at
sub-word t equals what a model fed only the prefix [x_1..x_t] would compute, so all prefix
predictions come out at once. `stream_windows` reproduces the literal [x_{t-N}..x_t] view used
at inference time (and in the equivalence test).
"""
from __future__ import annotations

import os
import pickle
import random
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import Dataset

from .data import IGNORE, read_processed


def align(utt: dict, tokenizer, max_len: int, stats: Counter | None = None) -> dict:
    """Encode text and move each word-level decision onto the last sub-word before the next word.

    Decisions are sorted by next_start, so one pointer walks over the sub-words once (linear time).
    Rules (same as Update 1):
      - the label goes on the last real sub-word that ends at or before the next word starts
      - if a sub-word straddles the boundary, the label stays on the piece before it (shorter prefix)
      - if no sub-word ends after the boundary, the next word was cut off by truncation -> dropped
      - two decisions landing on the same sub-word -> the later one is dropped (collision)
    """
    enc = tokenizer(utt["text"], return_offsets_mapping=True, truncation=True, max_length=max_len)
    ids = enc["input_ids"]
    offs = enc["offset_mapping"]
    special = set(tokenizer.all_special_ids)
    text = utt["text"]
    stats = stats if stats is not None else Counter()

    # real (non-special, non-empty) sub-word positions, in order
    real = []
    for i in range(len(offs)):
        s, e = offs[i]
        if ids[i] not in special and e > s:
            real.append(i)

    sw = [IGNORE] * len(ids)
    dur = [IGNORE] * len(ids)
    kept = []
    p = 0          # index into real
    last = None    # last real sub-word that ends before the current boundary
    for k, dec in enumerate(utt["decisions"]):
        next_start, y_sw, y_dur = dec[2], dec[3], dec[4]
        stats["decisions"] += 1
        while p < len(real) and offs[real[p]][1] <= next_start:
            last = real[p]
            p += 1
        if p == len(real):
            stats["dropped_truncated"] += 1
            continue
        s = offs[real[p]][0]
        if s < next_start and text[s:next_start].strip():
            stats["shifted_straddle"] += 1
        if last is None:
            continue
        if sw[last] != IGNORE:
            stats["dropped_collision"] += 1
            continue
        sw[last] = y_sw
        dur[last] = y_dur
        kept.append(k)
        stats["aligned"] += 1
    return {"input_ids": ids, "kept": kept, "y_sw": sw, "y_dur": dur, "pair": utt["pair"],
            "row": utt.get("row"), "turn": utt.get("turn"), "cs_type": utt["cs_type"]}


def _cache_name(tokenizer, max_len):
    return tokenizer.name_or_path.strip("/").replace("/", "__") + f".len{max_len}"


def aligned_split(processed_path: Path, split: str, tokenizer, max_len: int, cache_dir: Path | None = None):
    """Align all utterances of one pair/split. Result is cached on disk per tokenizer, because every
    seed and epoch of a backbone reuses the exact same alignment."""
    processed_path = Path(processed_path)
    cache = None
    if cache_dir is not None:
        cache = Path(cache_dir) / _cache_name(tokenizer, max_len) / f"{processed_path.stem}.{split}.pkl"
        if cache.exists() and cache.stat().st_mtime >= processed_path.stat().st_mtime:
            with open(cache, "rb") as f:
                return pickle.load(f)
    items = []
    stats = Counter()
    for u in read_processed(processed_path, split):
        items.append(align(u, tokenizer, max_len, stats))
    out = (items, stats)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        # per-process temp name: two runs of the same backbone on different GPUs may build the cache at once
        tmp = cache.with_suffix(f".{os.getpid()}.tmp")
        with open(tmp, "wb") as f:
            pickle.dump(out, f)
        os.replace(tmp, cache)
    return out


class SwitchDataset(Dataset):
    """Aligned utterances that still have at least one decision point after alignment."""

    def __init__(self, items, stats: Counter | None = None):
        self.stats = stats if stats is not None else Counter()
        self.items = [x for x in items if any(y != IGNORE for y in x["y_sw"])]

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
