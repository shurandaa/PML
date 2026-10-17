"""SwitchLingua loading, script-based LID, word segmentation and predictive label generation.

Pipeline for one utterance:
    raw text -> NFKC -> script runs -> words (jieba / fugashi / whitespace) -> Token(lid)
             -> decision points with (y_sw, y_dur) for the *next* lexical word.

A decision point is placed on the last token *before* lexical word k+1 (k >= 1), so the prefix
includes any punctuation between the two words but nothing of word k+1 itself.
"""
from __future__ import annotations

import ast
import csv
import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

csv.field_size_limit(10**9)

IGNORE = -1  # ignore_index for both label tensors (spec: duration uses -1)

# file name -> (pair id, L1 code, L1 script names as reported by unicodedata)
PAIRS = {
    "Chinese_eng.csv": ("zh-en", "zh", {"CJK"}),
    "Hindi_eng.csv": ("hi-en", "hi", {"DEVANAGARI"}),
    "Arabic_eng.csv": ("ar-en", "ar", {"ARABIC"}),
    "Japanese_eng.csv": ("ja-en", "ja", {"CJK", "HIRAGANA", "KATAKANA", "KATAKANA-HIRAGANA"}),
    "Russian_eng.csv": ("ru-en", "ru", {"CYRILLIC"}),
}

DUR_BINS = ((1, 2), (3, 6), (7, None))  # Small / Medium / Large, in lexical words


def duration_bin(n: int) -> int:
    return 0 if n <= 2 else 1 if n <= 6 else 2


# ---------------------------------------------------------------- loading

def parse_turns(cell: str) -> list[str]:
    try:
        turns = json.loads(cell)
    except json.JSONDecodeError:
        turns = ast.literal_eval(cell)
    return [t for t in turns if isinstance(t, str) and t.strip()]


def split_of(pair: str, row: int) -> str:
    """Deterministic 80/10/10 split by conversation row, so turns of one conversation never cross splits."""
    h = int(hashlib.md5(f"{pair}:{row}".encode()).hexdigest(), 16) % 10
    return "train" if h < 8 else "dev" if h == 8 else "test"


def load_utterances(path: Path):
    pair, l1, _ = PAIRS[path.name]
    with open(path, encoding="utf-8") as f:
        for row, r in enumerate(csv.DictReader(f)):
            for turn, text in enumerate(parse_turns(r["data_generation_result"])):
                yield {
                    "pair": pair, "l1": l1, "row": row, "turn": turn, "split": split_of(pair, row),
                    "cs_type": r["cs_type"], "conversation_type": r["conversation_type"], "text": text,
                }


# ---------------------------------------------------------------- LID + segmentation

@dataclass
class Token:
    text: str
    start: int
    end: int
    lid: str | None  # L1 code, "en", or None for language-neutral (punctuation, digits, other scripts)


def _script(ch: str) -> str | None:
    if not (ch.isalpha() or unicodedata.category(ch) in ("Mn", "Mc", "Lm")):
        return None
    return unicodedata.name(ch, "?").split()[0]


def _char_lids(text: str, l1: str, l1_scripts: set[str]) -> list[str | None]:
    out: list[str | None] = []
    for ch in text:
        cat = unicodedata.category(ch)
        s = _script(ch)
        if cat in ("Mn", "Mc") and out:  # combining marks (matras, harakat) follow their base
            out.append(out[-1])
        elif s == "LATIN":
            out.append("en")
        elif s in l1_scripts or (l1 == "ja" and ch == "ー"):
            out.append(l1)
        else:
            out.append(None)
    return out


@lru_cache(maxsize=1)
def _jieba():
    import jieba
    jieba.setLogLevel(60)
    return jieba


@lru_cache(maxsize=1)
def _fugashi():
    import fugashi
    return fugashi.Tagger()


def _segment_cjk(chunk: str, lid: str) -> list[str]:
    """Word-segment a run of Chinese (jieba) or Japanese (fugashi/UniDic) characters."""
    if lid == "zh":
        return [w for w in _jieba().lcut(chunk, HMM=True) if w.strip()]
    return [w.surface for w in _fugashi()(chunk)]


def tokenize(text: str, l1: str) -> tuple[str, list[Token]]:
    """Return (normalized text, tokens with char offsets into it)."""
    text = unicodedata.normalize("NFKC", text)
    lids = _char_lids(text, l1, next(v[2] for v in PAIRS.values() if v[1] == l1))
    toks: list[Token] = []
    i, n = 0, len(text)
    while i < n:
        if text[i].isspace():
            i += 1
            continue
        lid = lids[i]
        if lid is None:  # neutral: a digit run or one symbol
            j = i + 1
            if text[i].isdigit():
                while j < n and (text[j].isdigit() or (text[j] in ".,:" and j + 1 < n and text[j + 1].isdigit())):
                    j += 1
            toks.append(Token(text[i:j], i, j, None))
            i = j
            continue
        # maximal run of the same language; apostrophes/hyphens inside a Latin/Cyrillic word stay attached
        j = i
        while j < n and (lids[j] == lid or (text[j] in "'’-" and j + 1 < n and lids[j + 1] == lid and lid not in ("zh", "ja"))):
            j += 1
        if lid in ("zh", "ja"):
            pieces = _segment_cjk(text[i:j], lid)
        else:  # whitespace languages never contain spaces inside a run, so the run is one word
            pieces = [text[i:j]]
        pos = i
        for p in pieces:
            s = text.index(p, pos)
            toks.append(Token(p, s, s + len(p), lid))
            pos = s + len(p)
        i = j
    return text, toks


# ---------------------------------------------------------------- labels

@dataclass
class Decision:
    pos: int          # token index of the prediction point (last token before next lexical word)
    cur_lid: str      # LID of the current (most recent) lexical word
    next_start: int   # char offset where the next lexical word begins
    y_sw: int
    y_dur: int        # IGNORE unless y_sw == 1
    direction: str = field(default="")  # e.g. "zh>en" for switches


def make_decisions(toks: list[Token]) -> list[Decision]:
    lex = [i for i, t in enumerate(toks) if t.lid is not None]
    # length (in lexical words) of the same-language run starting at each lexical word
    run_len = [0] * len(lex)
    for k in range(len(lex) - 1, -1, -1):
        same_next = k + 1 < len(lex) and toks[lex[k + 1]].lid == toks[lex[k]].lid
        run_len[k] = run_len[k + 1] + 1 if same_next else 1
    out = []
    for k in range(len(lex) - 1):
        cur, nxt = toks[lex[k]], toks[lex[k + 1]]
        sw = int(cur.lid != nxt.lid)
        out.append(Decision(
            pos=lex[k + 1] - 1, cur_lid=cur.lid, next_start=nxt.start, y_sw=sw,
            y_dur=duration_bin(run_len[k + 1]) if sw else IGNORE,
            direction=f"{cur.lid}>{nxt.lid}" if sw else "",
        ))
    return out


def process(utt: dict) -> dict:
    text, toks = tokenize(utt["text"], utt["l1"])
    decs = make_decisions(toks)
    return {
        **utt, "text": text,
        "tokens": [[t.text, t.start, t.end, t.lid] for t in toks],
        "decisions": [[d.pos, d.cur_lid, d.next_start, d.y_sw, d.y_dur, d.direction] for d in decs],
    }


def keep(utt: dict) -> bool:
    """Hindi: only Devanagari utterances; romanized Hinglish needs lexical LID (deferred)."""
    if utt["l1"] == "hi":
        return bool(re.search(r"[ऀ-ॿ]", utt["text"]))
    return True


def read_processed(path: Path, split: str | None = None):
    with open(path, encoding="utf-8") as f:
        for line in f:
            u = json.loads(line)
            if split is None or u["split"] == split:
                yield u
