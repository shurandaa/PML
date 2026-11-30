"""SwitchLingua loading, script-based LID, word segmentation and predictive label generation.

Pipeline for one utterance:
    raw text -> NFKC -> script runs -> words (jieba / PyCantonese / fugashi / whitespace) -> Token(lid)
             -> decision points with (y_sw, y_dur) for the *next* lexical word.
Latin-script L1s (es, fr, de, it, vi) share the script with English, so their words get a lexical LID
(latin_lid.py) instead of the script tag.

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

from . import latin_lid
from .latin_lid import LATIN_L1

csv.field_size_limit(10**9)

IGNORE = -1  # ignore_index for both label tensors (spec: duration uses -1)

# file name -> (pair id, L1 code, L1 script names as reported by unicodedata)
PAIRS = {
    "Chinese_eng.csv": ("zh-en", "zh", {"CJK"}),
    "Hindi_eng.csv": ("hi-en", "hi", {"DEVANAGARI"}),
    "Arabic_eng.csv": ("ar-en", "ar", {"ARABIC"}),
    "Japanese_eng.csv": ("ja-en", "ja", {"CJK", "HIRAGANA", "KATAKANA", "KATAKANA-HIRAGANA"}),
    "Russian_eng.csv": ("ru-en", "ru", {"CYRILLIC"}),
    "Korean_eng.csv": ("ko-en", "ko", {"HANGUL", "CJK"}),  # CJK: the occasional Hanja
    "Can_Eng.csv": ("yue-en", "yue", {"CJK"}),
    # Latin-script L1s: no script of their own, so words get a lexical LID instead (latin_lid.py)
    "Spanish_eng.csv": ("es-en", "es", set()),
    "French_eng.csv": ("fr-en", "fr", set()),
    "German_Eng.csv": ("de-en", "de", set()),
    "Italian_eng.csv": ("it-en", "it", set()),
    "Vietnamese_eng.csv": ("vi-en", "vi", set()),
}

# languages written without spaces between words: runs are split by a word segmenter
UNSPACED = ("zh", "ja", "yue")

# Can_Eng.csv has ~119K conversations, ~14x the other files; keep 1 row in k so every pair has a similar size
ROW_SAMPLE = {"yue-en": 14}

DUR_BINS = ((1, 2), (3, 6), (7, None))  # Small / Medium / Large, in lexical words


def duration_bin(n: int) -> int:
    return 0 if n <= 2 else 1 if n <= 6 else 2


# ---------------------------------------------------------------- loading

def parse_turns(cell: str) -> list[str]:
    try:
        turns = json.loads(cell)
    except json.JSONDecodeError:
        try:
            turns = ast.literal_eval(cell)
        except (SyntaxError, ValueError):
            # a few Can_Eng.csv rows hold one bare utterance instead of a list literal
            turns = [cell] if not cell.lstrip().startswith(("[", "{")) else []
    if not isinstance(turns, list):  # 2 Can_Eng.csv rows hold a dict; nothing usable
        return []
    return [t for t in turns if isinstance(t, str) and t.strip()]


def split_of(pair: str, row: int) -> str:
    """Deterministic 80/10/10 split by conversation row, so turns of one conversation never cross splits."""
    h = int(hashlib.md5(f"{pair}:{row}".encode()).hexdigest(), 16) % 10
    return "train" if h < 8 else "dev" if h == 8 else "test"


def sampled(pair: str, row: int) -> bool:
    """Deterministic row subsample for oversized files (hashed with a different salt than split_of)."""
    k = ROW_SAMPLE.get(pair, 1)
    return k == 1 or int(hashlib.md5(f"sample:{pair}:{row}".encode()).hexdigest(), 16) % k == 0


def load_utterances(path: Path):
    pair, l1, _ = PAIRS[path.name]
    with open(path, encoding="utf-8") as f:
        for row, r in enumerate(csv.DictReader(f)):
            if not sampled(pair, row):
                continue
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


@lru_cache(maxsize=1)
def _pycantonese():
    import pycantonese
    return pycantonese


def _segment_cjk(chunk: str, lid: str) -> list[str]:
    """Word-segment a run of Chinese (jieba), Cantonese (PyCantonese/HKCanCor) or Japanese (fugashi/UniDic) characters."""
    if lid == "zh":
        return [w for w in _jieba().lcut(chunk, HMM=True) if w.strip()]
    if lid == "yue":
        return [w for w in _pycantonese().segment(chunk) if w.strip()]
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
        while j < n and (lids[j] == lid or (text[j] in "'’-" and j + 1 < n and lids[j + 1] == lid and lid not in UNSPACED)):
            j += 1
        if lid in UNSPACED:
            pieces = _segment_cjk(text[i:j], lid)
        else:  # whitespace languages never contain spaces inside a run, so the run is one word
            # (a Korean particle glued to an English word, "WWE가", becomes its own Korean word, like Japanese は)
            pieces = [text[i:j]]
        pos = i
        for p in pieces:
            s = text.index(p, pos)
            toks.append(Token(p, s, s + len(p), lid))
            pos = s + len(p)
        i = j
    if l1 in LATIN_L1:  # every Latin word was tagged "en" by script; decide L1 vs English per word
        lex = [k for k, t in enumerate(toks) if t.lid is not None]
        after_punct = [k > 0 and lex[k] - lex[k - 1] > 1 for k in range(len(lex))]
        for k, lid in zip(lex, latin_lid.decode([toks[k].text for k in lex], after_punct, l1)):
            toks[k].lid = lid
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
