"""Word-level language ID for Latin-script pairs (Spanish, French, German, Italian, Vietnamese with English).

Unicode script cannot tell these languages from English, so the lexical words of one utterance are decoded
with a two-state HMM (L1 / English) and Viterbi:
  * emission   log P(word | lang) from wordfreq's frequency lists. A word missing from a list gets half the
               frequency of that list's rarest word, so a short list (Vietnamese has ~11K words) is not
               punished against the 320K-word English list for every rare word.
  * letters    words with letters English does not use (ñ, ß, è, ơ, ...) get their English emission
               multiplied by FOREIGN_LETTER_EN. The other way round, Vietnamese words are single syllables
               with a strict shape (no f/j/w/z, finals only c/ch/m/n/ng/nh/p/t), so a word that cannot be a
               Vietnamese syllable (game, hype, off) gets its Vietnamese emission multiplied by the same factor;
               the Vietnamese list contains many such English loans.
  * transition log P(switch) between two lexical words is P_WORD, or P_PUNCT when punctuation sits between
               them (sentence and clause boundaries are where SwitchLingua switches most).
Proper nouns have no language of their own, so they follow the context (the decoder keeps the current state).
"""
from __future__ import annotations

import math
import re
import unicodedata
from functools import lru_cache

LATIN_L1 = ("es", "fr", "de", "it", "vi")

P_WORD = 0.02           # switch prior between adjacent words
P_PUNCT = 0.3           # switch prior when punctuation separates the two words
FOREIGN_LETTER_EN = 1e-3

_ENGLISH_LETTERS = re.compile(r"[A-Za-z'’\-]+")
# Vietnamese syllable, tone and vowel marks removed: onset, 1-3 vowels, optional final
_VI_SYLLABLE = re.compile(r"(ngh|ng|gh|gi|kh|nh|ph|qu|th|tr|ch|[bcdghklmnprstvx])?[aeiouy]{1,3}(ch|ng|nh|[cmnpt])?")


def _vi_base(word: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", word.lower()) if not unicodedata.combining(c)).replace("đ", "d")


@lru_cache(maxsize=None)
def _floor(lang: str) -> float:
    from wordfreq import get_frequency_dict
    return 0.5 * min(get_frequency_dict(lang).values())


@lru_cache(maxsize=1_000_000)
def emission(word: str, lang: str) -> float:
    from wordfreq import word_frequency
    f = word_frequency(word, lang)
    parts = [p for p in re.split(r"(?<=['’])|-", word) if p.strip("'’")]
    if f == 0 and len(parts) > 1:
        # elisions and compounds the list lacks as a whole (Italian sull'eurodeputata): mean over the parts
        return sum(emission(p, lang) for p in parts) / len(parts)
    f = max(f, _floor(lang))
    if lang == "en" and not _ENGLISH_LETTERS.fullmatch(word):
        f *= FOREIGN_LETTER_EN
    if lang == "vi" and not _VI_SYLLABLE.fullmatch(_vi_base(word)):
        f *= FOREIGN_LETTER_EN
    return math.log(f)


def decode(words: list[str], after_punct: list[bool], l1: str,
           p_word: float = P_WORD, p_punct: float = P_PUNCT) -> list[str]:
    """Most likely language of each word. after_punct[k]: a neutral token sits between words k-1 and k."""
    if not words:
        return []
    langs = (l1, "en")
    score = [emission(words[0], lang) for lang in langs]  # uniform start
    back = []
    for k in range(1, len(words)):
        p = p_punct if after_punct[k] else p_word
        stay, switch = math.log(1 - p), math.log(p)
        new, ptr = [], []
        for j, lang in enumerate(langs):
            from_same, from_other = score[j] + stay, score[1 - j] + switch
            best = j if from_same >= from_other else 1 - j
            new.append(max(from_same, from_other) + emission(words[k], lang))
            ptr.append(best)
        score, back = new, back + [ptr]
    j = 0 if score[0] >= score[1] else 1
    path = [j]
    for ptr in reversed(back):
        j = ptr[j]
        path.append(j)
    return [langs[j] for j in reversed(path)]
