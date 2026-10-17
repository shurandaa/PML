from collections import Counter

from transformers import AutoTokenizer

from cswitch.data import IGNORE, duration_bin, make_decisions, tokenize
from cswitch.streaming import align


def _switches(text, l1):
    _, toks = tokenize(text, l1)
    return toks, [(toks[d.pos].text, d.direction, d.y_dur) for d in make_decisions(toks) if d.y_sw]


def test_bins():
    assert [duration_bin(n) for n in (1, 2, 3, 6, 7, 20)] == [0, 0, 1, 1, 2, 2]


def test_zh_switch_placed_on_punctuation_before_next_word():
    _, sw = _switches("我朋友推荐给我，he said it's a must-watch。", "zh")
    assert sw == [(",", "zh>en", 1)]  # 5 English words -> Medium


def test_ja_insertion_and_return():
    toks, sw = _switches("トランプ政権はCHIPS法の助成条件を見直している、by the way。", "ja")
    assert ("は", "ja>en", 0) in sw and ("CHIPS", "en>ja", 2) in sw and ("、", "ja>en", 1) in sw


def test_neutral_tokens_never_switch_or_count():
    toks, sw = _switches("प्रियदर्शन अपने 68वें जन्मदिन पर खुश हैं", "hi")
    assert sw == []
    assert next(t for t in toks if t.text == "68").lid is None


def test_last_word_has_no_label():
    _, toks = tokenize("hello 你好", "zh")
    decs = make_decisions(toks)
    assert len(decs) == 1 and decs[0].y_sw == 1 and decs[0].y_dur == 0


def test_subword_alignment_xlmr():
    tok = AutoTokenizer.from_pretrained("FacebookAI/xlm-roberta-base")
    text, toks = tokenize("我今天好 busy，等下要开 meeting。", "zh")
    utt = {"text": text, "pair": "zh-en", "cs_type": "x",
           "decisions": [[d.pos, d.cur_lid, d.next_start, d.y_sw, d.y_dur, d.direction] for d in make_decisions(toks)]}
    stats = Counter()
    x = align(utt, tok, 64, stats)
    pieces = tok.convert_ids_to_tokens(x["input_ids"])
    on = [pieces[i] for i, y in enumerate(x["y_sw"]) if y == 1]
    assert stats["aligned"] == stats["decisions"]
    # every switch label sits on a piece that ends before the next-language word
    assert all("busy" not in p and "meeting" not in p for p in on)
    assert all(d == IGNORE for d, s in zip(x["y_dur"], x["y_sw"]) if s != 1)
