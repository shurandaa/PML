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


def test_ko_particle_glued_to_english_is_a_korean_word():
    toks, sw = _switches("WWE가 이번에 Bloodline 재결합 경기를 발표했어.", "ko")
    assert [(t.text, t.lid) for t in toks[:3]] == [("WWE", "en"), ("가", "ko"), ("이번에", "ko")]
    assert sw == [("WWE", "en>ko", 0), ("이번에", "ko>en", 0), ("Bloodline", "en>ko", 1)]


def test_yue_segmented_and_switches_back():
    toks, sw = _switches("你有冇聽到Bella嘅新聞？", "yue")
    assert ("有冇", "yue") in [(t.text, t.lid) for t in toks]  # Cantonese word, not split into 有 / 冇
    assert sw == [("到", "yue>en", 0), ("Bella", "en>yue", 0)]  # 嘅 新聞: 2 words -> Small


def test_yue_row_sample_is_deterministic_and_about_one_in_14():
    from cswitch.data import sampled
    kept = [r for r in range(14000) if sampled("yue-en", r)]
    assert kept == [r for r in range(14000) if sampled("yue-en", r)]
    assert 850 < len(kept) < 1150
    assert all(sampled("zh-en", r) for r in range(100))


def test_es_lexical_lid_switch_after_comma():
    _, sw = _switches("Me interesa entender cómo las decisiones afectan a todos, anyway.", "es")
    assert sw == [(",", "es>en", 0)]


def test_vi_insertion_and_return():
    _, sw = _switches("Ông ấy sẽ đề xuất một chính sách fiscal policy mới để hỗ trợ quốc phòng.", "vi")
    assert sw == [("sách", "vi>en", 0), ("policy", "en>vi", 1)]  # 6 Vietnamese syllables -> Medium


def test_it_elision_stays_italian():
    toks, _ = _switches("Ho letto la notizia sull'eurodeputata ieri sera.", "it")
    assert {t.lid for t in toks if t.lid} == {"it"}


def test_lexical_lid_ignores_neutral_and_never_touches_script_pairs():
    from cswitch.latin_lid import decode
    assert decode([], [], "de") == []
    _, toks = tokenize("我今天好 busy", "zh")
    assert [t.lid for t in toks][-1] == "en"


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
