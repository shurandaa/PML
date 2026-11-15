"""Prefix-only guarantee: outputs at position t must not depend on tokens after t."""
import os

import pytest
import torch
from transformers import AutoTokenizer

from cswitch.model import CausalSwitchModel
from cswitch.streaming import stream_windows

# default: one causally-masked encoder + a tiny random Qwen2 (exercises the native-decoder path quickly).
# Full check: CS_BACKBONES=FacebookAI/xlm-roberta-base,google-bert/bert-base-multilingual-cased,Qwen/Qwen2.5-0.5B,bigscience/bloom-560m
BACKBONES = os.environ.get(
    "CS_BACKBONES", "FacebookAI/xlm-roberta-base,trl-internal-testing/tiny-Qwen2ForCausalLM-2.5").split(",")


@pytest.fixture(scope="module", params=BACKBONES)
def setup(request):
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(request.param)
    model = CausalSwitchModel(request.param).eval()
    return tok, model


def _logits(model, ids):
    ids = torch.tensor([ids])
    with torch.no_grad():
        sw, dur = model(ids, torch.ones_like(ids))
    return sw[0], dur[0]


def test_future_perturbation_does_not_change_prefix(setup):
    tok, model = setup
    a = tok("我今天好 busy, 等下还要开个 meeting.")["input_ids"]
    t = 5
    b = a[: t + 1] + [tok.convert_tokens_to_ids("▁hello") if "▁hello" in tok.get_vocab() else a[1]] * (len(a) - t - 1)
    sw_a, dur_a = _logits(model, a)
    sw_b, dur_b = _logits(model, b)
    assert torch.allclose(sw_a[: t + 1], sw_b[: t + 1], atol=1e-5)
    assert torch.allclose(dur_a[: t + 1], dur_b[: t + 1], atol=1e-5)
    assert not torch.allclose(sw_a[t + 1:], sw_b[t + 1:], atol=1e-5)  # sanity: the perturbation does matter later


def test_full_pass_equals_streaming_windows(setup):
    tok, model = setup
    ids = tok("Она уверена, что вратарь улучшит свою игру, right?")["input_ids"]
    full_sw, _ = _logits(model, ids)
    for t, win in stream_windows(ids, window=len(ids)):
        sw, _ = _logits(model, win)
        assert torch.allclose(sw[-1], full_sw[t], atol=1e-4), t


def test_right_padding_does_not_change_outputs(setup):
    tok, model = setup
    ids = tok("شفت الرسمة اللي عملها الفنان، wow!")["input_ids"]
    padded = torch.tensor([ids + [tok.pad_token_id] * 7])
    mask = torch.tensor([[1] * len(ids) + [0] * 7])
    with torch.no_grad():
        sw_p, _ = model(padded, mask)
    sw, _ = _logits(model, ids)
    assert torch.allclose(sw_p[0, : len(ids)], sw, atol=1e-4)
