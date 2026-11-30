"""Causal multilingual backbone with switch + duration heads.

Two backbone families are supported:
  * encoders pretrained bidirectionally (XLM-R, mBERT): we load them with is_decoder=True, which puts a
    look-ahead mask on self-attention, so position t can't see t+1.
  * natively causal decoder LMs (Qwen, BLOOM, ...): already left-to-right, we just take the hidden states
    (no LM head).
tests/test_causal.py checks there is no leakage from positions > t for every backbone.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel

from .data import IGNORE


def is_native_decoder(config) -> bool:
    """True for decoder-only LMs (architectures like Qwen2ForCausalLM), False for MLM encoders."""
    archs = getattr(config, "architectures", None) or []
    return any(a.endswith("ForCausalLM") for a in archs)


class CausalSwitchModel(nn.Module):
    def __init__(self, backbone: str, dropout: float = 0.1):
        super().__init__()
        config = AutoConfig.from_pretrained(backbone)
        self.native_decoder = is_native_decoder(config)
        # weights are kept in fp32 (Qwen ships bf16); mixed precision is done with autocast in train.py
        if self.native_decoder:
            self.encoder = AutoModel.from_pretrained(backbone, dtype=torch.float32)
        else:
            # is_decoder=True turns the bidirectional encoder's self-attention into causal attention
            config = AutoConfig.from_pretrained(backbone, is_decoder=True, add_cross_attention=False)
            self.encoder = AutoModel.from_pretrained(backbone, config=config, add_pooling_layer=False,
                                                     dtype=torch.float32)
        h = config.hidden_size
        self.drop = nn.Dropout(dropout)
        self.switch_head = nn.Linear(h, 2)
        self.duration_head = nn.Linear(h, 3)

    def forward(self, input_ids, attention_mask):
        hs = self.encoder(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
        hs = self.drop(hs)
        return self.switch_head(hs), self.duration_head(hs)

    def head_parameters(self):
        return list(self.switch_head.parameters()) + list(self.duration_head.parameters())


class UncertaintyWeighting(nn.Module):
    """Learned task weights (Kendall et al., 2018): s_i = log sigma_i^2 per task, L = sum_i exp(-s_i) L_i + s_i.

    Kept outside CausalSwitchModel so model.pt has the same format for every run."""

    def __init__(self):
        super().__init__()
        self.log_var = nn.Parameter(torch.zeros(2))  # [switch, duration], start at weight 1

    def weights(self):
        return torch.exp(-self.log_var.detach())


def multitask_loss(sw_logits, dur_logits, y_sw, y_dur, lam_sw=1.0, lam_dur=1.0, sw_weight=None, uncertainty=None):
    """L_total = lam_sw * CE(switch) + lam_dur * CE(duration), both with ignore_index=-1.

    With `uncertainty` (an UncertaintyWeighting) the weights are learned instead of lam_sw / lam_dur. Its duration
    terms are only added when the batch has a switch, otherwise s_dur would drift down for nothing."""
    l_sw = F.cross_entropy(sw_logits.reshape(-1, 2), y_sw.reshape(-1), weight=sw_weight, ignore_index=IGNORE)
    has_dur = bool((y_dur != IGNORE).any())
    if has_dur:
        l_dur = F.cross_entropy(dur_logits.reshape(-1, 3), y_dur.reshape(-1), ignore_index=IGNORE)
    else:
        l_dur = sw_logits.sum() * 0.0
    if uncertainty is None:
        total = lam_sw * l_sw + lam_dur * l_dur
    else:
        s = uncertainty.log_var
        total = torch.exp(-s[0]) * l_sw + s[0]
        if has_dur:
            total = total + torch.exp(-s[1]) * l_dur + s[1]
    return total, l_sw.detach(), l_dur.detach()
