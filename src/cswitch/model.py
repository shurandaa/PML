"""Causal multilingual encoder with switch + duration heads."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel

from .data import IGNORE


class CausalSwitchModel(nn.Module):
    def __init__(self, backbone: str, dropout: float = 0.1):
        super().__init__()
        # is_decoder=True turns the bidirectional encoder's self-attention into causal (look-ahead masked)
        # attention; tests/test_causal.py verifies there is no leakage from positions > t.
        config = AutoConfig.from_pretrained(backbone, is_decoder=True, add_cross_attention=False)
        self.encoder = AutoModel.from_pretrained(backbone, config=config, add_pooling_layer=False)
        h = config.hidden_size
        self.drop = nn.Dropout(dropout)
        self.switch_head = nn.Linear(h, 2)
        self.duration_head = nn.Linear(h, 3)

    def forward(self, input_ids, attention_mask):
        hs = self.encoder(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
        hs = self.drop(hs)
        return self.switch_head(hs), self.duration_head(hs)


def multitask_loss(sw_logits, dur_logits, y_sw, y_dur, lam_sw=1.0, lam_dur=1.0, sw_weight=None):
    l_sw = F.cross_entropy(sw_logits.reshape(-1, 2), y_sw.reshape(-1), weight=sw_weight, ignore_index=IGNORE)
    if (y_dur != IGNORE).any():
        l_dur = F.cross_entropy(dur_logits.reshape(-1, 3), y_dur.reshape(-1), ignore_index=IGNORE)
    else:
        l_dur = sw_logits.sum() * 0.0
    return lam_sw * l_sw + lam_dur * l_dur, l_sw.detach(), l_dur.detach()
