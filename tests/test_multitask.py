"""Multitask loss: both heads send gradient into the shared backbone, the duration loss only at switch points."""
import os

import pytest
import torch

from cswitch.data import IGNORE
from cswitch.model import CausalSwitchModel, UncertaintyWeighting, multitask_loss

BACKBONES = os.environ.get(
    "CS_BACKBONES", "FacebookAI/xlm-roberta-base,trl-internal-testing/tiny-Qwen2ForCausalLM-2.5").split(",")


@pytest.fixture(scope="module", params=BACKBONES)
def model(request):
    torch.manual_seed(0)
    return CausalSwitchModel(request.param, dropout=0.0).train()


def _batch():
    ids = torch.tensor([[5, 6, 7, 8, 9, 10], [11, 12, 13, 14, 15, 16]])
    y_sw = torch.tensor([[IGNORE, 0, 1, 0, 0, IGNORE], [0, 0, 0, 1, IGNORE, IGNORE]])
    y_dur = torch.tensor([[IGNORE, IGNORE, 2, IGNORE, IGNORE, IGNORE], [IGNORE, IGNORE, IGNORE, 0, IGNORE, IGNORE]])
    return ids, torch.ones_like(ids), y_sw, y_dur


def _grads(model, lam_sw, lam_dur):
    model.zero_grad(set_to_none=True)
    ids, mask, y_sw, y_dur = _batch()
    sw, dur = model(ids, mask)
    loss, _, _ = multitask_loss(sw, dur, y_sw, y_dur, lam_sw, lam_dur)
    loss.backward()

    def norm(params):
        return sum(float(p.grad.norm()) for p in params if p.grad is not None)

    return (norm(model.encoder.parameters()), norm(model.switch_head.parameters()),
            norm(model.duration_head.parameters()))


def test_each_task_alone_reaches_the_shared_backbone(model):
    enc, sw_head, dur_head = _grads(model, 1.0, 0.0)
    assert enc > 0 and sw_head > 0 and dur_head == 0
    enc, sw_head, dur_head = _grads(model, 0.0, 1.0)
    assert enc > 0 and sw_head == 0 and dur_head > 0


def test_joint_backbone_gradient_is_the_sum_of_the_two_tasks(model):
    ids, mask, y_sw, y_dur = _batch()
    params = list(model.encoder.parameters())
    model.eval()  # backbone dropout would draw a different mask in each of the three passes

    def grad(lam_sw, lam_dur):
        model.zero_grad(set_to_none=True)
        sw, dur = model(ids, mask)
        multitask_loss(sw, dur, y_sw, y_dur, lam_sw, lam_dur)[0].backward()
        return [p.grad.clone() if p.grad is not None else torch.zeros_like(p) for p in params]

    try:
        g_both, g_sw, g_dur = grad(1.0, 1.0), grad(1.0, 0.0), grad(0.0, 1.0)
        # float32 error relative to the largest gradient anywhere in the backbone: a tensor whose own gradient is
        # rounding noise (~1e-9, e.g. an unused pooler on GPU) cannot be checked relative to itself
        scale = max(float(b.abs().max()) for b in g_both)
        for both, sw_only, dur_only in zip(g_both, g_sw, g_dur):
            assert (both - sw_only - dur_only).abs().max() <= 1e-4 * scale + 1e-8
    finally:
        model.train()


def test_duration_loss_ignores_non_switch_positions(model):
    ids, mask, y_sw, y_dur = _batch()
    model.zero_grad(set_to_none=True)
    sw, dur = model(ids, mask)
    dur.retain_grad()
    multitask_loss(sw, dur, y_sw, y_dur, 0.0, 1.0)[0].backward()
    g = dur.grad.abs().sum(-1)
    assert (g[y_dur == IGNORE] == 0).all() and (g[y_dur != IGNORE] > 0).all()


def test_uncertainty_weighting_learns_both_weights():
    torch.manual_seed(0)
    unc = UncertaintyWeighting()
    sw, dur = torch.randn(2, 6, 2, requires_grad=True), torch.randn(2, 6, 3, requires_grad=True)
    _, _, y_sw, y_dur = _batch()
    loss, l_sw, l_dur = multitask_loss(sw, dur, y_sw, y_dur, uncertainty=unc)
    assert torch.isclose(loss, l_sw + l_dur)  # s = 0 -> weights 1, no log-variance penalty yet
    loss.backward()
    assert (unc.log_var.grad != 0).all()
    # a batch with no switch adds no duration term, so s_dur gets no gradient from it
    unc.zero_grad()
    multitask_loss(sw, dur, torch.zeros_like(y_sw), torch.full_like(y_dur, IGNORE), uncertainty=unc)[0].backward()
    assert unc.log_var.grad[1] == 0
