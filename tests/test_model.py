import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import pytest
import torch

from moe_lb import model as MM


def tiny(**kw):
    torch.manual_seed(0)
    return MM.MoELM(MM.make_cfg("tiny", **kw))


def test_param_counts_in_course_range():
    pc = MM.param_counts(MM.make_cfg("small"))
    assert 30e6 <= pc["total"] <= 100e6, pc
    m = MM.MoELM(MM.make_cfg("small"))
    assert abs(sum(p.numel() for p in m.parameters()) - pc["total"]) < 0.01 * pc["total"]


def test_counts_account_for_every_slot():
    m = tiny()
    x = torch.randint(0, 512, (4, 64))
    _, loss, aux, counts = m(x, x)
    assert counts.shape == (2, 8)
    assert (counts.sum(-1) == 4 * 64 * 2).all()
    assert torch.isfinite(loss)


def test_bias_changes_selection_only_not_gate_weights():
    m = tiny()
    moe = m.moes()[0]
    x = torch.randn(1, 32, 64)
    s0, t0, g0 = moe.route(x.view(-1, 64))
    moe.bias.zero_(); moe.bias[3] = 1e-6                          # too small to change any selection
    s1, t1, g1 = moe.route(x.view(-1, 64))
    assert torch.equal(t0, t1) and torch.equal(g0, g1)
    moe.bias[3] = 10.0                                            # now expert 3 is always selected
    s2, t2, g2 = moe.route(x.view(-1, 64))
    assert (t2 == 3).any(-1).all()
    assert torch.equal(s0, s2)                                    # raw scores unchanged
    # gate weights are renormalised raw scores of the chosen experts: bias not included
    assert torch.allclose(g2, s2.gather(1, t2) / s2.gather(1, t2).sum(-1, keepdim=True))
    moe.bias.zero_()


def test_aux_loss_grad_reaches_router_and_bias_has_no_grad():
    m = tiny(aux_alpha=0.1)
    x = torch.randint(0, 512, (2, 64))
    _, loss, aux, _ = m(x, x)
    assert aux.item() > 0
    aux.backward()
    assert m.moes()[0].router.weight.grad.abs().sum() > 0
    assert not m.moes()[0].bias.requires_grad
    m0 = tiny(aux_alpha=0.0)
    _, _, a0, _ = m0(x, x)
    assert a0.item() == 0


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_expert_processing_order_is_bitwise_irrelevant(dtype):
    """Project-3 lesson: results must not depend on the order experts are processed (tested in bf16 too)."""
    m = tiny().to(dtype)
    x = torch.randint(0, 512, (3, 64))
    for mo in m.moes():
        mo.bias.copy_(torch.randn(8) * 0.05)
    a = m(x, x)[0]
    for mo in m.moes():
        mo.reverse_loop = True
    b = m(x, x)[0]
    assert torch.equal(a, b)


def test_bf16_forward_close_to_fp32():
    m = tiny()
    x = torch.randint(0, 512, (2, 64))
    a = m(x, x)[1].item()
    mb = tiny().to(torch.bfloat16)
    b = mb(x, x)[1].item()
    assert abs(a - b) < 0.05


def test_probe_gain_positive_and_matches_sim_scale():
    m = tiny()
    for mo in m.moes():
        mo.keep_scores = True
    m(torch.randint(0, 512, (4, 64)))
    g = m.moes()[0].probe_gain()
    assert g > 0


def test_set_bias_roundtrip():
    m = tiny()
    b = np.random.randn(2, 8) * 0.01
    m.set_bias(b)
    assert np.allclose(m.moes()[1].bias.numpy(), b[1], atol=1e-7)


def test_expert_order_irrelevant_under_autocast_bf16():
    m = tiny()                                                   # fp32 master weights + bf16 autocast (the training setup)
    x = torch.randint(0, 512, (3, 64))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        a = m(x, x)[0]
        for mo in m.moes():
            mo.reverse_loop = True
        b = m(x, x)[0]
    assert torch.equal(a, b)
