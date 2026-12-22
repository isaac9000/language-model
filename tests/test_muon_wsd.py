import math

import pytest
import torch

from cs336_basics.optimizer import Muon, get_lr_wsd_schedule, newton_schulz


@pytest.mark.parametrize("shape", [(64, 128), (128, 64), (512, 1344), (32, 32)])
def test_newton_schulz_orthogonalizes(shape):
    torch.manual_seed(0)
    g = torch.randn(shape)
    out = newton_schulz(g)
    assert out.shape == g.shape
    # Every singular value lands near 1 (Keller Jordan's coefficients trade exactness for speed).
    s = torch.linalg.svdvals(out.float())
    assert 0.6 < s.min() and s.max() < 1.2
    # Same singular vectors: U V^T is the polar factor of G, so <G, out> = sum of G's singular values (roughly).
    assert torch.sum(g * out.float()) > 0.6 * torch.linalg.svdvals(g).sum()


def test_muon_update_rms_matches_adamw_scale():
    torch.manual_seed(0)
    w = torch.nn.Parameter(torch.randn(256, 512))
    before = w.detach().clone()
    w.grad = torch.randn_like(w)
    Muon([w], lr=1e-2).step()
    # The orthogonalized update is scaled to RMS ~0.2, so one step moves the weights by ~0.2 * lr RMS.
    rms = (w.detach() - before).pow(2).mean().sqrt().item()
    assert 0.6 * 0.2 * 1e-2 < rms < 1.2 * 0.2 * 1e-2


@pytest.mark.parametrize("nesterov", [True, False])
def test_muon_batched_step_matches_per_matrix(nesterov):
    # Muon batches same-shaped matrices through Newton-Schulz; check it against the one-at-a-time algorithm.
    torch.manual_seed(0)
    shapes = [(64, 64), (64, 64), (64, 64), (128, 64), (128, 64), (64, 128)]
    params = [torch.nn.Parameter(torch.randn(s)) for s in shapes]
    ref = [p.detach().clone() for p in params]
    bufs = [torch.zeros_like(p) for p in ref]
    lr, wd, mu = 0.02, 0.1, 0.95
    opt = Muon(params, lr=lr, momentum=mu, nesterov=nesterov, weight_decay=wd)
    for _ in range(3):
        grads = [torch.randn(s) for s in shapes]
        for p, g in zip(params, grads):
            p.grad = g.clone()
        opt.step()
        for w, b, g in zip(ref, bufs, grads):
            b.mul_(mu).add_(g)
            update = newton_schulz(g.add(b, alpha=mu) if nesterov else b)
            w.mul_(1 - lr * wd).add_(update.float(), alpha=-lr * 0.2 * math.sqrt(max(w.shape)))
    for p, w in zip(params, ref):
        torch.testing.assert_close(p.detach(), w, rtol=0, atol=1e-6)


def test_muon_with_adamw_groups_fits_regression():
    torch.manual_seed(0)
    x = torch.randn(512, 32)
    true_w, true_b = torch.randn(16, 32), torch.randn(16)
    y = x @ true_w.T + true_b
    w = torch.nn.Parameter(torch.zeros(16, 32))
    b = torch.nn.Parameter(torch.zeros(16))
    opt = Muon([{"params": [w]}, {"params": [b], "use_muon": False}], lr=0.05)
    losses = []
    for _ in range(300):
        loss = (x @ w.T + b - y).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.01 * losses[0]
    assert opt.state[b]["step"] == 300  # the bias went through AdamW


def test_muon_rejects_non_matrix_params():
    with pytest.raises(ValueError, match="2D"):
        Muon([torch.nn.Parameter(torch.zeros(4))])


def test_wsd_schedule():
    lr = lambda it: get_lr_wsd_schedule(it, 1.0, 0.1, warmup_iters=10, decay_iters=20, total_iters=100)  # noqa: E731
    assert lr(0) == 0.0 and lr(5) == 0.5  # linear warmup
    assert lr(10) == lr(50) == lr(80) == 1.0  # stable until the last 20 steps
    assert lr(90) == pytest.approx(0.1 + (1 - math.sqrt(0.5)) * 0.9)  # 1 - sqrt cooldown
    assert lr(100) == lr(150) == pytest.approx(0.1)
