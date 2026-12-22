"""Optimizers (AdamW, Muon) and learning-rate schedules (cosine, warmup-stable-decay), all with linear warmup."""

import math
from collections import defaultdict
from collections.abc import Callable

import torch


def _adamw_update(p: torch.Tensor, state: dict, lr: float, beta1: float, beta2: float, eps: float, weight_decay: float):
    """One AdamW step for parameter p (with p.grad set), keeping its moments in `state`."""
    grad = p.grad
    if not state:
        state["step"] = 0
        state["exp_avg"] = torch.zeros_like(p)  # m, first moment
        state["exp_avg_sq"] = torch.zeros_like(p)  # v, second moment
    state["step"] += 1
    t = state["step"]  # t starts at 1
    m, v = state["exp_avg"], state["exp_avg_sq"]

    # Bias-corrected step size: alpha_t = alpha * sqrt(1 - beta2^t) / (1 - beta1^t).
    alpha_t = lr * math.sqrt(1 - beta2**t) / (1 - beta1**t)
    # Decoupled weight decay: theta <- theta - alpha * lambda * theta.
    p.mul_(1 - lr * weight_decay)
    # m <- beta1 m + (1 - beta1) g;  v <- beta2 v + (1 - beta2) g^2.
    m.mul_(beta1).add_(grad, alpha=1 - beta1)
    v.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
    # theta <- theta - alpha_t m / (sqrt(v) + eps).
    p.addcdiv_(m, v.sqrt().add_(eps), value=-alpha_t)


# AdamW (Loshchilov & Hutter, Algorithm 2): Adam with decoupled weight decay.
class AdamW(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not (0.0 <= betas[0] < 1.0 and 0.0 <= betas[1] < 1.0):
            raise ValueError(f"Invalid betas: {betas}")
        defaults = {"lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay}
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Callable | None = None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            for p in group["params"]:
                if p.grad is not None:
                    _adamw_update(p, self.state[p], group["lr"], beta1, beta2, group["eps"], group["weight_decay"])
        return loss


# Approximately orthogonalize G: map its SVD U S V^T to roughly U V^T, setting every singular value
# to ~1, with a quintic Newton-Schulz iteration that only needs matmuls (cheap in bf16 on GPU).
def newton_schulz(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    # Keller Jordan's coefficients: tuned to converge fast from small singular values, at the cost
    # of landing in roughly [0.7, 1.2] instead of exactly 1, which doesn't hurt training.
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16()
    # Iterate on the wide orientation so the Gram matrix X X^T is the smaller one.
    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.mT
    # Scale so the spectral norm is <= 1 (it's <= the Frobenius norm), where the iteration converges.
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + eps)
    for _ in range(steps):
        A = X @ X.mT
        X = a * X + (b * A + c * (A @ A)) @ X  # odd polynomial a s + b s^3 + c s^5 of each singular value
    return X.mT if transposed else X


# Muon (Keller Jordan, 2024): SGD with Nesterov momentum, where each weight matrix's update is
# orthogonalized, so every direction in its row/column space moves at the same rate.
#
# Muon is only for 2D hidden weight matrices. Param groups with use_muon=False (embeddings, the LM
# head, RMSNorm gains) get AdamW instead, so one optimizer covers the whole model.
#
# The orthogonalized update is scaled by 0.2 * sqrt(max(rows, cols)), which gives it an RMS of ~0.2,
# about that of a typical AdamW update (Liu et al. 2025, "Muon is Scalable for LLM Training"). Muon
# groups can then use the same learning rate and decoupled weight decay as the AdamW groups.
class Muon(torch.optim.Optimizer):
    def __init__(
        self, params, lr=1e-3, momentum=0.95, nesterov=True, ns_steps=5, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0
    ):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"Invalid momentum: {momentum}")
        defaults = {
            "lr": lr, "momentum": momentum, "nesterov": nesterov, "ns_steps": ns_steps,
            "betas": betas, "eps": eps, "weight_decay": weight_decay, "use_muon": True,
        }  # fmt: skip
        super().__init__(params, defaults)
        for group in self.param_groups:
            if group["use_muon"] and any(p.dim() != 2 for p in group["params"]):
                raise ValueError("Muon groups must hold only 2D weight matrices; use use_muon=False for the rest")

    @torch.no_grad()
    def step(self, closure: Callable | None = None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, weight_decay = group["lr"], group["weight_decay"]
            params = [p for p in group["params"] if p.grad is not None]
            if not group["use_muon"]:
                for p in params:
                    _adamw_update(p, self.state[p], lr, *group["betas"], group["eps"], weight_decay)
                continue
            # Matrices of the same shape go through Newton-Schulz as one batch. Done one at a time,
            # the ~40 small kernel launches per matrix made the step launch-bound (38% slower than AdamW).
            by_shape = defaultdict(list)
            for p in params:
                by_shape[p.shape].append(p)
            for shape, ps in by_shape.items():
                grads = [p.grad for p in ps]
                for p in ps:
                    if not self.state[p]:
                        self.state[p]["momentum_buffer"] = torch.zeros_like(p)
                bufs = [self.state[p]["momentum_buffer"] for p in ps]
                # b <- mu b + g; Nesterov looks ahead: g + mu b. (Newton-Schulz normalizes the
                # update's scale away, so plain SGD momentum is equivalent to an EMA here.)
                torch._foreach_mul_(bufs, group["momentum"])
                torch._foreach_add_(bufs, grads)
                updates = torch._foreach_add(grads, bufs, alpha=group["momentum"]) if group["nesterov"] else bufs
                orthogonal = newton_schulz(torch.stack(updates), group["ns_steps"]).to(ps[0].dtype)
                torch._foreach_mul_(ps, 1 - lr * weight_decay)
                torch._foreach_add_(ps, list(orthogonal.unbind(0)), alpha=-lr * 0.2 * math.sqrt(max(shape)))
        return loss


# Cosine annealing with linear warmup, as used to train LLaMA.
def get_lr_cosine_schedule(
    it: int, max_learning_rate: float, min_learning_rate: float, warmup_iters: int, cosine_cycle_iters: int
) -> float:
    if it < warmup_iters:
        # Warm-up: alpha_t = (t / T_w) alpha_max.
        return it / warmup_iters * max_learning_rate
    if it <= cosine_cycle_iters:
        # Annealing: alpha_min + 1/2 (1 + cos(pi (t - T_w) / (T_c - T_w))) (alpha_max - alpha_min).
        progress = (it - warmup_iters) / (cosine_cycle_iters - warmup_iters)
        return min_learning_rate + 0.5 * (1 + math.cos(math.pi * progress)) * (max_learning_rate - min_learning_rate)
    # Post-annealing: hold at alpha_min.
    return min_learning_rate


# Warmup-stable-decay (WSD): linear warmup, constant max LR, then a cooldown over the last
# decay_iters steps with the 1 - sqrt shape, which Hägele et al. (2024, "Scaling Laws and
# Compute-Optimal Training Beyond Fixed Training Durations") found works better than linear.
def get_lr_wsd_schedule(
    it: int, max_learning_rate: float, min_learning_rate: float, warmup_iters: int, decay_iters: int, total_iters: int
) -> float:
    if it < warmup_iters:
        return it / warmup_iters * max_learning_rate
    decay_start = total_iters - decay_iters
    if it < decay_start:
        return max_learning_rate
    if it <= total_iters:
        progress = (it - decay_start) / decay_iters
        return min_learning_rate + (1 - math.sqrt(progress)) * (max_learning_rate - min_learning_rate)
    return min_learning_rate
