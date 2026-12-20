"""AdamW optimizer and cosine learning-rate schedule with linear warmup."""

import math
from collections.abc import Callable

import torch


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
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]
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
