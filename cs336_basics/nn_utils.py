"""Loss and gradient utilities: cross-entropy and global-norm gradient clipping."""

from collections.abc import Iterable

import torch
from jaxtyping import Float, Int
from torch import Tensor


# Mean cross-entropy -log softmax(o)[target] over all leading batch dims.
def cross_entropy(logits: Float[Tensor, "... vocab"], targets: Int[Tensor, "..."]) -> Float[Tensor, ""]:
    # Upcast so low-precision (bf16) logits don't lose accuracy in the log-sum-exp.
    logits = logits.float()
    # Subtract the per-row max so exp() can't overflow; log and exp then cancel:
    # -log softmax(o)[y] = log(sum_a exp(o_a - m)) - (o_y - m).
    shifted = logits - logits.amax(dim=-1, keepdim=True)
    log_sum_exp = torch.log(torch.exp(shifted).sum(dim=-1))
    target_logit = shifted.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return (log_sum_exp - target_logit).mean()


# Scale all gradients by M / (||g||_2 + eps) when their combined l2 norm exceeds M.
def clip_gradients(parameters: Iterable[torch.nn.Parameter], max_l2_norm: float, eps: float = 1e-6) -> Tensor:
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads:
        return torch.tensor(0.0)
    # Norm over the concatenation of every gradient, not per-parameter.
    total_norm = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in grads]))
    # clamp(max=1) leaves gradients untouched when the norm is already under M;
    # multiplying by a tensor keeps this sync-free on GPU (no .item()).
    scale = (max_l2_norm / (total_norm + eps)).clamp(max=1.0)
    for g in grads:
        g.mul_(scale)
    # Returned (pre-clip) so the training loop can log it.
    return total_norm
