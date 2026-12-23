"""Per-layer training diagnostics: attention statistics, activation scales, weight and update norms.

The activation statistics come from a separate no-grad fp32 pass on a fixed batch, so training
steps are unchanged. Attention logits and entropy need the full (seq x seq) score matrix, which
the FlashAttention kernel never forms, so this pass recomputes q, k and the scores itself, the
same way MultiHeadSelfAttention does.
"""

import math
from collections import defaultdict

import torch
from einops import einsum

from cs336_basics.transformer import TransformerLM, softmax


def _rms(x: torch.Tensor) -> float:
    return x.float().pow(2).mean().sqrt().item()


@torch.no_grad()
def activation_stats(model: TransformerLM, ids: torch.Tensor) -> dict[str, float]:
    """Per layer: q/k RMS, max |logit| over unmasked positions, mean attention entropy (nats),
    and the RMS of the residual stream after the block; with gated attention, the mean gate value."""
    seq = ids.shape[-1]
    positions = torch.arange(seq, device=ids.device)
    causal = torch.tril(torch.ones(seq, seq, dtype=torch.bool, device=ids.device))
    stats = {}
    x = model.token_embeddings(ids)
    v_first = None
    for i, layer in enumerate(model.layers):
        attn = layer.attn
        h = layer.ln1(x)
        q, k = attn.qk(h, positions)
        scores = einsum(q, k, "... q d, ... k d -> ... q k") / math.sqrt(attn.d_k)
        probs = softmax(scores.masked_fill(~causal, float("-inf")), dim=-1)
        # xlogy(0, 0) = 0, so masked keys add nothing to -sum p log p.
        entropy = -torch.special.xlogy(probs, probs).sum(-1)
        # Same layer loop as TransformerLM.forward, including the value residual.
        if model.value_residual and i == 0:
            x, v_first = layer(x, positions, return_v=True)
        else:
            x = layer(x, positions, v_first=v_first)
        stats |= {
            f"layer{i}/q_rms": _rms(q),
            f"layer{i}/k_rms": _rms(k),
            f"layer{i}/max_attn_logit": scores.masked_fill(~causal, 0.0).abs().amax().item(),
            f"layer{i}/attn_entropy": entropy.mean().item(),
            f"layer{i}/resid_rms": _rms(x),
        }
        if attn.gate_proj is not None:
            stats[f"layer{i}/gate_mean"] = torch.sigmoid(attn.gate_proj(h)).mean().item()
    return stats


@torch.no_grad()
def param_norms(model: TransformerLM, before: dict[str, torch.Tensor]) -> dict[str, float]:
    """L2 norm of the weights, and of the last optimizer update (weights minus `before`), per layer.

    Parameters outside the blocks are grouped by module: token_embeddings, ln_final, lm_head.
    """
    weight_sq, update_sq = defaultdict(float), defaultdict(float)
    for name, p in model.named_parameters():
        parts = name.split(".")
        group = f"layer{parts[1]}" if parts[0] == "layers" else parts[0]
        weight_sq[group] += p.float().pow(2).sum()
        update_sq[group] += (p.float() - before[name].float()).pow(2).sum()
    stats = {}
    for group in weight_sq:
        stats[f"{group}/weight_norm"] = math.sqrt(weight_sq[group])
        stats[f"{group}/update_norm"] = math.sqrt(update_sq[group])
    return stats
