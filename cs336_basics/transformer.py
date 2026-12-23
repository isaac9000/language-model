"""Pre-norm Transformer language model built from scratch.

Implements the standard components used by modern LLMs (GPT-3, LLaMA, PaLM):
RMSNorm, SwiGLU feed-forward, rotary position embeddings, and causal multi-head self-attention, assembled into a full LM.
"""

import math

import torch
import torch.nn as nn
from einops import einsum, rearrange
from jaxtyping import Bool, Float, Int
from torch import Tensor

try:
    from cs336_basics.flash_attention import flash_attention
except ImportError:  # Triton only ships with Linux CUDA builds of PyTorch (not on macOS)
    flash_attention = None


# Bias-free linear layer y = W x, like nn.Linear but without a bias term.
class Linear(nn.Module):
    def __init__(self, in_features: int, out_features: int, device=None, dtype=None):
        super().__init__()
        # Weight stored as W (shape d_out x d_in), not its transpose.
        self.weight = nn.Parameter(torch.empty(out_features, in_features, device=device, dtype=dtype))
        # Truncated-normal init: N(0, 2/(d_in + d_out)) clipped to [-3σ, 3σ].
        std = math.sqrt(2.0 / (in_features + out_features))
        nn.init.trunc_normal_(self.weight, mean=0.0, std=std, a=-3 * std, b=3 * std)

    def forward(self, x: Float[Tensor, "... d_in"]) -> Float[Tensor, "... d_out"]:
        # einsum contracts d_in and keeps arbitrary leading batch dims.
        return einsum(x, self.weight, "... d_in, d_out d_in -> ... d_out")


# Token-ID -> d_model vector lookup, like nn.Embedding.
class Embedding(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int, device=None, dtype=None):
        super().__init__()
        # Embedding matrix (vocab_size x d_model); d_model is the final dimension.
        self.weight = nn.Parameter(torch.empty(num_embeddings, embedding_dim, device=device, dtype=dtype))
        # Truncated-normal init: N(0, 1) clipped to [-3, 3].
        nn.init.trunc_normal_(self.weight, mean=0.0, std=1.0, a=-3.0, b=3.0)

    def forward(self, token_ids: Int[Tensor, "..."]) -> Float[Tensor, "... d_model"]:
        # Advanced indexing gathers one row per token id, preserving input shape.
        return self.weight[token_ids]


# Root-mean-square layer norm: RMSNorm(a_i) = a_i / RMS(a) * g_i.
class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5, device=None, dtype=None):
        super().__init__()
        self.eps = eps
        # Learnable per-channel gain g, initialized to 1.
        self.weight = nn.Parameter(torch.ones(d_model, device=device, dtype=dtype))

    def forward(self, x: Float[Tensor, "... d_model"]) -> Float[Tensor, "... d_model"]:
        # Upcast to fp32 so squaring the activations doesn't overflow.
        in_dtype = x.dtype
        x = x.to(torch.float32)
        # rms = 1 / sqrt(mean(a^2) + eps); reciprocal sqrt avoids a divide.
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        # Scale by rms and gain, then restore the caller's original dtype.
        return (x * rms * self.weight).to(in_dtype)


# SiLU/Swish activation: SiLU(x) = x * sigmoid(x), a smooth version of ReLU.
def silu(x: Float[Tensor, "..."]) -> Float[Tensor, "..."]:
    return x * torch.sigmoid(x)


# SwiGLU feed-forward network: FFN(x) = W2 ( SiLU(W1 x) ⊙ W3 x ).
# A SiLU-gated linear unit (GLU) with no bias terms, as used in LLaMA/Qwen.
class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int, device=None, dtype=None):
        super().__init__()
        # W1/W3 project up to d_ff (canonically ~8/3*d_model, a multiple of 64);
        # W2 projects back down to d_model.
        self.w1 = Linear(d_model, d_ff, device=device, dtype=dtype)
        self.w2 = Linear(d_ff, d_model, device=device, dtype=dtype)
        self.w3 = Linear(d_model, d_ff, device=device, dtype=dtype)

    def forward(self, x: Float[Tensor, "... d_model"]) -> Float[Tensor, "... d_model"]:
        # W1 x is the gated branch (through SiLU); W3 x is the linear gate.
        return self.w2(silu(self.w1(x)) * self.w3(x))


# Numerically-stable softmax over a chosen dimension.
def softmax(x: Float[Tensor, "..."], dim: int) -> Float[Tensor, "..."]:
    # Subtract the per-row max so exp() can't overflow to inf (softmax is
    # shift-invariant, so this doesn't change the result).
    x = x - x.amax(dim=dim, keepdim=True)
    e = torch.exp(x)
    return e / e.sum(dim=dim, keepdim=True)


# Scaled dot-product attention: softmax(Q Kᵀ / sqrt(d_k)) V.
def scaled_dot_product_attention(
    Q: Float[Tensor, "... queries d_k"],
    K: Float[Tensor, "... keys d_k"],
    V: Float[Tensor, "... keys d_v"],
    mask: Bool[Tensor, "... queries keys"] | None = None,
) -> Float[Tensor, "... queries d_v"]:
    d_k = Q.shape[-1]
    # Query-key dot products scaled by 1/sqrt(d_k); leading dims broadcast.
    scores = einsum(Q, K, "... q d, ... k d -> ... q k") / math.sqrt(d_k)
    # Mask + softmax in fp32: under bf16 autocast, the torch.compile'd backward of the
    # -inf-masked softmax yields NaN gradients (and fp32 is more accurate regardless).
    scores = scores.float()
    if mask is not None:
        # Mask convention: True = attend. Set disallowed (False) scores to
        # -inf so softmax assigns them zero probability.
        scores = scores.masked_fill(~mask, float("-inf"))
    attn = softmax(scores, dim=-1)
    # Weighted sum of value vectors (back in V's precision).
    return einsum(attn.to(V.dtype), V, "... q k, ... k d -> ... q d")


# Rotary Position Embeddings (RoPE).
# Rotates each 2D pair of a query/key vector by angle θ_{i,k} = i / Θ^{(2k)/d},
# injecting relative position. No learnable parameters; cos/sin tables are
# precomputed buffers.
class RotaryPositionalEmbedding(nn.Module):
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None):
        super().__init__()
        assert d_k % 2 == 0, "RoPE requires an even head dimension"
        # inv_freq[k] = Θ^{-(2k)/d_k}, one frequency per rotated pair (d_k/2 total).
        inv_freq = 1.0 / (theta ** (torch.arange(0, d_k, 2, device=device).float() / d_k))
        positions = torch.arange(max_seq_len, device=device).float()
        # angles[i, k] = i * inv_freq[k] = θ_{i,k}, precomputed for all positions.
        angles = einsum(positions, inv_freq, "seq, half -> seq half")
        # persistent=False: fixed tables, so exclude them from the state_dict.
        self.register_buffer("cos_cache", torch.cos(angles), persistent=False)
        self.register_buffer("sin_cache", torch.sin(angles), persistent=False)

    def forward(
        self,
        x: Float[Tensor, "... seq d_k"],
        token_positions: Int[Tensor, "... seq"],
    ) -> Float[Tensor, "... seq d_k"]:
        # Gather the cos/sin for each token's absolute position.
        cos = self.cos_cache[token_positions]
        sin = self.sin_cache[token_positions]
        # Split interleaved even/odd elements into the two halves of each pair.
        x1 = x[..., 0::2]
        x2 = x[..., 1::2]
        # Apply the 2x2 rotation to every (x1, x2) pair.
        out = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
        # Re-interleave the rotated pairs back into a d_k-length vector.
        return rearrange(out, "... half two -> ... (half two)")


# Causal multi-head self-attention.
# MHSA(x) = W_O · Concat_h Attention(W_Q x, W_K x, W_V x).
# On CUDA it uses the fused Triton FlashAttention kernel unless use_flash=False.
#
# Optional, all off by default:
# - qk_norm: RMSNorm each head's query and key over d_k before RoPE (Dehghani et al. 2023), which
#   bounds the attention logits by the norms' learned gains instead of letting them drift with the weights.
# - attn_gate: head-wise gated attention (Qiu et al. 2025): each head's output is scaled by
#   sigmoid(w_h · x) before W_O, so a head can switch itself off instead of having to spread its
#   softmax weight over the context or park it on one token.
# - v_first (value residual, Zhou et al. 2024): mix the first layer's values into this layer's,
#   v <- (v + v_first) / 2. Pass return_v=True to get this layer's own values back.
class MultiHeadSelfAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        rope: RotaryPositionalEmbedding | None = None,
        use_flash: bool = True,
        qk_norm: bool = False,
        attn_gate: bool = False,
        device=None,
        dtype=None,
    ):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.num_heads = num_heads
        self.d_k = d_model // num_heads  # per-head dim (d_k = d_v = d_model / num_heads).
        # One d_model x d_model matrix per projection: the per-head W_Q/W_K/W_V
        # are stacked along the output dim, so Q/K/V each cost a single matmul.
        self.q_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.k_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.v_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.output_proj = Linear(d_model, d_model, device=device, dtype=dtype)  # W_O
        self.rope = rope
        self.use_flash = use_flash
        # Gains of size d_k, shared across heads.
        self.q_norm = RMSNorm(self.d_k, device=device, dtype=dtype) if qk_norm else None
        self.k_norm = RMSNorm(self.d_k, device=device, dtype=dtype) if qk_norm else None
        # One gate logit per head, from the same (normalized) input as Q/K/V.
        self.gate_proj = Linear(d_model, num_heads, device=device, dtype=dtype) if attn_gate else None

    def qk(
        self,
        x: Float[Tensor, "... seq d_model"],
        token_positions: Int[Tensor, "... seq"] | None = None,
    ) -> tuple[Float[Tensor, "... h seq d_k"], Float[Tensor, "... h seq d_k"]]:
        """Per-head queries and keys, as the attention scores use them (after QK-norm and RoPE)."""
        # Project, then split the d_model axis into (head, d_k). The head axis
        # becomes a batch dim so attention runs independently per head.
        q = rearrange(self.q_proj(x), "... seq (h d) -> ... h seq d", h=self.num_heads)
        k = rearrange(self.k_proj(x), "... seq (h d) -> ... h seq d", h=self.num_heads)
        if self.q_norm is not None:
            q, k = self.q_norm(q), self.k_norm(k)
        if self.rope is not None:
            # Default to positions 0..seq-1 when the caller doesn't supply them.
            if token_positions is None:
                token_positions = torch.arange(x.shape[-2], device=x.device)
            tp = token_positions.unsqueeze(-2)  # add head axis so RoPE broadcasts over heads
            # RoPE is applied to queries and keys only, not values.
            q = self.rope(q, tp)
            k = self.rope(k, tp)
        return q, k

    def forward(
        self,
        x: Float[Tensor, "... seq d_model"],
        token_positions: Int[Tensor, "... seq"] | None = None,
        v_first: Float[Tensor, "... h seq d_k"] | None = None,
        return_v: bool = False,
    ):
        seq = x.shape[-2]
        q, k = self.qk(x, token_positions)
        v = own_v = rearrange(self.v_proj(x), "... seq (h d) -> ... h seq d", h=self.num_heads)
        if v_first is not None:
            v = 0.5 * (v + v_first)

        if self.use_flash and flash_attention is not None and x.is_cuda:
            # The kernel needs one dtype. Under autocast, RoPE's fp32 tables promote q and k to
            # fp32 while v stays bf16; the naive path's einsum casts them back to bf16 the same way.
            out = flash_attention(q.to(v.dtype), k.to(v.dtype), v)
        else:
            # Causal mask: lower-triangular True lets query i attend only to keys j <= i.
            causal = torch.tril(torch.ones(seq, seq, dtype=torch.bool, device=x.device))
            out = scaled_dot_product_attention(q, k, v, mask=causal)
        if self.gate_proj is not None:
            gate = torch.sigmoid(self.gate_proj(x))
            out = out * rearrange(gate, "... seq h -> ... h seq 1")
        # Concatenate heads back into d_model and apply the output projection W_O.
        out = self.output_proj(rearrange(out, "... h seq d -> ... seq (h d)"))
        return (out, own_v) if return_v else out


# Pre-norm Transformer block.
# Two sub-layers, each = residual + sublayer(RMSNorm(x)). Normalizing the
# *input* of each sub-layer keeps a clean residual stream for gradient flow.
class TransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        rope: RotaryPositionalEmbedding | None = None,
        use_flash: bool = True,
        qk_norm: bool = False,
        attn_gate: bool = False,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.ln1 = RMSNorm(d_model, device=device, dtype=dtype)  # pre-norm for attention
        self.attn = MultiHeadSelfAttention(
            d_model, num_heads, rope=rope, use_flash=use_flash, qk_norm=qk_norm, attn_gate=attn_gate,
            device=device, dtype=dtype,
        )  # fmt: skip
        self.ln2 = RMSNorm(d_model, device=device, dtype=dtype)  # pre-norm for feed-forward
        self.ffn = SwiGLU(d_model, d_ff, device=device, dtype=dtype)

    def forward(
        self,
        x: Float[Tensor, "... seq d_model"],
        token_positions: Int[Tensor, "... seq"] | None = None,
        v_first: Float[Tensor, "... h seq d_k"] | None = None,
        return_v: bool = False,
    ):
        # Sub-layer 1: x + MHSA(RMSNorm(x)). (v_first / return_v: value residual, see MultiHeadSelfAttention.)
        attn_out = self.attn(self.ln1(x), token_positions, v_first=v_first, return_v=return_v)
        if return_v:
            attn_out, v = attn_out
        x = x + attn_out
        # Sub-layer 2: x + FFN(RMSNorm(x)).
        x = x + self.ffn(self.ln2(x))
        return (x, v) if return_v else x


# The full language model:
# embedding -> num_layers Transformer blocks -> final RMSNorm -> LM head (logits).
#
# Optional, all off by default: qk_norm and attn_gate (see MultiHeadSelfAttention); value_residual,
# where every layer after the first mixes the first layer's values into its own (ResFormer,
# Zhou et al. 2024); and logit_softcap c > 0, which squashes the output logits to c * tanh(logits / c)
# (Gemma 2), so no logit can exceed c in magnitude.
class TransformerLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
        d_ff: int,
        rope_theta: float,
        use_flash: bool = True,
        qk_norm: bool = False,
        attn_gate: bool = False,
        value_residual: bool = False,
        logit_softcap: float = 0.0,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.context_length = context_length
        self.value_residual = value_residual
        self.logit_softcap = logit_softcap
        self.token_embeddings = Embedding(vocab_size, d_model, device=device, dtype=dtype)
        # One shared RoPE module (sized to the per-head dim) reused by every layer,
        # so the cos/sin buffers are computed once.
        rope = RotaryPositionalEmbedding(rope_theta, d_model // num_heads, context_length, device=device)
        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    d_model,
                    num_heads,
                    d_ff,
                    rope=rope,
                    use_flash=use_flash,
                    qk_norm=qk_norm,
                    attn_gate=attn_gate,
                    device=device,
                    dtype=dtype,
                )
                for _ in range(num_layers)
            ]
        )
        self.ln_final = RMSNorm(d_model, device=device, dtype=dtype)  # final norm on the residual stream
        self.lm_head = Linear(d_model, vocab_size, device=device, dtype=dtype)  # projects to vocab logits

    def forward(self, in_indices: Int[Tensor, "... seq"]) -> Float[Tensor, "... seq vocab_size"]:
        seq = in_indices.shape[-1]
        # Absolute token positions 0..seq-1, passed down so each block applies RoPE.
        positions = torch.arange(seq, device=in_indices.device)
        x = self.token_embeddings(in_indices)
        v_first = None
        for i, layer in enumerate(self.layers):
            if self.value_residual and i == 0:
                x, v_first = layer(x, positions, return_v=True)
            else:
                x = layer(x, positions, v_first=v_first)
        # Final RMSNorm then unembed to per-token vocab logits (unnormalized).
        logits = self.lm_head(self.ln_final(x))
        if self.logit_softcap:
            # In fp32: under bf16 autocast, tanh of bf16 logits would lose most of their precision near the cap.
            logits = self.logit_softcap * torch.tanh(logits.float() / self.logit_softcap)
        return logits
