"""Causal FlashAttention-2 in Triton: exact attention without materializing the (seq x seq) scores.

Forward: each program owns one tile of queries and streams over key/value tiles, keeping a
running row max m and softmax denominator (online softmax), so it reads Q, K, V and writes O
once: O(seq * d) memory traffic instead of O(seq^2). It also saves each row's log-sum-exp
L = m + log(denominator).

Backward: P = exp(S - L) is recomputed tile by tile instead of stored. One kernel owns a key
tile and accumulates dK, dV over query tiles; a second owns a query tile and accumulates dQ
over key tiles. No atomics, so gradients are deterministic.

Inputs are (..., seq, d) with d a power of two >= 16. Requires a CUDA GPU.
"""

import math

import torch
import triton
import triton.language as tl

# Tuned once per head dim on the first sequence length seen, not per length: autoregressive
# generation calls this with a new length every token and would otherwise re-tune each time.
_CONFIGS = [
    triton.Config({"BQ": bq, "BK": bk}, num_warps=warps, num_stages=stages)
    for bq, bk, warps, stages in (
        (64, 32, 4, 2),
        (64, 64, 4, 2),
        (64, 64, 4, 3),
        (128, 64, 4, 2),
        (128, 64, 8, 2),
        (128, 128, 8, 2),
    )
]


@triton.autotune(configs=_CONFIGS, key=["D"])
@triton.jit
def _attn_fwd(Q, K, V, OUT, LSE, T, scale: tl.constexpr, D: tl.constexpr, BQ: tl.constexpr, BK: tl.constexpr):
    qi = tl.program_id(0)
    base = tl.program_id(1).to(tl.int64) * T * D  # start of this (batch, head) slice
    offs_q = qi * BQ + tl.arange(0, BQ)
    offs_d = tl.arange(0, D)
    q = tl.load(Q + base + offs_q[:, None] * D + offs_d[None, :], mask=offs_q[:, None] < T, other=0.0)

    m = tl.full([BQ], float("-inf"), tl.float32)  # running row max of the scores
    denom = tl.zeros([BQ], tl.float32)  # running softmax denominator, relative to m
    acc = tl.zeros([BQ, D], tl.float32)  # running unnormalized output
    # Causal: this tile's queries only see keys up to its last query.
    for start in range(0, tl.minimum((qi + 1) * BQ, T), BK):
        offs_k = start + tl.arange(0, BK)
        kv_offsets = base + offs_k[:, None] * D + offs_d[None, :]
        k = tl.load(K + kv_offsets, mask=offs_k[:, None] < T, other=0.0)
        v = tl.load(V + kv_offsets, mask=offs_k[:, None] < T, other=0.0)
        s = tl.dot(q, tl.trans(k)) * scale
        # Keys past the end of the sequence are always > every real query, so this masks them too.
        s = tl.where(offs_q[:, None] >= offs_k[None, :], s, float("-inf"))
        # Every query sees key 0 in the first tile, so m is finite from then on and this never
        # computes -inf - -inf.
        m_new = tl.maximum(m, tl.max(s, 1))
        p = tl.exp(s - m_new[:, None])
        alpha = tl.exp(m - m_new)  # rescales what was accumulated against the old max
        denom = denom * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m = m_new

    out = acc / denom[:, None]
    tl.store(OUT + base + offs_q[:, None] * D + offs_d[None, :], out.to(OUT.dtype.element_ty), mask=offs_q[:, None] < T)
    tl.store(LSE + tl.program_id(1).to(tl.int64) * T + offs_q, m + tl.log(denom), mask=offs_q < T)


@triton.autotune(configs=_CONFIGS, key=["D"])
@triton.jit
def _attn_bwd_dkdv(
    Q, K, V, DO, LSE, DELTA, DK, DV, T, scale: tl.constexpr, D: tl.constexpr, BQ: tl.constexpr, BK: tl.constexpr
):
    kj = tl.program_id(0)
    row_base = tl.program_id(1).to(tl.int64) * T
    base = row_base * D
    offs_k = kj * BK + tl.arange(0, BK)
    offs_d = tl.arange(0, D)
    kv_offsets = base + offs_k[:, None] * D + offs_d[None, :]
    k = tl.load(K + kv_offsets, mask=offs_k[:, None] < T, other=0.0)
    v = tl.load(V + kv_offsets, mask=offs_k[:, None] < T, other=0.0)

    dk = tl.zeros([BK, D], tl.float32)
    dv = tl.zeros([BK, D], tl.float32)
    # Causal: only queries at or after this tile's first key attend to it.
    for start in range(kj * BK // BQ * BQ, T, BQ):
        offs_q = start + tl.arange(0, BQ)
        q_offsets = base + offs_q[:, None] * D + offs_d[None, :]
        q = tl.load(Q + q_offsets, mask=offs_q[:, None] < T, other=0.0)
        do = tl.load(DO + q_offsets, mask=offs_q[:, None] < T, other=0.0)
        lse = tl.load(LSE + row_base + offs_q, mask=offs_q < T, other=0.0)
        delta = tl.load(DELTA + row_base + offs_q, mask=offs_q < T, other=0.0)

        p = tl.exp(tl.dot(q, tl.trans(k)) * scale - lse[:, None])  # (BQ, BK) attention probabilities
        p = tl.where((offs_q[:, None] >= offs_k[None, :]) & (offs_q[:, None] < T), p, 0.0)
        dv += tl.dot(tl.trans(p.to(do.dtype)), do)  # dV = P^T dO
        dp = tl.dot(do, tl.trans(v))  # dP = dO V^T
        # Softmax backward, dS = P * (dP - rowsum(dO * O)), times the 1/sqrt(d) from S = scale * Q K^T.
        ds = p * (dp - delta[:, None]) * scale
        dk += tl.dot(tl.trans(ds.to(q.dtype)), q)  # dK = dS^T Q

    tl.store(DK + kv_offsets, dk.to(DK.dtype.element_ty), mask=offs_k[:, None] < T)
    tl.store(DV + kv_offsets, dv.to(DV.dtype.element_ty), mask=offs_k[:, None] < T)


@triton.autotune(configs=_CONFIGS, key=["D"])
@triton.jit
def _attn_bwd_dq(
    Q, K, V, DO, LSE, DELTA, DQ, T, scale: tl.constexpr, D: tl.constexpr, BQ: tl.constexpr, BK: tl.constexpr
):
    qi = tl.program_id(0)
    row_base = tl.program_id(1).to(tl.int64) * T
    base = row_base * D
    offs_q = qi * BQ + tl.arange(0, BQ)
    offs_d = tl.arange(0, D)
    q_offsets = base + offs_q[:, None] * D + offs_d[None, :]
    q = tl.load(Q + q_offsets, mask=offs_q[:, None] < T, other=0.0)
    do = tl.load(DO + q_offsets, mask=offs_q[:, None] < T, other=0.0)
    lse = tl.load(LSE + row_base + offs_q, mask=offs_q < T, other=0.0)
    delta = tl.load(DELTA + row_base + offs_q, mask=offs_q < T, other=0.0)

    dq = tl.zeros([BQ, D], tl.float32)
    for start in range(0, tl.minimum((qi + 1) * BQ, T), BK):
        offs_k = start + tl.arange(0, BK)
        kv_offsets = base + offs_k[:, None] * D + offs_d[None, :]
        k = tl.load(K + kv_offsets, mask=offs_k[:, None] < T, other=0.0)
        v = tl.load(V + kv_offsets, mask=offs_k[:, None] < T, other=0.0)
        p = tl.exp(tl.dot(q, tl.trans(k)) * scale - lse[:, None])
        p = tl.where(offs_q[:, None] >= offs_k[None, :], p, 0.0)
        ds = p * (tl.dot(do, tl.trans(v)) - delta[:, None]) * scale
        dq += tl.dot(ds.to(k.dtype), k)  # dQ = dS K

    tl.store(DQ + q_offsets, dq.to(DQ.dtype.element_ty), mask=offs_q[:, None] < T)


class FlashAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v):
        shape = q.shape
        T, D = shape[-2:]
        assert D >= 16 and (D & (D - 1)) == 0, f"head dim must be a power of two >= 16, got {D}"
        # Flatten the batch and head dims into one, contiguous (N, T, D) per tensor.
        q, k, v = (x.reshape(-1, T, D).contiguous() for x in (q, k, v))
        N = q.shape[0]
        o = torch.empty_like(q)
        lse = torch.empty((N, T), device=q.device, dtype=torch.float32)
        scale = 1.0 / math.sqrt(D)
        _attn_fwd[lambda meta: (triton.cdiv(T, meta["BQ"]), N)](q, k, v, o, lse, T, scale, D=D)
        ctx.save_for_backward(q, k, v, o, lse)
        ctx.shape, ctx.scale = shape, scale
        return o.reshape(shape)

    @staticmethod
    def backward(ctx, do):
        q, k, v, o, lse = ctx.saved_tensors
        N, T, D = q.shape
        do = do.reshape(N, T, D).contiguous()
        # rowsum(dO * O) = rowsum(dP * P), the term softmax's backward subtracts.
        delta = (do.float() * o.float()).sum(-1)
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        _attn_bwd_dkdv[lambda meta: (triton.cdiv(T, meta["BK"]), N)](q, k, v, do, lse, delta, dk, dv, T, ctx.scale, D=D)
        _attn_bwd_dq[lambda meta: (triton.cdiv(T, meta["BQ"]), N)](q, k, v, do, lse, delta, dq, T, ctx.scale, D=D)
        return dq.reshape(ctx.shape), dk.reshape(ctx.shape), dv.reshape(ctx.shape)


# Causal softmax(Q K^T / sqrt(d)) V over (..., seq, d) tensors of the same dtype.
def flash_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return FlashAttention.apply(q, k, v)
