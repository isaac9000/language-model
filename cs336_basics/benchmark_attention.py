"""Time causal attention forward + backward on GPU: naive (compiled) vs the Triton FlashAttention kernel.

PyTorch's built-in fused attention is timed as a speed-of-light reference only; the model never uses it.

    python -m cs336_basics.benchmark_attention
"""

import torch
import torch.nn.functional as F
import triton

from cs336_basics.flash_attention import flash_attention
from cs336_basics.transformer import scaled_dot_product_attention


def naive_causal(q, k, v):
    seq = q.shape[-2]
    return scaled_dot_product_attention(q, k, v, torch.tril(torch.ones(seq, seq, dtype=torch.bool, device=q.device)))


IMPLEMENTATIONS = {
    "naive (compiled)": torch.compile(naive_causal),
    "flash (ours)": flash_attention,
    "torch sdpa (reference)": lambda q, k, v: F.scaled_dot_product_attention(q, k, v, is_causal=True),
}

# (batch, heads, seq, head dim): v0's shape, then context 512 at the same 32K tokens per step,
# then a GPT-2-small-like shape (12 heads x 64).
SHAPES = [(128, 16, 256, 32), (64, 16, 512, 32), (64, 12, 512, 64)]


def main() -> None:
    print(torch.cuda.get_device_name())
    for shape in SHAPES:
        print(f"\nshape (batch, heads, seq, d) = {shape}, bf16, forward + backward per layer:")
        q, k, v = (torch.randn(shape, device="cuda", dtype=torch.bfloat16, requires_grad=True) for _ in range(3))
        grad_out = torch.randn_like(q)
        for name, fn in IMPLEMENTATIONS.items():
            ms = triton.testing.do_bench(lambda: fn(q, k, v).backward(grad_out), grad_to_none=[q, k, v])
            print(f"  {name:24s} {ms:7.3f} ms")


if __name__ == "__main__":
    main()
