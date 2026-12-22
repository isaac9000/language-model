import pytest
import torch

from cs336_basics.nn_utils import cross_entropy
from cs336_basics.transformer import TransformerLM, scaled_dot_product_attention

pytest.importorskip("triton")
if not torch.cuda.is_available():
    pytest.skip("FlashAttention kernels need a CUDA GPU", allow_module_level=True)

from cs336_basics.flash_attention import flash_attention  # noqa: E402

# bf16 inputs vs an fp32 reference; fp32 inputs still use TF32 in the kernel's matmuls.
TOLERANCE = {torch.bfloat16: 2e-2, torch.float32: 5e-3}


def naive_causal(q, k, v):
    seq = q.shape[-2]
    return scaled_dot_product_attention(q, k, v, torch.tril(torch.ones(seq, seq, dtype=torch.bool, device=q.device)))


def forward_backward(fn, inputs, grad_out):
    inputs = [x.detach().clone().requires_grad_() for x in inputs]
    out = fn(*inputs)
    out.backward(grad_out)
    return [out] + [x.grad for x in inputs]


# Sequence lengths that aren't tile multiples, a single token, and head dims 32 and 64.
@pytest.mark.parametrize("shape", [(2, 4, 256, 32), (3, 2, 100, 64), (1, 1, 1, 32), (2, 3, 513, 32), (1, 2, 700, 16)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_flash_attention_matches_naive(shape, dtype):
    torch.manual_seed(0)
    q, k, v, grad_out = (torch.randn(shape, device="cuda", dtype=dtype) for _ in range(4))
    actual = forward_backward(flash_attention, (q, k, v), grad_out)
    expected = forward_backward(naive_causal, [x.float() for x in (q, k, v)], grad_out.float())
    for name, a, e in zip(("out", "dq", "dk", "dv"), actual, expected):
        assert a.dtype == dtype
        torch.testing.assert_close(a.float(), e, atol=TOLERANCE[dtype], rtol=TOLERANCE[dtype], msg=name)


def test_flash_attention_under_compile():
    torch.manual_seed(0)
    q, k, v, grad_out = (torch.randn(4, 4, 256, 32, device="cuda", dtype=torch.bfloat16) for _ in range(4))
    eager = forward_backward(flash_attention, (q, k, v), grad_out)
    compiled = forward_backward(torch.compile(flash_attention, fullgraph=True), (q, k, v), grad_out)
    # Not bitwise: Inductor fuses backward's rowsum(dO * O) with a different summation order, which
    # changes rounding noise (~1e-7) in gradients that are exactly zero in exact arithmetic.
    for a, e in zip(compiled, eager):
        torch.testing.assert_close(a, e, atol=1e-6, rtol=1e-2)


# The whole model under bf16 autocast, as in training: flash and naive attention agree on the
# logits and on every parameter gradient.
def test_model_flash_matches_naive():
    config = dict(vocab_size=512, context_length=128, d_model=128, num_layers=2, num_heads=4, d_ff=344, rope_theta=1e4)
    torch.manual_seed(0)
    flash = TransformerLM(**config, use_flash=True, device="cuda")
    naive = TransformerLM(**config, use_flash=False, device="cuda")
    naive.load_state_dict(flash.state_dict())
    ids = torch.randint(0, config["vocab_size"], (8, 129), device="cuda")
    logits = []
    for model in (flash, naive):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits.append(model(ids[:, :-1]))
        cross_entropy(logits[-1], ids[:, 1:]).backward()
    torch.testing.assert_close(logits[0].float(), logits[1].float(), atol=5e-2, rtol=2e-2)
    for (name, a), b in zip(flash.named_parameters(), naive.parameters()):
        # Relative to each gradient's overall scale, since some gradients are tiny elementwise.
        err = (a.grad - b.grad).norm() / b.grad.norm()
        assert err < 2e-2, f"{name}: relative grad error {err:.3g}"
