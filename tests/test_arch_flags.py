"""Optional architecture changes (QK-norm, gated attention, value residual, logit soft-cap) and the
token embedding's separate LR / weight decay. Each is off by default; the snapshot tests in
test_model.py cover the default model."""

import json

import pytest
import torch

from cs336_basics import train
from cs336_basics.diagnostics import activation_stats
from cs336_basics.transformer import MultiHeadSelfAttention, RotaryPositionalEmbedding, TransformerLM

from .test_train import data_paths, run, weights  # noqa: F401  (data_paths is a fixture)

CONFIG = dict(vocab_size=64, context_length=16, d_model=32, num_layers=3, num_heads=4, d_ff=64, rope_theta=10000.0)
FLAGS = {
    "qk_norm": {"qk_norm": True},
    "attn_gate": {"attn_gate": True},
    "value_residual": {"value_residual": True},
    "logit_softcap": {"logit_softcap": 5.0},
    "all": {"qk_norm": True, "attn_gate": True, "value_residual": True, "logit_softcap": 5.0},
}


def model_with(**flags) -> TransformerLM:
    torch.manual_seed(0)
    return TransformerLM(**CONFIG, **flags)


@pytest.mark.parametrize("flags", FLAGS.values(), ids=FLAGS.keys())
def test_flags_keep_the_model_causal(flags):
    model = model_with(**flags)
    ids = torch.randint(0, 64, (2, 16))
    changed = ids.clone()
    changed[:, 10:] = (changed[:, 10:] + 1) % 64
    # Changing tokens from position 10 on must not change any prediction before it.
    torch.testing.assert_close(model(ids)[:, :10], model(changed)[:, :10])
    assert not torch.allclose(model(ids)[:, 10:], model(changed)[:, 10:])


def test_qk_norm_normalizes_each_head():
    torch.manual_seed(0)
    attn = MultiHeadSelfAttention(32, 4, rope=RotaryPositionalEmbedding(10000.0, 8, 16), qk_norm=True)
    q, k = attn.qk(torch.randn(2, 16, 32) * 50)
    # Gains start at 1 and RoPE only rotates pairs, so every head's query and key has RMS 1.
    for t in (q, k):
        torch.testing.assert_close(t.pow(2).mean(-1).sqrt(), torch.ones(2, 4, 16), rtol=0, atol=1e-4)


def test_attn_gate_scales_each_head():
    torch.manual_seed(0)
    gated = MultiHeadSelfAttention(32, 4, attn_gate=True)
    plain = MultiHeadSelfAttention(32, 4)
    plain.load_state_dict({k: v for k, v in gated.state_dict().items() if not k.startswith("gate_proj")})
    x = torch.randn(2, 16, 32)
    # Zero gate weights: sigmoid(0) = 1/2 on every head.
    torch.nn.init.zeros_(gated.gate_proj.weight)
    torch.testing.assert_close(gated(x), 0.5 * plain(x))
    # Gates read only feature 0, which is 1 everywhere: head 0's gate is ~0, the others' ~1. That's the
    # ungated output with head 0's columns of W_O zeroed.
    x[..., 0] = 1.0
    with torch.no_grad():
        gated.gate_proj.weight[:, 0] = torch.tensor([-1e4, 1e4, 1e4, 1e4])
        plain.output_proj.weight[:, : plain.d_k] = 0.0
    torch.testing.assert_close(gated(x), plain(x))


def test_value_residual_mixes_first_layer_values():
    torch.manual_seed(0)
    attn = MultiHeadSelfAttention(32, 4)
    x = torch.randn(2, 16, 32)
    out, v = attn(x, return_v=True)
    torch.testing.assert_close(out, attn(x))
    # Mixing a layer's values with themselves changes nothing: (v + v) / 2 = v.
    torch.testing.assert_close(attn(x, v_first=v), out)
    assert not torch.allclose(attn(x, v_first=torch.zeros_like(v)), out)


def test_value_residual_leaves_layer_one_alone():
    ids = torch.randint(0, 64, (2, 16))
    for num_layers, same in ((1, True), (2, False)):
        plain = TransformerLM(**{**CONFIG, "num_layers": num_layers})
        mixed = TransformerLM(**{**CONFIG, "num_layers": num_layers}, value_residual=True)
        mixed.load_state_dict(plain.state_dict())
        assert torch.allclose(mixed(ids), plain(ids)) == same


def test_logit_softcap():
    plain, capped = model_with(), model_with(logit_softcap=0.5)
    ids = torch.randint(0, 64, (2, 16))
    torch.testing.assert_close(capped(ids), 0.5 * torch.tanh(plain(ids) / 0.5))
    assert capped(ids).abs().max() < 0.5


@pytest.mark.parametrize("flags", FLAGS.values(), ids=FLAGS.keys())
def test_diagnostics_follow_the_real_forward_pass(flags):
    model = model_with(**flags)
    ids = torch.randint(0, 64, (2, 16))
    final_resid = {}
    model.ln_final.register_forward_hook(lambda module, inputs, output: final_resid.update(x=inputs[0]))
    model(ids)
    stats = activation_stats(model, ids)
    expected = final_resid["x"].pow(2).mean().sqrt().item()
    assert stats[f"layer{CONFIG['num_layers'] - 1}/resid_rms"] == pytest.approx(expected, rel=1e-5)
    assert ("layer0/gate_mean" in stats) == bool(flags.get("attn_gate"))
    if flags.get("qk_norm"):
        assert stats["layer0/q_rms"] == pytest.approx(1.0, abs=1e-3)


def test_old_checkpoint_configs_build_the_default_model():
    config = {**CONFIG, "no_flash": False}  # a pre-flag checkpoint's config has none of the new keys
    model = train.build_model(config, "cpu")
    assert not model.value_residual and not model.logit_softcap
    assert model.layers[0].attn.q_norm is None and model.layers[0].attn.gate_proj is None


def test_training_with_all_flags_logs_and_reloads(data_paths, tmp_path):  # noqa: F811
    flags = ["--qk-norm", "--attn-gate", "--value-residual", "--logit-softcap", "30", "--num-layers", "2"]
    result = run(data_paths, tmp_path / "run", "--optimizer", "muon", "--diag-interval", "2", *flags)
    assert result["steps"] == 6
    with open(tmp_path / "run" / "log.jsonl") as f:
        records = [json.loads(line) for line in f]
    assert any("layer1/gate_mean" in r for r in records)
    model, config = train.load_model(str(tmp_path / "run" / "ckpt.pt"), device="cpu")
    assert config["qk_norm"] and config["value_residual"] and model.logit_softcap == 30
    assert model.layers[1].attn.gate_proj is not None


def test_embed_lr_mult_and_no_embed_wd(data_paths, tmp_path):  # noqa: F811
    # The same tiny model test_train.run builds; train.main seeds 0 before building it.
    torch.manual_seed(0)
    init = TransformerLM(vocab_size=64, context_length=8, d_model=16, num_layers=1, num_heads=2, d_ff=32,
                         rope_theta=10000.0)  # fmt: skip
    for optimizer in ("adamw", "muon"):
        # LR multiplier 0 and no weight decay: the embedding never moves; everything else trains.
        run(data_paths, tmp_path / optimizer, "--optimizer", optimizer, "--embed-lr-mult", "0", "--no-embed-wd")
        trained = weights(tmp_path / optimizer)
        torch.testing.assert_close(trained["token_embeddings.weight"], init.token_embeddings.weight, rtol=0, atol=0)
        assert not torch.equal(trained["lm_head.weight"], init.lm_head.weight)
