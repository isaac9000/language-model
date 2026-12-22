import json
import math

import numpy as np
import pytest
import torch

from cs336_basics import train

TINY = [
    "--vocab-size", "64", "--context-length", "8", "--d-model", "16", "--num-layers", "1", "--num-heads", "2",
    "--d-ff", "32", "--batch-size", "4", "--max-iters", "6", "--log-interval", "1", "--eval-batches", "2",
    "--device", "cpu", "--no-compile",
]  # fmt: skip


@pytest.fixture
def data_paths(tmp_path):
    rng = np.random.default_rng(0)
    paths = {}
    for split, n in (("train", 5000), ("val", 200)):
        paths[split] = str(tmp_path / f"{split}.bin")
        rng.integers(0, 64, size=n).astype(np.uint16).tofile(paths[split])
    return paths


def run(data_paths, out_dir, *extra):
    argv = ["--train-data", data_paths["train"], "--val-data", data_paths["val"], "--out-dir", str(out_dir)]
    return train.main(argv + TINY + list(extra))


def weights(out_dir):
    return torch.load(out_dir / "ckpt.pt", weights_only=False)["model"]


def assert_same_weights(a, b):
    assert a.keys() == b.keys()
    for k in a:
        torch.testing.assert_close(a[k], b[k], rtol=0, atol=0)


@pytest.mark.parametrize(
    "recipe", [[], ["--optimizer", "muon", "--schedule", "wsd"]], ids=["adamw-cosine", "muon-wsd"]
)
def test_resume_matches_uninterrupted_run(data_paths, tmp_path, recipe):
    run(data_paths, tmp_path / "straight", *recipe)
    # --max-wall-minutes 0 stops (and checkpoints) after the first step; the second call resumes to the end.
    interrupted = run(data_paths, tmp_path / "resumed", "--max-wall-minutes", "0", *recipe)
    assert interrupted["steps"] == 1
    run(data_paths, tmp_path / "resumed", "--resume", *recipe)
    assert_same_weights(weights(tmp_path / "straight"), weights(tmp_path / "resumed"))


def test_eval_frequency_does_not_change_training(data_paths, tmp_path):
    run(data_paths, tmp_path / "frequent", "--eval-interval", "1")
    run(data_paths, tmp_path / "never", "--eval-interval", "1000")
    assert_same_weights(weights(tmp_path / "frequent"), weights(tmp_path / "never"))


def test_resume_refuses_changed_config(data_paths, tmp_path):
    run(data_paths, tmp_path / "run")
    with pytest.raises(ValueError, match=r"lr: 0\.002 -> 0\.004"):
        run(data_paths, tmp_path / "run", "--resume", "--lr", "4e-3")
    # Settings that don't affect the weights are fine to change.
    run(data_paths, tmp_path / "run", "--resume", "--eval-interval", "3", "--final-eval-tokens", "64")


def test_diagnostics_are_logged_and_do_not_change_training(data_paths, tmp_path):
    run(data_paths, tmp_path / "diag", "--diag-interval", "2", "--num-layers", "2")
    run(data_paths, tmp_path / "plain", "--diag-interval", "0", "--num-layers", "2")
    assert_same_weights(weights(tmp_path / "diag"), weights(tmp_path / "plain"))

    with open(tmp_path / "diag" / "log.jsonl") as f:
        records = [json.loads(line) for line in f]
    assert records[0]["config"]["seed"] == 0
    diag = [r for r in records if "layer0/q_rms" in r]
    assert [r["step"] for r in diag] == [2, 4, 6]
    for metric in ("q_rms", "k_rms", "max_attn_logit", "attn_entropy", "resid_rms", "weight_norm", "update_norm"):
        for group in ("layer0", "layer1"):
            assert math.isfinite(diag[-1][f"{group}/{metric}"]), f"{group}/{metric}"
    assert diag[-1]["lm_head/update_norm"] > 0
    # Uniform attention over i + 1 keys has entropy log(i + 1); real attention can't exceed that.
    assert 0 < diag[-1]["layer0/attn_entropy"] < math.log(8)
