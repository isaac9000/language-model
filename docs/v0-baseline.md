# v0 baseline: OpenWebText LM (CS336 Assignment 1)

The first complete version: every Assignment 1 component implemented from scratch, a 32K BPE
tokenizer trained on OpenWebText, and the handout's base model trained on one B200 via Modal.
This is the reference point for future improvements. Compare against the numbers here using the
same evaluation protocol (see [Comparing future versions](#comparing-future-versions)).

| | |
|---|---|
| **Final validation loss** | **3.947** (perplexity 51.8), full OWT validation set, context 256 |
| Model | 45.2M params total, 12.5M non-embedding (4 layers, d_model 512) |
| Training | 10,000 steps × 32,768 tokens = 327.7M tokens, 3.3 min on 1× B200 |
| Total project cost | ~$7.44 (failsafe estimate, an upper bound; includes the failed first sweep and debugging) |
| Date | 2026-12-19 |

## Contents

- [Code layout](#code-layout)
- [Reproducing v0](#reproducing-v0)
- [Model and training configuration](#model-and-training-configuration)
- [Data and tokenizer](#data-and-tokenizer)
- [Results](#results)
- [Timing](#timing)
- [Cost](#cost)
- [Problems hit and fixed](#problems-hit-and-fixed)
- [Known limitations](#known-limitations)
- [Ideas for improvement](#ideas-for-improvement)
- [Comparing future versions](#comparing-future-versions)

## Code layout

All of `cs336_basics/` is from scratch: no `torch.nn`/`torch.nn.functional`/`torch.optim` beyond
`Parameter`, containers, and the `Optimizer` base class, per the handout.

| File | What it is |
|---|---|
| `cs336_basics/transformer.py` | `Linear`, `Embedding`, `RMSNorm`, `silu`, `SwiGLU`, `softmax`, `scaled_dot_product_attention`, `RotaryPositionalEmbedding`, `MultiHeadSelfAttention`, `TransformerBlock`, `TransformerLM` (pre-norm, RoPE, causal) |
| `cs336_basics/pretokenization_example.py` | BPE training (`bpe_trainer`): parallel pre-tokenization over ~64MB chunks split at `<\|endoftext\|>`, then incremental pair-count merging with a lazy-deletion max-heap. CLI: `python -m cs336_basics.pretokenization_example` |
| `cs336_basics/tokenizer.py` | `Tokenizer` (`encode`, `encode_iterable`, `decode`, `from_files`) plus GPT-2-format `vocab.json`/`merges.txt` save/load |
| `cs336_basics/tokenize_data.py` | Parallel corpus → flat `uint16` `.bin` encoder |
| `cs336_basics/nn_utils.py` | `cross_entropy` (fp32, max-subtracted), `clip_gradients` (global l2 norm) |
| `cs336_basics/optimizer.py` | `AdamW` (decoupled weight decay, bias-corrected step), `get_lr_cosine_schedule` (linear warmup + cosine) |
| `cs336_basics/data.py` | `get_batch`: random windows from a memmap, pinned async copies to GPU |
| `cs336_basics/serialization.py` | `save_checkpoint` / `load_checkpoint` (model + optimizer + iteration + extra metadata) |
| `cs336_basics/train.py` | Training loop CLI: memmap data, bf16 autocast + `torch.compile` on CUDA, cosine LR, grad clipping, periodic eval, atomic resumable checkpoints, JSONL log (+ optional wandb), `--max-wall-minutes`. Also `load_model()` |
| `cs336_basics/generate.py` | Sampling with temperature and top-p, stopping at `<\|endoftext\|>`. CLI and `generate()` function |
| `modal_app.py` | Modal pipeline (app `test`, Volume `data`): `test`, `prepare`, `sweep`, `train`, `sample`, `spend`, all behind a $50 spend failsafe |
| `tests/adapters.py` | Glue from the course tests to the code above (no logic) |

**Tests:** 46 passed / 2 skipped locally (macOS skips the two rlimit memory tests). On Linux (Modal)
47 passed / 1 xfailed, where the xfail is the upstream "plain `encode` isn't memory-bounded"
test, which is expected to fail.

## Reproducing v0

```sh
uv run pytest                                                         # local unit tests
uv run modal run modal_app.py::test                                   # full suite on Linux
uv run modal run --detach modal_app.py::prepare --dataset owt         # download + BPE + tokenize (~15 min)
uv run modal run --detach modal_app.py::sweep --sweep-name owt-sweep --dataset owt \
    --lrs 1e-3,2e-3,4e-3,8e-3 --train-args "--max-iters 2500 --final-eval-tokens 10000000"
uv run modal run --detach modal_app.py::train --dataset owt --run-name owt-base \
    --train-args "--lr 3e-3 --max-iters 10000"
uv run modal run modal_app.py::sample --run-name owt-base --prompt "The city council voted on Tuesday to"
uv run modal run modal_app.py::spend                                  # cost so far
```

Download the trained model:

```sh
uv run modal volume get data runs/owt-base/ckpt.pt artifacts/checkpoints/owt-base.pt
uv run modal volume get data tokenizers/owt-32k/vocab.json artifacts/tokenizers/owt-32k/vocab.json
uv run modal volume get data tokenizers/owt-32k/merges.txt artifacts/tokenizers/owt-32k/merges.txt
```

Use it from Python:

```python
from cs336_basics.generate import generate
from cs336_basics.tokenizer import Tokenizer
from cs336_basics.train import load_model

model, config = load_model("artifacts/checkpoints/owt-base.pt", device="cpu")  # or "mps" / "cuda"
tok = Tokenizer.from_files("artifacts/tokenizers/owt-32k/vocab.json",
                           "artifacts/tokenizers/owt-32k/merges.txt", ["<|endoftext|>"])
ids = generate(model, tok.encode("Scientists have discovered"), max_new_tokens=100,
               temperature=0.8, top_p=0.95, eos_id=tok.special_to_id["<|endoftext|>"])
print(tok.decode(ids))
```

Or from the command line:
`uv run python -m cs336_basics.generate --checkpoint artifacts/checkpoints/owt-base.pt --tokenizer-dir artifacts/tokenizers/owt-32k --prompt "..."`.

## Model and training configuration

These are the handout's TinyStories architecture and token budget, applied to OWT (the
`main_experiment` setup). The full config is stored in the checkpoint under `config`.

| Architecture | | Optimization | |
|---|---|---|---|
| vocab_size | 32,000 | optimizer | AdamW (own implementation) |
| context_length | 256 | peak / final LR | 3e-3 / 3e-4 (cosine) |
| d_model | 512 | warmup | 500 steps (5%) |
| num_layers | 4 | betas, eps | (0.9, 0.95), 1e-8 |
| num_heads | 16 (d_head 32) | weight decay | 0.1 on matrices, 0 on RMSNorm gains |
| d_ff | 1,344 (SwiGLU) | grad clip | 1.0 (global l2) |
| rope_theta | 10,000 | batch | 128 × 256 = 32,768 tokens/step |
| norm | pre-norm RMSNorm, eps 1e-5 | steps | 10,000 |
| embeddings | untied, init N(0,1) trunc ±3 | precision | bf16 autocast, fp32 master weights, fp32 attention softmax + loss |
| linear init | N(0, 2/(d_in+d_out)) trunc ±3σ | compile | `torch.compile` (model and loss) |

Parameters: 45.2M total = 12.5M non-embedding + 16.4M input embedding + 16.4M LM head.

## Data and tokenizer

| | |
|---|---|
| Training data | `owt_train.txt`, 11.9 GB, as **2,727,120,452 tokens** (5.5 GB uint16) |
| Validation data | `owt_valid.txt`, 290 MB, as **66,401,098 tokens** |
| Tokenizer | byte-level BPE, 32,000 tokens = 256 bytes + `<\|endoftext\|>` (ID 256) + 31,743 merges |
| BPE training | 610 s on 32 cores (handout budget: ≤12 h) |
| Compression | 4.37 bytes/token on both splits |
| Encoding throughput | ~121 MB/s on 32 cores (train split took 99 s) |
| Longest token | 64 bytes of `ÃÂÃÂ…`: double-encoded UTF-8 mojibake, common in web scrapes |

v0 training used 327.7M of the 2.73B available tokens (12%), so a run could be about 8× longer
before repeating data.

A TinyStories 10K tokenizer was also trained locally (18.5 s on 12 cores, 459 MB RSS; longest
token `" accomplishment"`) and sits in `artifacts/tokenizers/tinystories-10k/`. No TinyStories
model was trained.

## Results

### Learning-rate sweep

Four 2,500-step runs in parallel on 4 B200s. Each run's cosine schedule decays fully at 2,500
steps; validation loss is measured on the first 10M validation tokens.

| Peak LR | Val loss | Notes |
|---|---|---|
| 1e-3 | 4.448 | too slow |
| 2e-3 | 4.290 | |
| 4e-3 | **4.283** | best, effectively tied with 2e-3 |
| 8e-3 | 5.107 | unstable: grad norm spiking to ~2 (others ~0.2–0.4), loss plateaued |

The optimum is flat between 2e-3 and 4e-3. The full 4× longer run used 3e-3, since longer
runs usually prefer a slightly lower LR. 8e-3 is past the edge of stability.

### Full run (`owt-base`)

Validation loss during training (20 random batches) and at the end (all 66.4M validation tokens):

| Step | 500 | 1k | 2k | 3k | 4k | 5k | 6k | 7k | 8k | 9k | 9.5k | **10k (full val)** |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Val loss | 5.263 | 4.817 | 4.494 | 4.362 | 4.263 | 4.194 | 4.140 | 4.061 | 4.021 | 3.968 | 3.941 | **3.947** |

Training loss: 7.79 (step 50) → 5.32 (500) → 4.84 (1k) → 4.46 (2.5k) → 4.23 (5k) → 4.01 (7.5k) → 3.89 (10k).
Loss was still falling at the end (3.97 → 3.95 over the last 1k steps, even as the LR decayed), consistent with an undertrained model; more tokens should help.
The per-step curve (step, wall time, train loss, LR, grad norm, tokens/s) is in
`docs/v0-baseline-log.jsonl`, a copy of the run's `log.jsonl`.

**Throughput:** 2.0M tokens/s, steady. That's about 180 MFLOP/token (6 × 28.9M matmul params,
plus attention), or roughly 360 TFLOP/s, about 16% MFU against the B200's ~2.25 PFLOP/s
dense-bf16 peak. This is a rough estimate. The small model and naive attention leave a lot
of the GPU unused.

**Sample** (temperature 0.8, top-p 0.95, prompt in bold):

> **The city council voted on Tuesday to** repeal the provincial rule. Ottawa's $1.4 billion economic stimulus will be eliminated in the next four years, when it will be a $2 billion investment and it will boost that industry. The province's second minister, Michael Duggan, has declared that the province will cut it off from $11 billion to $3.5 billion.

The grammar and news register are fluent, but the meaning doesn't hold together: numbers
contradict each other and entities get mixed up. That's expected at 12.5M non-embedding params
and 328M tokens.

**Leaderboard context:** the Spring 2026 class leaderboard (45 min on 1× B200, evaluated at
context 512) has a top 5 of 3.04–3.20, entries going down to ~4.33, and a naive baseline of 5.00.
v0 used ~7% of that time budget and a 256 context, so it isn't a like-for-like comparison.

## Timing

In-job times are derived from the failsafe ledger (cost ÷ hourly rate − 3 min overhead). They
exclude Modal's container startup, which is typically well under a minute once the image is cached.

**Data prep:** ~15.9 min in one 32-core job, run once.

| Step | Time |
|---|---|
| Download + gunzip from Hugging Face (12.2 GB) | ~3 min |
| BPE training, 32K vocab | 10.2 min (610 s) |
| Tokenize validation / train | 5 s / 99 s |
| Copies to the Volume, other | ~1 min |

**Final training run** (`owt-base`): ~4.0 min in-job.

| Step | Time |
|---|---|
| `torch.compile` warm-up (first steps) | ~18 s (step 50 logged at 19.1 s) |
| Steady-state training | **16.4 ms/step**, about 2.0M tokens/s, 10k steps ≈ 164 s |
| Periodic evals (19 × 20 batches) + checkpoints | ~13 s |
| **Training loop total** (compile + steps + periodic evals) | **195.7 s = 3.3 min** |
| Outside the loop: copy 5.5 GB of tokens to local disk, final full-validation pass (66.4M tokens), save | ~45 s total |

**LR sweep:** four 2,500-step runs in parallel, ~1.5 min in-job each. The training loop took
1.07–1.08 min, so the whole sweep took about 2–3 min of wall-clock time.

**Sampling:** a few seconds per batch of samples on an L4. On a Mac CPU, ~100 tokens take a
couple of seconds (there's no KV cache, so time grows with output length).

**For scale:** the handout expects 20–30 min on a B200 for this config, with "correct and
efficient" code. v0's loop is faster because of bf16 + `torch.compile` and sync-free logging,
where `.item()` only runs at log steps.

## Cost

These are failsafe-ledger estimates: reserved CPU, memory and GPU time × Modal's rates, plus 3 min
overhead per job. They're upper bounds; Modal's own billing report lags by several hours.

| Item | Est. cost |
|---|---|
| Linux test runs | $0.01 |
| OWT prep (download + BPE + tokenize, 32 cores) | $0.80 |
| First sweep (all NaN, see below) | $2.01 |
| NaN diagnosis (2 short B200 jobs) | $1.08 |
| LR sweep (4 × 2,500 steps) | $2.52 |
| Final 10k-step run | $0.98 |
| Sampling (L4) | $0.05 |
| **Total** | **$7.44** |

Rates (`modal billing rates`, 2026-12-19): B200 $7.49/h, CPU $0.0473/core/h, memory $0.008/GiB/h, L4 $0.74/h.
A B200 training job reserves 8 cores and 64 GiB, for $8.38/h all-in. Billed to the `kunleslab` workspace.

**Spend failsafe:** every Modal job records its running cost in the `test-spend` Modal Dict every
30 s. Once the total reaches `BUDGET_USD` ($50, in `modal_app.py`), running jobs commit the Volume
and exit, and new jobs refuse to start. CPU and memory limits equal the requests, so the estimate
can't undercount. Raise `BUDGET_USD` to allow more spend.

## Problems hit and fixed

1. **NaN gradients with `torch.compile` + bf16 autocast** (cost the first sweep). All four runs
   went NaN by step 50, including lr 1e-3. A diagnostic over {compile on/off} × {bf16 on/off}
   showed only compiled+bf16 failed, on the very first backward pass: forward and loss were
   fine, the value projection's gradient was fine, and the query/key projections and everything
   upstream were NaN. So the culprit was the backward pass of the `-inf`-masked softmax over
   attention scores. **Fix:** cast scores to fp32 before masking and softmax in
   `scaled_dot_product_attention`, then cast back to V's dtype. After the fix, compiled bf16
   matched fp32 within 0.03 loss at step 200. Fp32 inputs are unchanged, so the snapshot tests still pass.
2. **`encode_iterable` chunk boundaries.** Encoding a stream line by line differs from encoding the
   whole text (`"\n"`+`"\n"` vs `"\n\n"`, `"'l"`+`"l"` vs `"'ll"`). The fix buffers input and flushes
   only at a non-whitespace→whitespace boundary, where no GPT-2 pre-token can cross. This assumes
   special tokens contain no whitespace.
3. **BPE trainer scaling.** It was originally a linear `max` over all pairs per merge, with one
   chunk per process. It now uses a lazy-deletion heap (with an inverted-ordering key so ties go
   to the lexicographically greatest pair), many ~64 MB chunks consumed via `imap_unordered`, and
   counts pre-token strings before converting only the unique ones to byte tuples.
   Full TinyStories (2.2 GB) now trains in 18.5 s.
4. **Empty special-token list.** `re.split("")` splits between every character; that case is
   now guarded.
5. **Broken `__main__`** in the trainer, which never called the function; it's now a CLI.

## Known limitations

- **Context 256.** The model can't attend beyond 256 tokens (the RoPE tables stop there), and
  `generate()` conditions on the last 256 tokens only. The leaderboard evaluates at 512.
- **Naive attention.** It materializes the full (B, H, T, T) score tensor, which is fine at
  T=256 but quadratic in memory. It doesn't use FlashAttention (not allowed from scratch).
- **Generation has no KV cache.** Every new token re-runs the full window, so it's slow for
  long outputs but fine for short samples.
- **The checkpoint includes optimizer state** (543 MB). A weights-only copy would be ~180 MB.
- **The checkpoint's recorded `tokenizer_dir` is the Modal path** (`/vol/tokenizers/owt-32k`),
  so pass `--tokenizer-dir` locally.
- **Periodic validation uses 20 random batches**, which is noisy (step 9.5k's estimate was 3.941 vs 3.947 on the full set). Only the final full
  pass is a reliable number.
- **The LR sweep was short-horizon and on one config.** A different model size will need its own sweep.

## Ideas for improvement

Roughly in order of expected gain per effort for this setup:

1. **Use the compute budget.** v0 trained for 3.3 minutes, while the leaderboard allows 45. A
   bigger model (e.g. 12 layers, d_model 768, d_ff ~2048, ~85M non-embedding params) on
   1–1.5B tokens should reach ~3.3–3.6, at roughly $7–9 per 45-minute run. Use `--max-wall-minutes 45`
   and set `--max-iters` from a short throughput probe so the cosine schedule actually finishes.
2. **Context 512**, to match leaderboard evaluation and give the model more to condition on.
3. **Tie the input embedding and LM-head weights.** That saves 16.4M params here; the
   handout notes you may need a smaller embedding init std.
4. **Throughput.** At ~16% MFU, faster code means more tokens in the same budget. Possible
   levers: a fused/flash-style attention kernel (Triton, if staying "from scratch"), a batched
   `torch._foreach` AdamW, and larger batches.
5. **Optimizer and schedule.** Options include warmup-stable-decay instead of cosine, Muon for
   the matrix parameters (popular in modded-nanogpt), and retuning β2 and weight decay at the new scale.
6. **Stability tricks for higher LR.** QK-norm and z-loss on the logits; a larger stable LR
   usually means faster convergence (8e-3 was unstable here).
7. **Architecture tweaks** from the modded-nanogpt speedrun: value residuals, ReLU², and
   untied but scaled embeddings. Test on short runs first.

## Comparing future versions

To keep numbers comparable with v0:

- Use the same tokenizer (`owt-32k`) and data files. A different tokenizer changes the loss's
  units, so compare bits-per-byte instead: loss / ln 2 / 4.37 bytes per token.
- Report the **final full-validation-set loss** (`final_val_loss` in `log.jsonl`, i.e.
  `--final-eval-tokens 0`), not the noisy periodic estimates.
- Record wall-clock training time and cost next to the loss. v0 is **3.947 @ 3.3 min, $0.98**.
- Give each version its own `--run-name` so runs don't overwrite each other on the Volume.
  Note that `--resume` continues from an existing `ckpt.pt` in that run directory.
