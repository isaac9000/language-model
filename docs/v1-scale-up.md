# v1: scale-up to 12 layers × 768 (OpenWebText LM)

v1 scales the v0 model from 4 layers × 512 to a GPT-2-small-sized 12 layers × 768 and trains it
4× longer, with the learning rate retuned for the new size. Everything else is the v0 recipe:
same data, tokenizer, context length, batch, optimizer (AdamW), cosine schedule and weight decay.
Along the way the training code gained reproducibility fixes, a from-scratch Triton
FlashAttention kernel, per-layer diagnostics and a plotting tool, and a series of experiments
(run length, depth, LR) explains where the gain comes from.

| | |
|---|---|
| **Final validation loss** | **3.406** (perplexity 30.1), full OWT validation set, context 256 |
| vs v0 | 3.947 → 3.406 (−0.541) |
| Model | 134.1M params total, 85.0M non-embedding (12 layers, d_model 768, 12 heads) |
| Training | 40,000 steps × 32,768 tokens = 1.31B tokens, 31.8 min on 1× B200 |
| Final run cost | ~$5.11 (failsafe estimate, an upper bound) |
| Cost of this version | ~$20.80 including every experiment below; project total ~$28.30 |
| Date | 2026-12-21 |

![v1 vs v0](v1-scale-up/v1-vs-v0.png)

## Contents

- [What changed since v0](#what-changed-since-v0)
- [Reproducing v1](#reproducing-v1)
- [Model and training configuration](#model-and-training-configuration)
- [Experiments](#experiments)
- [Results](#results)
- [Timing and throughput](#timing-and-throughput)
- [Cost](#cost)
- [Problems hit and fixed](#problems-hit-and-fixed)
- [Known limitations](#known-limitations)
- [Ideas for v2](#ideas-for-v2)

## What changed since v0

**The model:** 12 layers, d_model 768, 12 heads (d_head 64), SwiGLU d_ff 2,048, peak LR 1.2e-3,
40k steps. No architectural changes; the same `TransformerLM`.

**Code** (all of it still from scratch, no `torch.nn.functional` attention or `torch.optim`):

| Change | Where | Why |
|---|---|---|
| Causal FlashAttention-2, forward + backward, in Triton | `cs336_basics/flash_attention.py`, used by `MultiHeadSelfAttention` on CUDA (`--no-flash` to disable) | Never materializes the (seq × seq) score matrix. 1.9× faster attention at v0's shape, 5× at context 512 |
| Per-step data RNG seeded by `(seed, step)`; separate validation RNG | `train.py`, `data.py` | Resuming no longer replays already-seen batches; eval settings can't change the training data order; periodic evals score the same batches every time |
| Resume refuses a checkpoint with a different config | `train.py` (`RESUME_SAFE_KEYS`) | Reusing a run name with new settings used to silently continue (or skip) the old run |
| `sweep` requires `--sweep-name` | `modal_app.py` | Sweep runs were named only by dataset and LR, so two sweeps collided |
| Per-layer diagnostics every 250 steps | `cs336_basics/diagnostics.py` (`--diag-interval`) | q/k RMS, max attention logit, attention entropy, residual RMS, weight and update norms, from a separate no-grad pass on a fixed batch |
| Peak GPU memory and the run config in `log.jsonl` | `train.py` | Self-describing logs |
| Log plotting | `cs336_basics/plot_logs.py` | Overlay runs' curves, or plot diagnostics per layer |
| GPU test + benchmark job | `modal_app.py::gpu_check`, `tests/test_flash_attention.py`, `cs336_basics/benchmark_attention.py` | Kernel vs naive attention, under `torch.compile`, and in the full model |
| Muon optimizer and warmup-stable-decay schedule | `optimizer.py` (`--optimizer muon`, `--schedule wsd`) | Implemented and unit-tested but **not used or evaluated in v1**; planned for v2 |

Every figure here can be regenerated from the per-run logs in [`v1-scale-up/logs/`](v1-scale-up/logs/), e.g.
`uv run python -m cs336_basics.plot_logs docs/v1-scale-up/logs/owt-12x768-40k.jsonl --diagnostics -o diag.png`.

## Reproducing v1

```sh
uv run pytest                                                         # 59 pass locally (GPU tests skip)
uv run modal run modal_app.py::gpu_check                              # FlashAttention tests + benchmark on a B200
# LR sweep at 10k steps (v1 used 1e-3, 1.5e-3, 2e-3, 3e-3)
uv run modal run --detach modal_app.py::sweep --sweep-name owt-12x768-10k --dataset owt --lrs 1e-3,1.5e-3,2e-3,3e-3 \
    --train-args "--num-layers 12 --d-model 768 --num-heads 12 --d-ff 2048 --max-iters 10000"
# Final run
uv run modal run --detach modal_app.py::train --dataset owt --run-name owt-12x768-40k \
    --train-args "--num-layers 12 --d-model 768 --num-heads 12 --d-ff 2048 --lr 1.2e-3 --max-iters 40000"
uv run modal run modal_app.py::sample --run-name owt-12x768-40k --prompt "The city council voted on Tuesday to"
```

Download and use it as in v0 (the checkpoint is 1.6 GB, including optimizer state):

```sh
uv run modal volume get data runs/owt-12x768-40k/ckpt.pt artifacts/checkpoints/owt-12x768-40k.pt
```

```python
model, config = load_model("artifacts/checkpoints/owt-12x768-40k.pt", device="cpu")  # see README
```

Data preparation is unchanged from v0 (`modal_app.py::prepare --dataset owt`).

## Model and training configuration

| Architecture | v0 | **v1** | | Optimization | v0 | **v1** |
|---|---|---|---|---|---|---|
| layers | 4 | **12** | | optimizer | AdamW | AdamW |
| d_model | 512 | **768** | | peak / final LR | 3e-3 / 3e-4 | **1.2e-3 / 1.2e-4** |
| heads (d_head) | 16 (32) | **12 (64)** | | warmup (5%) | 500 | **2,000** |
| d_ff (SwiGLU) | 1,344 | **2,048** | | steps | 10,000 | **40,000** |
| context | 256 | 256 | | tokens | 328M | **1.31B** |
| vocab | 32,000 | 32,000 | | batch | 128 × 256 | 128 × 256 |
| non-embedding params | 12.5M | **85.0M** | | betas, eps | (0.9, 0.95), 1e-8 | same |
| total params | 45.2M | **134.1M** | | weight decay | 0.1 | 0.1 |
| attention | naive | **Triton FlashAttention** | | grad clip | 1.0 | 1.0 |

Embeddings remain untied (24.6M params each for the input embedding and the LM head).
Precision, compilation and the rest of the training loop are as in v0.

## Experiments

Everything below uses the v0 recipe except for the stated changes, and reports the
final full-validation-set loss (all 66.4M tokens). Single seed per configuration; the v0
reproduction suggests run-to-run noise of about ±0.004.

### 1. Reproduce v0 with the new code

The reproducibility fixes change the training data order, and on CUDA attention now runs
through the FlashAttention kernel, so v0 was retrained with both (`owt-v0-repro`).

| | v0 | Reproduction |
|---|---|---|
| Final val loss | 3.947 | **3.943** |
| Throughput | 2.00M tok/s | **2.32M tok/s** (+16%, from FlashAttention) |
| Training loop | 3.3 min | 3.0 min |

The train and validation curves overlap v0's, so the new data order and kernel don't change the result.

### 2. Train v0 longer: 10k / 20k / 40k steps

![run length, 4x512](v1-scale-up/run-length-4x512.png)

| Steps (tokens) | Final val loss | Gain | Training |
|---|---|---|---|
| 10k (328M) | 3.943 | | 3.0 min |
| 20k (655M) | 3.839 | −0.104 | 5.5 min |
| 40k (1.31B) | 3.774 | −0.065 | 10.6 min |

Findings:

- **Diminishing returns: the 4×512 model is capacity-limited.** Each doubling of data gains
  less; a rough fit to the three points puts its ceiling near 3.65–3.7. It isn't data-limited:
  40k steps use 48% of the training set, with no repetition.
- **Weight decay compounds with run length.** Decoupled decay acts in proportion to
  lr × wd × steps, so 0.1 (tuned on 2.5k-step runs) shrinks the weights ~4× more over 40k
  steps. Final token-embedding norm: 840 (10k), 314 (20k), 227 (40k); block weight norms
  147 → 133 → 111; residual RMS falls the same way.
- **Gradient norm rises as the LR decays,** ending at 0.30 / 0.43 / 0.57. A known
  interaction of weight decay, normalization and LR decay; below the clip threshold, so not
  harmful here.
- **One gradient spike in 40k steps** (step 25,300, norm 3.85, train loss 3.93 → 4.00),
  absorbed by clipping and recovered within ~100 steps.
- **No growth in attention logits late in training.** Layer 2's max logit spikes to 110–132
  at the end of warmup in all three runs and settles to 34–41.

### 3. Depth: 8 × 512

![model size at 10k](v1-scale-up/model-size-10k.png)

| Model | LR | Final val loss | Training | Tok/s |
|---|---|---|---|---|
| 4 × 512 | 3e-3 | 3.943 | 3.0 min | 2.32M |
| 8 × 512 (24.9M non-emb.) | 2e-3 | 3.823 | 4.4 min | 1.55M |
| 8 × 512 | **3e-3** | **3.815** | 4.3 min | 1.55M |

Doubling depth gains 0.13 at the same token count, and beats training the 4-layer model
twice as long (3.839 in 5.5 min) in less time. The LR optimum is flat between 2e-3 and 3e-3.
At 3e-3, four of the eight layers show the early attention-logit spike (peaks 101–126), against
one layer in the 4-layer model: deeper models get closer to their stability limit at the same LR.

### 4. Width + depth: 12 × 768 LR sweep (10k steps)

![LR sweep, 12x768](v1-scale-up/lr-sweep-12x768.png)

| LR | Final val loss | Val at 2.5k / 5k / 7.5k | Peak max attention logit | Grad-norm spikes > 1 |
|---|---|---|---|---|
| 1e-3 | 3.645 | 4.182 / 3.897 / 3.718 | 140 | 0 |
| **1.5e-3** | **3.641** | 4.198 / 3.909 / 3.723 | 204 | 0 |
| 2e-3 | 3.654 | 4.242 / 3.942 / 3.744 | 503 | 0 |
| 3e-3 | 4.261 | 4.764 / 4.679 / 4.406 | 7,395 | 48 |

- **The best LR is lower than for the smaller models** (1–1.5e-3 vs ~3e-3), as expected:
  with Adam, the same LR changes a wider layer's outputs more, so the stable LR scales roughly
  with 1/width (the μP argument), and depth adds to it.
- **3e-3 is unstable.** Attention logits in the middle and late layers grow into the
  thousands, validation loss stalls around 4.75 for ~2,500 steps with repeated gradient spikes,
  and only partly recovers as the cosine schedule lowers the LR. This is the attention-logit
  growth instability that QK-norm targets (Wortsman et al. 2023). See
  [its diagnostics](v1-scale-up/lr3e-3-instability-diagnostics.png).
- **1e-3 and 1.5e-3 tie within noise.** 1e-3 leads for most of the run and keeps the logits
  well below the unstable range (peak 140 vs 204), so **v1 uses 1.2e-3**, leaning low because
  longer runs prefer lower LRs.

At 10k steps the 12 × 768 model (3.641 in 8.1 min) already beats the 4-layer model trained
for 40k steps (3.774 in 10.6 min).

### 5. The v1 run: 12 × 768, LR 1.2e-3, 40k steps

| Step | 1k | 2k | 5k | 10k | 15k | 20k | 25k | 30k | 35k | 39.5k | **40k (full val)** |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Val loss | 4.916 | 4.487 | 4.023 | 3.828 | 3.730 | 3.649 | 3.568 | 3.492 | 3.426 | 3.395 | **3.406** |

![v1 diagnostics](v1-scale-up/v1-diagnostics.png)

- **Stable throughout:** no gradient spikes (max norm 0.67); max attention logit peaks at 123
  around step 2k and ends at 33 or below in every layer.
- **Scale makes data more useful.** 10k → 40k steps gains 0.235 at 12 × 768 versus 0.169 at
  4 × 512; the larger model isn't near its ceiling.
- **No overfitting:** train loss 3.399 vs validation 3.406, on 48% of the training set.
- **The weight-decay effect is still there:** token-embedding norm ends at 422 (2,177 at 10k
  steps), residual RMS is much lower than in the 10k run, and the gradient norm rises
  0.31 → 0.50 as the LR decays.

## Results

| Version / run | Model | Tokens | Final val loss | Training | Cost |
|---|---|---|---|---|---|
| v0 | 4 × 512 | 328M | 3.947 | 3.3 min | $0.98 |
| v0 recipe, 40k steps | 4 × 512 | 1.31B | 3.774 | 10.6 min | $2.00 |
| 12 × 768, 10k steps | 12 × 768 | 328M | 3.641 | 8.1 min | $1.72 |
| **v1** | **12 × 768** | **1.31B** | **3.406** | **31.8 min** | **$5.11** |

In bits per byte (loss / ln 2 / 4.37 bytes per token): v0 1.303, v1 1.124.

**Sample** (temperature 0.8, top-p 0.95, seed 0, prompt in bold; first of three):

> **The city council voted on Tuesday to** approve the $10 million contract.
> "The City and the City are committed to bringing a full human services foundation to the city and working with the local community to bring the best into the city," councilman Frank O'Connor said.
> The $10 million contract covers a total of $24 million in new aid and services, including the $15.8 million the city will provide to the city.

Compared with v0's sample, the text stays on one topic with a consistent cast (a contract, a
councilman, the city) and plausible news structure, though the numbers still don't add up and
phrases repeat ("the city ... to the city"). The other two samples (a unanimous motion, a fine
for a construction project) read similarly; all three are in [`v1-scale-up/samples.txt`](v1-scale-up/samples.txt).

**Leaderboard context:** the CS336 Spring 2026 leaderboard (45 min on 1× B200, evaluated at
context 512) has a top 5 of 3.04–3.20. v1 used 31.8 of those 45 minutes, at context 256, so
it's still not a like-for-like comparison.

## Timing and throughput

| | 4 × 512 (repro) | 8 × 512 | 12 × 768 |
|---|---|---|---|
| Throughput | 2.32M tok/s | 1.55M tok/s | 0.77M tok/s |
| Step time | 14.1 ms | 21.1 ms | 42.4 ms |
| Approx. model FLOP/s (6 × matmul params + attention) | ~420 TFLOP/s | ~400 TFLOP/s | ~520 TFLOP/s |
| Approx. MFU (of ~2.25 PFLOP/s dense bf16) | ~19% | ~18% | ~23% |
| Peak GPU memory | 15.8 GB | 18.5 GB | 26.0 GB |

**The v1 run:** the first 50 steps (compilation plus FlashAttention autotuning) take 50 s;
steady state is 42.4 ms/step; the training loop totals 31.8 min. Outside the loop (copying 5.5 GB
of tokens to local disk, the full validation pass, the final checkpoint) adds about 2 min.

**FlashAttention benchmark** (B200, bf16, one layer's forward + backward):

| Shape (batch, heads, seq, d_head) | Naive (compiled) | Ours | PyTorch fused (reference only) |
|---|---|---|---|
| (128, 16, 256, 32), v0 | 0.963 ms | 0.518 ms | 0.283 ms |
| (64, 16, 512, 32) | 3.289 ms | 0.648 ms | 0.333 ms |
| (64, 12, 512, 64), v1 heads at context 512 | 3.007 ms | 0.793 ms | 0.303 ms |

The kernel is 2–2.6× slower than PyTorch's fused attention, so there's room left in it.

## Cost

Failsafe-ledger estimates (reserved resources × Modal rates + 3 min overhead per job), so upper
bounds. Modal's own billing report lags by hours.

| Item | Est. cost |
|---|---|
| GPU checks: FlashAttention tests + benchmark (3 runs, two of which found bugs) | $2.23 |
| v0 reproduction (4 × 512, 10k) | $0.94 |
| v0 recipe at 20k and 40k steps | $3.29 |
| 8 × 512 at 10k, LR 2e-3 and 3e-3 | $2.30 |
| 12 × 768 LR sweep at 10k (4 LRs) | $6.90 |
| **v1 final run (12 × 768, 40k)** | **$5.11** |
| Sampling (L4) | ~$0.05 |
| **Total for v1** | **~$20.80** |

Project total including v0: ~$28.30 of the $50 failsafe (which is a safety stop, not a budget).

## Problems hit and fixed

1. **`torch.compile` passed the softmax scale to the Triton kernels as fp64,** turning the
   scores fp64 and failing compilation ("loop-carried variable m ... fp32 ... re-assigned to
   fp64"). Eager Triton treats Python floats as fp32, so only the compiled path failed. Fixed by
   making the scale a `tl.constexpr` (it depends only on the head dim, which already specializes
   the kernel).
2. **The compile test demanded bitwise-equal gradients.** Inductor sums backward's
   rowsum(dO ∘ O) in a different order than eager, changing ~1e-7 rounding noise in gradients
   that are exactly zero in exact arithmetic (query 0, which only sees key 0). The test now uses
   tight tolerances.
3. **Operator precedence, twice, caught before running:** `D & (D - 1) == 0` (the head-dim
   check, which would have rejected every head dim) and `a.keys() | b.keys() - SAFE` (the resume
   check, which would have compared safe keys).
4. **NumPy `SeedSequence` pads entropy with zeros,** so seeds `(0, 1)` and `(0, 1, 0)` give the
   same stream. Training uses `(seed, 0, step)` and validation `(seed, 1)`, which can't collide.
5. **Plot colors shifted between panels** when one run lacked a metric (v0 has no memory log);
   each run now has a fixed color.

## Known limitations

- **Context 256.** The leaderboard evaluates at 512, and RoPE tables stop at the context length.
- **Weight decay isn't retuned for long runs.** 0.1 was tuned on 2.5k-step runs; at 40k steps
  it shrinks the embeddings and residual stream far more (experiment 2). Possibly costing loss.
- **The LR was tuned at 10k steps** and set to 1.2e-3 for 40k steps by judgment, not by a
  sweep at 40k.
- **Stability margin is about 2×:** 12 × 768 diverges at 3e-3, and at 2e-3 one layer's
  logits already reach 503. Higher LRs or bigger models will need QK-norm or similar.
- **One seed per configuration;** differences under ~0.01 are within noise.
- **About 23% MFU.** The FlashAttention kernel is 2–2.6× off PyTorch's fused kernel, AdamW
  loops over parameters, and only 26 of 180 GB of GPU memory is used.
- **Embeddings are still untied** (49M of the 134M parameters).
- **The checkpoint is 1.6 GB** (with optimizer state) and records the Modal `tokenizer_dir`;
  pass `--tokenizer-dir` locally. Generation still has no KV cache.
- **Muon and WSD are in the code but unevaluated.** `--optimizer muon` and `--schedule wsd`
  pass unit tests (including exact resume) but haven't been used in a training run.
- W&B logging (`--wandb-project`) starts a new W&B run on resume instead of continuing it;
  `log.jsonl` plus `plot_logs` is the supported path.

## Ideas for v2

Roughly in order of expected gain per effort:

1. **Muon + WSD on 12 × 768** (already implemented). Compare at 10k steps against 3.641
   (2×2 with AdamW/cosine to separate the two), then confirm at 40k against 3.406.
2. **Weight decay scaled to run length,** keeping lr × wd × steps about constant
   (e.g. wd ≈ 0.025 at 40k steps).
3. **QK-norm** to widen the stability margin seen in experiment 4, which would let the LR or
   model grow.
4. **Use the full 45-minute budget:** about 63k steps / 2.1B tokens at the current throughput,
   still under one epoch.
5. **Context 512,** to match leaderboard evaluation; the kernel makes it much cheaper than with
   naive attention (5× faster at 512).
6. **Throughput:** larger batches (memory headroom is ~7×), a faster attention kernel,
   `_foreach` optimizer updates.
7. **Tie the embeddings,** saving 24.6M parameters.
