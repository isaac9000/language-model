# v2: Muon + warmup-stable-decay (OpenWebText LM)

v2 keeps v1's model (12 layers × 768) and token budget (40k steps, 1.31B tokens) and changes only
the optimizer and the learning-rate schedule: Muon for the transformer blocks' weight matrices, and
a warmup-stable-decay (WSD) schedule with a long cooldown to zero. Both were implemented in v1 and
unevaluated; v2 evaluates them at 10k steps (LR sweep, a 2 × 2 of optimizer × schedule, a schedule
follow-up and a control), makes Muon's optimizer step fast enough to be worth using, and confirms
the result at 40k steps.

| | |
|---|---|
| **Final validation loss** | **3.346** (perplexity 28.4), full OWT validation set, context 256 |
| vs v1 | 3.406 → 3.346 (−0.060) |
| Model | Same as v1: 134.1M params total, 85.0M non-embedding (12 layers, d_model 768, 12 heads) |
| Training | 40,000 steps × 32,768 tokens = 1.31B tokens, 33.7 min on 1× B200 |
| Final run cost | ~$5.36 (failsafe estimate, an upper bound) |
| Cost of this version | ~$27.40 including every experiment below (failsafe estimate) |
| Date | 2026-12-22 |

![v2 vs v1](v2-muon-wsd/v2-vs-v1.png)

## Contents

- [What changed since v1](#what-changed-since-v1)
- [Reproducing v2](#reproducing-v2)
- [Model and training configuration](#model-and-training-configuration)
- [Experiments](#experiments)
- [Results](#results)
- [Timing and throughput](#timing-and-throughput)
- [Cost](#cost)
- [Problems hit and fixed](#problems-hit-and-fixed)
- [Known limitations](#known-limitations)
- [Ideas for v3](#ideas-for-v3)

## What changed since v1

**The recipe:** Muon (LR 1.5e-3) instead of AdamW for the blocks' weight matrices, and WSD
(constant LR, then a 1 − sqrt cooldown over the last 40% of steps, down to LR 0) instead of cosine
to LR/10. Model, data, tokenizer, batch, context, weight decay and step count are v1's.

**Code:**

| Change | Where | Why |
|---|---|---|
| Muon's step batches same-shaped matrices through Newton–Schulz, with `_foreach` momentum and weight-decay updates | `optimizer.py` (`Muon.step`) | One Newton–Schulz call per matrix (84 of them) made the step launch-bound: 38% slower than AdamW. Now 3 batched calls (one per shape), ~5% slower. Same math; optimizer state unchanged, so old checkpoints load |
| Equivalence test: batched step vs the per-matrix algorithm | `tests/test_muon_wsd.py` | Weights match to 1e-6 over 3 steps, mixed shapes, Nesterov on and off |
| `BUDGET_USD` raised from $50 to $75 | `modal_app.py` | The failsafe is a tripwire, not a budget; v2's runs would have crossed $50 |
| `spend` reads Modal's billing hourly | `modal_app.py::spend` | The daily report omits the current UTC day (see [problems](#problems-hit-and-fixed)) |

Every figure can be regenerated from the per-run logs in [`v2-muon-wsd/logs/`](v2-muon-wsd/logs/), e.g.
`uv run python -m cs336_basics.plot_logs docs/v2-muon-wsd/logs/owt-12x768-40k-muon-wsd.jsonl --diagnostics -o diag.png`.

## Reproducing v2

```sh
uv run pytest                                                         # 61 pass locally (GPU tests skip)
uv run modal run --detach modal_app.py::train --dataset owt --run-name owt-12x768-40k-muon-wsd \
    --train-args "--num-layers 12 --d-model 768 --num-heads 12 --d-ff 2048 --optimizer muon \
                  --schedule wsd --decay-frac 0.4 --min-lr 0 --lr 1.5e-3 --max-iters 40000"
uv run modal run modal_app.py::sample --run-name owt-12x768-40k-muon-wsd --prompt "The city council voted on Tuesday to" \
    --max-new-tokens 100
uv run modal volume get data runs/owt-12x768-40k-muon-wsd/ckpt.pt artifacts/checkpoints/owt-12x768-40k-muon-wsd.pt
```

The 10k-step experiments use the same `--train-args` with `--max-iters 10000` and the optimizer,
schedule and LR in each table below; each run's full config is the first line of its log.

## Model and training configuration

| | v1 | **v2** |
|---|---|---|
| Model | 12 × 768, 12 heads, d_ff 2,048, context 256 | same |
| Block weight matrices (q, k, v, o, w1, w2, w3; 84 total) | AdamW | **Muon**: Nesterov momentum 0.95, 5 Newton–Schulz steps, update scaled to RMS ~0.2 (0.2 · sqrt(max dim)) |
| Embedding, LM head, RMSNorm gains | AdamW | AdamW (same LR as Muon) |
| AdamW betas, eps | (0.9, 0.95), 1e-8 | same |
| Peak LR | 1.2e-3 | **1.5e-3** |
| Schedule | warmup 2,000, cosine to 1.2e-4 | **warmup 2,000, constant to step 24,000, 1 − sqrt cooldown to 0 over 16,000 steps** |
| Weight decay | 0.1 (decoupled, matrices only) | same, for Muon and AdamW matrices |
| Grad clip | 1.0 | 1.0 |
| Steps × batch | 40,000 × 128 × 256 = 1.31B tokens | same |
| Peak GPU memory | 26.0 GB | 25.7 GB |

## Experiments

All at 12 × 768 with v1's settings except as stated, reporting the final full-validation-set loss
(66.4M tokens). Single seed per configuration; run-to-run noise is about ±0.004 (v1).

### 1. Muon LR sweep (cosine, 10k steps)

![Muon LR sweep](v2-muon-wsd/muon-lr-sweep-10k.png)

| Optimizer, LR | Final val loss | Val at 2.5k / 5k / 7.5k | Peak max attention logit | Grad-norm spikes > 1 |
|---|---|---|---|---|
| AdamW 1.5e-3 (v1 sweep, best) | 3.641 | 4.198 / 3.909 / 3.723 | 204 | 0 |
| Muon 1.5e-3 | 3.597 | 4.123 / 3.860 / 3.680 | 53 | 0 |
| **Muon 3e-3** | **3.589** | 4.144 / 3.886 / 3.692 | 139 | 0 |
| Muon 6e-3 | 3.919 | 4.648 / 4.416 / 4.099 | 3,291 | 0 |

- **Muon beats AdamW by 0.044–0.052 at the same step count,** ahead from the first eval onward.
- **Its LR optimum is flat from 1.5e-3 to 3e-3,** the same range as AdamW's, as the update scaling
  intends (Muon's updates are sized like AdamW's, so the two can share an LR).
- **6e-3 shows AdamW's 3e-3 instability:** attention logits grow into the thousands. Unlike AdamW,
  there are no gradient spikes: Muon's orthogonalized updates bound each step but not the logit drift.
- **Muon keeps attention logits much smaller:** peak 53 at 1.5e-3 vs 204 for AdamW.
- **But it was 38% slower per step** (~465K vs 755K tok/s), which [the speedup](#timing-and-throughput)
  fixed before any further run. These runs used the old step; the math is the same (tested), so their
  losses are comparable but their times are not.

### 2. Optimizer × schedule (10k steps)

WSD here is the default: constant LR, then a 1 − sqrt cooldown over the last 20% of steps to LR/10,
the same final LR as cosine.

| | Cosine | WSD (20% to LR/10) | WSD − cosine |
|---|---|---|---|
| AdamW 1.5e-3 | 3.641 | 3.638 | −0.003 |
| Muon 1.5e-3 | 3.597 | 3.602 | +0.005 |
| Muon 3e-3 | 3.589 | 3.610 | +0.021 |

- **Muon's gain holds under both schedules** (−0.04 to −0.05).
- **This WSD doesn't help.** Loss stays high through the constant phase (Muon 3e-3: 3.915 at 8k
  vs cosine's 3.657), then drops fast in the 2k-step cooldown and ends level with cosine or behind.
- **The higher LR loses more under WSD:** holding 3e-3 for 75% of the run leaves more to recover
  than a 2k-step cooldown can.

### 3. A longer cooldown, and a control (Muon 1.5e-3, 10k steps)

![Schedules at 10k](v2-muon-wsd/schedules-10k.png)

| Schedule | Final val loss | Val at 8k / 9k / 9.5k |
|---|---|---|
| Cosine to LR/10 | 3.597 | 3.651 / 3.610 / 3.594 |
| Cosine to 0 (control) | 3.601 | 3.629 / 3.596 / 3.590 |
| WSD, 20% cooldown to LR/10 | 3.602 | 3.847 / 3.676 / 3.625 |
| **WSD, 40% cooldown to 0** | **3.582** | 3.668 / 3.606 / 3.582 |

- **WSD with a 40% cooldown to 0 is the best 10k result,** 0.015 below cosine.
- **Decaying to 0 alone does nothing:** cosine to 0 ties cosine to LR/10. So the gain comes from the
  WSD shape (a long stretch at peak LR, then a long cooldown), most likely from the longer cooldown,
  since the 20% one lost to cosine. WSD with a 40% cooldown to LR/10 wasn't run, so decaying to 0
  could still matter in combination with WSD.

### 4. The 40k runs

| Step | 10k | 20k | 24k | 30k | 35k | 39.5k | **40k (full val)** |
|---|---|---|---|---|---|---|---|
| v1: AdamW + cosine, 1.2e-3 | 3.828 | 3.649 | 3.584 | 3.492 | 3.426 | 3.395 | **3.406** |
| Muon + cosine, 2e-3 | 3.829 | 3.666 | 3.600 | 3.496 | 3.417 | 3.379 | **3.390** |
| **v2: Muon + WSD (40% to 0), 1.5e-3** | 3.828 | 3.736 | 3.714 | 3.517 | 3.412 | 3.337 | **3.346** |

![v2 diagnostics](v2-muon-wsd/v2-diagnostics.png)

- **Muon + cosine at 2e-3 gains only 0.016 over v1**, against 0.05 at 10k steps. It trails v1 from
  10k to 30k and pulls ahead only as the LR decays. 2e-3 (chosen between the tied 1.5e-3 and 3e-3,
  as v1 chose 1.2e-3) looks too high for 40k steps, and weight decay compounds with it: decoupled
  decay acts in proportion to lr × wd × steps, and the token-embedding norm ends at 256 vs v1's 422.
- **v2 gains 0.060.** The WSD shape repeats at 4× the length: loss sits well above both cosine runs
  through the constant phase (3.736 vs 3.649 at 20k), then falls through the 16k-step cooldown,
  crossing them near 35k. **The schedule's gain grew with run length,** from 0.015 at 10k to 0.044
  over Muon + cosine at 40k, though the two 40k runs also differ in LR (1.5e-3 vs 2e-3), so 40k alone
  doesn't separate LR from schedule; the flat LR optimum at 10k suggests most of it is the schedule.
- **Stable throughout:** no gradient spikes (max norm 0.57), max attention logit peaks at 64 and ends
  at 26 or below in every layer (v1: 123 and 33).
- **No overfitting:** final train loss 3.36 vs validation 3.346, on 48% of the training set.
- **The gradient norm still rises as the LR decays,** 0.25 → 0.45, though less than v1's (→ 0.54).

## Results

| Version / run | Optimizer, schedule | Tokens | Final val loss | Training | Cost |
|---|---|---|---|---|---|
| v1 | AdamW, cosine | 1.31B | 3.406 | 31.8 min | $5.11 |
| Muon + cosine | Muon 2e-3, cosine | 1.31B | 3.390 | 33.4 min | $5.40 |
| **v2** | **Muon 1.5e-3, WSD 40% to 0** | **1.31B** | **3.346** | **33.7 min** | **$5.36** |

In bits per byte (loss / ln 2 / 4.37 bytes per token): v1 1.124, v2 1.105.

**Sample** (temperature 0.8, top-p 0.95, seed 0, prompt in bold; first of three):

> **The city council voted on Tuesday to** approve the project, which would be paid for by the state and federal governments.
> It would have been the first time that the federal government had a budget that was as heavily subsidized as the state was.
> "We have a budget that is very conservative, that's in line with the state budget," said Robert Henderson, an organizer with the Guilford Society. "This is a very conservative budget. It's not a budget for the state."

Much like v1's samples: one topic, a named speaker, plausible news structure, and logic that doesn't
hold together ("a budget for the state" / "not a budget for the state"). The other two (a motion
voted by "19 men and one woman, two women and two men", a debt increase whose numbers don't add up
and a repeated phrase) read similarly; a 0.06 loss gain isn't visible in three samples. All three are
in [`v2-muon-wsd/samples.txt`](v2-muon-wsd/samples.txt).

**Leaderboard context:** the CS336 Spring 2026 leaderboard (45 min on 1× B200, evaluated at
context 512) has a top 5 of 3.04–3.20. v2 used 33.7 of those 45 minutes, at context 256.

## Timing and throughput

| | AdamW (v1) | Muon, per-matrix step | **Muon, batched step (v2)** |
|---|---|---|---|
| Throughput, 10k runs | 735–755K tok/s | 461–471K tok/s | 703–735K tok/s |
| Step time | ~43 ms | ~70 ms | ~45 ms |
| 40k run (average incl. evals) | 742K tok/s, 31.8 min | | 691K tok/s, 33.7 min |
| Peak GPU memory | 26.0 GB | 25.7 GB | 25.7 GB |

The per-matrix step ran Newton–Schulz once for each of the 84 block matrices: 5 iterations of three
small bf16 matmuls plus elementwise ops each, issued one kernel at a time from Python. At this model
size those launches, not the FLOPs, evidently set the step time: batching them recovered most of the gap. Stacking matrices of the same shape (48 at
768 × 768, 24 at 2,048 × 768, 12 at 768 × 2,048) turns them into 3 batched Newton–Schulz calls, and
`torch._foreach_*` does the momentum, weight-decay and update steps for each group at once. A ~5%
gap to AdamW remains (not profiled).

## Cost

Failsafe-ledger estimates (reserved resources × Modal rates + 3 min overhead per job), so upper
bounds: for the jobs up to the Muon LR sweep, Modal billed $28.05 against the ledger's $35.69
(the ledger runs about 27% high).

| Item | Est. cost |
|---|---|
| Muon LR sweep at 10k, 3 LRs (per-matrix step) | $7.42 |
| AdamW + WSD, Muon + WSD × 2 LRs at 10k | $5.48 |
| WSD 40%-to-0 follow-up and cosine-to-0 control at 10k | $3.71 |
| Muon + cosine at 40k | $5.40 |
| **v2 final run (Muon + WSD, 40k)** | **$5.36** |
| Sampling (L4) | ~$0.05 |
| **Total for v2** | **~$27.40** |

Project total: ~$55.70 on the ledger; Modal billed $40.09 through the hour before v2's final run
finished, so the real total is roughly $44.

## Problems hit and fixed

1. **Muon was launch-bound.** 38% slower per step than AdamW, which erased its per-step gain on
   wall-clock time. Fixed by batching same-shaped matrices (above), checked against the per-matrix
   algorithm by a new unit test.
2. **The `spend` report undercounted real billing by about 3×.** It requested a daily Modal billing
   report, which only includes complete UTC days, so the current UTC day (most of v1's runs and all
   of v2's at the time) was missing: it showed $8.88 when the hourly report showed $28.05. Now hourly.
   The billing report also covers the whole Modal workspace; `spend` filters to this app's name.
3. **The failsafe would have stopped v2's 40k runs** at $50. Raised to $75 before launching them.

## Known limitations

- **The 40k comparison changes LR and schedule together** (Muon + cosine at 2e-3 vs Muon + WSD at
  1.5e-3). The 10k experiments separate them; 40k alone doesn't.
- **Muon's LR wasn't swept at 40k;** 1.5e-3 is the 10k optimum's lower end.
- **WSD with a 40% cooldown to LR/10 is untested,** so the cooldown length and the final LR aren't
  fully separated within WSD.
- **Weight decay still isn't scaled to run length.** The embedding norm (286) is lower than v1's (422).
- **The Muon LR sweep used the per-matrix step;** its losses compare, its times don't.
- **One seed per configuration;** differences under ~0.01 are within noise.
- **Context 256,** while the leaderboard evaluates at 512.
- **Muon applies to the full d_model × d_model q, k, v projections** rather than per head, and its
  AdamW groups share Muon's LR; neither was tuned.

## Ideas for v3

Roughly in order of expected gain per effort:

1. **Use the full 45-minute budget:** about 55k steps / 1.8B tokens at v2's throughput. WSD makes
   this cheap to study: one long constant-LR run can be branched into cooldowns of several lengths.
2. **Weight decay scaled to run length,** now for both Muon and the AdamW groups.
3. **Cooldown length and LR at 40k:** 50% cooldown, LR 1e-3 to 2e-3.
4. **Context 512,** to match leaderboard evaluation.
5. **QK-norm,** less urgent now that Muon keeps logits low, but 6e-3 still diverged.
6. **Throughput:** faster attention kernel, larger batches, compiling the optimizer step.
7. **Tie the embeddings,** saving 24.6M parameters.
