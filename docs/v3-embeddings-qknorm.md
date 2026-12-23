# v3: embedding learning rate + QK-norm (OpenWebText LM)

v3 keeps v2's model (12 layers × 768, context 256), data, tokenizer and token budget (40k steps,
1.31B tokens), and changes how two parts of it are trained: the token embedding gets its own,
much larger learning rate and no weight decay, and queries and keys are RMS-normalized per head
(QK-norm), which makes a 2× higher peak learning rate pay off. Both changes came from reading v2's
diagnostics rather than from a list of tricks. Five candidate changes were screened at 10k steps;
two survived, and together they gained 0.060 at 10k. **At 40k the gain is only 0.008:** most of the
10k gain came from doubling the learning rate, which costs more over a long constant-LR phase than
it does in a short one. What does hold at 40k is the change the embedding fix makes to the model:
layer 0's attention, uniform in v1 and v2, becomes selective.

| | |
|---|---|
| **Final validation loss** | **3.338** (perplexity 28.2), full OWT validation set, context 256 |
| vs v2 | 3.346 → 3.338 (−0.008, about 2× run-to-run noise) |
| Model | Same as v2 plus QK-norm gains (+1.5K parameters): 134.1M total, 85.0M non-embedding |
| Training | 40,000 steps × 32,768 tokens = 1.31B tokens, 34.9 min on 1× B200 (interrupted at step 12,400 and resumed from 12,000; includes the extra startup) |
| Final run cost | ~$6.01 (failsafe estimate, an upper bound; both segments) |
| Cost of this version | ~$28.73 including every experiment below (failsafe estimate) |
| Date | 2026-12-22 to 12-23 |

![v3 vs v2](v3-embeddings-qknorm/v3-vs-v2.png)

## Contents

- [What changed since v2](#what-changed-since-v2)
- [Why: what v2's diagnostics showed](#why-what-v2s-diagnostics-showed)
- [Reproducing v3](#reproducing-v3)
- [Experiments](#experiments)
- [Results](#results)
- [Timing and throughput](#timing-and-throughput)
- [Cost](#cost)
- [Problems hit](#problems-hit)
- [Known limitations](#known-limitations)
- [Ideas for v4](#ideas-for-v4)

## What changed since v2

**The recipe:** v2's (Muon, warmup-stable-decay with a 40% cooldown to 0) plus:

| | v2 | **v3** |
|---|---|---|
| Peak LR | 1.5e-3 | **3e-3** |
| Token embedding LR | = peak LR (1.5e-3) | **15 × peak LR (4.5e-2)** |
| Token embedding weight decay | 0.1 | **0** |
| Queries and keys | as projected | **RMSNorm per head over d_k (learned gain), before RoPE** |

Everything else (model size, context, batch, schedule shape, weight decay on all other matrices,
Muon settings, data order) is v2's.

**Code:** every change is a flag that defaults off, so v2 reproduces exactly (the snapshot tests
cover the default model).

| Change | Where | Flag |
|---|---|---|
| QK-norm | `transformer.py` (`MultiHeadSelfAttention.qk`) | `--qk-norm` |
| Separate token-embedding LR and weight decay (own optimizer group with an LR multiplier) | `train.py` | `--embed-lr-mult`, `--no-embed-wd` |
| Gated attention, value residual, logit soft-cap (tested, not adopted) | `transformer.py` | `--attn-gate`, `--value-residual`, `--logit-softcap` |
| Diagnostics follow the new options; mean gate value per layer | `diagnostics.py` | |
| `--keys` plots chosen metrics across runs | `plot_logs.py` | |
| Tests for each option (causality, exact equivalences, checkpoint reloading, diagnostics vs the real forward pass) | `tests/test_arch_flags.py` | |
| `BUDGET_USD` raised from $75 to $100 | `modal_app.py` | |

The token embedding now always has its own optimizer parameter group (same LR and weight decay as
before unless the flags say otherwise), so runs started before this change can't be resumed with
the new code. Checkpoints from before still load for sampling.

Every figure can be regenerated from the per-run logs in [`v3-embeddings-qknorm/logs/`](v3-embeddings-qknorm/logs/)
with `cs336_basics.plot_logs` (`--keys` for the metric-specific figures).

## Why: what v2's diagnostics showed

Two things in v2's per-layer diagnostics looked wrong:

1. **The token embeddings mostly just decayed for the first half of training.** They start at
   std 1 (norm ~4,900) and were trained by AdamW at Muon's LR (1.5e-3) with weight decay 0.1. A
   per-element step of ~1.5e-3 is tiny next to an entry of size ~1, so the gradient barely moves
   them, while decoupled weight decay shrinks them by lr × wd per step. v2's logged embedding norm
   tracks the weight-decay-only prediction ∏(1 − lr·wd) almost exactly through step 10k:

   | v2 step | 2k | 5k | 10k | 20k | 40k |
   |---|---|---|---|---|---|
   | Embedding norm | 4,222 | 2,731 | 1,352 | 483 | 286 |
   | Weight decay alone | 4,185 | 2,669 | 1,261 | 281 | 70 |

   The LR the embeddings shared with Muon was never tuned for them (v2's known limitations).
2. **Layer 0's attention was uniform.** Its mean attention entropy was 4.47 nats; uniform
   attention over a causal 256-token window has entropy (1/256) Σᵢ ln i = 4.56. Its q/k RMS fell to
   ~0.25 and its max logit stayed near 7: layer 0 averaged over all previous tokens, in v1 too (4.56).
   A plausible link to 1: if the inputs are still mostly random vectors, there's nothing to attend
   to selectively.

So the screen tested the embedding LR directly, plus four architecture changes from the literature,
picked because they're a few lines each, keep parameter count and tokens fixed, and connect to
something in the diagnostics: gated attention (Qiu et al. 2025) lets a head switch off instead of
spreading its weight uniformly; QK-norm (Dehghani et al. 2023; Wortsman et al. 2023) bounds the
attention logits that blew up at high LR in v1 and v2; value residual learning (Zhou et al. 2024)
targets attention concentration in deep layers; logit soft-capping (Gemma 2) bounds the output logits.

## Reproducing v3

```sh
uv run pytest                                                         # 79 pass locally (GPU tests skip)
uv run modal run --detach modal_app.py::train --dataset owt --run-name owt-12x768-40k-v3 \
    --train-args "--num-layers 12 --d-model 768 --num-heads 12 --d-ff 2048 --optimizer muon \
                  --schedule wsd --decay-frac 0.4 --min-lr 0 --lr 3e-3 --max-iters 40000 \
                  --embed-lr-mult 15 --no-embed-wd --qk-norm"
uv run modal run modal_app.py::sample --run-name owt-12x768-40k-v3 --prompt "The city council voted on Tuesday to" \
    --max-new-tokens 100
uv run modal volume get data runs/owt-12x768-40k-v3/ckpt.pt artifacts/checkpoints/owt-12x768-40k-v3.pt
```

The 10k-step experiments use v2's recipe with `--max-iters 10000` and the flags in each table below;
each run's full config is the first line of its log.

## Experiments

All at 12 × 768 with v2's recipe (Muon, LR 1.5e-3, WSD 40% cooldown to 0) except as stated,
reporting the final full-validation-set loss (66.4M tokens). The baseline is v2's 10k run of the
same recipe: **3.582**. One seed per configuration; run-to-run noise is about ±0.004 (v1).

### 1. The screen: one change at a time (10k steps)

| Change | Final val loss | vs v2 | Diagnostics at 10k |
|---|---|---|---|
| v2 recipe (baseline) | 3.582 | | layer 0 entropy 4.45, embedding norm 1,739, peak logit 52 |
| **Embedding LR × 30, no embedding weight decay** | **3.548** | **−0.034** | layer 0 entropy **3.79**, embedding norm 16,271 |
| **QK-norm** | **3.565** | **−0.017** | peak logit 18 |
| Gated attention (one sigmoid gate per head) | 3.574 | −0.008 | mean gates 0.06–0.13 in layers 1–5, ~0.5 in layer 0 |
| Logit soft-cap 30 | 3.579 | −0.003 | 10% lower throughput (fp32 tanh over the logits) |
| Value residual (v ← (v + v₁)/2 after layer 1) | 3.5825 | 0.000 | |

- **The embedding fix is the largest single gain since Muon,** and it changes the mechanism the
  diagnostics pointed at: layer 0's attention stops being uniform.
- **QK-norm helps even though v2 was stable,** and caps attention logits near 18 (v2: 52).
- **Gating finds its own sparsity, but not where expected.** It mostly switches off attention in
  layers 1–5 (mean gate 0.06–0.13); layer 0's gate stays near its initial ~0.5. Its loss gain is
  about 2× the noise, so it's weak evidence. ([Diagnostics](v3-embeddings-qknorm/gate-diagnostics-10k.png).)
- **Soft-capping and value residual do nothing measurable here.** Both appear in the
  modded-nanogpt speedrun alongside many other changes; on their own, at this scale, they don't
  transfer.

### 2. Embedding LR sweep (10k steps, no embedding weight decay)

![Embedding LR sweep](v3-embeddings-qknorm/embedding-lr-10k.png)

| Embedding LR | Final val loss | Embedding norm at 10k | Layer 0 attention entropy | Layer 0 q RMS |
|---|---|---|---|---|
| = LR, wd 0.1 (v2) | 3.582 | 1,739 | 4.45 | 0.25 |
| 10 × LR | 3.563 | 7,491 | 4.03 | 0.74 |
| **30 × LR** | **3.548** | 16,271 | 3.79 | 0.94 |
| 100 × LR | 3.550 | 45,422 | 3.52 | 1.05 |

- **The optimum is flat from 30× to 100×** (embedding LR 4.5e-2 to 1.5e-1): with a std-1 init,
  the embedding wants an LR one to two orders of magnitude above the blocks'.
- **Layer 0's attention gets steadily more selective with the embedding LR,** even past the loss
  optimum. The embedding norm grows instead of decaying; scale doesn't matter to the blocks (every
  sub-layer reads the residual stream through RMSNorm), but it does set how much of the residual
  stream the embedding occupies relative to the blocks' outputs.

### 3. QK-norm and the learning rate (10k steps)

![QK-norm and LR](v3-embeddings-qknorm/qknorm-lr-10k.png)

| | LR 1.5e-3 | LR 3e-3 | 3e-3 − 1.5e-3 |
|---|---|---|---|
| Without QK-norm | 3.582 (v2) | 3.570 | −0.012 |
| With QK-norm | 3.565 | **3.550** | −0.015 |
| QK-norm effect | −0.017 | −0.020 | |

- **The two effects are roughly independent:** QK-norm is worth ~0.02 at either LR, and doubling
  the LR is worth ~0.01 with or without it. QK-norm doesn't "unlock" the higher LR so much as add to it.
- **What QK-norm does change is the logits.** Without it, 3e-3 drives layer 7's max attention logit
  to 129 early in training (v2: 52); with it, every layer stays under ~20 throughout.
- **Without QK-norm at 3e-3, layer 0 shuts its queries off entirely:** q RMS 0.02, attention
  entropy 4.56, exactly uniform.
- **The higher-LR runs trail during the constant phase and win in the cooldown** (QK-norm 3e-3:
  3.925 at 6k vs 3.883 at 1.5e-3, then 3.550 vs 3.565 at the end), the same pattern WSD showed in v2.

### 4. Combining the two winners (10k steps)

The embedding LR multiplier is relative to the peak LR, so at LR 3e-3 the combined run uses 15×,
keeping the embedding's actual LR at 4.5e-2, the value that won at 1.5e-3.

| | Final val loss | vs v2 |
|---|---|---|
| Embedding fix (LR 1.5e-3, embedding ×30) | 3.548 | −0.034 |
| QK-norm, LR 3e-3 | 3.550 | −0.032 |
| **Both: QK-norm, LR 3e-3, embedding ×15, no embedding wd** | **3.522** | **−0.060** |
| Sum of the separate gains | | −0.066 |

**The gains nearly add up** (−0.060 vs −0.066), which makes sense: one acts on the embedding, the
other on attention. Layer 0's entropy in the combined run is 3.85 and its logits stay under 20.

### 5. The 40k run

The combined recipe at 40k steps, against v2 (periodic validation estimates, then the full
validation set):

| Step | 2k | 10k | 12k | 20k | 24k | 30k | 35k | 39.5k | **40k (full val)** |
|---|---|---|---|---|---|---|---|---|---|
| v2 | 4.394 | 3.828 | 3.799 | 3.736 | 3.714 | 3.517 | 3.412 | 3.337 | **3.346** |
| **v3** | 4.311 | 3.814 | 3.795 | 3.747 | 3.732 | 3.539 | 3.427 | 3.331 | **3.338** |
| v3 − v2 | −0.083 | −0.014 | −0.004 | +0.011 | +0.018 | +0.022 | +0.015 | −0.006 | **−0.008** |

![v3 vs v2: embedding and layer 0](v3-embeddings-qknorm/v3-vs-v2-embedding.png)

- **The gain shrinks from 0.060 at 10k to 0.008 at 40k.** v3 leads early, falls behind from about
  step 13k, trails by up to 0.022 around step 30k (early in the cooldown), and only crosses back
  below v2 at about step 38.5k.
- **The likely cause is the LR.** At 3e-3 the loss stays higher through the constant phase, which
  is 22k steps long at 40k but only 4k at 10k; at 10k the cooldown more than made up for it, at 40k
  it barely does. v2 saw the same with Muon + cosine at 2e-3. This is an inference: the 40k run
  changes three things at once, and no 40k run separates them.
- **The embedding fix holds mechanically.** Layer 0's attention entropy falls steadily to 3.47 (v2:
  4.47, near-uniform) and its query RMS rises to 1.10 (v2: 0.25). The embedding norm grows to
  ~31,000 and stops growing when the cooldown starts (v2: decays to 286).
- **QK-norm bounds the logits less tightly over a long run:** the max attention logit drifts from
  ~17 to ~31 as the norms' learned gains grow (v2: 26 at the end). Still no gradient spikes.
- **No overfitting:** final train loss 3.336 vs validation 3.338.

![v3 diagnostics](v3-embeddings-qknorm/v3-diagnostics.png)

## Results

| Version / run | Changes | Tokens | Final val loss | Training | Cost |
|---|---|---|---|---|---|
| v2 | Muon 1.5e-3, WSD 40% to 0 | 1.31B | 3.346 | 33.7 min | $5.36 |
| **v3** | **v2 + QK-norm, LR 3e-3, embedding LR 4.5e-2 without weight decay** | **1.31B** | **3.338** | **34.9 min** | **$6.01** |

v3's time and cost include one extra startup from the interruption. In bits per byte
(loss / ln 2 / 4.37 bytes per token): v2 1.105, v3 1.102.

**Sample** (temperature 0.8, top-p 0.95, seed 0, prompt in bold; first of three):

> **The city council voted on Tuesday to** approve the bill, which would allow drivers to stop cars within 10 miles of their destination without a fine, but not by a traffic violation.
> “We will not allow the drivers to stop themselves,” councilmember Frank O’Brien said.
> He said he will introduce legislation to allow the city to ban drivers from driving without a fine and to allow drivers to get into the control of the vehicle.

As with v2: news structure, a named speaker, quotes, and logic that doesn't hold together. The
other two (a $5 billion "Project Zero" traffic plan whose figure stays consistent across two
sentences, and a fine "on the accused" who turns out to be the one shot) read the same; a 0.008
loss difference isn't visible in samples. All three are in [`v3-embeddings-qknorm/samples.txt`](v3-embeddings-qknorm/samples.txt).

## Timing and throughput

| Run (10k steps) | Median throughput | Peak GPU memory |
|---|---|---|
| v2 recipe | 739K tok/s | 25.6 GB |
| Embedding fix | 713–721K tok/s | 25.6 GB |
| QK-norm | 695–712K tok/s | 26.9 GB |
| Gated attention | 690K tok/s | 25.7 GB |
| Logit soft-cap | 666K tok/s | 27.9 GB |
| Value residual | 727K tok/s | 25.7 GB |

Runs land on different B200s, and throughput varies by a few percent between machines (the two
v2-recipe runs at LR 1.5e-3 and 3e-3 differ by 2%). The consistent costs: QK-norm ~4–6% (two more
normalizations per layer, not fused into the attention kernel), soft-capping ~10% (an extra fp32
pass over the 128 × 256 × 32K logits). The embedding fix adds no computation (it only changes an
LR); its runs measured 1–3% below the v2-recipe runs, within the machine-to-machine spread.

At 40k: median 697K tok/s vs v2's 716K (−3%, mostly QK-norm), peak memory 26.9 GB vs 25.6 GB.

## Cost

Failsafe-ledger estimates (reserved resources × Modal rates + 3 min overhead per job), so upper
bounds; Modal's actual billing has run about a quarter lower.

| Item | Est. cost |
|---|---|
| Screen: 6 runs at 10k (each in two segments after the interruption) | $15.20 |
| Second batch at 10k: combined, LR 3e-3 control, embedding ×10 and ×100 | $7.47 |
| **v3 40k run (two segments)** | **$6.01** |
| Sampling (L4) | $0.05 |
| **Total for v3** | **~$28.73** |

Project total: $84.39 on the ledger; Modal billed $63.07 up to the latest complete hour.

## Problems hit

1. **Runs were cancelled partway through, twice.** At 19:16 PST all six screening runs received a
   cancellation signal from Modal within three seconds of each other (between steps 6,150 and
   8,050), and at 23:30 the 40k run did too (step 12,400). It wasn't the spend failsafe. The most
   likely cause is the local launcher disconnecting (the laptop sleeping or losing its connection),
   not confirmed. Each run had committed its checkpoint, so every run resumed under the same name
   from its last 1000-step checkpoint; the resumed 40k launch was wrapped in `caffeinate -i` and
   finished uninterrupted. Training resumes reproduce uninterrupted runs exactly
   (`tests/test_train.py`), so the results stand; the logs contain the replayed steps twice (plots
   use the later record), and the screening runs' logged training times cover only the last segment.
2. **A finished run's container stayed up for a few minutes** after its job returned (Modal's idle
   shutdown), which looked like a stray job. It shut down on its own; the failsafe ledger already
   charges 3 minutes of overhead per job for this.

## Known limitations

- **One seed per configuration.** The gated-attention gain (−0.008) is about 2× the noise; the
  adopted changes are 4–15× the noise.
- **The 40k run changes three things at once** (QK-norm, LR, embedding LR and weight decay). The
  10k controls separate them at 10k; at 40k, "the LR is what didn't transfer" is an inference.
- **The 10k screen over-predicted again:** −0.060 at 10k became −0.008 at 40k (Muon in v2:
  −0.05 → −0.016). Gains that depend on the LR schedule shouldn't be trusted from 10k runs.
- **The embedding LR was swept at LR 1.5e-3 only;** the combined run assumes the embedding's absolute
  LR (4.5e-2), not its multiplier, is what matters.
- **Gated attention used a single scalar per head;** the paper's best variant gates every dimension
  (+7M parameters), excluded here to keep parameter count fixed.
- **The embedding init (std 1) is unchanged;** a smaller init at the old LR might work as well, and
  wasn't tested.
- **Context 256,** while the leaderboard evaluates at 512 (kept fixed so versions stay comparable).

## Ideas for v4

In order of what the 40k result points to:

1. **The embedding fix + QK-norm at v2's LR (1.5e-3) at 40k** (~$5.40). Of the 10k gains, these two
   were the ones that didn't depend on the LR (−0.034 and −0.017 at 1.5e-3); this run tests whether
   they hold at 40k without the LR change that didn't transfer.
2. **A better proxy than 10k steps.** Twice now a 10k ranking hasn't survived 40k. Options: 20k-step
   screens, or (with WSD) one long constant-LR run with cooldowns branched off it at several points,
   which shows how a change's gain scales with run length for little extra cost.
3. **Per-group LRs more generally:** the LM head and the norm gains still share the peak LR; the
   embedding result suggests that's worth sweeping too.
4. **Gated attention with a gate per dimension** (the paper's best variant, +7M parameters), if a
   small parameter increase is acceptable; the per-head version's gain was weak.
5. **Throughput** (PyTorch's fused attention, a fused QK-norm): no loss gain at a fixed step count,
   but cheaper experiments.
