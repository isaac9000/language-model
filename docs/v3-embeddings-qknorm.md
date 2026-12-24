# v3: a separate learning rate for the token embedding (OpenWebText LM)

v3 keeps v2's model (12 layers × 768, context 256), data, tokenizer, recipe and token budget (40k
steps, 1.31B tokens), and changes one thing: the token embedding gets its own learning rate, 30× the
peak LR, and no weight decay. The change came from reading v2's diagnostics rather than from a list
of tricks: v2's embeddings mostly just decayed from their random start, and layer 0's attention was
uniform. With the fix, layer 0's attention becomes selective, and v3 is ahead of v2 at every
validation check through 40k steps, finishing **0.012 better**.

Five candidate changes were screened at 10k steps. Two survived (the embedding fix and QK-norm), and
together with a doubled learning rate they gained 0.060 at 10k. At 40k that combination gained only
0.008: the doubled LR costs more over a long constant-LR phase than it does in a short one. The
embedding fix alone, at v2's LR, did better, so it is v3's recipe. Both 40k gains are only 2–3× a
noise estimate that rests on a single pair of runs (see [Known limitations](#known-limitations)).

| | |
|---|---|
| **Final validation loss** | **3.334** (perplexity 28.1), full OWT validation set, context 256 |
| vs v2 | 3.346 → 3.334 (−0.012; one seed each) |
| Model | Same as v2: 134.1M parameters, 85.0M non-embedding |
| Training | 40,000 steps × 32,768 tokens = 1.31B tokens, 32.2 min on 1× B200 |
| Final run cost | ~$5.09 (failsafe estimate, an upper bound) |
| Cost of this version | ~$33.82 including every experiment below (failsafe estimate) |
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
| Token embedding LR | = peak LR (1.5e-3) | **30 × peak LR (4.5e-2)** |
| Token embedding weight decay | 0.1 | **0** |

Everything else (model size, context, batch, peak LR 1.5e-3, schedule, weight decay on all other
matrices, Muon settings, data order) is v2's. QK-norm and a 2× higher peak LR were also run at 40k
together with the embedding fix ([experiment 5](#5-the-40k-runs)); that came out slightly worse than
the embedding fix alone, so they're not in the recipe.

**Code:** every change is a flag that defaults off, so v2 reproduces exactly (the snapshot tests
cover the default model).

| Change | Where | Flag |
|---|---|---|
| Separate token-embedding LR and weight decay (own optimizer group with an LR multiplier) | `train.py` | `--embed-lr-mult`, `--no-embed-wd` |
| QK-norm (tested; in the combined 40k run, not in the recipe) | `transformer.py` (`MultiHeadSelfAttention.qk`) | `--qk-norm` |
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
uv run modal run --detach modal_app.py::train --dataset owt --run-name owt-12x768-40k-v3-embed30 \
    --train-args "--num-layers 12 --d-model 768 --num-heads 12 --d-ff 2048 --optimizer muon \
                  --schedule wsd --decay-frac 0.4 --min-lr 0 --lr 1.5e-3 --max-iters 40000 \
                  --embed-lr-mult 30 --no-embed-wd"
uv run modal volume get data runs/owt-12x768-40k-v3-embed30/ckpt.pt artifacts/checkpoints/owt-12x768-40k-v3-embed30.pt
```

The combined 40k run (experiment 5), and the samples in [Results](#results), which come from it:

```sh
uv run modal run --detach modal_app.py::train --dataset owt --run-name owt-12x768-40k-v3 \
    --train-args "--num-layers 12 --d-model 768 --num-heads 12 --d-ff 2048 --optimizer muon \
                  --schedule wsd --decay-frac 0.4 --min-lr 0 --lr 3e-3 --max-iters 40000 \
                  --embed-lr-mult 15 --no-embed-wd --qk-norm"
uv run modal run modal_app.py::sample --run-name owt-12x768-40k-v3 --prompt "The city council voted on Tuesday to" \
    --max-new-tokens 100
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

### 5. The 40k runs

Two recipes at 40k steps against v2: the combined recipe from experiment 4, and the embedding fix
alone at v2's LR (embedding ×30, the 10k winner). Periodic validation estimates, then the full
validation set:

| Step | 2k | 10k | 12k | 20k | 24k | 30k | 35k | 39.5k | **40k (full val)** |
|---|---|---|---|---|---|---|---|---|---|
| v2 | 4.394 | 3.828 | 3.799 | 3.736 | 3.714 | 3.517 | 3.412 | 3.337 | **3.346** |
| Combined − v2 | −0.083 | −0.014 | −0.004 | +0.011 | +0.018 | +0.022 | +0.015 | −0.006 | **−0.008** (3.338) |
| **Embedding fix − v2** | −0.079 | −0.064 | −0.062 | −0.060 | −0.054 | −0.035 | −0.022 | −0.012 | **−0.012** (3.334) |

![v3 vs v2: embedding and layer 0](v3-embeddings-qknorm/v3-vs-v2-embedding.png)

- **The embedding fix alone is ahead of v2 at every validation check** (every 500 steps). The lead
  is about 0.06 through the constant-LR phase and shrinks during the cooldown to 0.012. One reading:
  the embedding problem matters most while v2's embeddings are still mostly random vectors, and by
  the end of a long run the rest of v2's model has partly made up for it.
- **The combined recipe's gain shrinks from 0.060 at 10k to 0.008 at 40k.** It leads early, falls
  behind v2 from about step 13k, trails by up to 0.022 around step 30k (early in the cooldown), and
  only crosses back below v2 at about step 38.5k.
- **The higher LR is what didn't carry over.** The two runs use the same embedding LR (4.5e-2); the
  combined run adds LR 3e-3 and QK-norm, and it's the one that falls behind during the constant
  phase. At 3e-3 the loss stays higher through that phase, which is 22k steps long at 40k but only
  4k at 10k; at 10k the cooldown more than made up for it, at 40k it doesn't. v2 saw the same with
  Muon + cosine at 2e-3. QK-norm at v2's LR hasn't been run at 40k, so whether its 10k gain carries
  over is still open.
- **The embedding fix changes layer 0 in both runs.** With the fix alone, layer 0's attention entropy
  drops to 3.87 by step 3k and ends at 3.64; in the combined run it falls slowly to 3.47; v2 stays at
  4.47 (uniform is 4.56). Layer 0's query RMS ends at 0.92 and 1.10 (v2: 0.25). The embedding norm
  grows to ~29,000 and ~31,000 and stops growing when the cooldown starts (v2: decays to 286).
- **Attention logits stay bounded without QK-norm:** v3's max attention logit ends at 30 (peak over
  the run 45; v2: 26 and 64). With QK-norm, the combined run's drifts from ~17 to ~31 as the norms'
  learned gains grow. No gradient spikes in any run.
- **No overfitting:** v3's last logged train loss is 3.342 against validation 3.334 (combined: 3.336
  vs 3.338).

![v3 diagnostics](v3-embeddings-qknorm/v3-diagnostics.png)

The combined run's per-layer diagnostics are in [`combined-40k-diagnostics.png`](v3-embeddings-qknorm/combined-40k-diagnostics.png).

## Results

| Version / run | Changes | Tokens | Final val loss | Training | Cost |
|---|---|---|---|---|---|
| v2 | Muon 1.5e-3, WSD 40% to 0 | 1.31B | 3.346 | 33.7 min | $5.36 |
| Combined (experiment 5) | v2 + QK-norm, LR 3e-3, embedding LR 4.5e-2 without weight decay | 1.31B | 3.338 | 34.9 min | $6.01 |
| **v3** | **v2 + embedding LR 4.5e-2 (30× peak) without weight decay** | **1.31B** | **3.334** | **32.2 min** | **$5.09** |

The combined run's time and cost include one extra startup from its interruption. In bits per byte
(loss / ln 2 / 4.37 bytes per token): v2 1.105, combined 1.102, v3 1.101.

**Sample from the combined run** (generated before the embedding-only run existed; temperature 0.8,
top-p 0.95, seed 0, prompt in bold; first of three):

> **The city council voted on Tuesday to** approve the bill, which would allow drivers to stop cars within 10 miles of their destination without a fine, but not by a traffic violation.
> “We will not allow the drivers to stop themselves,” councilmember Frank O’Brien said.
> He said he will introduce legislation to allow the city to ban drivers from driving without a fine and to allow drivers to get into the control of the vehicle.

As with v2: news structure, a named speaker, quotes, and logic that doesn't hold together. The
other two (a $5 billion "Project Zero" traffic plan whose figure stays consistent across two
sentences, and a fine "on the accused" who turns out to be the one shot) read the same; differences
of 0.01 in loss aren't visible in samples. All three are in [`v3-embeddings-qknorm/samples.txt`](v3-embeddings-qknorm/samples.txt).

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

At 40k: v3 median 720K tok/s (v2: 716K) and peak memory 25.6 GB, the same as v2. The combined run:
697K tok/s (−3%, mostly QK-norm) and 26.9 GB.

## Cost

Failsafe-ledger estimates (reserved resources × Modal rates + 3 min overhead per job), so upper
bounds; Modal's actual billing has run about a quarter lower.

| Item | Est. cost |
|---|---|
| Screen: 6 runs at 10k (each in two segments after the interruption) | $15.20 |
| Second batch at 10k: combined, LR 3e-3 control, embedding ×10 and ×100 | $7.47 |
| Combined 40k run (two segments) | $6.01 |
| **v3 40k run (embedding fix)** | **$5.09** |
| Sampling (L4) | $0.05 |
| **Total for v3** | **~$33.82** |

Project total: $89.48 on the ledger. Modal had billed $63.07 before the embedding-only 40k run.

## Problems hit

1. **Runs were cancelled partway through, twice.** At 19:16 PST all six screening runs received a
   cancellation signal from Modal within three seconds of each other (between steps 6,150 and
   8,050), and at 23:30 the combined 40k run did too (step 12,400). It wasn't the spend failsafe. The most
   likely cause is the local launcher disconnecting (the laptop sleeping or losing its connection),
   not confirmed. Each run had committed its checkpoint, so every run resumed under the same name
   from its last 1000-step checkpoint; the resumed 40k launch, and the embedding-only 40k run,
   were wrapped in `caffeinate -i` and finished uninterrupted. Training resumes reproduce uninterrupted runs exactly
   (`tests/test_train.py`), so the results stand; the logs contain the replayed steps twice (plots
   use the later record), and the screening runs' logged training times cover only the last segment.
2. **A finished run's container stayed up for a few minutes** after its job returned (Modal's idle
   shutdown), which looked like a stray job. It shut down on its own; the failsafe ledger already
   charges 3 minutes of overhead per job for this.

## Known limitations

- **One seed per configuration, and a weak noise estimate.** The ±0.004 figure comes from a single
  pair of runs (v0 and its retrain in v1, at 4 × 512 and 10k steps, which also differed in code).
  v3's −0.012 at 40k is about 3× that and the combined run's −0.008 about 2×; neither is established
  without a second seed. The 10k gains of the embedding fix (−0.034) and the combined recipe (−0.060)
  are well above any plausible noise, and so is the change to layer 0's attention.
- **QK-norm at 40k was only run together with LR 3e-3,** so its effect at 40k on its own is unknown.
- **The 10k screen over-predicted again:** the embedding fix went from −0.034 at 10k to −0.012 at 40k,
  the combined recipe from −0.060 to −0.008 (Muon in v2: −0.05 → −0.016). Gains measured at 10k
  shrink at 40k, and ones that depend on the LR can disappear.
- **The embedding LR was swept at 10k only, at LR 1.5e-3;** at 40k only ×30 was run.
- **Gated attention used a single scalar per head;** the paper's best variant gates every dimension
  (+7M parameters), excluded here to keep parameter count fixed.
- **The embedding init (std 1) is unchanged;** a smaller init at the old LR might work as well, and
  wasn't tested.
- **Context 256,** while the leaderboard evaluates at 512 (kept fixed so versions stay comparable).

## Ideas for v4

In order of what the 40k results point to:

1. **Second seeds of v2 and v3 at 40k** (~$10). This settles whether v3's −0.012 is real, and gives a
   noise estimate at the scale every later comparison is made at.
2. **QK-norm on top of v3 at 40k** (~$5.40): v3 plus QK-norm at LR 1.5e-3, the one 10k gain (−0.017)
   not yet tested at 40k without the LR change that didn't carry over.
3. **A better proxy than 10k steps.** Twice now a 10k ranking hasn't survived 40k. Options: 20k-step
   screens, or (with WSD) one long constant-LR run with cooldowns branched off it at several points,
   which shows how a change's gain scales with run length for little extra cost.
4. **Per-group LRs more generally:** the LM head and the norm gains still share the peak LR; the
   embedding result suggests that's worth sweeping too.
5. **Gated attention with a gate per dimension** (the paper's best variant, +7M parameters), if a
   small parameter increase is acceptable; the per-head version's gain was weak.
6. **Throughput** (PyTorch's fused attention, a fused QK-norm): no loss gain at a fixed step count,
   but cheaper experiments.
