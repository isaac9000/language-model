# language-model

A from-scratch Transformer language model trained on OpenWebText, and an ongoing effort to make it better.

## Origin

The first version (v0) is my solution to Assignment 1 ("basics") of Stanford's
[CS336: Language Modeling from Scratch](https://cs336.stanford.edu/) (Spring 2026), which I
worked through as self-study. The assignment's starter code, unit tests, test fixtures and handout
(`cs336_assignment1_basics.pdf`) come from
[stanford-cs336/assignment1-basics](https://github.com/stanford-cs336/assignment1-basics) (MIT license,
see `LICENSE`). Everything in `cs336_basics/` is implemented from scratch: the BPE tokenizer, the
Transformer, AdamW, the training loop and sampling. No `torch.nn` layers or `torch.optim` optimizers are used.

**This repo is about improving on that model:** lower validation loss for the same or less compute,
and more coherent text.

## Results

All numbers are full-validation-set loss on OpenWebText, using the same 32K BPE tokenizer and the
protocol in [Comparing versions](#comparing-versions).

| Version | Val loss | Perplexity | Model | Tokens | Train time | Cost | Write-up |
|---|---|---|---|---|---|---|---|
| v0 (`v0-baseline`) | 3.947 | 51.8 | 4 layers, d_model 512, 12.5M non-embedding params | 328M | 3.3 min, 1× B200 | ~$1 | [docs/v0-baseline.md](docs/v0-baseline.md) |
| v1 (`v1`) | 3.406 | 30.1 | 12 layers, d_model 768, 85.0M non-embedding params | 1.31B | 31.8 min, 1× B200 | ~$5 | [docs/v1-scale-up.md](docs/v1-scale-up.md) |
| v2 (`v2`) | 3.346 | 28.4 | Same as v1; Muon optimizer, warmup-stable-decay schedule | 1.31B | 33.7 min, 1× B200 | ~$5 | [docs/v2-muon-wsd.md](docs/v2-muon-wsd.md) |
| **v3** | **3.334** | 28.1 | Same as v2; token embedding LR 4.5e-2 (30× the peak LR), no weight decay | 1.31B | 32.2 min, 1× B200 | ~$5 | [docs/v3-embeddings-qknorm.md](docs/v3-embeddings-qknorm.md) |

For reference, the CS336 Spring 2026 leaderboard (45 min on 1× B200, evaluated at context 512) has a
top 5 of 3.04–3.20. v3 used 72% of that time budget, at context 256.

## Roadmap

These are ideas from the v0–v3 write-ups, roughly ordered by expected gain per effort:

- [x] **Use more compute.** Train a GPT-2-small-sized model (~85M non-embedding params) on 1–1.5B tokens within 45 min. Expected val loss ~3.3–3.6. *(v1: 3.406 on 1.31B tokens in 32 min.)*
- [x] **Optimizer and schedule:** Muon, and warmup-stable-decay with a 40% cooldown to 0. *(v2: 3.346 on the same 1.31B tokens.)*
- [ ] Weight decay scaled to run length (v1 found 0.1 over-shrinks weights in long runs).
- [x] **Per-group learning rates:** the token embedding gets 30× the peak LR and no weight decay; layer 0's attention stops being uniform. *(v3: −0.034 at 10k, −0.012 at 40k.)*
- [ ] Second seeds of v2 and v3 at 40k, to measure run-to-run noise at the scale versions are compared at.
- [ ] QK-norm on top of v3 at LR 1.5e-3, for 40k steps. *(v3 tried it with LR 3e-3 and the embedding fix: 0.060 better than v2 at 10k, but only 0.008 at 40k, behind the embedding fix alone; the higher LR doesn't carry over.)*
- [ ] Use the full 45 min (~1.8B tokens at v2's throughput); WSD cooldowns can branch off one long run.
- [ ] Context length 512.
- [ ] Throughput, now ~23% MFU: our FlashAttention kernel is in (2–2.6× slower than PyTorch's fused one), `_foreach` optimizer updates, bigger batches.
- [ ] Tie the input and output embeddings.
- [ ] Ideas from the [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) speedrun. *(v3 tried logit soft-capping and value residual: no gain alone; gated attention: −0.008 at 10k.)*

## Repo layout

| Path | What it is |
|---|---|
| `cs336_basics/transformer.py` | Model: RMSNorm, SwiGLU, RoPE, causal multi-head attention, pre-norm blocks, `TransformerLM` |
| `cs336_basics/flash_attention.py` | Causal FlashAttention-2 forward + backward in Triton, used on CUDA (`--no-flash` for the naive path) |
| `cs336_basics/pretokenization_example.py` | BPE tokenizer training |
| `cs336_basics/tokenizer.py` | `Tokenizer`: encode/decode, streaming encode, vocab/merges files |
| `cs336_basics/tokenize_data.py` | Corpus → `uint16` token file |
| `cs336_basics/{nn_utils,optimizer,data,serialization}.py` | Loss, grad clipping, AdamW and Muon, cosine and WSD schedules, batching, checkpoints |
| `cs336_basics/train.py` | Training loop CLI (`python -m cs336_basics.train -h`) |
| `cs336_basics/diagnostics.py` | Per-layer diagnostics logged every 250 steps: q/k RMS, max attention logit, attention entropy, residual RMS, weight and update norms |
| `cs336_basics/plot_logs.py` | Plot one or more runs' `log.jsonl` (curves, or `--diagnostics`) |
| `cs336_basics/benchmark_attention.py` | Attention forward + backward timing: naive vs FlashAttention |
| `cs336_basics/generate.py` | Sampling CLI and `generate()` |
| `modal_app.py` | Remote pipeline on [Modal](https://modal.com): data prep, LR sweeps, training, sampling, spend tracking |
| `artifacts/tokenizers/` | Trained tokenizers (`owt-32k` is the one the model uses) |
| `docs/` | One write-up per version, plus its training log |
| `tests/` | The course's unit tests; `tests/adapters.py` connects them to `cs336_basics` |

## Setup

This project uses [uv](https://github.com/astral-sh/uv):

```sh
uv run pytest          # 79 pass locally; GPU tests and 2 Linux-only memory tests are skipped on macOS
```

Training runs on Modal, not locally. Authenticate once with `uv run modal token new`.

## Training and sampling

```sh
uv run modal run modal_app.py::test                                    # full test suite on Linux
uv run modal run modal_app.py::gpu_check                               # FlashAttention tests + benchmark on a B200
uv run modal run --detach modal_app.py::prepare --dataset owt          # download + tokenizer + tokenize (~16 min, once)
uv run modal run --detach modal_app.py::sweep --sweep-name <name> --dataset owt \
    --lrs 1e-3,2e-3,4e-3 --train-args "--max-iters 2500"               # short parallel LR sweep
uv run modal run --detach modal_app.py::train --dataset owt \
    --run-name <name> --train-args "--lr 3e-3 --max-iters 10000"       # full run
uv run modal run modal_app.py::sample --run-name <name> --prompt "..."
uv run modal run modal_app.py::spend                                   # spend so far
uv run modal volume get data runs/<name>/ckpt.pt artifacts/checkpoints/<name>.pt
uv run modal volume get data runs/<name>/log.jsonl artifacts/runs/<name>-log.jsonl
uv run python -m cs336_basics.plot_logs artifacts/runs/<name>-log.jsonl docs/v0-baseline-log.jsonl -o curves.png
```

Everything after `--train-args` goes to `cs336_basics.train`. That covers model size, context length,
batch size, LR schedule, `--max-wall-minutes` and more. Every Modal job goes through a spend
failsafe: once the estimated total reaches `BUDGET_USD` ($100, in `modal_app.py`), running jobs stop
and new ones refuse to start.

To use a trained model from Python:

```python
from cs336_basics.generate import generate
from cs336_basics.tokenizer import Tokenizer
from cs336_basics.train import load_model

model, config = load_model("artifacts/checkpoints/owt-12x768-40k-v3-embed30.pt", device="cpu")  # v3
tok = Tokenizer.from_files("artifacts/tokenizers/owt-32k/vocab.json",
                           "artifacts/tokenizers/owt-32k/merges.txt", ["<|endoftext|>"])
ids = generate(model, tok.encode("Scientists have discovered"), max_new_tokens=100,
               temperature=0.8, top_p=0.95, eos_id=tok.special_to_id["<|endoftext|>"])
print(tok.decode(ids))
```

## Comparing versions

- Keep the `owt-32k` tokenizer and the OWT data fixed. If the tokenizer changes, compare
  bits-per-byte instead of loss (loss / ln 2 / 4.37 bytes per token for this tokenizer).
- Report `final_val_loss` from the run's `log.jsonl`: the full 66.4M-token validation pass
  (`--final-eval-tokens 0`, the default), not the periodic estimates.
- Record train time and cost next to every loss.
- Give every experiment a new `--run-name`. Training resumes from any existing checkpoint in that
  run directory.
- For each new version, add a `docs/vN-*.md` write-up and a row in the results table, and tag the commit.
