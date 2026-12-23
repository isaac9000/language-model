"""Train a TransformerLM on a tokenized (uint16) corpus.

Defaults are the handout's TinyStories setup: 4 layers, d_model 512, 16 heads,
d_ff 1344, context 256, and batch 128 x 10,000 steps = 327.68M tokens.

    uv run python -m cs336_basics.train --train-data data/tinystories-train.bin \
        --val-data data/tinystories-valid.bin --vocab-size 10000 \
        --tokenizer-dir artifacts/tokenizers/tinystories-10k --out-dir artifacts/runs/ts-base

Writes <out-dir>/ckpt.pt (latest, resumable with --resume), <out-dir>/log.jsonl
(the run config at each start, then one JSON record per log/eval/diagnostics step, with
step and wall-clock time), and optionally logs to Weights & Biases with --wandb-project.
Plot logs with `python -m cs336_basics.plot_logs`.
"""

import argparse
import json
import math
import os
import time
from contextlib import nullcontext

import numpy as np
import torch

from cs336_basics.data import get_batch
from cs336_basics.diagnostics import activation_stats, param_norms
from cs336_basics.nn_utils import clip_gradients, cross_entropy
from cs336_basics.optimizer import AdamW, Muon, get_lr_cosine_schedule, get_lr_wsd_schedule
from cs336_basics.serialization import load_checkpoint, save_checkpoint
from cs336_basics.transformer import TransformerLM

# Keys of the run config that define the architecture (used to rebuild the model at load time).
MODEL_KEYS = ("vocab_size", "context_length", "d_model", "num_layers", "num_heads", "d_ff", "rope_theta")
# Optional architecture changes, off by default. Checkpoints from before they existed lack these keys,
# and load with the defaults.
ARCH_FLAG_KEYS = ("qk_norm", "attn_gate", "value_residual", "logit_softcap")
# Run config keys that don't change the trained weights, so they may differ when resuming.
# Every other key must match the checkpoint's config.
RESUME_SAFE_KEYS = {
    "train_data", "val_data", "out_dir", "tokenizer_dir", "resume", "log_interval", "eval_interval",
    "eval_batches", "final_eval_tokens", "checkpoint_interval", "max_wall_minutes", "wandb_project",
    "run_name", "device", "no_compile", "no_flash", "diag_interval",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # Data and output
    p.add_argument("--train-data", required=True, help="uint16 token file")
    p.add_argument("--val-data", required=True, help="uint16 token file")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--tokenizer-dir", default=None, help="recorded in the checkpoint so generation can find it")
    p.add_argument(
        "--resume", action="store_true", help="continue from <out-dir>/ckpt.pt if it exists (its config must match)"
    )
    # Model
    p.add_argument("--vocab-size", type=int, default=10000)
    p.add_argument("--context-length", type=int, default=256)
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--num-layers", type=int, default=4)
    p.add_argument("--num-heads", type=int, default=16)
    p.add_argument("--d-ff", type=int, default=1344)
    p.add_argument("--rope-theta", type=float, default=10000.0)
    p.add_argument("--qk-norm", action="store_true", help="RMSNorm each head's queries and keys before RoPE")
    p.add_argument("--attn-gate", action="store_true", help="head-wise sigmoid gate on each attention head's output")
    p.add_argument("--value-residual", action="store_true", help="mix layer 1's values into every later layer's")
    p.add_argument("--logit-softcap", type=float, default=0.0, help="logits -> c * tanh(logits / c) (0 = off)")
    # Optimization
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--max-iters", type=int, default=10000)
    p.add_argument(
        "--optimizer", choices=["adamw", "muon"], default="adamw",
        help="muon: Muon for the blocks' weight matrices, AdamW (same lr) for embeddings, LM head and gains",
    )  # fmt: skip
    p.add_argument("--muon-momentum", type=float, default=0.95)
    p.add_argument("--lr", type=float, default=2e-3, help="peak learning rate")
    p.add_argument("--min-lr", type=float, default=None, help="final learning rate (default: lr / 10)")
    p.add_argument("--warmup-iters", type=int, default=None, help="default: 5%% of max-iters")
    p.add_argument(
        "--schedule", choices=["cosine", "wsd"], default="cosine",
        help="cosine decay after warmup, or warmup-stable-decay with a 1 - sqrt cooldown",
    )  # fmt: skip
    p.add_argument("--decay-frac", type=float, default=0.2, help="wsd: fraction of max-iters spent in the cooldown")
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument(
        "--embed-lr-mult", type=float, default=1.0,
        help="token embedding LR = lr x this (its decoupled weight decay scales with it too, unless --no-embed-wd)",
    )  # fmt: skip
    p.add_argument("--no-embed-wd", action="store_true", help="no weight decay on the token embedding")
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.95)
    p.add_argument("--eps", type=float, default=1e-8)
    p.add_argument("--grad-clip", type=float, default=1.0)
    # Logging, evaluation, checkpointing
    p.add_argument("--log-interval", type=int, default=50)
    p.add_argument("--eval-interval", type=int, default=500)
    p.add_argument("--eval-batches", type=int, default=20, help="random val batches per periodic eval")
    p.add_argument("--final-eval-tokens", type=int, default=0, help="tokens for the final eval pass (0 = whole val set)")
    p.add_argument("--checkpoint-interval", type=int, default=1000)
    p.add_argument("--diag-interval", type=int, default=250, help="per-layer diagnostics every N steps (0 = off)")
    p.add_argument("--max-wall-minutes", type=float, default=None, help="stop (and still eval + save) after this long")
    p.add_argument("--wandb-project", default=None)
    p.add_argument("--run-name", default=None)
    # System
    p.add_argument("--device", default=None, help="default: cuda, then mps, then cpu")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--no-flash", action="store_true", help="use naive attention instead of the Triton kernel on CUDA")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    if args.min_lr is None:
        args.min_lr = args.lr / 10
    if args.warmup_iters is None:
        args.warmup_iters = max(1, args.max_iters // 20)
    return args


def default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def build_model(config: dict, device: str) -> TransformerLM:
    # Checkpoints from before --no-flash existed use the default (flash on CUDA).
    return TransformerLM(
        **{k: config[k] for k in MODEL_KEYS},
        **{k: config[k] for k in ARCH_FLAG_KEYS if k in config},
        use_flash=not config.get("no_flash"),
        device=device,
    )


def load_model(checkpoint_path: str, device: str | None = None) -> tuple[TransformerLM, dict]:
    """Rebuild a trained model from a checkpoint written by this script. Returns (model, config)."""
    device = device or default_device()
    config = torch.load(checkpoint_path, map_location="cpu", weights_only=False)["config"]
    model = build_model(config, device)
    load_checkpoint(checkpoint_path, model)
    model.eval()
    return model, config


@torch.no_grad()
def evaluate(model, data: np.ndarray, batch_size: int, context_length: int, device: str, autocast, max_tokens: int = 0):
    """Mean per-token loss over consecutive, non-overlapping windows of `data` (deterministic)."""
    model.eval()
    num_windows = (len(data) - 1) // context_length
    if max_tokens:
        num_windows = min(num_windows, max_tokens // context_length)
    total_loss, total_tokens = torch.zeros((), device=device), 0
    for first in range(0, num_windows, batch_size):
        window_ids = np.arange(first, min(first + batch_size, num_windows))
        idx = window_ids[:, None] * context_length + np.arange(context_length + 1)
        windows = torch.from_numpy(data[idx].astype(np.int64)).to(device)
        with autocast:
            logits = model(windows[:, :-1])
        # cross_entropy returns a mean; reweight by token count to average across batches.
        total_loss += cross_entropy(logits, windows[:, 1:]) * windows[:, 1:].numel()
        total_tokens += windows[:, 1:].numel()
    model.train()
    return (total_loss / total_tokens).item()


@torch.no_grad()
def estimate_loss(
    model, data: np.ndarray, batches: int, batch_size: int, context_length: int, device: str, autocast, seed: int
):
    """Cheap val-loss estimate from a few randomly sampled batches, for periodic evals.

    The batches come from their own seeded stream (tag 1; training uses tag 0), so every eval
    scores the same batches and evals never change the training data order.
    """
    model.eval()
    rng = np.random.default_rng((seed, 1))
    total = torch.zeros((), device=device)
    for _ in range(batches):
        x, y = get_batch(data, batch_size, context_length, device, rng)
        with autocast:
            total += cross_entropy(model(x), y)
    model.train()
    return (total / batches).item()


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    config = vars(args)
    device = args.device or default_device()
    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)

    if device.startswith("cuda"):
        # TF32 matmuls for anything not under bf16 autocast. (Not on MPS: the
        # handout notes its TF32 kernels can be silently broken.)
        torch.set_float32_matmul_precision("high")
        autocast = torch.autocast("cuda", dtype=torch.bfloat16)
    else:
        autocast = nullcontext()

    # Memory-mapped: batches read only the pages they touch.
    train_data = np.memmap(args.train_data, dtype=np.uint16, mode="r")
    val_data = np.memmap(args.val_data, dtype=np.uint16, mode="r")
    # Sanity-check the token files against the configured vocab.
    for name, data in (("train", train_data), ("val", val_data)):
        sample_max = int(data[: 10_000_000].max())
        assert sample_max < args.vocab_size, f"{name} data has token {sample_max} >= vocab_size {args.vocab_size}"
    print(f"train tokens: {len(train_data):,}  val tokens: {len(val_data):,}  device: {device}")

    model = build_model(config, device)
    num_params = sum(p.numel() for p in model.parameters())
    num_embedding = model.token_embeddings.weight.numel() + model.lm_head.weight.numel()
    print(f"parameters: {num_params / 1e6:.1f}M total, {(num_params - num_embedding) / 1e6:.1f}M non-embedding")

    # No weight decay on 1-D parameters (RMSNorm gains); decay all weight matrices. The token embedding
    # gets its own group so its LR (lr_mult, applied each step below) and weight decay can be set separately.
    embed = model.token_embeddings.weight
    decay = [p for p in model.parameters() if p.dim() >= 2 and p is not embed]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    embed_group = {
        "params": [embed], "weight_decay": 0.0 if args.no_embed_wd else args.weight_decay, "lr_mult": args.embed_lr_mult,
    }  # fmt: skip
    if args.optimizer == "adamw":
        optimizer = AdamW(
            [
                {"params": decay, "weight_decay": args.weight_decay},
                embed_group,
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=args.lr,
            betas=(args.beta1, args.beta2),
            eps=args.eps,
        )
    else:
        # Muon only for the transformer blocks' weight matrices; the embedding and LM head are
        # lookups/readouts rather than hidden linear maps, and stay on AdamW like the gains.
        hidden = [p for name, p in model.named_parameters() if name.startswith("layers.") and p.dim() == 2]
        hidden_ids = {id(p) for p in hidden}
        optimizer = Muon(
            [
                {"params": hidden, "weight_decay": args.weight_decay},
                {"params": [p for p in decay if id(p) not in hidden_ids], "weight_decay": args.weight_decay,
                 "use_muon": False},
                {**embed_group, "use_muon": False},
                {"params": no_decay, "weight_decay": 0.0, "use_muon": False},
            ],
            lr=args.lr,
            momentum=args.muon_momentum,
            betas=(args.beta1, args.beta2),
            eps=args.eps,
        )  # fmt: skip

    ckpt_path = os.path.join(args.out_dir, "ckpt.pt")
    start_iter = 0
    if args.resume and os.path.exists(ckpt_path):
        # Refuse to continue a run that was started with different settings. mmap reads just the config.
        saved = torch.load(ckpt_path, map_location="cpu", weights_only=False, mmap=True)["config"]
        changed = sorted(k for k in (saved.keys() | config.keys()) - RESUME_SAFE_KEYS if saved.get(k) != config.get(k))
        if changed:
            diff = ", ".join(f"{k}: {saved.get(k)!r} -> {config.get(k)!r}" for k in changed)
            raise ValueError(f"{ckpt_path} has a different config ({diff}); use a new --run-name / --out-dir")
        start_iter = load_checkpoint(ckpt_path, model, optimizer)
        print(f"resumed from {ckpt_path} at iteration {start_iter}")

    # Compile a separate handle; checkpoints save the uncompiled `model`, so their
    # state_dict keys don't get the "_orig_mod." prefix.
    if args.no_compile:
        train_model, loss_fn = model, cross_entropy
    elif device.startswith("cuda") or device == "cpu":
        # Compiling the loss too fuses the upcast/max/exp over the (batch, seq, vocab) logits.
        train_model, loss_fn = torch.compile(model), torch.compile(cross_entropy)
    else:
        # Inductor isn't supported on MPS.
        train_model, loss_fn = torch.compile(model, backend="aot_eager"), cross_entropy

    wandb_run = None
    if args.wandb_project:
        import wandb

        wandb_run = wandb.init(project=args.wandb_project, name=args.run_name, config=config, resume="allow")

    log_file = open(os.path.join(args.out_dir, "log.jsonl"), "a")
    # Make the log self-describing: the full config (including the seed) at every (re)start.
    log_file.write(json.dumps({"step": start_iter, "config": config}) + "\n")

    def log(record: dict) -> None:
        log_file.write(json.dumps(record) + "\n")
        log_file.flush()
        if wandb_run is not None:
            wandb_run.log(record, step=record["step"])

    def checkpoint(iteration: int) -> None:
        # Write-then-rename so an interrupted save never corrupts the latest checkpoint.
        save_checkpoint(model, optimizer, iteration, ckpt_path + ".tmp", config=config)
        os.replace(ckpt_path + ".tmp", ckpt_path)

    tokens_per_step = args.batch_size * args.context_length
    # One fixed validation batch, so diagnostics are comparable across steps (stream tag 2).
    diag_ids, _ = get_batch(val_data, 8, args.context_length, device, np.random.default_rng((args.seed, 2)))
    start_time = time.time()
    last_log_time, last_log_iter = start_time, start_iter
    it = start_iter
    model.train()
    while it < args.max_iters:
        if args.schedule == "wsd":
            decay_iters = round(args.decay_frac * args.max_iters)
            lr = get_lr_wsd_schedule(it, args.lr, args.min_lr, args.warmup_iters, decay_iters, args.max_iters)
        else:
            lr = get_lr_cosine_schedule(it, args.lr, args.min_lr, args.warmup_iters, args.max_iters)
        for group in optimizer.param_groups:
            group["lr"] = lr * group.get("lr_mult", 1.0)

        # Each step's batch depends only on (seed, step), so a resumed run picks up the same
        # data sequence instead of replaying it from the start.
        rng = np.random.default_rng((args.seed, 0, it))
        x, y = get_batch(train_data, args.batch_size, args.context_length, device, rng)
        with autocast:
            logits = train_model(x)
        loss = loss_fn(logits, y)
        loss.backward()
        grad_norm = clip_gradients(model.parameters(), args.grad_clip)
        diag_step = args.diag_interval > 0 and (it + 1) % args.diag_interval == 0
        if diag_step:
            # Snapshot the weights so the update norm is this step's actual change.
            before = {name: p.detach().clone() for name, p in model.named_parameters()}
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        it += 1

        if diag_step:
            log({"step": it, **activation_stats(model, diag_ids), **param_norms(model, before)})
            del before

        elapsed = time.time() - start_time
        out_of_time = args.max_wall_minutes is not None and elapsed > args.max_wall_minutes * 60

        if it % args.log_interval == 0 or it == args.max_iters:
            # .item() syncs with the GPU, so it only happens at log steps.
            loss_value = loss.item()
            if not math.isfinite(loss_value):
                raise RuntimeError(f"loss diverged to {loss_value} at step {it}")
            now = time.time()
            tok_per_sec = (it - last_log_iter) * tokens_per_step / (now - last_log_time)
            last_log_time, last_log_iter = now, it
            print(
                f"step {it:6d} | loss {loss_value:.4f} | lr {lr:.2e} | grad norm {grad_norm.item():.2f} "
                f"| {tok_per_sec / 1e3:.0f}K tok/s | {elapsed / 60:.1f} min"
            )
            record = {"step": it, "time": elapsed, "train_loss": loss_value, "lr": lr, "grad_norm": grad_norm.item(),
                      "tokens": it * tokens_per_step, "tok_per_sec": tok_per_sec}
            if device.startswith("cuda"):
                record["max_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9  # peak since the start
            log(record)

        if it % args.eval_interval == 0 and it != args.max_iters and not out_of_time:
            val_loss = estimate_loss(
                train_model, val_data, args.eval_batches, args.batch_size, args.context_length, device, autocast,
                args.seed,
            )
            print(f"step {it:6d} | val loss {val_loss:.4f}")
            log({"step": it, "time": time.time() - start_time, "val_loss": val_loss})

        if it % args.checkpoint_interval == 0:
            checkpoint(it)

        if out_of_time:
            print(f"stopping at step {it}: hit --max-wall-minutes {args.max_wall_minutes}")
            break

    train_time = time.time() - start_time
    checkpoint(it)
    final_val = evaluate(
        train_model, val_data, args.batch_size, args.context_length, device, autocast, args.final_eval_tokens
    )
    print(f"final val loss {final_val:.4f} (perplexity {math.exp(final_val):.2f}) after {it} steps, "
          f"{train_time / 60:.1f} min of training")
    log({"step": it, "time": train_time, "final_val_loss": final_val, "final_val_perplexity": math.exp(final_val)})
    log_file.close()
    if wandb_run is not None:
        wandb_run.finish()
    return {"final_val_loss": final_val, "steps": it, "train_minutes": train_time / 60}


if __name__ == "__main__":
    main()
