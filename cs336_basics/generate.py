"""Sample text from a trained TransformerLM with temperature and top-p (nucleus) sampling.

    uv run python -m cs336_basics.generate --checkpoint artifacts/runs/ts-base/ckpt.pt \
        --prompt "Once upon a time" --temperature 0.8 --top-p 0.95
"""

import argparse
import os

import torch

from cs336_basics.tokenizer import Tokenizer
from cs336_basics.train import load_model
from cs336_basics.transformer import TransformerLM, softmax


# Next-token distribution: softmax(v / tau), truncated to the smallest top-p set and renormalized.
def next_token_probs(logits: torch.Tensor, temperature: float, top_p: float) -> torch.Tensor:
    probs = softmax(logits.float() / temperature, dim=-1)
    if top_p < 1.0:
        sorted_probs, sorted_ids = torch.sort(probs, descending=True)
        # Keep a token if the mass strictly before it is < p: that is exactly the
        # smallest prefix whose total reaches p (the top token is always kept).
        mass_before = torch.cumsum(sorted_probs, dim=-1) - sorted_probs
        sorted_probs = sorted_probs.masked_fill(mass_before >= top_p, 0.0)
        probs = torch.zeros_like(probs).scatter_(-1, sorted_ids, sorted_probs)
        probs = probs / probs.sum(dim=-1, keepdim=True)
    return probs


@torch.no_grad()
def generate(
    model: TransformerLM,
    prompt_ids: list[int],
    max_new_tokens: int = 256,
    temperature: float = 1.0,
    top_p: float = 1.0,
    eos_id: int | None = None,
) -> list[int]:
    """Autoregressively sample up to max_new_tokens after prompt_ids, stopping at eos_id.

    temperature=0 means greedy decoding. Returns only the newly generated IDs.
    """
    device = next(model.parameters()).device
    ids = torch.tensor(prompt_ids, dtype=torch.long, device=device)
    generated: list[int] = []
    for _ in range(max_new_tokens):
        # RoPE tables only cover context_length positions, so condition on the most recent window.
        logits = model(ids[-model.context_length :].unsqueeze(0))[0, -1]
        if temperature == 0:
            next_id = int(torch.argmax(logits))
        else:
            next_id = int(torch.multinomial(next_token_probs(logits, temperature, top_p), 1))
        if next_id == eos_id:
            break
        generated.append(next_id)
        ids = torch.cat([ids, torch.tensor([next_id], device=device)])
    return generated


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--tokenizer-dir", default=None, help="default: the one recorded in the checkpoint")
    p.add_argument("--prompt", default="")
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--num-samples", type=int, default=1)
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)
    model, config = load_model(args.checkpoint, args.device)
    tokenizer_dir = args.tokenizer_dir or config.get("tokenizer_dir")
    if tokenizer_dir is None:
        raise SystemExit("checkpoint has no tokenizer_dir recorded; pass --tokenizer-dir")
    tokenizer = Tokenizer.from_files(
        os.path.join(tokenizer_dir, "vocab.json"), os.path.join(tokenizer_dir, "merges.txt"), ["<|endoftext|>"]
    )
    eos_id = tokenizer.special_to_id["<|endoftext|>"]
    # An empty prompt starts from a document boundary, like the start of a training document.
    prompt_ids = tokenizer.encode(args.prompt) if args.prompt else [eos_id]

    for i in range(args.num_samples):
        out = generate(model, prompt_ids, args.max_new_tokens, args.temperature, args.top_p, eos_id)
        if args.num_samples > 1:
            print(f"--- sample {i + 1} ({len(out)} tokens) ---")
        print(args.prompt + tokenizer.decode(out))


if __name__ == "__main__":
    main()
