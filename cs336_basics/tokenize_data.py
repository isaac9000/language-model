"""Encode a text corpus into a flat uint16 token-ID file for training.

The corpus is split at <|endoftext|> boundaries (so chunks encode independently
with identical results) and chunks are encoded in parallel. The output is raw
uint16, to be opened with np.memmap(path, dtype=np.uint16, mode="r").

    uv run python -m cs336_basics.tokenize_data --tokenizer-dir artifacts/tokenizers/tinystories-10k \
        --input data/TinyStoriesV2-GPT4-train.txt --output data/tinystories-train.bin
"""

import argparse
import os
import time
from multiprocessing import Pool

import numpy as np

from cs336_basics.pretokenization_example import find_chunk_boundaries
from cs336_basics.tokenizer import Tokenizer

_tokenizer: Tokenizer | None = None


def _init_worker(tokenizer_dir: str, special_tokens: list[str]) -> None:
    global _tokenizer
    _tokenizer = Tokenizer.from_files(
        os.path.join(tokenizer_dir, "vocab.json"), os.path.join(tokenizer_dir, "merges.txt"), special_tokens
    )


def _encode_range(job: tuple[str, int, int]) -> np.ndarray:
    path, start, end = job
    with open(path, "rb") as f:
        f.seek(start)
        text = f.read(end - start).decode("utf-8", errors="replace")
    return np.array(_tokenizer.encode(text), dtype=np.uint16)


def tokenize_file(
    tokenizer_dir: str, input_path: str, output_path: str, special_tokens: list[str], num_workers: int | None = None
) -> int:
    num_workers = num_workers or os.cpu_count() or 4
    _init_worker(tokenizer_dir, special_tokens)
    # uint16 holds IDs < 65536, which covers both the 10K and 32K vocabularies.
    assert max(_tokenizer.vocab) < 2**16, "vocab too large for uint16"

    with open(input_path, "rb") as f:
        file_size = os.fstat(f.fileno()).st_size
        # ~16MB chunks: small enough to balance load and bound per-worker memory.
        boundaries = find_chunk_boundaries(f, max(num_workers, file_size // (16 * 1024 * 1024)), b"<|endoftext|>")
    jobs = [(input_path, s, e) for s, e in zip(boundaries[:-1], boundaries[1:])]

    start_time = time.time()
    total_tokens = 0
    tmp_path = output_path + ".tmp"
    with (
        open(tmp_path, "wb") as out,
        Pool(num_workers, initializer=_init_worker, initargs=(tokenizer_dir, special_tokens)) as pool,
    ):
        # imap (not imap_unordered) keeps chunks in corpus order.
        for i, ids in enumerate(pool.imap(_encode_range, jobs)):
            out.write(ids.tobytes())
            total_tokens += len(ids)
            if (i + 1) % 20 == 0 or i + 1 == len(jobs):
                elapsed = time.time() - start_time
                done = boundaries[i + 1] - boundaries[0]
                print(f"  {i + 1}/{len(jobs)} chunks, {done / elapsed / 1e6:.1f} MB/s", flush=True)
    # Rename only once complete, so a crashed run never leaves a truncated .bin behind.
    os.replace(tmp_path, output_path)

    elapsed = time.time() - start_time
    print(
        f"{input_path}: {total_tokens:,} tokens, {file_size / total_tokens:.2f} bytes/token, "
        f"{elapsed:.0f}s ({file_size / elapsed / 1e6:.1f} MB/s) -> {output_path}"
    )
    return total_tokens


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tokenizer-dir", required=True, help="directory with vocab.json and merges.txt")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--special-tokens", nargs="*", default=["<|endoftext|>"])
    parser.add_argument("--num-workers", type=int, default=None)
    args = parser.parse_args()
    tokenize_file(args.tokenizer_dir, args.input, args.output, args.special_tokens, args.num_workers)
