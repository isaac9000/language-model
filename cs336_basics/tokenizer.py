"""Byte-level BPE tokenizer: encodes text to token IDs and decodes them back.

Vocab and merges are serialized in the GPT-2 format (vocab.json mapping token
string -> id, merges.txt with one "a b" pair per line), where each byte is
remapped to a printable unicode character so the files are human-readable.
"""

import json
import os
from collections.abc import Iterable, Iterator

import regex as re

from cs336_basics.pretokenization_example import PAT

_PAT = re.compile(PAT)
_WHITESPACE = re.compile(r"\s")


def bytes_to_unicode() -> dict[int, str]:
    """GPT-2's reversible byte -> printable-character map (bytes that are already
    printable map to themselves; the rest are shifted to code points >= 256)."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


def save_vocab_and_merges(
    vocab: dict[int, bytes], merges: list[tuple[bytes, bytes]], vocab_path: str | os.PathLike, merges_path: str | os.PathLike
) -> None:
    byte_encoder = bytes_to_unicode()

    def to_str(b: bytes) -> str:
        return "".join(byte_encoder[x] for x in b)

    with open(vocab_path, "w", encoding="utf-8") as f:
        json.dump({to_str(token): idx for idx, token in vocab.items()}, f, ensure_ascii=False, indent=0)
    with open(merges_path, "w", encoding="utf-8") as f:
        for a, b in merges:
            f.write(f"{to_str(a)} {to_str(b)}\n")


def load_vocab_and_merges(
    vocab_path: str | os.PathLike, merges_path: str | os.PathLike
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    byte_decoder = {c: b for b, c in bytes_to_unicode().items()}

    def to_bytes(s: str) -> bytes:
        return bytes(byte_decoder[c] for c in s)

    with open(vocab_path, encoding="utf-8") as f:
        vocab = {idx: to_bytes(token) for token, idx in json.load(f).items()}
    merges = []
    with open(merges_path, encoding="utf-8") as f:
        for line in f:
            # The remapped alphabet has no space character, so a single split is unambiguous.
            parts = line.rstrip("\n").split(" ")
            if len(parts) == 2:
                merges.append((to_bytes(parts[0]), to_bytes(parts[1])))
    return vocab, merges


class Tokenizer:
    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str] | None = None,
    ):
        self.vocab = dict(vocab)
        self.byte_to_id = {token: idx for idx, token in self.vocab.items()}
        # Append any special tokens the vocab doesn't already contain.
        self.special_tokens = list(special_tokens or [])
        for token in self.special_tokens:
            token_bytes = token.encode("utf-8")
            if token_bytes not in self.byte_to_id:
                new_id = max(self.vocab) + 1 if self.vocab else 0
                self.vocab[new_id] = token_bytes
                self.byte_to_id[token_bytes] = new_id
        self.special_to_id = {token: self.byte_to_id[token.encode("utf-8")] for token in self.special_tokens}

        # A merge's rank is its creation order; lower ranks are applied first.
        self.merge_ranks = {pair: rank for rank, pair in enumerate(merges)}

        # Longest-first alternation so overlapping specials (e.g. "<|eot|><|eot|>"
        # vs "<|eot|>") match the longest one; the capture group keeps them in re.split.
        if self.special_tokens:
            alternation = "|".join(re.escape(t) for t in sorted(self.special_tokens, key=len, reverse=True))
            self._special_pattern = re.compile(f"({alternation})")
        else:
            self._special_pattern = None

        # Pre-token string -> token IDs. Natural text repeats pre-tokens heavily,
        # so this skips almost all of the merge work.
        self._cache: dict[str, list[int]] = {}

    @classmethod
    def from_files(
        cls,
        vocab_filepath: str | os.PathLike,
        merges_filepath: str | os.PathLike,
        special_tokens: list[str] | None = None,
    ) -> "Tokenizer":
        vocab, merges = load_vocab_and_merges(vocab_filepath, merges_filepath)
        return cls(vocab, merges, special_tokens)

    def _bpe(self, pretoken: str) -> list[int]:
        parts = [bytes([b]) for b in pretoken.encode("utf-8")]
        ranks = self.merge_ranks
        while len(parts) > 1:
            # The earliest-created merge present in this pre-token goes next.
            best_rank, best_pair = None, None
            for pair in zip(parts, parts[1:]):
                rank = ranks.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank, best_pair = rank, pair
            if best_pair is None:
                break
            # Merge every (non-overlapping, left-to-right) occurrence of that pair.
            first, second = best_pair
            merged = []
            i = 0
            while i < len(parts):
                if i < len(parts) - 1 and parts[i] == first and parts[i + 1] == second:
                    merged.append(first + second)
                    i += 2
                else:
                    merged.append(parts[i])
                    i += 1
            parts = merged
        return [self.byte_to_id[p] for p in parts]

    def _encode_ordinary(self, text: str, ids: list[int]) -> None:
        """Encode text known to contain no special tokens, appending to ids."""
        cache = self._cache
        for match in _PAT.finditer(text):
            pretoken = match.group(0)
            token_ids = cache.get(pretoken)
            if token_ids is None:
                token_ids = self._bpe(pretoken)
                cache[pretoken] = token_ids
            ids.extend(token_ids)

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        if self._special_pattern is None:
            self._encode_ordinary(text, ids)
            return ids
        # re.split with a capture group alternates [text, special, text, special, ...].
        for i, segment in enumerate(self._special_pattern.split(text)):
            if i % 2 == 1:
                ids.append(self.special_to_id[segment])
            elif segment:
                self._encode_ordinary(segment, ids)
        return ids

    @staticmethod
    def _safe_split_point(buffer: str) -> int:
        """Last index p where buffer[p-1] is non-whitespace and buffer[p] is whitespace.

        No GPT-2 pre-token contains whitespace after a non-whitespace character, so
        encoding buffer[:p] and buffer[p:] separately gives the same IDs as encoding
        the whole buffer. (Assumes special tokens contain no whitespace.) Returns 0
        if there is no such point yet.
        """
        for p in range(len(buffer) - 1, 0, -1):
            if _WHITESPACE.match(buffer, p) and not _WHITESPACE.match(buffer, p - 1):
                return p
        return 0

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        """Lazily encode a stream of strings (e.g. a file handle) in constant memory.

        Chunks are buffered and flushed only at safe split points, so a pre-token
        or special token straddling two chunks is never split.
        """
        buffer = ""
        for chunk in iterable:
            buffer += chunk
            split = self._safe_split_point(buffer)
            if split:
                yield from self.encode(buffer[:split])
                buffer = buffer[split:]
        if buffer:
            yield from self.encode(buffer)

    def decode(self, ids: list[int]) -> str:
        # Arbitrary ID sequences may not form valid UTF-8; malformed bytes become U+FFFD.
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")
