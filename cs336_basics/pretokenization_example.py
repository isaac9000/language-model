import argparse
import heapq
import os
import time
from collections import Counter
from multiprocessing import Pool
from typing import BinaryIO

import regex as re

PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.
    """
    assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"

    # Get total file size in bytes
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks

    # Initial guesses for chunk boundary locations, uniformly spaced
    # Chunks start on previous index, don't include last index
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096  # Read ahead by 4k bytes at a time

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)  # Start at boundary guess
        while True:
            mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

            # If EOF, this boundary should be at the end of the file
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            # Find the special token in the mini chunk
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
    return sorted(set(chunk_boundaries))

'''
## Usage
with open(..., "rb") as f:
    num_processes = 4
    boundaries = find_chunk_boundaries(f, num_processes, b"<|endoftext|>")

    # The following is a serial implementation, but you can parallelize this
    # by sending each start/end pair to a set of processes.
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        f.seek(start)
        chunk = f.read(end - start).decode("utf-8", errors="ignore")
        # Run pre-tokenization on your chunk and store the counts for each pre-token
'''

def process_chunk(
        input_path: str,
        start: int,
        end: int,
        special_tokens: list[str],
) -> dict[tuple, int]:
    # count pretoken strings first, then convert only the unique ones to byte tuples
    # (converting every occurrence is the expensive part on big corpora)
    str_freq = Counter()

    with open(input_path, "rb") as f:
        f.seek(start)
        chunk = f.read(end - start).decode("utf-8", errors="ignore")
        # Run pre-tokenization on your chunk and store the counts for each pre-token
        if special_tokens:
            pattern = "|".join(re.escape(w) for w in sorted(special_tokens, key=len, reverse=True))
            chunk_no_special = re.split(pattern, chunk)
        else:
            # an empty pattern would split between every character
            chunk_no_special = [chunk]

        for segment in chunk_no_special:
            str_freq.update(m.group(0) for m in re.finditer(PAT, segment))

    local_pretoken_freq = {}
    for pretoken, freq in str_freq.items():
        byte_tuple = tuple(bytes([b]) for b in pretoken.encode("utf-8"))
        local_pretoken_freq[byte_tuple] = local_pretoken_freq.get(byte_tuple, 0) + freq
    return local_pretoken_freq


def _process_chunk_job(job: tuple) -> dict[tuple, int]:
    return process_chunk(*job)


class _ReversedPair:
    """Heap key that inverts pair ordering, so heapq's min-heap pops the
    lexicographically *greatest* pair first among equal counts."""

    __slots__ = ("pair",)

    def __init__(self, pair: tuple[bytes, bytes]):
        self.pair = pair

    def __lt__(self, other: "_ReversedPair") -> bool:
        return self.pair > other.pair

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _ReversedPair) and self.pair == other.pair


def bpe_trainer(
        input_path: str,
        vocab_size: int,
        special_tokens: list[str],
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    
    vocab = {}
    pretoken_freq = {}
    pair_freq = {}
    pair_to_pretoken = {}
    merges = []

    for i in range(256):
        vocab[i] = bytes([i])

    for i in range(len(special_tokens)):
        vocab[256+i] = special_tokens[i].encode("utf-8")
    
    
    num_processes = os.cpu_count() or 4
    with open(input_path, "rb") as f:
        # many ~64MB chunks rather than one per process, so a multi-GB corpus
        # never has a whole quarter of the file decoded in memory per worker
        file_size = os.fstat(f.fileno()).st_size
        num_chunks = max(num_processes, file_size // (64 * 1024 * 1024))
        boundaries = find_chunk_boundaries(f, num_chunks, b"<|endoftext|>")

    chunk_jobs = [(input_path, start, end, special_tokens) for start, end in zip(boundaries[:-1], boundaries[1:])]

    # put the results together to pretoken_freq as each chunk finishes
    with Pool(num_processes) as pool:
        for result in pool.imap_unordered(_process_chunk_job, chunk_jobs):
            for k, v in result.items():
                pretoken_freq[k] = pretoken_freq.get(k, 0) + v

    '''
        # The following is a serial implementation, but you can parallelize this
        # by sending each start/end pair to a set of processes.
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            f.seek(start)
            chunk = f.read(end - start).decode("utf-8", errors="ignore")
            # Run pre-tokenization on your chunk and store the counts for each pre-token 
            special_tokens.sort(key=len, reverse=True)
            pattern = "|".join(re.escape(w) for w in special_tokens)
            chunk_no_special = re.split(pattern, chunk)
            
            for segment in chunk_no_special:
                pretokens_idx = re.finditer(PAT, segment)
                for pretoken in pretokens_idx:
                    byte_tuple = tuple(
                                    bytes([b]) for b in pretoken.group(0).encode("utf-8")
                    )
                    if byte_tuple in pretoken_freq:
                        pretoken_freq[byte_tuple] += 1
                    else:
                        pretoken_freq[byte_tuple] = 1
    '''


    
    # initialize pair_freq and pair_to_pretoken
    # change the pretokens to lists for merge, add separate list for their frequencies
    pretoken_list = []
    pretoken_freq_list = []
    dic_idx = 0
    for byte_tuple, freq in pretoken_freq.items():
        for i in range(len(byte_tuple)-1):
            if (byte_tuple[i], byte_tuple[i+1]) in pair_freq:
                pair_freq[(byte_tuple[i], byte_tuple[i+1])] += pretoken_freq[byte_tuple]
            else:
                pair_freq[(byte_tuple[i], byte_tuple[i+1])] = pretoken_freq[byte_tuple]
            if (byte_tuple[i], byte_tuple[i+1]) in pair_to_pretoken:
                pair_to_pretoken[(byte_tuple[i], byte_tuple[i+1])].add(dic_idx)
            else:
                pair_to_pretoken[(byte_tuple[i], byte_tuple[i+1])] = {dic_idx}
        dic_idx += 1
        pretoken_list.append(list(byte_tuple))
        pretoken_freq_list.append(freq)

    
    # time to merge
    
    vocab_len = len(vocab)
    merges = []

    # max-heap of (-count, pair) with lazy deletion: whenever a pair's count
    # changes we push a fresh entry, and stale entries are skipped on pop
    heap = [(-freq, _ReversedPair(pair)) for pair, freq in pair_freq.items()]
    heapq.heapify(heap)

    while vocab_len < vocab_size:
        # find the largest pair
        next_merge = None
        while heap:
            neg_freq, rev = heapq.heappop(heap)
            if pair_freq.get(rev.pair, 0) == -neg_freq:
                next_merge = rev.pair
                break
        if next_merge is None or pair_freq[next_merge] <= 0:
            break
        merges.append(next_merge)
        # pairs whose count changes during this merge, re-pushed onto the heap at the end
        touched = set()
        vocab[vocab_len] = b''.join(next_merge)
        set_to_check = pair_to_pretoken[next_merge].copy()
      

        # merge in pretoken_list by checking only the pretokens that contain the merge
        for idx in set_to_check:

            #set of tuples
            pairs_to_check = set()

            needs_merge = pretoken_list[idx]
            
            i = 0
            while i < (len(needs_merge) - 1):
                # finds the pair
                if needs_merge[i] == next_merge[0] and needs_merge[i+1] == next_merge[1]:
                    
                    # front
                    if i > 0:
                        # remove pair frequency
                        pair_freq[(needs_merge[i-1], needs_merge[i])] -= pretoken_freq_list[idx]
                        touched.add((needs_merge[i-1], needs_merge[i]))
                        
                        # this pair needs checking for potential removal pair_to_pretoken
                        pairs_to_check.add((needs_merge[i-1], needs_merge[i]))

                        # add new pairs for pair_to_pretoken
                        if (needs_merge[i-1], b''.join(next_merge)) in pair_to_pretoken:
                            pair_to_pretoken[(needs_merge[i-1], b''.join(next_merge))].add(idx)
                        else:
                            pair_to_pretoken[(needs_merge[i-1], b''.join(next_merge))] = {idx}
                        
                        # add pair frequency
                        if (needs_merge[i-1], b''.join(next_merge)) in pair_freq: 
                            pair_freq[(needs_merge[i-1], b''.join(next_merge))] += pretoken_freq_list[idx]
                        else:
                            pair_freq[(needs_merge[i-1], b''.join(next_merge))] = pretoken_freq_list[idx]
                        touched.add((needs_merge[i-1], b''.join(next_merge)))
                    
                    # back
                    if i < len(needs_merge) - 2:

                        # remove pair frequency
                        pair_freq[(needs_merge[i+1], needs_merge[i+2])] -= pretoken_freq_list[idx]
                        touched.add((needs_merge[i+1], needs_merge[i+2]))
                        
                        # this pair needs checking for potential remove pai_to_pretoken
                        pairs_to_check.add((needs_merge[i+1], needs_merge[i+2]))

                        # add new pairs for pair_to_pretoken
                        if (b''.join(next_merge), needs_merge[i+2]) in pair_to_pretoken:
                            pair_to_pretoken[(b''.join(next_merge), needs_merge[i+2])].add(idx)
                        else:
                            pair_to_pretoken[(b''.join(next_merge), needs_merge[i+2])] = {idx}

                        # add pair frequency
                        if (b''.join(next_merge), needs_merge[i+2]) in pair_freq:
                            pair_freq[(b''.join(next_merge), needs_merge[i+2])] += pretoken_freq_list[idx]
                        else:
                            pair_freq[(b''.join(next_merge), needs_merge[i+2])] = pretoken_freq_list[idx]
                        touched.add((b''.join(next_merge), needs_merge[i+2]))
                

                    # update the pretoken in pretoken_freq
                    needs_merge[i] = b''.join(next_merge)
                    needs_merge.pop(i+1)

                    # pretoken_list[idx] = needs_merge
                else:
                    i += 1
            
            # remove this index from the pair that is merged

            pair_to_pretoken[next_merge].discard(idx)
            
            # check the pairs that are uncertain by looping through the updated pretoken
            for i in range(len(needs_merge)-1):                
                if (needs_merge[i], needs_merge[i+1]) in pairs_to_check:
                    pairs_to_check.discard((needs_merge[i], needs_merge[i+1]))            
            
            # remove the pairs no longer existing for pair_to_pretoken
            for pair in pairs_to_check:
                pair_to_pretoken[pair].discard(idx)


        # assert pair_freq[next_merge] = 0
        
        # clearly this merged tuple should have 0 freq after merging.
        pair_freq[next_merge] = 0
        touched.discard(next_merge)
        for pair in touched:
            heapq.heappush(heap, (-pair_freq[pair], _ReversedPair(pair)))
        vocab_len += 1

    return vocab, merges



if __name__ == "__main__":
    from cs336_basics.tokenizer import save_vocab_and_merges

    parser = argparse.ArgumentParser(description="Train a byte-level BPE tokenizer.")
    parser.add_argument("--input", required=True, help="training text file")
    parser.add_argument("--vocab-size", type=int, required=True)
    parser.add_argument("--special-tokens", nargs="*", default=["<|endoftext|>"])
    parser.add_argument("--out-dir", required=True, help="writes vocab.json and merges.txt here")
    args = parser.parse_args()

    start_time = time.time()
    vocab, merges = bpe_trainer(args.input, args.vocab_size, args.special_tokens)
    print(f"trained {len(vocab)} tokens / {len(merges)} merges in {time.time() - start_time:.1f}s")

    os.makedirs(args.out_dir, exist_ok=True)
    save_vocab_and_merges(vocab, merges, os.path.join(args.out_dir, "vocab.json"), os.path.join(args.out_dir, "merges.txt"))
    longest = max(vocab.values(), key=len)
    print(f"longest token ({len(longest)} bytes): {longest!r}")

