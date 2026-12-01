"""
best_fit_packing.py

A small, readable implementation of the two ways to turn a pile of documents
into fixed length training sequences, as compared in:

    Ding et al., "Fewer Truncations Improve Language Modeling", ICML 2024.

    1. Concatenation (the standard baseline): glue every document into one long
       token stream, then cut the stream every L tokens. No padding, but many
       documents get cut in two.

    2. Best-fit Packing (the paper's method): only cut documents that are longer
       than L. Then fit the resulting pieces ("chunks") whole into sequences
       using the Best-Fit-Decreasing bin packing heuristic.

We never need real tokens to study packing. A document is fully described by
its LENGTH in tokens, so everything here works on lists of integers. This also
keeps the code fast enough to run on hundreds of thousands of documents.

Data model used throughout
--------------------------
    Chunk    = (doc_id, start, end)   a slice [start, end) of one document
    Sequence = list[Chunk]            one training example of at most L tokens

Run this file directly for a demo:
    python code/best_fit_packing.py
"""

from __future__ import annotations

import math
import random
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

Chunk = Tuple[int, int, int]  # (doc_id, start, end)
Sequence = List[Chunk]


# ---------------------------------------------------------------------------
# Baseline: concatenate then split
# ---------------------------------------------------------------------------

def concatenate_then_split(doc_lengths: List[int], L: int) -> List[Sequence]:
    """
    The standard approach. Lay every document end to end in one stream and cut
    the stream into windows of exactly L tokens.

    A document is "truncated" whenever a window boundary falls inside it, so
    its tokens end up in two (or more) different training sequences that can
    never attend to each other.

    Example with L = 8 and documents of length [14, 7, 5, 2, 3]:

        stream:  AAAAAAAA|AAAAAABB|BBBBBCCC|CCDDEEE
        window:     0        1        2       3

    Documents A, B and C are all cut. (Only A had to be, since it is longer
    than 8.) The last window has 7 tokens; real pipelines either pad it or
    carry the leftover into the next epoch.
    """
    sequences: List[Sequence] = []
    current: Sequence = []
    space_left = L

    for doc_id, length in enumerate(doc_lengths):
        start = 0
        while start < length:
            take = min(space_left, length - start)
            current.append((doc_id, start, start + take))
            start += take
            space_left -= take
            if space_left == 0:          # window is full: close it
                sequences.append(current)
                current, space_left = [], L

    if current:                          # final partial window
        sequences.append(current)
    return sequences


# ---------------------------------------------------------------------------
# Best-fit Packing, step 1: split only what must be split
# ---------------------------------------------------------------------------

def chunk_documents(doc_lengths: List[int], L: int) -> List[Chunk]:
    """
    Cut every document into pieces of at most L tokens.

    A document of length <= L stays whole (one chunk). A document of length
    14 with L = 8 becomes chunks of 8 and 6. This is the minimum truncation
    possible: the model physically cannot see more than L tokens at once.
    """
    chunks: List[Chunk] = []
    for doc_id, length in enumerate(doc_lengths):
        for start in range(0, length, L):
            chunks.append((doc_id, start, min(start + L, length)))
    return chunks


def chunk_len(chunk: Chunk) -> int:
    return chunk[2] - chunk[1]


def sort_decreasing(chunks: List[Chunk], L: int) -> List[Chunk]:
    """
    Sort chunks from longest to shortest using counting sort.

    Every chunk length is an integer in [1, L], so we can drop each chunk into
    one of L buckets and read the buckets back from L down to 1. This costs
    O(N + L) instead of the O(N log N) of a general sort.
    """
    buckets: List[List[Chunk]] = [[] for _ in range(L + 1)]
    for c in chunks:
        buckets[chunk_len(c)].append(c)
    out: List[Chunk] = []
    for length in range(L, 0, -1):
        out.extend(buckets[length])
    return out


# ---------------------------------------------------------------------------
# Best-fit Packing, step 2a: the plain Best-Fit-Decreasing heuristic
# ---------------------------------------------------------------------------

def best_fit_decreasing_simple(chunks: List[Chunk], L: int) -> List[Sequence]:
    """
    Best-Fit-Decreasing (BFD), written the obvious way (Algorithm 1 in the
    paper). Good for understanding, too slow for billions of documents.

    For each chunk, longest first:
        look at every open sequence ("bin") that still has room for it,
        pick the one with the LEAST room left (the tightest fit),
        if none has room, open a new sequence.

    Why "tightest fit"? It saves the roomy bins for the big chunks still to
    come, which is what keeps the total number of sequences close to optimal.

    Cost: O(N * number_of_bins), roughly quadratic.
    """
    bins: List[Sequence] = []
    remaining: List[int] = []            # remaining[b] = free tokens in bin b

    for c in sort_decreasing(chunks, L):
        w = chunk_len(c)
        best_bin, best_room = -1, L + 1
        for b, room in enumerate(remaining):
            if w <= room < best_room:     # fits, and is tighter than best so far
                best_bin, best_room = b, room
        if best_bin == -1:               # nothing fits: open a new bin
            bins.append([])
            remaining.append(L)
            best_bin = len(bins) - 1
        bins[best_bin].append(c)
        remaining[best_bin] -= w
    return bins


# ---------------------------------------------------------------------------
# Best-fit Packing, step 2b: the paper's fast version (segment tree)
# ---------------------------------------------------------------------------

class CapacityTree:
    """
    A max segment tree over the capacities 1..L (Section 3.1, Appendix B).

    Key idea from the paper: BFD only cares about HOW MUCH room a bin has, not
    WHICH bin it is. Two bins with 5 tokens of room are interchangeable. So
    instead of tracking millions of bins, we track at most L distinct
    "room sizes", and the tree has only L leaves no matter how big N is.

    Leaf i holds the value i if at least one open bin has exactly i tokens of
    room, and 0 otherwise. Every internal node holds the max of its children.

    Query "smallest room >= w": start at the root; at each node, go LEFT if
    the left child's max is >= w (a fitting room exists on the smaller side),
    otherwise go RIGHT. The leaf we land on is the best fit. Cost O(log L).
    """

    def __init__(self, L: int):
        self.L = L
        self.size = 1
        while self.size < L:
            self.size *= 2
        self.tree = [0] * (2 * self.size)  # index 1 is the root

    def _leaf(self, capacity: int) -> int:
        return self.size + capacity - 1    # capacity 1 is the leftmost leaf

    def set(self, capacity: int, available: bool) -> None:
        """Mark whether some bin has exactly `capacity` room, then fix parents."""
        pos = self._leaf(capacity)
        self.tree[pos] = capacity if available else 0
        pos //= 2
        while pos >= 1:
            self.tree[pos] = max(self.tree[2 * pos], self.tree[2 * pos + 1])
            pos //= 2

    def best_fit(self, w: int) -> int:
        """Return the smallest available capacity >= w (0 if none)."""
        if self.tree[1] < w:
            return 0
        pos = 1
        while pos < self.size:
            pos = 2 * pos if self.tree[2 * pos] >= w else 2 * pos + 1
        return self.tree[pos]


def best_fit_decreasing_fast(chunks: List[Chunk], L: int) -> List[Sequence]:
    """
    Optimized BFD from the paper. Same decisions as the simple version (up to
    which of several equally tight bins gets picked), but each chunk is placed
    in O(log L) time, so the whole run is O(N log L), linear in data size.

    Three structures, matching Appendix B of the paper:
        bins             bin id -> chunks in it         (bin-to-items table)
        space_to_bins    room size -> bin ids with it   (space-to-bins table)
        tree             which room sizes exist now     (segment tree)
    """
    tree = CapacityTree(L)
    tree.set(L, True)     # an empty bin of full size is always available
    bins: List[Sequence] = []
    space_to_bins = defaultdict(list)

    for c in sort_decreasing(chunks, L):
        w = chunk_len(c)
        room = tree.best_fit(w)            # always succeeds because w <= L

        if room == L:                      # tightest fit is a brand new bin
            bins.append([])
            b = len(bins) - 1
        else:                              # reuse an existing bin
            b = space_to_bins[room].pop()
            if not space_to_bins[room]:    # no bins left with this room size
                tree.set(room, False)

        bins[b].append(c)
        new_room = room - w
        if new_room > 0:                   # bin still has space: re-register it
            space_to_bins[new_room].append(b)
            tree.set(new_room, True)
    return bins


def best_fit_packing(doc_lengths: List[int], L: int, fast: bool = True) -> List[Sequence]:
    """The full method: chunk, then pack with BFD."""
    chunks = chunk_documents(doc_lengths, L)
    pack = best_fit_decreasing_fast if fast else best_fit_decreasing_simple
    return pack(chunks, L)


# ---------------------------------------------------------------------------
# Attention mask: how a packed sequence connects to the transformer
# ---------------------------------------------------------------------------

def document_attention_mask(sequence: Sequence, L: int | None = None) -> np.ndarray:
    """
    Build the attention mask for one training sequence.

    A normal decoder uses a causal mask: token i may look at tokens j <= i.
    In a packed sequence we ALSO forbid looking across a chunk boundary, so
    each chunk behaves exactly as if it were trained alone. The result is a
    block diagonal of small causal triangles:

        chunk lengths [3, 2]  ->   1 . . . .
                                   1 1 . . .
                                   1 1 1 . .
                                   . . . 1 .
                                   . . . 1 1

    mask[i, j] == True means "query token i may attend to key token j".
    Padding positions (if L is given and the sequence is short) attend to
    nothing and are ignored by the loss.

    Note: the paper keeps ordinary position ids (0..L-1) for the whole
    sequence. With rotary embeddings (RoPE) only relative distance matters,
    so restarting positions at each chunk is unnecessary.
    """
    lengths = [chunk_len(c) for c in sequence]
    n = sum(lengths) if L is None else L
    mask = np.zeros((n, n), dtype=bool)
    start = 0
    for length in lengths:
        end = start + length
        mask[start:end, start:end] = np.tril(np.ones((length, length), dtype=bool))
        start = end
    return mask


def causal_mask(n: int) -> np.ndarray:
    """The standard decoder mask, for comparison."""
    return np.tril(np.ones((n, n), dtype=bool))


# ---------------------------------------------------------------------------
# Measuring the result
# ---------------------------------------------------------------------------

@dataclass
class PackingStats:
    num_docs: int
    num_sequences: int
    total_tokens: int
    padding_tokens: int
    truncated_docs: int        # documents whose tokens are spread over >1 sequence
    unnecessary_truncations: int  # truncated docs that were short enough to fit whole
    truncation_events: int     # total number of cuts (a doc cut into 3 pieces = 2 cuts)
    L: int

    @property
    def padding_pct(self) -> float:
        return 100.0 * self.padding_tokens / (self.num_sequences * self.L)

    def summary(self) -> str:
        return (f"{self.num_sequences:>9,} sequences | "
                f"{self.padding_tokens:>9,} pad tokens | "
                f"{self.truncated_docs:>7,} docs truncated "
                f"({self.unnecessary_truncations:,} unnecessary)")


def packing_stats(sequences: List[Sequence], doc_lengths: List[int], L: int) -> PackingStats:
    """
    Count what the paper cares about: how many sequences (training cost), how
    much padding (wasted compute), and how many documents got cut.
    """
    pieces_per_doc = defaultdict(int)
    for seq in sequences:
        for doc_id, _, _ in seq:
            pieces_per_doc[doc_id] += 1

    truncated = [d for d, k in pieces_per_doc.items() if k > 1]
    total_tokens = sum(doc_lengths)
    stats = PackingStats(
        num_docs=len(doc_lengths),
        num_sequences=len(sequences),
        total_tokens=total_tokens,
        padding_tokens=len(sequences) * L - total_tokens,
        truncated_docs=len(truncated),
        unnecessary_truncations=sum(1 for d in truncated if doc_lengths[d] <= L),
        truncation_events=sum(k - 1 for k in pieces_per_doc.values()),
        L=L,
    )
    return stats


def check_valid(sequences: List[Sequence], doc_lengths: List[int], L: int) -> None:
    """Raise if any sequence overflows or any token is lost or duplicated."""
    covered = defaultdict(list)
    for seq in sequences:
        assert sum(chunk_len(c) for c in seq) <= L, "sequence longer than L"
        for doc_id, s, e in seq:
            covered[doc_id].append((s, e))
    for doc_id, length in enumerate(doc_lengths):
        spans = sorted(covered[doc_id])
        pos = 0
        for s, e in spans:
            assert s == pos, f"doc {doc_id}: gap or overlap at {pos}"
            pos = e
        assert pos == length, f"doc {doc_id}: covered {pos} of {length} tokens"


# ---------------------------------------------------------------------------
# Synthetic data that looks like a web corpus
# ---------------------------------------------------------------------------

def sample_doc_lengths(n: int, median: int = 500, sigma: float = 1.1,
                       max_len: int = 32_000, seed: int = 0) -> List[int]:
    """
    Draw document lengths from a log-normal distribution: most documents are
    short, with a long tail. This matches the shape of the dashed
    "num_docs" curves in Figure 4 of the paper (RefinedWeb and the Stack).
    The exact numbers are illustrative, not fitted to those datasets.
    """
    rng = np.random.default_rng(seed)
    x = rng.lognormal(mean=math.log(median), sigma=sigma, size=n)
    return [int(v) for v in np.clip(np.round(x), 1, max_len)]


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

def _show_sequences(name: str, sequences: List[Sequence], L: int) -> None:
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    print(f"  {name}")
    for i, seq in enumerate(sequences):
        row = "".join(letters[d % 26] * (e - s) for d, s, e in seq)
        print(f"    seq {i}: {row.ljust(L, '.')}")


def demo() -> None:
    print("=" * 72)
    print("1) The toy example from Figure 1 of the paper (L = 8)")
    print("=" * 72)
    docs, L = [14, 7, 5, 2, 3], 8
    print(f"  document lengths: {docs}  (A=14, B=7, C=5, D=2, E=3; '.' = padding)\n")
    for name, seqs in [("Concatenation", concatenate_then_split(docs, L)),
                       ("Best-fit Packing", best_fit_packing(docs, L))]:
        _show_sequences(name, seqs, L)
        st = packing_stats(seqs, docs, L)
        noun = "document" if st.truncated_docs == 1 else "documents"
        print(f"    -> {st.num_sequences} sequences, {st.truncated_docs} {noun} truncated\n")

    print("=" * 72)
    print("2) A web-like corpus of 200,000 documents")
    print("=" * 72)
    docs = sample_doc_lengths(200_000)
    print(f"  median length {int(np.median(docs))} tokens, "
          f"{sum(docs):,} tokens total\n")
    for L in (2048, 8192):
        concat = concatenate_then_split(docs, L)
        packed = best_fit_packing(docs, L)
        check_valid(concat, docs, L)
        check_valid(packed, docs, L)
        sc, sp = packing_stats(concat, docs, L), packing_stats(packed, docs, L)
        extra = 100 * (sp.num_sequences - sc.num_sequences) / sc.num_sequences
        print(f"  L = {L}")
        print(f"    Concatenation    {sc.summary()}")
        print(f"    Best-fit Packing {sp.summary()}")
        print(f"    -> packing needs {extra:+.4f}% sequences and removes "
              f"{sc.unnecessary_truncations:,} unnecessary truncations\n")

    print("=" * 72)
    print("3) Simple BFD vs segment tree BFD (same answer, different speed)")
    print("=" * 72)
    L = 2048
    for n in (2_000, 8_000):
        docs = sample_doc_lengths(n, seed=1)
        chunks = chunk_documents(docs, L)
        t0 = time.perf_counter(); a = best_fit_decreasing_simple(chunks, L)
        t1 = time.perf_counter(); b = best_fit_decreasing_fast(chunks, L)
        t2 = time.perf_counter()
        same = sorted(sum(chunk_len(c) for c in s) for s in a) == \
               sorted(sum(chunk_len(c) for c in s) for s in b)
        print(f"  {n:>6,} docs: simple {t1 - t0:6.3f}s  fast {t2 - t1:6.3f}s  "
              f"bins {len(a)} vs {len(b)}  identical fill levels: {same}")
    docs = sample_doc_lengths(1_000_000, seed=2)
    t0 = time.perf_counter(); seqs = best_fit_packing(docs, L)
    print(f"  1,000,000 docs with the fast version: {time.perf_counter() - t0:.1f}s "
          f"({len(seqs):,} sequences)")


if __name__ == "__main__":
    random.seed(0)
    demo()
