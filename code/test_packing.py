"""
Tests for best_fit_packing.py.  Run with:  python -m pytest code -q
"""

import numpy as np
import pytest

from best_fit_packing import (
    CapacityTree, best_fit_decreasing_fast, best_fit_decreasing_simple,
    best_fit_packing, check_valid, chunk_documents, chunk_len,
    concatenate_then_split, document_attention_mask, packing_stats,
    sample_doc_lengths,
)

FIG1_DOCS, FIG1_L = [14, 7, 5, 2, 3], 8


def fill_levels(seqs):
    return sorted(sum(chunk_len(c) for c in s) for s in seqs)


def test_figure1_concatenation_matches_paper():
    seqs = concatenate_then_split(FIG1_DOCS, FIG1_L)
    st = packing_stats(seqs, FIG1_DOCS, FIG1_L)
    assert st.num_sequences == 4
    assert st.truncated_docs == 3          # "3 out of the 5 documents are truncated"


def test_figure1_packing_matches_paper():
    seqs = best_fit_packing(FIG1_DOCS, FIG1_L)
    st = packing_stats(seqs, FIG1_DOCS, FIG1_L)
    assert st.num_sequences == 4
    assert st.truncated_docs == 1          # only the 14 token document
    assert st.unnecessary_truncations == 0
    # Same groups as the paper's figure: [8], [7], [6, 2], [5, 3]
    groups = sorted(tuple(sorted((chunk_len(c) for c in s), reverse=True)) for s in seqs)
    assert groups == sorted([(8,), (7,), (6, 2), (5, 3)])


def test_chunking_only_splits_long_documents():
    chunks = chunk_documents([3, 8, 9, 20], 8)
    assert [chunk_len(c) for c in chunks] == [3, 8, 8, 1, 8, 8, 4]


@pytest.mark.parametrize("L", [16, 128, 2048])
def test_packing_is_valid_and_never_cuts_short_docs(L):
    docs = sample_doc_lengths(3000, median=L // 4, seed=L)
    for fast in (True, False):
        seqs = best_fit_packing(docs, L, fast=fast)
        check_valid(seqs, docs, L)
        assert packing_stats(seqs, docs, L).unnecessary_truncations == 0


@pytest.mark.parametrize("seed", range(5))
def test_fast_and_simple_bfd_agree(seed):
    docs = sample_doc_lengths(1500, median=300, seed=seed)
    chunks = chunk_documents(docs, 1024)
    a = best_fit_decreasing_simple(chunks, 1024)
    b = best_fit_decreasing_fast(chunks, 1024)
    assert fill_levels(a) == fill_levels(b)


def test_concatenation_is_valid():
    docs = sample_doc_lengths(2000, seed=7)
    seqs = concatenate_then_split(docs, 2048)
    check_valid(seqs, docs, 2048)
    assert all(sum(chunk_len(c) for c in s) == 2048 for s in seqs[:-1])


def test_capacity_tree_matches_appendix_b():
    # Appendix B state: bins with 2, 2, 4 tokens of room (plus empty bins of 8).
    t = CapacityTree(8)
    for cap in (2, 4, 8):
        t.set(cap, True)
    assert t.best_fit(3) == 4              # Figure 7: query 3 lands on 4
    assert t.best_fit(1) == 2
    assert t.best_fit(5) == 8
    t.set(4, False); t.set(1, True)        # Figure 8 update
    assert t.best_fit(3) == 8
    assert t.best_fit(1) == 1


def test_attention_mask_is_block_diagonal_causal():
    seq = [(0, 0, 3), (1, 0, 2)]
    m = document_attention_mask(seq).astype(int)
    expected = np.array([[1, 0, 0, 0, 0],
                         [1, 1, 0, 0, 0],
                         [1, 1, 1, 0, 0],
                         [0, 0, 0, 1, 0],
                         [0, 0, 0, 1, 1]])
    assert (m == expected).all()


def test_packing_overhead_is_tiny():
    docs = sample_doc_lengths(50_000, seed=3)
    c = packing_stats(concatenate_then_split(docs, 2048), docs, 2048)
    p = packing_stats(best_fit_packing(docs, 2048), docs, 2048)
    assert (p.num_sequences - c.num_sequences) / c.num_sequences < 1e-3


def test_concatenation_cut_rate_matches_formula():
    # P(cut | length l) is about (l - 1) / L for documents no longer than L
    L = 2048
    docs = sample_doc_lengths(200_000, seed=11)
    seqs = concatenate_then_split(docs, L)
    pieces = {}
    for s in seqs:
        for d, _, _ in s:
            pieces[d] = pieces.get(d, 0) + 1
    for lo, hi in [(200, 300), (900, 1100), (1500, 1700)]:
        sel = [d for d, l in enumerate(docs) if lo <= l < hi]
        observed = sum(pieces[d] > 1 for d in sel) / len(sel)
        expected = sum((docs[d] - 1) / L for d in sel) / len(sel)
        assert abs(observed - expected) < 0.02, (lo, observed, expected)
