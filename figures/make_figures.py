"""
make_figures.py  -  regenerate every figure in this folder.

    python figures/make_figures.py

Figures
    fig1_concat_vs_packing.png   our redraw of the paper's Figure 1 (L = 8)
    fig2_attention_masks.png     causal mask vs document mask on a packed sequence
    fig3_truncation_by_length.png  which documents get cut, on a synthetic web corpus
"""

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))
from best_fit_packing import (  # noqa: E402
    best_fit_packing, causal_mask, chunk_len, concatenate_then_split,
    document_attention_mask, packing_stats, sample_doc_lengths,
)

# Validated categorical palette (light mode), fixed order.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
TEXT, TEXT_2, GRID, BLOCKED = "#191919", "#666666", "#e6e6e6", "#f0f0f0"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "text.color": TEXT,
    "axes.labelcolor": TEXT_2, "xtick.color": TEXT_2, "ytick.color": TEXT_2,
    "axes.edgecolor": GRID, "figure.facecolor": "white", "axes.facecolor": "white",
})
LETTERS = "ABCDE"


# ---------------------------------------------------------------------------
# Figure 1
# ---------------------------------------------------------------------------

def draw_token_row(ax, x0, y, chunks, L=None, cell=0.9, gap=0.1):
    """Draw one sequence as a row of rounded token boxes, labeled with the doc letter."""
    x = x0
    for doc_id, s, e in chunks:
        for _ in range(e - s):
            ax.add_patch(FancyBboxPatch((x, y), cell, cell, boxstyle="round,pad=0,rounding_size=0.12",
                                        fc=SERIES[doc_id], ec="none"))
            ax.text(x + cell / 2, y + cell / 2, LETTERS[doc_id], ha="center", va="center",
                    fontsize=8, color="white", fontweight="bold")
            x += cell + gap
    if L is not None:
        used = sum(e - s for _, s, e in chunks)
        for _ in range(L - used):   # padding slots
            ax.add_patch(FancyBboxPatch((x, y), cell, cell, boxstyle="round,pad=0,rounding_size=0.12",
                                        fc="white", ec="#bbbbbb", lw=1, ls=(0, (2, 2))))
            x += cell + gap


def mark_cuts(ax, x0, y, seq, L, cell=0.9, gap=0.1, docs=None):
    """Put a scissors mark at the end of a row if a document continues in the next row."""
    last_doc, _, last_end = seq[-1]
    if last_end < docs[last_doc]:
        x = x0 + L * (cell + gap)
        ax.text(x + 0.15, y + cell / 2, "✂ cut", va="center", fontsize=9, color=TEXT)


def figure1():
    docs, L = [14, 7, 5, 2, 3], 8
    concat = concatenate_then_split(docs, L)
    packed = best_fit_packing(docs, L)
    # order packed rows to read like the paper: by first document id
    packed = sorted(packed, key=lambda s: (s[0][0], s[0][1]))
    sc, sp = packing_stats(concat, docs, L), packing_stats(packed, docs, L)

    fig, ax = plt.subplots(figsize=(12, 6.2))
    ax.set_xlim(-0.5, 25.5); ax.set_ylim(-1.2, 9.6); ax.axis("off")

    ax.text(0, 9.1, "Raw Documents", fontsize=13, fontweight="bold")
    ax.text(5.6, 9.12, "lengths 14, 7, 5, 2, 3", fontsize=10, color=TEXT_2)
    x = 0.0
    for d, length in enumerate(docs):
        draw_token_row(ax, x, 7.9, [(d, 0, length)], cell=0.6, gap=0.08)
        x += length * 0.68 + 0.6

    ax.text(0, 6.4, "Concatenation (Baseline)", fontsize=13, fontweight="bold")
    ax.text(0, 5.85, f"{sc.num_sequences} sequences, {sc.truncated_docs} of 5 documents cut",
            fontsize=10, color=TEXT_2)
    for i, seq in enumerate(concat):
        y = 4.6 - i * 1.25
        draw_token_row(ax, 0, y, seq, L)
        mark_cuts(ax, 0, y, seq, L, docs=docs)

    ax.text(13.5, 6.4, "Best-fit Packing (This Paper)", fontsize=13, fontweight="bold")
    ax.text(13.5, 5.85, f"{sp.num_sequences} sequences, {sp.truncated_docs} of 5 documents cut "
            f"(A is longer than L, so it must be)", fontsize=10, color=TEXT_2)
    for i, seq in enumerate(packed):
        y = 4.6 - i * 1.25
        draw_token_row(ax, 13.5, y, seq, L)
        mark_cuts(ax, 13.5, y, seq, L, docs=docs)

    ax.plot([12.4, 12.4], [-0.6, 6.6], color=GRID, lw=1.5)
    ax.text(0, -0.9, "Max sequence length L = 8 tokens.  Each box is one token; dashed box = padding.",
            fontsize=9, color=TEXT_2)
    fig.savefig(os.path.join(HERE, "fig1_concat_vs_packing.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2
# ---------------------------------------------------------------------------

def figure2():
    seq = [(0, 0, 5), (1, 0, 4), (2, 0, 3)]   # one packed sequence, three chunks
    n = 12
    masks = [("Standard Causal Mask\n(concatenation: tokens see earlier documents)", causal_mask(n)),
             ("Document Mask\n(Best-fit Packing: each chunk sees only itself)", document_attention_mask(seq))]
    owner = np.repeat([0, 1, 2], [5, 4, 3])

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.6))
    for ax, (title, m) in zip(axes, masks):
        img = np.ones((n, n, 3))
        for i in range(n):
            for j in range(n):
                if m[i, j]:
                    img[i, j] = matplotlib.colors.to_rgb(SERIES[owner[i]]) if owner[i] == owner[j] \
                        else matplotlib.colors.to_rgb("#7a7a7a")
                else:
                    img[i, j] = matplotlib.colors.to_rgb(BLOCKED)
        ax.imshow(img, interpolation="nearest")
        ax.set_xticks(range(n)); ax.set_yticks(range(n))
        ax.set_xticklabels([LETTERS[o] for o in owner], fontsize=9)
        ax.set_yticklabels([LETTERS[o] for o in owner], fontsize=9)
        ax.set_xticks(np.arange(-.5, n, 1), minor=True); ax.set_yticks(np.arange(-.5, n, 1), minor=True)
        ax.grid(which="minor", color="white", lw=2); ax.tick_params(which="both", length=0)
        for b in (4.5, 8.5):
            ax.axhline(b, color=TEXT_2, lw=0.8, ls=":"); ax.axvline(b, color=TEXT_2, lw=0.8, ls=":")
        ax.set_xlabel("Key token (what is attended to)"); ax.set_ylabel("Query token (who is predicting)")
        ax.set_title(title, fontsize=11.5, loc="left", pad=10)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.text(0.5, 0.01, "One training sequence holding chunks A (5 tokens), B (4) and C (3).  "
             "Colored = attention allowed within a document; gray = attention ACROSS documents; "
             "light = blocked.", ha="center", fontsize=9, color=TEXT_2)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(os.path.join(HERE, "fig2_attention_masks.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3
# ---------------------------------------------------------------------------

def truncated_doc_ids(seqs):
    pieces = {}
    for s in seqs:
        for d, _, _ in s:
            pieces[d] = pieces.get(d, 0) + 1
    return {d for d, k in pieces.items() if k > 1}


def figure3():
    L = 2048
    docs = np.array(sample_doc_lengths(200_000))
    cut_c = truncated_doc_ids(concatenate_then_split(docs.tolist(), L))
    cut_p = truncated_doc_ids(best_fit_packing(docs.tolist(), L))
    edges = np.arange(0, 6145, 256)   # bin edges line up with L = 2048
    centers = (edges[:-1] + edges[1:]) / 2
    idx = np.arange(len(docs))
    frac_c, frac_p = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = idx[(docs >= lo) & (docs < hi)]
        frac_c.append(100 * np.mean([i in cut_c for i in sel]) if len(sel) else np.nan)
        frac_p.append(100 * np.mean([i in cut_p for i in sel]) if len(sel) else np.nan)

    fig, (top, bot) = plt.subplots(2, 1, figsize=(10, 6.4), sharex=True,
                                   gridspec_kw={"height_ratios": [1, 2]})
    top.hist(docs[docs < 6144], bins=edges, color="#b9b9b9", rwidth=0.9)
    top.set_ylabel("Documents")
    top.set_title("Most Documents Are Shorter Than L, and Packing Keeps Them Whole",
                  loc="left", fontsize=12, fontweight="bold", pad=10)
    top.axvline(L, color=TEXT_2, lw=1, ls="--")
    top.text(L + 60, top.get_ylim()[1] * 0.8, "L = 2048", fontsize=9, color=TEXT_2)

    bot.plot(centers, frac_c, color=SERIES[0], lw=2, marker="o", ms=4)
    bot.plot(centers, frac_p, color=SERIES[1], lw=2, marker="o", ms=4)
    bot.axvline(L, color=TEXT_2, lw=1, ls="--")
    bot.set_ylabel("% of documents truncated"); bot.set_xlabel("Document length (tokens)")
    bot.set_ylim(-3, 105)
    bot.annotate("Concatenation: the chance of a cut\ngrows roughly like length / L",
                 xy=(1450, 70), xytext=(2600, 62), color=TEXT, fontsize=10, fontweight="bold",
                 arrowprops=dict(arrowstyle="-", color=TEXT_2, lw=1))
    bot.text(450, 6, "Best-fit Packing: 0% below L", color=TEXT, fontsize=10, fontweight="bold")
    bot.legend(["Concatenation", "Best-fit Packing"], frameon=False, loc="lower right")
    for ax in (top, bot):
        ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.text(0.01, -0.01, "Synthetic web-like corpus: 200,000 log-normal document lengths (median 500 tokens). "
             "Documents longer than L must be cut by either method.", fontsize=9, color=TEXT_2)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig3_truncation_by_length.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    figure1(); figure2(); figure3()
    print("figures written to", HERE)
