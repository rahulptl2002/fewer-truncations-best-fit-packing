# Fewer Truncations Improve Language Modeling

A learning resource for **Best-fit Packing** (Ding et al., ICML 2024), by Micah Latif-Prahl and Rahul Patel for DS 5690, Generative AI.

> **Status: in progress.** Part 1 (code, pseudocode, figures) and Part 2 (interactive lab) are done. The full README walkthrough and references come next.

**Interactive Lab (Live):** `https://YOUR-USERNAME.github.io/YOUR-REPO/interactive/` (replace with your GitHub Pages link). Source: [`interactive/index.html`](interactive/index.html) (see [`interactive/README.md`](interactive/README.md) for the GitHub Pages link and class activity).

## Repository Layout

```
code/
  best_fit_packing.py   documented implementation: concatenation, chunking, simple BFD,
                        segment tree BFD, document attention mask, statistics, demo
  PSEUDOCODE.md         pipeline diagram, formal pseudocode, key equations, and how to use packing
                        in your own fine-tuning (Hugging Face TRL)
  test_packing.py       tests, including checks against the paper's Figure 1 and Appendix B
interactive/
  index.html            Best-fit Packing Lab: pack documents step by step, scale up, toy model
  README.md             how to open it, what the class does with it
  fallback/             screenshots in case a live demo fails
figures/
  make_figures.py       regenerates every figure below
  fig1_concat_vs_packing.png
  fig2_attention_masks.png
  fig3_truncation_by_length.png
```

## Quick Start

```bash
pip install -r requirements.txt
python code/best_fit_packing.py      # demo: toy example, 200k document corpus, speed test
python -m pytest code -q             # 16 tests
python figures/make_figures.py       # rebuild figures
```

## Figures

**Concatenation vs. Best-fit Packing** (our redraw of the paper's Figure 1)

![Concatenation vs Best-fit Packing](figures/fig1_concat_vs_packing.png)

**How Packing Changes Attention Inside the Transformer**

![Attention masks](figures/fig2_attention_masks.png)

**Which Documents Get Cut** (synthetic corpus, L = 2048)

![Truncation by document length](figures/fig3_truncation_by_length.png)
