# Fewer Truncations Improve Language Modeling

A learning resource for **Best-fit Packing** (Ding et al., ICML 2024), by Micah Latif-Prahl and Rahul Patel for DS 5690, Generative AI.

**Interactive Lab:** [rahulptl2002.github.io/fewer-truncations-best-fit-packing/interactive](https://rahulptl2002.github.io/fewer-truncations-best-fit-packing/interactive/)

**Paper:** [proceedings.mlr.press/v235/ding24f.html](https://proceedings.mlr.press/v235/ding24f.html)

Read the sections in order. Each one builds on the last.

1. [The Problem](#1-the-problem)
2. [Earlier Approaches](#2-earlier-approaches)
3. [What This Paper Adds](#3-what-this-paper-adds)
4. [How It Works](#4-how-it-works)
5. [Results](#5-results)
6. [Critique](#6-critique)
7. [Where to Use It](#7-where-to-use-it)
8. [Questions for the Class](#8-questions-for-the-class)
9. [Try It Yourself](#9-try-it-yourself)
10. [References](#10-references)

---

## 1. The Problem

A language model trains on sequences of exactly L tokens (for example 2048), but documents come in every length. The standard fix, **concatenation**, joins every document into one long stream and cuts it every L tokens. That wastes no compute on padding, but the cut points ignore where documents begin and end, so many short documents get split across two sequences that can never see each other.

That matters because text depends on earlier text. In the paper's Figure 2:

* **Code:** `config = json.load(file)` lands in one sequence and `model = DecoderModel(**config)` lands in the next. The model learns to use names that were never defined.
* **News:** a summary says "Monday morning" but the sentence that gave the date was cut off. The model learns to state facts it cannot see, which is *closed-domain hallucination*.
* **Knowledge:** "ICML 2024 is held Jul 21st" and "at the Messe Wien Exhibition Congress Center" end up in different sequences, so the fact is never learned as one unit.

Under concatenation, a document of length ℓ ≤ L is cut with probability of about (ℓ − 1)/L. A document half the context length is cut about half the time.

![Which documents get cut](figures/fig3_truncation_by_length.png)

**Why a cut hurts, even with unlimited data (Section 2.1).** The paper builds a toy process: token X₀ is a fair coin, and every later token copies X₀ with probability p. Model A trains on full sequences. Model B trains on sequences with X₀ cut off. Even with infinite data, B's loss is strictly higher than A's at every position. When the lost information is rarely repeated later (low p), the damage lasts longer. The third part of the lab lets you explore this.

## 2. Earlier Approaches

| Approach | What it does | Limitation |
|---|---|---|
| **Padding** | One document per sequence, fill the rest with padding tokens | Wastes compute when most documents are much shorter than L |
| **Concatenation** (GPT-3, LLaMA, BLOOM, CodeGen) | Join everything, cut every L tokens | No padding, but cuts documents that would have fit |
| **Packing for encoders** (RoBERTa, T5, Krell et al. 2021) | Group whole sentences or samples into a sequence | Built for short BERT-style sequences; did not scale to billions of documents or show downstream gains |
| **In-context Pretraining** (Shi et al. 2024) | Concatenate *related* documents together | Better neighbors, but still concatenation, so documents are still cut |

## 3. What This Paper Adds

1. **Names the problem.** Truncation from concatenation is a source of hallucination, not just lost tokens.
2. **Proves it hurts in a simple case.** The toy model shows a truncated model is strictly worse even with unlimited data.
3. **A packing method that scales.** Best-fit Packing splits only documents longer than L, then packs pieces whole using Best-Fit-Decreasing. A segment tree makes it O(N log L), fast enough for 2 billion documents, with under 0.01% more sequences than concatenation.
4. **Shows it helps.** Models from 7B to 13B parameters, trained on text and code, improve on reading comprehension, inference, context following, summarization, and code generation, with fewer hallucinations.

## 4. How It Works

![Concatenation vs Best-fit Packing](figures/fig1_concat_vs_packing.png)

With L = 8 and documents of lengths 14, 7, 5, 2 and 3, both methods use 4 sequences. Concatenation cuts 3 of the 5 documents. Best-fit Packing cuts only document A, which has to be cut because it is longer than L.

**Step 1: Chunk.** Split each document into pieces of at most L tokens. A document no longer than L stays whole.

**Step 2: Pack with Best-Fit-Decreasing.** Sort chunks from longest to shortest. Put each one into the open sequence with the *least* room that still fits it, or open a new sequence. Taking the tightest fit saves roomy sequences for larger chunks still to come.

```
BEST-FIT-PACKING(documents D, context length L)
    C ← chunks of every d in D, each of length ≤ L          ▷ only documents longer than L are split
    sort C by length, longest first                        ▷ counting sort, O(N + L)
    for each chunk c in C
        J ← { open sequences with room(s) ≥ |c| }
        s* ← argmin_{s in J} room(s), or a new sequence if J is empty
        add c to s*;  room(s*) ← room(s*) − |c|
    return the sequences
```

**Making it fast.** Scanning every open sequence for every chunk is far too slow for billions of documents. The key observation is that BFD only cares *how much* room a sequence has, which is an integer from 1 to L. A max segment tree over those L values finds the tightest fit in O(log L), so the whole run is O(N log L), linear in dataset size. On 1 billion documents this cut packing time from 26,354 to 10,816 seconds on one CPU thread (Table 1).

**The connection to the transformer.** A packed sequence holds several unrelated chunks, so attention is masked across chunk boundaries. The usual causal triangle becomes a block diagonal of small triangles:

$$
\mathrm{Attn}(Q,K,V) = \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}} + M\right)V,
\qquad
M_{ij} = \begin{cases} 0 & j \le i \text{ and } \mathrm{doc}(i) = \mathrm{doc}(j) \\ -\infty & \text{otherwise} \end{cases}
$$

![Attention masks](figures/fig2_attention_masks.png)

Nothing else changes: same architecture (LLaMA), same loss, same optimizer. Position ids stay 0 to L − 1 because rotary embeddings (RoPE) depend only on the distance between tokens. FlashAttention 2 handles the block mask with no noticeable slowdown.

Full pseudocode for every step, the segment tree, all equations and a pipeline diagram are in [`code/PSEUDOCODE.md`](code/PSEUDOCODE.md). A runnable, documented implementation is in [`code/best_fit_packing.py`](code/best_fit_packing.py).

## 5. Results

**Setup.** LLaMA-architecture models pretrained from scratch twice, once with each method: 13B on RefinedWeb text at 2k and 8k context (500B tokens each) and 7B on the Stack code at 2k (300B tokens). Evaluation covers 22 tasks.

**Efficiency (Table 2).** Packing needs only 0.0024% more sequences than concatenation on RefinedWeb at 2k, and at most 0.0028% in any setting. Training cost is effectively the same.

**Quality (Tables 4, 5, 7, 9).** Relative change, packing vs. concatenation:

| Task group | Metric | 2k | 8k |
|---|---|---|---|
| Reading comprehension (8 tasks) | average | +4.7% | +4.0% |
| Natural language inference | MNLI / RTE accuracy | +3.6% / +8.1% | +4.5% / +9.3% |
| Context following | NQ-Swap / MemoTrap | +11.9% / +16.8% | +6.3% / +7.1% |
| Commonsense and closed-book QA | average | +0.7% | +1.1% |
| Code, HumanEval | Pass@1 / Pass@100 | +4.4% / +15.0% | n/a |
| Code, MBPP | Pass@100 | +5.8% | n/a |

**Hallucination.** Generated code with an undefined name drops from 5.10% to 2.41% on HumanEval and from 9.52% to 3.97% on MBPP, a 58.3% reduction. On CNN/DailyMail summaries, faithfulness scores rise (SummaC 32.8% → 39.6% at 2k), and packed models follow the "3 sentences" instruction better (3.1 vs. 4.9 sentences).

**The pattern.** Gains are largest where the answer must come from context (context following, code) and smallest where it comes from memorized knowledge (commonsense). The authors explain this: common facts appear in many documents, so losing one copy to a cut matters little, while rare facts are more vulnerable. ARC-Challenge, which has more rare knowledge, gains more than ARC-Easy.

**Our reproduction of the efficiency claim** (synthetic web-like corpus of 200,000 documents, `python code/best_fit_packing.py`):

| L | Method | Sequences | Documents cut | Unnecessary cuts |
|---|---|---|---|---|
| 2048 | Concatenation | 89,448 | 71,086 | 51,113 |
| 2048 | Best-fit Packing | 89,450 | 19,973 | 0 |
| 8192 | Concatenation | 22,362 | 21,779 | 20,690 |
| 8192 | Best-fit Packing | 22,363 | 1,089 | 0 |

Packing used 0.0022% more sequences at 2k, close to the paper's 0.0024%, and our segment tree version packs 1 million documents in about 4 seconds.

## 6. Critique

**1. The main comparison changes two things at once.** Concatenation lets tokens attend across documents; packing adds a mask that blocks it. Appendix C.3 (Table 10) separates them with a third model, concatenation plus the mask, at 2k on text only:

| Method | Mask | Perplexity | Reading comp. | NLI | Context following | Summarization (ROUGE-2) |
|---|---|---|---|---|---|---|
| Concatenation | no | 9.64 | 46.71 | 49.26 | 40.60 | 12.16 |
| Concatenation | yes | 9.53 | 47.92 | 50.35 | 42.41 | 11.79 |
| Best-fit Packing | yes | 9.53 | 48.92 | 52.31 | 46.30 | 13.14 |

The mask alone explains *all* of the perplexity gain and about 55% of the reading comprehension gain, but only about 32% of the context-following gain. So the claim holds best where the paper emphasizes it, but some of the headline improvement is really "stop attending to unrelated documents," which anyone can get without packing. This ablation was not run for code or at 8k.

**2. One training run per setting.** Each configuration is pretrained once. The significance tests are paired t-tests over evaluation examples, so they measure noise in the test sets, not variation between training runs. Several gaps are small and marked not significant (QuAC, Natural Questions, BoolQ at 2k), and a few go the other way (RACE-m at 8k, HellaSwag and ARC-E at 2k, XSUM at 2k). The claim that packing never significantly hurts is fair, but "monotonic improvement" is stronger than one run per setting can show. This is understandable at 13B scale, but worth knowing.

**3. Headline numbers are the best cases.** The +16.8% context-following figure is MemoTrap at 2k (35.58% → 41.56%, about 6 points absolute); at 8k the same task gains 7.1%. The abstract reports +9.2% for program synthesis while Section 4 reports +15.0% (HumanEval Pass@100), and we could not match the abstract's figure to a single table entry.

**4. The benefit shrinks as context grows.** Unnecessary cuts happen at sequence boundaries, and a longer L means fewer boundaries, so fewer documents are cut needlessly. In our simulation, about 26% of documents are cut unnecessarily at L = 2048 but 10% at 8192 (the lab's second part shows this). The paper tests only 2k and 8k, while current models train at 32k to 128k or more. Documents longer than L are cut identically by both methods, so packing does nothing for the long documents that long-context training cares about.

**5. Hallucination is measured narrowly.** Undefined names in code are a clean, automatic signal, but they cover one kind of error. The summarization faithfulness metrics have known weaknesses, which the authors acknowledge in Appendix C.2, and the 8k SummaC gain is not significant.

**6. Open questions.**
* **Sequence composition.** BFD places the longest chunks first, so most sequences are one large chunk plus small filler documents. Does that skew what each batch contains, and does shuffling fully fix it?
* **Combining with In-context Pretraining.** Grouping *related* documents (Shi et al. 2024) is orthogonal to avoiding cuts. Could you pack related documents together, without the mask, and get both benefits?
* **Fine-tuning.** The paper studies pretraining only, though it argues the method applies to fine-tuning, where examples are short and many fit in one sequence.

## 7. Where to Use It

* **Fine-tuning is where most of us will meet this.** Hugging Face TRL's `SFTTrainer` offers the same choice the paper studies: `packing_strategy="bfd_split"` is essentially Best-fit Packing, `"bfd"` (the default) drops tokens beyond `max_length` instead of chunking them, and `"wrapped"` is concatenation. See [`code/PSEUDOCODE.md`](code/PSEUDOCODE.md#5-using-it-in-your-own-work).
* **Code models,** where a cut separates a definition from its use and causes undefined-name errors.
* **Any pipeline where many documents are a large fraction of L.** A quick check: compute the share of documents shorter than L but longer than about L/4. If it is small, packing will change little.
* **Drop-in.** Packing is an offline data step, so it needs no change to the model or training framework (Megatron-LM, DeepSpeed). It does require an attention kernel that supports per-document masks, such as FlashAttention 2's variable-length mode.

## 8. Questions for the Class

**Main question (answer it with the lab's second part).** As the context length L grows from 512 to 32k, does Best-fit Packing's advantage over concatenation grow or shrink? Why?

> *Expected reasoning:* it shrinks. Concatenation makes one cut per sequence boundary, and a larger L means fewer boundaries, so short documents are cut less often (probability about ℓ/L). Documents longer than L are cut either way. A strong answer adds that the remaining benefit depends on the document length distribution, so a code corpus with long files behaves differently from web text.

**Backup question.** Table 10 shows the attention mask alone gives the same perplexity gain as packing. If you could only change one thing in your training pipeline, mask or packing, which would you choose for a code model, and why?

> *Expected reasoning:* the mask is cheaper to add, but packing gave most of the context-following gain, and code depends heavily on context (definitions before use). Packing with the mask is the better choice for code, and the extra cost is negligible.

## 9. Try It Yourself

**Interactive Lab:** [rahulptl2002.github.io/fewer-truncations-best-fit-packing/interactive](https://rahulptl2002.github.io/fewer-truncations-best-fit-packing/interactive/). It has three parts: pack documents step by step, scale up to 20,000 documents, and explore the toy model. Instructions and a class activity are in [`interactive/README.md`](interactive/README.md).

**Run the code:**

```bash
pip install -r requirements.txt
python code/best_fit_packing.py      # demo: Figure 1 example, 200,000 document corpus, speed test
python -m pytest code -q             # 16 tests, including checks against the paper's Figure 1 and Appendix B
python figures/make_figures.py       # rebuild the figures
```

**Repository layout:**

```
code/
  best_fit_packing.py   concatenation, chunking, simple and segment tree BFD, attention mask, statistics
  PSEUDOCODE.md         pipeline diagram, formal pseudocode, equations, use with Hugging Face TRL
  test_packing.py       tests
figures/
  make_figures.py       regenerates the three figures in this README
interactive/
  index.html            Best-fit Packing Lab (runs in the browser, no install)
  README.md             how to open it and the class activity
  fallback/             screenshots in case a live demo fails
```

## 10. References

**The paper**

Ding, H., Wang, Z., Paolini, G., Kumar, V., Deoras, A., Roth, D., and Soatto, S. (2024). Fewer Truncations Improve Language Modeling. In *Proceedings of the 41st International Conference on Machine Learning*, PMLR 235. [proceedings.mlr.press/v235/ding24f.html](https://proceedings.mlr.press/v235/ding24f.html) ([arXiv:2404.10830](https://arxiv.org/abs/2404.10830))

**Additional resources**

* Krell, M. M., Kosec, M., Perez, S. P., and Fitzgibbon, A. (2021). Efficient Sequence Packing without Cross-contamination: Accelerating Large Language Models without Impacting Performance. [arXiv:2107.02027](https://arxiv.org/abs/2107.02027). The earlier packing method for BERT that this paper builds on; it shows the masking and position-id tricks for packed sequences in detail.
* Shi, W., Min, S., Lomeli, M., et al. (2024). In-Context Pretraining: Language Modeling Beyond Document Boundaries. *ICLR 2024*. [arXiv:2310.10638](https://arxiv.org/abs/2310.10638). The opposite design choice: instead of isolating documents, it puts related documents next to each other, which is useful for the open question in our critique.
* Kandpal, N., Deng, H., Roberts, A., Wallace, E., and Raffel, C. (2023). Large Language Models Struggle to Learn Long-Tail Knowledge. *ICML 2023*. [arXiv:2211.08411](https://arxiv.org/abs/2211.08411). Explains why rare facts are fragile in training, the reason packing helps ARC-Challenge more than ARC-Easy.
* Dao, T. (2023). FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning. [arXiv:2307.08691](https://arxiv.org/abs/2307.08691). The attention kernel the paper uses; its variable-length mode is what makes the per-document mask cost nothing.
* Hugging Face TRL documentation, Reducing Memory Usage: Packing. [huggingface.co/docs/trl/v1.9.2/reducing_memory_usage](https://huggingface.co/docs/trl/v1.9.2/reducing_memory_usage). Shows how to use Best-Fit-Decreasing packing in your own fine-tuning with one setting.
