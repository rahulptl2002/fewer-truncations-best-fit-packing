# Best-fit Packing: Method, Pseudocode, and Equations

This page gives the core method from *Fewer Truncations Improve Language Modeling* (Ding et al., ICML 2024) as a pipeline diagram, formal pseudocode, and the key equations. Each pseudocode block maps to a function in [`best_fit_packing.py`](best_fit_packing.py), so you can read the idea here and then run it there.

**Notation**

| Symbol | Meaning |
|---|---|
| `L` | context length of the model (max tokens per training sequence) |
| `D = (d_1, ..., d_n)` | documents; `ℓ(d)` is a document's length in tokens |
| chunk | a contiguous slice of one document, at most `L` tokens |
| bin | one training sequence being filled; its *room* is `L` minus the tokens already in it |

## Where This Sits in a Transformer Training Run

Best-fit Packing changes only two things: how documents are grouped into sequences (an offline data step) and the attention mask inside each sequence. The transformer itself, the loss, and the optimizer are unchanged.

```mermaid
flowchart LR
    A[Raw documents] --> B[Tokenize]
    B --> C["Chunk: split only<br/>documents longer than L"]
    C --> D["Best-Fit-Decreasing<br/>(offline, O(N log L))"]
    D --> E["Packed sequence<br/>+ chunk boundaries"]
    E --> F["Token embeddings<br/>+ RoPE positions"]
    F --> G["Masked self-attention<br/>block diagonal causal mask"]
    G --> H[Feed-forward, ×N layers]
    H --> I["Next-token loss<br/>(padding ignored)"]
    style C fill:#ffd6e2,stroke:#ff5c8a
    style D fill:#ffd6e2,stroke:#ff5c8a
    style G fill:#ffd6e2,stroke:#ff5c8a
```

The pink boxes are what the paper changes. Concatenation replaces boxes C and D with "join everything and cut every L tokens" and uses the ordinary causal mask in box G. In the paper's implementation, the packing step only stores which chunks go in each sequence; the sequences are assembled on the fly during training (Appendix C.1).

---

## 1. Baseline: Concatenate Then Split

```
CONCATENATE-THEN-SPLIT(D, L)
    S  ← d_1 ⧺ <eos> ⧺ d_2 ⧺ <eos> ⧺ ... ⧺ d_n        ▷ one long token stream
    return [ S[0 : L], S[L : 2L], S[2L : 3L], ... ]     ▷ cut every L tokens
```

The cut points depend only on the running total of tokens, never on where documents start and end. Any document that straddles a multiple of `L` gets split, even if it is short.

## 2. Best-fit Packing

### Step 1: Chunk Documents Longer Than L

```
CHUNK(D, L)
    C ← empty list
    for each document d in D
        for start = 0, L, 2L, ... while start < |d|
            append d[start : min(start + L, |d|)] to C
    return C
```

A document with `|d| ≤ L` becomes exactly one chunk and is never cut.

### Step 2: Pack Chunks with Best-Fit-Decreasing (Algorithm 1)

```
BEST-FIT-DECREASING(C, L)
    sort C by length, longest first                ▷ counting sort: lengths are in [1, L]
    B ← empty list of bins
    for each chunk c in C
        J ← { b in B : room(b) ≥ |c| }              ▷ bins c fits in
        if J is empty
            open a new bin b* with room L
        else
            b* ← argmin_{b in J} room(b)            ▷ tightest fit
        put c into b*;  room(b*) ← room(b*) − |c|
    return B                                         ▷ each bin is one training sequence
```

Packing items into the fewest fixed size bins is the classic **bin packing problem**, which is NP-hard. Best-Fit-Decreasing is a fast heuristic that is guaranteed to use at most about 11/9 of the optimal number of bins. On real corpora it does far better, because most documents are much shorter than `L`, and many small items are easy to pack tightly.

### Step 2, Fast Version: Segment Tree (Section 3.1, Appendix B)

The plain version scans every open bin for every chunk, which is too slow for a billion documents. The key observation: **BFD only cares how much room a bin has, not which bin it is.** Room is an integer from 1 to `L`, so we only need to track which of those `L` values currently exist.

```
CapacityTree over leaves 1..L
    leaf[i]  = i   if some open bin has exactly i room, else 0
    node     = max(left child, right child)

BEST-FIT(tree, w)                                   ▷ smallest available room ≥ w
    node ← root
    while node is not a leaf
        if left(node).value ≥ w   then node ← left(node)
        else                           node ← right(node)
    return node.value

FAST-BFD(C, L)
    tree.set(L, available)                          ▷ a fresh empty bin always exists
    space_to_bins ← map from room size to list of bin ids
    for each chunk c in C, longest first
        r ← BEST-FIT(tree, |c|)
        if r = L
            b ← new bin
        else
            b ← pop any bin from space_to_bins[r]
            if space_to_bins[r] is empty then tree.set(r, unavailable)
        put c into b
        if r − |c| > 0
            push b onto space_to_bins[r − |c|];  tree.set(r − |c|, available)
```

Each `BEST-FIT` and `set` walks one root to leaf path, so placing a chunk costs `O(log L)` and packing `N` chunks costs `O(N log L)`. Since `L` is fixed (say 2048), this is linear in the size of the dataset.

## 3. Training on a Packed Sequence

A packed sequence holds several unrelated chunks. To make each chunk behave exactly like a standalone training example, the paper masks attention across chunk boundaries.

```
DOCUMENT-MASK(sequence with chunk lengths ℓ_1, ..., ℓ_k)
    M ← n × n matrix of False
    s ← 0
    for each ℓ in (ℓ_1, ..., ℓ_k)
        M[s : s+ℓ, s : s+ℓ] ← lower triangle of ones     ▷ causal inside the chunk
        s ← s + ℓ
    return M          ▷ token i may attend to token j only if M[i, j] is True
```

This turns the usual causal triangle into a **block diagonal of small causal triangles**. In attention, masked scores are set to negative infinity before the softmax, so no probability flows across documents. Position ids are left as ordinary `0..L−1`; with rotary position embeddings (RoPE), attention only depends on the distance between two tokens, so this works without resetting positions per chunk.

## 4. Key Equations

**Packing as an optimization problem (Section 3.1).** Given chunks $C = \{c_1, \dots, c_N\}$ with $\ell(c_i) \le L$, find a partition $S = \{s_1, \dots, s_M\}$ of $C$ that uses as few sequences as possible:

$$
\min_{S} \; |S| \quad \text{subject to} \quad \sum_{c \in s_j} \ell(c) \le L \quad \text{for every } s_j \in S.
$$

This is bin packing (NP-hard). Best-Fit-Decreasing is guaranteed to use at most about $\tfrac{11}{9}\,\mathrm{OPT}$ sequences (Ding et al., Section 3.1); in practice the paper measures under 0.01% more sequences than concatenation (Table 2).

**Why concatenation cuts short documents.** Under concatenation, a document of length $\ell \le L$ starts at a position within its window that is effectively random. It is cut if a window boundary falls strictly inside it, and there are $\ell - 1$ such gaps out of $L$ possible offsets:

$$
P(\text{cut} \mid \ell) \approx \frac{\ell - 1}{L} \quad (\ell \le L), \qquad P_{\text{packing}}(\text{cut} \mid \ell) = 0 .
$$

So a document half the context length is cut about half the time. This is the straight line in [`fig3_truncation_by_length.png`](../figures/fig3_truncation_by_length.png).

**Masked attention.** With queries $Q$, keys $K$, values $V$ and head size $d_k$, each attention layer computes

$$
\mathrm{Attn}(Q, K, V) = \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}} + M\right) V,
$$

and the only difference between the two methods is the mask $M$:

$$
M^{\text{causal}}_{ij} = \begin{cases} 0 & j \le i \\ -\infty & \text{otherwise} \end{cases}
\qquad
M^{\text{doc}}_{ij} = \begin{cases} 0 & j \le i \text{ and } \mathrm{doc}(i) = \mathrm{doc}(j) \\ -\infty & \text{otherwise} \end{cases}
$$

Since $e^{-\infty} = 0$, no attention weight flows between chunks from different documents. The training loss is the usual next-token cross entropy over non-padding positions $T$:

$$
\mathcal{L} = -\frac{1}{|T|} \sum_{t \in T} \log p_\theta\!\left(x_t \mid x_{<t} \text{ in the same chunk}\right).
$$

**The toy model (Section 2.1, Appendix A).** $X_0$ is a fair coin and each later $X_n$ equals $X_0$ with probability $p$. A model trained on full sequences reaches the best possible loss at every position $m \ge 1$:

$$
H(X_m \mid X_{0:m}) = -p \log p - q \log q, \qquad q = 1 - p .
$$

A model trained with $X_0$ cut off believes the first token it sees is an ordinary leaf, and predicts by first inferring the hidden root with Bayes' rule. With $k$ zeros among $m$ observed tokens,

$$
P_B(X_{\text{next}} = 0) = \frac{p^{k+1} q^{m-k} + p^{m-k} q^{k+1}}{p^{k} q^{m-k} + p^{m-k} q^{k}},
$$

and its expected cross entropy is strictly higher than model A's at every position, even with unlimited data. The interactive lab computes this exactly.

## 5. Using It in Your Own Work

You will most likely meet packing when fine-tuning, where examples are short and many fit in one sequence. Hugging Face TRL's `SFTTrainer` exposes the same choice the paper studies ([TRL docs](https://huggingface.co/docs/trl/v1.9.2/reducing_memory_usage)):

```python
from trl import SFTConfig

args = SFTConfig(
    packing=True,
    packing_strategy="bfd_split",  # the paper's method: split only examples longer than max_length, then BFD
    max_length=2048,
)
# packing_strategy="bfd"      (TRL's default) is BFD but DROPS tokens beyond max_length instead of chunking them
# packing_strategy="wrapped"  is concatenate-then-split, the baseline the paper argues against
```

TRL documents packing as requiring FlashAttention, which is what keeps packed examples from attending to each other.

## Complexity Summary

| Step | Cost |
|---|---|
| Chunking | `O(total tokens / L)` |
| Sorting (counting sort) | `O(N + L)` |
| Simple BFD | `O(N × bins)` |
| Segment tree BFD | `O(N log L)` |
