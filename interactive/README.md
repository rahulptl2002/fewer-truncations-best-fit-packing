# Interactive Component: Best-fit Packing Lab

One self-contained web page, [`index.html`](index.html). No install and no server: it runs entirely in the browser, and the algorithms inside are the same ones as in [`code/best_fit_packing.py`](../code/best_fit_packing.py).

## How to Open It

| Option | Steps |
|---|---|
| **GitHub Pages (Use in Class)** | Repo Settings → Pages → Source: *Deploy from a branch*, branch `main`, folder `/ (root)`. The lab is then at `https://<username>.github.io/<repo>/interactive/` |
| Locally | Download the repo and double-click `interactive/index.html` |
| Fallback if the demo fails | Screenshots of each part are in [`fallback/`](fallback/) |

Test the Pages link on a phone and on a classmate's laptop before the talk.

## Class Activity (About 3 Minutes)

**1. Pack It Yourself.** Pick L and a document mix. The two boards show the same documents loaded by concatenation (left) and Best-fit Packing (right); ✂ marks a document that continues in another sequence. Tap any colored token to highlight that document on both boards. Then press *Start over* and *Step* through Best-fit Packing one chunk at a time: the panel explains each choice, and the row of numbered leaves shows the segment tree's view of which room sizes exist.

> Ask the class: before pressing Step, which sequence will this chunk go into?

**2. Scale It Up.** The same two methods on 20,000 synthetic documents. Slide L from 512 to 32k and watch the shaded gap ("unnecessary cuts") shrink. The tiles show that packing needs almost no extra sequences (often zero), matching the paper's Table 2.

> Discussion question: as L grows, does packing's advantage grow or shrink? Have the class predict, then slide.

**3. Why a Cut Hurts.** The paper's toy process from Section 2.1, computed exactly from the formulas in Appendix A. Slide p to see that a cut costs extra loss even with unlimited data, and that low p (the lost token is rarely echoed later) makes the damage last longer. At p = 0.8 the peak is about 8% at position 2, matching the paper's Figure 3.

## Notes

* Document lengths in parts 1 and 2 are synthetic (log-normal), chosen to look like web text or code; they are not the paper's datasets.
* Fonts load from Google Fonts; without internet the page falls back to the system font and still works.
