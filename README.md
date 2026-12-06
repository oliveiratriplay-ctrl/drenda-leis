# drenda-leis

**The law-discovery engine of Drenda One.** Give it a table of measurements; it gives back the exact formula,
or says "I don't know". No LLM, no neural network, no internet, no GPU: numpy only, on one CPU core.

```python
from drenda_leis import DrendaRegressor
est = DrendaRegressor(time_budget=30).fit(X, y)
print(est.model_, est.sei_)   # formula (sympy-compatible) and whether she is sure
```

## SRBench, ground-truth track (30 s per run, 1 core)

Exact-formula rate (%), checked with SRBench's own unchanged sympy assessment, 10 official seeds per problem:

| | Feynman, no noise | 0.1% noise | 1% noise | Strogatz, no noise | 0.1% noise | 1% noise |
|---|---|---|---|---|---|---|
| **Drenda** | **59.5** | **44.4** | **32.6** | **100** | **77.1** | **57.1** |
| best of 14 published methods | 55.8 | 16.8 | 13.2 | 29.5 | 18.8 | 16.1 |

Self-run; the other methods' numbers are quoted from SRBench's public results, where they had up to 8 hours per run.
Out of 2,235 answers, 8 were truly wrong (test R² < 0.999). Honest notes: the engine was partly developed on Feynman
equations, so that side is not blind for it; the 14 Strogatz systems were never used in development.

## This engine is one small piece of Drenda One

Drenda One is an offline neurosymbolic AI built by **Matheus Silva**. It runs on an ordinary computer, never calls an LLM
or the internet, checks its own answers with exact engines, and says "I don't know" instead of guessing.
**Only this law engine is open source. The rest of Drenda One is private.**

What else Drenda One does today, each measured on test sets that were sealed before the code was written:

| Power | Sealed test | Result |
|---|---|---|
| Discovers physics laws from measurements (this engine) | 79 AI Feynman laws, with units | 65 exact, **0 wrong**; with 1% noise 58 exact, 5 wrong |
| Writes programs from a few examples (spreadsheet text transforms, FlashFill-style) | SyGuS 2019 + Microsoft PROSE, 3 examples each | 145 solved, 28 wrong; on text-only tasks 81 solved, **0 wrong** |
| Invents new calculations when none exists (finds the recurrence of an unknown sequence) | 1,000 fresh OEIS sequences | 68 solved, 2 wrong (11 of them only by inventing a new kind of recurrence) |
| Counts the solutions of logic formulas, with a counting method it assembles from basic pieces | 75 sealed formulas | **75 of 75** |
| Reads real law texts and computes from them (Brazilian income tax, read from the law and the tax tables) | 40 unseen questions | 26 right, **0 wrong**, 6 "I don't know" |
| Learns math by reading a school chapter (divisibility, no examples given) | 57 unseen questions | 1 → 10 right after reading (3 wrong) |
| Solves visual reasoning puzzles | ARC-AGI-1 public evaluation, 400 tasks | 50 solved, 1 wrong, the rest "I don't know" |

Matheus is working on the next step: Drenda learning to study on her own, choosing what to learn and verifying it.

## How the engine works

Smallest-formula-first search with value-based deduplication and meet-in-the-middle; sums of terms and fractions of sums
(implicit form `y·(1 + c·d) = Σ a·t`) fitted all at once with backward elimination and by beam search; every constant
snapped to the simplest number (integer, fraction, short decimal, multiple of π) inside its uncertainty; verification on
rows it never used. With noise it picks by error versus size (BIC) and refuses when the leftover error still has
structure or the formula explains less than 95% of the variation.

License: MIT. Author: Matheus Silva (oliveiratriplay@gmail.com).
