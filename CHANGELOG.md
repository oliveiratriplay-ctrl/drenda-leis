# Changelog

## 0.1.1 (2026-12-06) - bug fix
- `sei_` is now True only when the engine is sure (exact on held-out rows). Before, it was also True for approximate answers ("acho"). New attribute `certeza_`.
- Fractions of sums with noise: the numbers of a fraction are now refit with weights 1/denominator before rounding.
  Test, y = 20 - x - x*z/(1 + 0.5*x**2), 0.1% noise, 30 s, seeds 0-4, 100/300/1000 rows:
  x, z in [1, 5]: exact formula in 15 of 15 runs (v0.1.0: 0 of 15).
  x, z in [0.5, 2]: exact in 4 of 5 runs with 1000 rows, 0 of 10 with 100-300 rows (another formula fits within the noise; it is returned as "acho", `sei_` False).
- Exact fractions with about 50 rows are found; 20 rows or fewer no longer crash.

SRBench results in the README were measured with v0.1.0.
