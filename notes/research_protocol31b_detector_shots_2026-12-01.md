# I01 stage 31b — Finite-shot detector comparison under readout error (frozen before code and data)

Date 2026-12-01. Follows [stage 31a](research_result31a_detector_parity_2026-12-01.md), which passed all six exact predictions. Its frozen rule selected readout flips p = 0.03 on all 8 bits and **2^29 shots per label**. This protocol is committed before any 31b code exists. The analysis code is committed again before the pilot and acquisition. There is a single attempt; failures are recorded.

## Claims under test

On the stage-27b cutoff-one circuit with symmetric readout flips p = 0.03, consider the conjugate class:

- **A3.** With the stage-27b readout D0, the return-sign twirl leaves a detectable leak. The two-pulse twirl removes it.
- **B4.** With the sector-respecting readout D1 (two-level rotations), nothing is detected under any sign condition. Same flips, same zero-error effect.

## Fixed inputs

- **Exact model.** The 31a conjugate-class probabilities `exact_probabilities[D][RO_0.03]` (joint and clock-zero, per sign pair and cell) for D ∈ {D0, D1}.
- **Input gate.** Before running, the code re-checks the 31a record: its protocol path; `all_preregistered_checks_passed`; `stage31b.runs`; channel `RO_0.03`; exponent 29. It also pins the SHA-256 of the canonical JSON of `exact_probabilities`, sorted keys, as recorded at analysis-code commit.
- **Budget.** 2^29 shots per label with the skewed allocation `[724775731, 654027651, 495058156, 367574520, 367574520, 495058156, 654027650]`. Each condition table holds 42 cells (2 blocks × 3 axes × 7 labels), 22,548,578,304 preparations in all.
- **Tables (6).** In total 135,291,469,824 simulated preparations.

  | Table | Sign assignment |
  |---|---|
  | D0/twirl | return-sign twirl: per-cell binomial split into σ_b = ±1 with σ_a = +1 |
  | D0/twirl_both | two-pulse twirl: per-cell multinomial split into the four (σ_a, σ_b) pairs, ¼ each |
  | D1/plus | (+,+) |
  | D1/minus | (+,−) |
  | D1/twirl | as D0/twirl |
  | D1/twirl_both | as D0/twirl_both |

- **Sampler.** Each (cell, sign pair) count is a numpy multinomial over three categories. The probabilities are (joint, clock-zero − joint, 1 − clock-zero), and the seed comes from `seed_for(MULTINOMIAL_SEED, detector, condition, label, block, axis, pair)`. The detector indices are D0 = 0, D1 = 1. The condition order is (plus, minus, twirl, twirl_both). Per-pair records are stored; the analysis pools them.
- **Seeds.** No seed range overlaps an earlier stage; a test checks this.

  | Seed | Value |
  |---|---|
  | MULTINOMIAL_SEED | 2031000000 |
  | PILOT_AER_SEED | 2032000000 |
  | PILOT_MULTINOMIAL_SEED | 2033000000 |
  | SPLIT_SEED | 2034000001 |
  | BOOTSTRAP_SEED | 2034000002 |
  | CALIBRATION_SEED | 2034000003 |

## Sampler-equivalence pilot (gate, before acquisition)

- **Runs.** Aer statevector sampling with a `ReadoutError` of 0.03 on every measured qubit, and independently the multinomial sampler. Both cover the D0 and D1 conjugate circuits for all 4 sign pairs × 42 cells (336 cells), at 2^16 shots per cell.
- **Circuits.** D0 circuits use the stage-27b readout transpiled to u3/cx. D1 circuits use Aer `mcry`.
- **Expected counts.** The smallest category probability is 0.0219. The guide's minimum for ≥ 16 expected counts is 2^10, so 2^16 gives ≥ 1,436.
- **Criteria.** As in 29a2, each must have p > 0.01 (df = 672): Aer vs exact Pearson χ², multinomial vs exact, and Aer vs multinomial (two-sample, pooled means).
- **Stop rule.** If the pilot fails, there is no acquisition, and that is the finding.

## Calibration (before acquisition)

- **Panels.** 1,000 weak-null panels each under the exact D1/twirl and D0/twirl_both probabilities at the full budget. Joint counts per cell are binomial; the bounded weak-null bootstrap uses 999 replicates.
- **Judgment.** The rejection count at 0.05 is judged by an exact binomial test at 0.01 (`binomial_calibration_check`).
- **Consequence.** A failing check withholds the null-family judgment.

## Statistics

Contrasts are label-pooled block contrasts with the design weights (`_twirl_family.contrast`). Single-contrast tests use the bounded weak-null bootstrap (`weak_null_test`, 10,000 replicates). One RNG, `BOOTSTRAP_SEED`, is consumed in the order L1, N1, …, N5.

## Confirmatory predictions (all must pass)

1. **L1 (leak, positive).** D0/twirl: weak-null bootstrap p ≤ 0.05. The exact Λ is 27.7, giving power 0.997.
2. **Null family** (`null_family_decision`, α = 0.05, threshold 0.01). It fails if any test has p ≤ 0.01. The exact Λ of every member is ≤ 4×10⁻¹⁶.
   - N1: D0/twirl_both
   - N2: D1/plus
   - N3: D1/minus
   - N4: D1/twirl
   - N5: D1/twirl_both
3. **Calibration not withholding.** Both binomial checks pass.

## Secondary predictions (reported with the verdict, not part of it)

**Removal bounds.** The reference vector is u = the exact D0/twirl contrast. For B1 (D0/twirl_both) and B2 (D1/twirl):

- R = ⟨Δ̂, u⟩/⟨u, u⟩.
- The one-sided upper bound at 0.05/2 must lie below 0.5.

The exact-model power is 0.750 (B1) and 0.739 (B2). That is too low to put both bounds into the confirmatory verdict: under the theory, both would pass with probability only about 0.55. So they are reported separately. If the two-pulse twirl or D1 did nothing (R = 1), the null family would reject with probability about 0.98 at threshold 0.01.

## Exploratory (no criteria)

- Individual nominal p-values.
- Wald comparisons: D0/twirl vs D0/twirl_both, and D0/twirl vs D1/twirl. Each has exact Λ ≈ 13.9.
- Clock acceptance rates.
- Per-cell standardized residuals against the exact model.
- R for D1/plus and D1/minus.

## Outputs

- Code: `src/relational_atlas_i01/holdout/qiskit_rank_holdout31b_detector_shots.py`.
- Result: `results/qiskit_rank_holdout31b_detector_shots.json`. It contains the pilot raw counts, the calibration, the split tables, every per-pair count table, the analysis and the verdict.
