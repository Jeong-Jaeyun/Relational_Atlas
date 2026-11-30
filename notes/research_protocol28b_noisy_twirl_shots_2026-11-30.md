# I01 stage 28b: finite-shot twirl on/off under combined noise (frozen before acquisition)

Date: 2026-11-30. Stage 28a ([protocol](research_protocol28a_noisy_twirl_2026-11-30.md), result in `results/qiskit_rank_holdout28a_noisy_twirl.json`) passed all preregistered checks. Its frozen selection rule chose **COMB_0.030**: amplitude damping, phase damping and readout flips, each at p = 0.03. Stage 28b repeats the stage-27b family under that noise. The protocol is committed before any 28b code exists. The analysis code is committed again before acquisition. Failures are reported, not adjusted.

## Frozen design

- **Circuit, classes and conditions.** As stage 27b: cutoff-one, n = 3, ε = π/2, τ = 0, skewed L = 7, four support classes. The conditions are `plus` (σ = +1), `minus` (σ = −1) and `twirl` (return-only random sign per shot), with the binomial per-cell split. The twirl record is stored but discarded in the confirmatory analysis.
- **Noise** (stage-19/28a placement):
  - amplitude damping 0.03 on all 8 qubits right after barrier 1, before the source pulse;
  - phase damping 0.03 on the 6 system qubits right after barrier 2, before the return pulse;
  - Aer `ReadoutError([[0.97, 0.03], [0.03, 0.97]])` on every measured qubit.
- **Simulation.** The simulator is Aer density matrix with `measure_all`. Every circuit is run individually with its own seed, `20261201 + 1_000_000*class + 100_000*condition + 1_000*label + 10*(3*block + axis) + sign_index`. The twirl split seed is 20261202, the bootstrap seed 20261203 and the calibration seed 20261204.
- **Budget.** 1,048,576 shots per label, skewed allocation, 528,482,304 preparations in total.
- **Exact model.** Batched Aer density-matrix probabilities with the readout map applied to the full output distribution (the 28a model). Before acquisition, the exact Λ must reproduce the 28a COMB_0.030 values within 0.06.

## Statistics

Identical to stage 27b:
- label-pooled block contrasts with the design weights;
- Wald χ²₃ comparison tests;
- bounded weak-null bootstrap (10,000 replicates) for single-condition nulls.

## Predictions

**Positive family** (Bonferroni 0.05/6 = 0.008333; a test passes if p ≤ threshold). Exact Λ under COMB_0.030 from 28a; the ideal 27b values are in brackets.

| ID | Class | Test | Exact Λ |
|---|---|---|---:|
| S1 | same_support | plus vs minus | 468.3 [668.7] |
| S2 | different_pair_same_sign | plus vs minus | 105.4 [173.0] |
| S3 | different_pair_opposite_sign | plus vs minus | 322.0 [502.4] |
| W1 | same_support | plus vs twirl | 106.2 [149.9] |
| W2 | different_pair_same_sign | plus vs twirl | 25.3 [41.3] |
| W3 | different_pair_opposite_sign | plus vs twirl | 75.8 [117.5] |

The approximate power of W2 at its threshold is 0.94.

**Null predictions** (nominal 0.05 each; a test passes if p > 0.05). Under noise these are no longer exact nulls. The exact noncentralities from 28a are tiny:

| ID | Class / condition | Exact Λ |
|---|---|---:|
| Z1 | same_support / twirl | ≈ 0 |
| Z2 | different_pair_same_sign / twirl | 0.026 |
| Z3 | different_pair_opposite_sign / twirl | ≈ 0 |
| N1 | conjugate / plus | 0.028 |
| N2 | conjugate / minus | 0.087 |
| N3 | conjugate / twirl | 0.047 |

**Secondary prediction (D1–D3).** $\hat\Delta_{\rm plus}-\hat\Delta_{\rm minus}$ has a positive inner product with the *exact noisy* difference vector.

**Pass rule.** As in 27b, the interference account passes 28b if all 6 positive and all 6 null predictions pass. About one run in four would see at least one null rejected by chance; that outcome is reported, not reinterpreted.

## Pre-acquisition steps (same pipeline)

1. **Implementation gate.** For one setting (same_support, plus), 8,388,608 noisy Aer shots must give an all-zero frequency within |z| < 5 of the exact model. If not, the implementation is wrong; it is fixed and the gate is re-run before acquisition. This gate tests the code, not the hypothesis.
2. **Calibration audit**, as in 27b, using the exact noisy probabilities:
   - Wald comparison: 2,000 panels per allowed class; false-positive rate at 0.05 must lie in [0.035, 0.065].
   - Weak-null: 200 panels each for conjugate/plus and same_support/twirl; rate at 0.05 must lie in [0.02, 0.09].

   A failed check withholds the affected confirmatory conclusions.

## Exploratory (no criteria)

- Twirl with the record kept (σ = +1 vs σ = −1 shots inside the twirl run).
- Standardized residuals against the exact noisy model.
- Attenuation of the observed contrasts relative to the ideal 27b estimates.
- 28a post hoc observations that this run can illustrate but does not test:
  - return-only twirl leaves the readout-induced residual (other-axis/same-sign twirled exact contrast 1.0×10⁻⁵);
  - amplitude-damping leakage is removed by the twirl.

## Outputs

Code: `src/relational_atlas_i01/holdout/qiskit_rank_holdout28b_noisy_twirl_shots.py`. Results: `results/qiskit_rank_holdout28b_noisy_twirl_shots.json`, with a checkpoint, the implementation gate, the calibration, the raw tables, every test and pass/fail.
