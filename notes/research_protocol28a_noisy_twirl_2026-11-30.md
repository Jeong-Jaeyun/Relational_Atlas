# I01 stage 28a: does the twirl on/off discrimination survive noise? (exact; frozen before computation)

Date: 2026-11-30. Follows [stage 27b](research_result27b_twirl_shots_2026-11-13.md), where all 12 preregistered finite-shot predictions passed with ideal Aer sampling. Stage 28a is shot-free. It decides whether, and under which frozen noise model, the stage-28b finite-shot repeat should run. This protocol is committed before any 28a code exists; failures are reported, not adjusted.

## Frozen circuit, conditions and noise

- **Circuit and classes.** Identical to stage 27b: cutoff-one, n = 3, ε = π/2, τ = 0, skewed L = 7, shifts (0, 0.60), bias 1.25. The four support classes are same_support, conjugate_partner, different_pair_same_sign and different_pair_opposite_sign.
- **Pulse signs.** The source pulse is $R_x(\sigma_a\varepsilon)$ and the return pulse is $R_x(-\sigma_b\varepsilon)$. The conditions are:
  - `plus` = (σ_a, σ_b) = (+, +).
  - `minus` = (+, −).
  - `twirl` = mean of plus and minus. This is the return-only sign randomization used in 27b.
  - Exploratory `twirl_both` = mean over all four (σ_a, σ_b).
- **Noise scenarios.** The stage-19 placements are used; the slot is right after the stated barrier, before that slot's pulse.
  - `AD_p`: amplitude damping p on all 8 qubits at barrier 1.
  - `PD_p`: phase damping p on the 6 system qubits at barrier 2.
  - `RO_p`: independent symmetric readout flips p on all 8 measured bits, applied to the exact output distribution.
  - `COMB_p`: all three at once.
  - Levels are p ∈ {0.001, 0.01, 0.03}. Together with `ideal`, this gives 13 scenarios.
- **Computation.** Aer density-matrix probabilities with every circuit run separately. The joint event is the all-zero 8-bit outcome after readout flips.
- **Quantities.**
  - The label-pooled block contrast Δ per bias axis, with the stage-27b design weights.
  - Exact noncentralities at the **stage-27b budget** (1,048,576 shots/label), using the stage-27b formulas:
    - Λ for the comparison tests S1–S3 (plus vs minus) and W1–W3 (plus vs twirl);
    - single-contrast $\Lambda=\sum_{\rm axes}\Delta^2/V$ for Z1–Z3 (twirled allowed classes) and N1–N3 (conjugate under plus, minus and twirl).

## Derivation behind the predictions

For each Kraus branch, the return amplitude expands into four pulse branches (I or X for each pulse):

$$c^2A_{II}-i\sigma_a sc\,A_{XI}+i\sigma_b sc\,A_{IX}+\sigma_a\sigma_b s^2A_{XX}.$$

- **Diagonal Kraus operators** (phase damping) keep P = 0 support. Then $A_{XI}=A_{IX}=0$, and $|A_{II}|^2$ carries no common phase. Return-sign averaging leaves only $s^4\sum_K\Delta|A_{XX}^K|^2$, a D-type term of order 10⁻⁸.
- **Bit-changing Kraus operators** (the decay branch of amplitude damping) and **readout flips** can open single-flip branches. Return-sign averaging keeps the sign-independent squares $s^2c^2|A_{XI}|^2$ and $s^2c^2|A_{IX}|^2$. The $|A_{IX}|^2$ term passes through an out-of-sector intermediate during U and is common-phase dependent. A twirled residual of the same origin as the conjugate-null leakage is therefore expected. Stage 19 found that leakage to have Λ ≤ 0.0068 at the stage-17 budget, i.e. ≤ 0.055 at the 27b budget.

## Predictions

- **P1 (ideal reproduction).** The ideal scenario reproduces the frozen 27b Λ values (S1 668.7, S2 173.0, S3 502.4, W1 149.9, W2 41.3, W3 117.5) within 0.06.
- **P2 (positive robustness).** In each of the 12 noisy scenarios, every one of S1–S3 and W1–W3 has Λ ≥ 20. Basis: stage 19 found at most 20% attenuation of the weakest class at p = 0.03, so Λ, which is quadratic in the contrast, stays at or above about 0.56 × 41.3 ≈ 23.
- **P3 (diagonal channel).** In PD scenarios:
  - max|Δ_twirl| ≤ 1e-7 for every allowed class;
  - the conjugate class has max|Δ| ≤ 1e-14 under plus, minus and twirl.
- **P4 (non-diagonal channels).** In AD, RO and COMB scenarios at every level:
  - Λ_Z ≤ 1 for Z1–Z3;
  - Λ_N ≤ 1 for N1–N3.
  This is a risky prediction. It assumes that the twirled residual stays within about a factor of four, in amplitude, of the conjugate-leak scale.

## Frozen rule for stage 28b

Stage 28b uses the `COMB` scenario at the **highest** level p ∈ {0.03, 0.01, 0.001} for which COMB satisfies both P2 and P4. If no level does, 28b does not run, and the finding is the result. Stage 28b keeps the 27b family, thresholds, calibration rules and budget. Its own protocol is written after 28a, but this selection rule is fixed here. Aer seeds will differ from 27b.

## Exploratory (no criteria)

- twirl_both vs twirl under noise;
- the twirled residual relative to the coherent-condition conjugate leakage;
- the p-scaling of residuals between levels;
- per-class attenuation of the coherent contrasts.

## Outputs

Code: `src/relational_atlas_i01/holdout/qiskit_rank_holdout28a_noisy_twirl.py`. Results: `results/qiskit_rank_holdout28a_noisy_twirl.json`, holding every contrast, every Λ and pass/fail for P1–P4, plus the selected 28b level.
