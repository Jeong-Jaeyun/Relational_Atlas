# I01 stage 29c — Independent replication of 29b under the revised null design

Date 2026-12-01. Stage 29b ([result](research_result29b_code_preserving_twirl_shots_2026-11-30.md)) recorded a confirmatory **failure**: one of six null predictions, judged individually at the nominal 0.05, rejected (Z2, p = 0.0403). That verdict stands. The [post hoc review](posthoc_review29_2026-12-01.md) motivated a revised design for no-detection claims ([guide](../docs/PREREGISTRATION_GUIDE.md) §2, §5).

29c is a fresh, independent run of the same experiment under that design. It uses new seeds and no 29b counts. It is committed before any 29c code exists. The analysis code is committed again before acquisition. There is a single attempt.

## Fixed from 29a/29a2/29b

- **Circuit and model.** The ideal code-preserving cutoff-two circuit and its exact signed Aer category probabilities, pinned by the 29a design hash `1c95794e…c96c`. The angle is ε = 2.0. The four classes and three conditions (plus, minus, return-sign twirl with per-cell binomial split) are as in 29b.
- **Sampler and budget.** The multinomial sampler validated by 29a2, at 2^24 shots per label, with allocation `[22649242, 20438364, 15470567, 11486704, 11486704, 15470567, 20438364]`. This is 8,455,716,864 simulated preparations.
- **Statistics.** Contrasts, Wald comparison tests, the bounded weak-null bootstrap (10,000 replicates) and secondary direction checks as in 29b.
- **Gate.** The 29b input validation (design hash, allocation, frozen Λ, 29a2 gate) must pass before acquisition.

## New seeds

| Role | Seed |
|---|---|
| Multinomial base | 202612600 (`seed_for` addressing as in 29b) |
| Twirl split | 202612701 |
| Bootstrap | 202612702 |
| Calibration | 202612703 |

These are disjoint from every 29a/29a2/29b seed.

## Confirmatory criteria (all must pass)

1. **Positive family.** S1–S3 (plus vs minus) and W1–W3 (plus vs twirl), Wald χ²₃. Each must have p ≤ 0.05/6. Exact Λ: S1 1261.45, S2 127.68, S3 6077.27, W1 300.70, W2 30.64, W3 1500.92.
2. **No-detection family.** Z1–Z3 (twirled allowed classes) and N1–N3 (conjugate under plus, minus, twirl), weak-null bootstrap. The family fails only if some test has p ≤ 0.05/6 (`null_family_decision`). Individual nominal p-values are reported as exploratory and do not decide the stage.
3. **Twirl retention bound.** For each allowed class, take R = ⟨Δ̂_twirl, u⟩/⟨u,u⟩, where u is the exact plus contrast. Its one-sided upper bound at α = 0.05/3 (z = 2.128) must be below 0.5 (`twirl_retention`). The exact-model expected R is 0 in every class, with standard errors 0.040, 0.125 and 0.018. The design power is 1.000, 0.969 and 1.000; the minimum is 0.969.
4. **Calibration not withholding.** The pre-acquisition audit uses 2,000 comparison panels per allowed class and **1,000** weak-null panels each for the conjugate/plus and same-access/twirl models. Each rejection count at 0.05 is judged by an exact two-sided binomial test against 0.05 at α = 0.01 (`binomial_calibration_check`). A failing comparison family withholds criterion 1. A failing weak-null family withholds criterion 2.

**Secondary.** D1–D3 direction checks (positive inner product with the exact interference vector), as in 29b.

**Exploratory.** The individual nominal null p-values, the twirl with the record retained, standardized residuals, and the 29b-style all-nominal null verdict for comparison with 29b.

## Outputs

Code: `src/relational_atlas_i01/holdout/qiskit_rank_holdout29c_replication.py`. Results: `results/qiskit_rank_holdout29c_replication.json`, holding raw per-sign tables, splits, calibration with binomial checks, every test, the family decision, the retention bounds and the confirmatory verdict. The scope is the ideal code-preserving circuit in simulation.
