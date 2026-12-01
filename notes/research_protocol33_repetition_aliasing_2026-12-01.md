# I01 stage 33 — Why uniform-label cancellation fails for repeated blocks (exact; frozen before computation)

Date 2026-12-01. Shot-free. This protocol is committed before any stage-33 code exists.

## Observation and hypothesis

Stage 27a part C repeated the cutoff-one access block k times (source pulse, phase layer, return pulse). The label-pooled contrast with **uniform** label weights stayed at ≤ 1e-16 for k ≤ 2 in every class. From k = 3 on it became nonzero in the conjugate class and both different-axis classes, at ε = π/2 and at ε = 0.1. For example, the conjugate class at ε = π/2, k = 3 gave 5.2×10⁻³. The same-support class stayed at ≤ 1.2×10⁻¹⁶ up to k = 6. The stored table is in `results/qiskit_rank_holdout27a_exact_design.json`, `C_repetition`.

27a recorded the hypothesis (post hoc): the charge index accumulated over k phase layers reaches L = 7, and Z_L aliasing returns.

**Formalization.** The phase layer applies $e^{i\sum_j\theta_jk_j}$ with $\theta_j=\phi_{b,l}-\beta\,\delta_{j,\rm axis}$, where $\phi_{b,l}=\text{shift}_b+2\pi l/L$. Along a pulse branch, let $Q=\sum_{t=1}^kP(x_t)$ be the total charge seen by the k layers. Grouping branches by Q,

$$A=\sum_QA_Q\,e^{i\phi_{b,l}Q},\qquad p=2^{-2}\sum_{Q,Q'}A_QA_{Q'}^*e^{i\phi_{b,l}(Q-Q')},$$

where $A_Q$ depends neither on the label nor on the block. A uniform average over the L labels keeps only $Q-Q'\equiv0\pmod L$. Pairs with $Q=Q'$ do not depend on the block. Hence the uniform-label contrast is exactly the **aliasing sum** over $Q-Q'\in L\mathbb Z\setminus\{0\}$, and it can be nonzero only if some pair of nonzero $A_Q$, $A_{Q'}$ has $|Q-Q'|\ge L$.

## Setup (as 27a part C)

- Cutoff one, n = 3; the 27a preparation and reference vectors (β, reference β); τ = 0.
- Shifts (0, 0.60), bias 1.25; the four classes; ε ∈ {0.1, π/2}; k = 1, …, 6.
- Uniform contrast = `(values[1] − values[0]) @ uniform`, per bias axis. The probabilities carry the clock factor 1/4.

## Predictions (all must pass)

- **P0 (implementation).** A new Q-resolved evolution reproduces `repeated_grid` (27a) at L = 7 for all classes, k and ε: max abs ≤ 1e-15. Its max-abs skewed and uniform contrasts reproduce the stored 27a table: max abs ≤ 1e-15.
- **P1 (aliasing identity).** At L = 7, the uniform contrast equals the aliasing sum: max abs difference ≤ 1e-15 over classes, k, ε and axes.
- **P2 (large L removes it).** With L′ = 53 uniform labels (prime, > 8k for every k ≤ 6, which bounds |Q − Q′| here), the uniform contrast from direct simulation (`repeated_probability` with the L′ label angles) is ≤ 1e-15 for every class, k ≤ 6 and both ε.
- **P3 (onset).** For the conjugate and both different-axis classes, at each ε, the smallest k with a nonzero pair ($|A_Q|,|A_{Q'}|>10^{-14}$) at $|Q-Q'|\ge7$ equals the smallest k with max uniform contrast > 1e-12 at L = 7.

## Exploratory

- For each class and k, the maximum $|Q-Q'|$ over nonzero pairs.
- **Same-support class.** Whether pairs with $|Q-Q'|\ge7$ exist, and if so why their aliasing terms cancel.
- The τ dependence is not studied.

## Outputs

- Code: `src/relational_atlas_i01/holdout/qiskit_rank_holdout33_repetition_aliasing.py`.
- Results: `results/qiskit_rank_holdout33_repetition_aliasing.json`.
