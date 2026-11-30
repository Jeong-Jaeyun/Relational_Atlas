# I01 stage 29b — Finite-shot sign reversal and twirl in the code-preserving circuit

Date 2026-11-30. The [29a exact design](research_result29a_code_preserving_design_2026-11-30.md) selected this setup before any 29b count was drawn. The first pilot failed its expected-count criterion. The [independent 29a2 gate](research_protocol29a2_sampler_audit_2026-11-30.md) must pass before acquisition. Both pilots use separate seeds and supply no counts to this experiment.

## Circuit, acquisition, and budget

Use the ideal stage-26 code-preserving cutoff-two circuit and exact signed Aer category probabilities frozen by the 29a2 protocol's 29a design hash. Keep $n=3$, $(12+4)$ qubits, $\varepsilon=2.0$, $\tau=\pi/2$, the additive phase extension, two blocks, three axes and seven labels. The four classes keep their stage-26 order. Their analysis names are `same_support` (`same_bit`, bits 0→0), `conjugate_partner` (`conjugate`, 0→2), `different_pair_same_sign` (`other_same_sign`, 0→4) and `different_pair_opposite_sign` (`other_opposite_sign`, 0→6).

Each class has `plus`, `minus` and pooled `twirl` conditions. The return pulse angle is $-\sigma\varepsilon$. For twirl, draw the number of $\sigma=+1$ shots independently for each cell from $\mathrm{Binomial}(n_l,1/2)$, and assign the remaining shots to $\sigma=-1$. Draw each signed cell's nested counts from one NumPy multinomial with the frozen three-category probabilities. Save both sign tables, then pool signs for the confirmatory twirl comparison and weak-null test.

The skewed largest-remainder allocation at $2^{24}$ shots per label is `[22649242, 20438364, 15470567, 11486704, 11486704, 15470567, 20438364]`. Across the 12 tables the total is **8,455,716,864 simulated preparations**. This uses multinomial draws from exact ideal Aer probabilities as validated by the independent pilot.

Use base seed 202612200 for the signed draws via the existing `seed_for(base, class_index, condition_index, label, block, axis, sign_index)` formula. Condition indices are plus, minus, twirl in order. The sign index is zero in each fixed-sign condition, and 0/1 for plus/minus within twirl. Split seed is 202612301, bootstrap seed is 202612302, and calibration seed is 202612303.

## Confirmatory analysis

Inherit the [27b analysis](research_protocol27b_twirl_shots_2026-11-13.md). Use joint counts divided by the full number of preparations per cell. The label weights are proportional to the actual rounded allocation. The block contrast is the weighted block 1 minus block 0 difference per axis.

| Test | Class | Comparison | Exact $\Lambda$ |
|---|---|---|---:|
| S1 | Same access | Plus vs minus | 1261.4512 |
| S2 | Different axis, same sign | Plus vs minus | 127.6753 |
| S3 | Different axis, opposite sign | Plus vs minus | 6077.2741 |
| W1 | Same access | Plus vs twirl | 300.6955 |
| W2 | Different axis, same sign | Plus vs twirl | 30.6428 |
| W3 | Different axis, opposite sign | Plus vs twirl | 1500.9207 |

For S1–S3 and W1–W3 use the three-axis Wald comparison with the $\chi^2_3$ reference and require $p\le0.05/6$. For Z1–Z3 test the twirled contrast in the three allowed classes, and for N1–N3 test the conjugate class in the plus, minus and twirl conditions. Use the bounded weak-null bootstrap with 10,000 replicates and require $p>0.05$ for each null prediction. The largest exact null $\Lambda$ is $1.02\times10^{-11}$. The stage passes if calibration permits all conclusions and all 12 predictions pass. A failure is retained under the frozen decision rule.

For the secondary direction check in each allowed class, take the inner product of the observed plus-minus contrast with the exact interference vector $(\Delta_{\rm plus}-\Delta_{\rm minus})/2$. The prediction is a positive inner product in each class. Exploratory results include the twirl sign comparison with the record retained, exact standardized residuals, the twirl projection onto the plus contrast, and clock acceptance.

## Before drawing the science counts

The original 27b calibration runs first at the new budget. For each allowed class, run 2,000 paired independent exact `plus` panels and require the nominal 0.05 comparison rejection rate in $[0.035,0.065]$. For the conjugate `plus` and same-access `twirl` weak-null models, run 200 panels each with 999 bootstrap replicates and require the nominal 0.05 rejection rate in $[0.02,0.09]$. If one calibration family fails, acquisition still runs and the corresponding confirmatory conclusions are withheld.

Archive the rounded allocation, exact design checks, pilots' provenance, calibration, twirl splits, raw per-sign tables, and all test results. Commit the protocol and analysis code before acquisition. The result applies to the ideal code-preserving circuit in simulation.
