# I01 stage 31a — Detector dependence of readout leakage and of the twirl law (exact; frozen before computation)

Date 2026-12-01. Shot-free. This protocol is committed before any 31a code exists. Failures are reported, not adjusted.

## Question

Stage 28a found two facts that we observed but did not predict (post hoc, [28a result](research_result28a_noisy_twirl_2026-11-30.md)):

- Under symmetric readout flips at p = 0.03, the conjugate class leaks the same contrast, 1.65×10⁻⁵, under plus, minus and the return-sign twirl. Only averaging **both** pulse signs removes it (3×10⁻¹¹).
- The different-pair-same-sign class keeps a return-sign-twirl residual of 1.1×10⁻⁵, which also disappears under the two-pulse twirl.

The derivation below predicts that this leakage depends on the **readout unitary**, not on the readout flips themselves. A readout that respects the parity of the system register removes it exactly, for any classical confusion. Stage 31a tests this prediction, together with the general detector rule behind it, on the stage-27b circuit.

## Derivation

Notation: the system register has 6 qubits, the clock 2. The prepared joint state $|w\rangle$ lies on the seven valid P = 0 code words; all have even Hamming weight. The phase layer $U$ is diagonal. The source pulse is $R_x(\sigma_a\varepsilon)$ on bit a and the return pulse is $R_x(-\sigma_b\varepsilon)$ on bit b. With $c=\cos\frac\varepsilon2$, $s=\sin\frac\varepsilon2$:

$$|\psi\rangle=\underbrace{c^2U|w\rangle+\sigma_a\sigma_b s^2X_bUX_a|w\rangle}_{\text{even}}\;+\;\underbrace{\sigma_a\big(-isc\,UX_a|w\rangle+i\sigma_a\sigma_b\,sc\,X_bU|w\rangle\big)}_{\text{odd}}.$$

Let $\Pi=Z^{\otimes6}$ be the system parity. A detector is the effect $E$ of the accepted outcome.

1. **Parity rule.** If $[E,\Pi]=0$, the even–odd cross term vanishes. Both remaining terms depend on the signs only through $\sigma_a\sigma_b$. Hence $p(\sigma_a,\sigma_b)=p(-\sigma_a,-\sigma_b)$, there are no terms linear in $\sigma_a$ or $\sigma_b$ alone, and the return-sign twirl equals the two-pulse twirl exactly.
2. **Sector rule.** Suppose instead $E=\Pi_SE\Pi_S$, where $\Pi_S$ projects onto the span of the valid P = 0 code words (any clock part). For the conjugate pair (bits 0 and 1 of axis 0), $X_1X_0$ maps every support word to an invalid (1,1) word or to P = ±2. Only $c^2U|w\rangle$ then survives the projection. The common block shift is a global phase on P = 0. So the conjugate block contrast is **exactly zero** for every sign pair, whatever the detector inside the sector.
3. **Readout flips act through the readout unitary.** Let $V$ be the system readout unitary and let $M$ be any classical confusion matrix. The accepted effect is $E=\sum_xM(\text{acc}\mid x)\,V^\dagger|x\rangle\langle x|V$, times the clock part.
   - **D1 (sector-respecting readout).** $V_1$ is a product of two-level rotations between $|000000\rangle$ and each reference word. It fixes every other computational word. Each $V_1^\dagger|x\rangle$ is therefore either in the sector or a computational word outside it.
     - Both kinds commute with $\Pi$, so rule 1 holds for D1 under any $M$.
     - For the conjugate pair, a computational word $x$ outside the sector receives amplitude from at most one support word among $x,x\oplus e_0,x\oplus e_1,x\oplus e_0\oplus e_1$. Its probability carries no relative phase. So rule 2's conclusion also holds for D1 under any $M$.
   - **D0 (current readout).** $V_0$ is Qiskit's `StatePreparation(reference).inverse()`. It fixes $|0\rangle\leftrightarrow$ reference but has no reason to respect parity on the other words. Flips on system bits then give $E$ a parity-odd part. That part produces the $\sigma_a$-linear leak seen in 28a.
   - **Clock-only flips** leave the system effect $|{\rm ref}\rangle\langle{\rm ref}|$ in the sector for either readout.

## Frozen setup

- **Circuit.** Identical to stage 27b/28a: cutoff one, n = 3, ε = π/2, τ = 0, skewed L = 7, shifts (0, 0.60), bias 1.25. The classes are same_support (0,0), conjugate_partner (0,1), different_pair_same_sign (0,2) and different_pair_opposite_sign (0,3). There are four sign pairs (σ_a, σ_b). The conditions are:
  - plus (+,+);
  - minus (+,−);
  - twirl = mean of plus and minus (return-sign twirl);
  - twirl_both = mean of all four pairs.
- **Detectors (circuits).** In both, the clock Hadamards are unchanged and all 8 bits are then measured. The joint event is the all-zero outcome.
  - D0 is the stage-27b readout.
  - D1 is the two-level-rotation readout built like `inverse_readout` in stage 29a: CNOTs to a pivot bit, then Aer `mcry` via `AerMultiControlledRY` with the other system bits as zero-controls, in the order of the nonzero reference words.
- **Readout confusion channels.** Applied classically to the exact 256-outcome distribution:
  - `RO_p`: symmetric independent flips on all 8 bits, p ∈ {0.01, 0.03, 0.10};
  - `RO_asym`: independent flips with P(0→1) = 0.02 and P(1→0) = 0.05 on all 8 bits;
  - `RO_system`: symmetric p = 0.03 on the 6 system bits only;
  - `RO_clock`: symmetric p = 0.03 on the 2 clock bits only.
- **Synthetic detectors (effects, not circuits).** These are rank-one projectors $|\phi\rangle\langle\phi|$ applied to the state after the return pulse and the clock Hadamards. There are 5 draws of each kind. φ has independent standard complex Gaussian amplitudes on its allowed basis words, normalized; numpy seed 2026123100 + 100·kind + draw.
  - `E_sector`: φ on (7 valid P = 0 words) × (4 clock words).
  - `E_parity`: φ on (32 even-weight system words) × (4 clock words).
  - `E_generic`: φ on all 256 words.
- **Computation.** Exact numpy state-vector evolution of the circuit, with the readout unitaries taken as matrices (`Operator`) of the D0 and D1 readout circuits. The contrasts use the stage-27b design weights and budget (2^20 shots per label).

## Predictions (all must pass)

- **P1 (implementation, D0).** The numpy D0 pipeline reproduces the stored stage-28a contrasts of the `ideal` and `RO_0.030` scenarios for every class and condition (plus, minus, twirl, twirl_both): max absolute difference ≤ 1e-12.
- **P2 (implementation, D1).**
  - $\|V_1|{\rm ref}\rangle-|0\rangle\|\le10^{-12}$ up to a global phase, and $\|[V_1,\Pi]\|\le10^{-12}$.
  - Aer statevector runs of the D1 circuits match the numpy D1 outcome distributions on the full grid (4 classes × 4 sign pairs × 42 settings): max absolute difference ≤ 1e-12.
- **P3 (same zero-error detector).** Without readout flips, the joint probabilities of D0 and D1 agree to ≤ 1e-12 on the full grid.
- **P4 (parity rule).** For every parity-commuting detector, max over grid, classes and sign pairs of |p(σ_a,σ_b) − p(−σ_a,−σ_b)| ≤ 1e-14, and max |Δ_twirl − Δ_twirl_both| ≤ 1e-14 for every class. The parity-commuting detectors are:
  - E_sector and E_parity (all draws);
  - D1 under RO_0.01, RO_0.03, RO_0.10 and RO_asym;
  - D0 under RO_clock.
- **P5 (sector rule).** The conjugate block contrast satisfies max |Δ| ≤ 1e-14 under plus, minus, twirl and twirl_both for the following detectors:
  - E_sector (all draws);
  - D1 under all four RO channels named in P4;
  - D0 under RO_clock.
- **P6 (parity breaking).** max |p(σ_a,σ_b) − p(−σ_a,−σ_b)| ≥ 1e-8 for each E_generic draw and for D0 under RO_system.

## Exploratory (no criteria)

- Conjugate contrasts under E_parity and E_generic.
- $\|[V_0,\Pi]\|$ and the parity-odd weight of D0's single-flip effects.
- For D0 under RO_p:
  - how the return-sign-twirl residual scales with p;
  - its split by flip weight (single-flip outcomes versus the rest).
- Λ of the D0 conjugate leak at the 27b budget and the budget needed for Λ ≥ 20. D1 counterparts.

## Frozen rule for stage 31b

If P1–P6 all pass, stage 31b compares D0 and D1 under RO_0.03 (symmetric, all 8 bits) in finite shots. It will use a multinomial sampler from the exact probabilities, gated by an Aer `ReadoutError` sampler-equivalence pilot.

- **Budget.** The smallest 2^k shots per label, k ∈ {20, …, 30}, at which the single-contrast Λ of the D0 conjugate return-sign-twirl leak is ≥ 20.
- **Stop rule.** If no such k exists, or if P1–P6 do not all pass, 31b does not run and that is the finding.
- **Later fixings.** The 31b test family, calibration, pilot budget and seeds are fixed in the 31b protocol, written after 31a under the [preregistration guide](../docs/PREREGISTRATION_GUIDE.md).

## Outputs

- Code: `src/relational_atlas_i01/holdout/qiskit_rank_holdout31a_detector_parity.py`.
- Results: `results/qiskit_rank_holdout31a_detector_parity.json`, containing every criterion with its observed value and the 31b budget selection.
