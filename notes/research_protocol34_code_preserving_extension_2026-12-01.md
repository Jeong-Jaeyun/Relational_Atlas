# I01 stage 34 (E5) — Code-preserving circuit at n = 4 and at cutoff 3 (exact; frozen before computation)

Date 2026-12-01. Shot-free ([handoff](handoff_stage26_code_preserving_extension_2026-11-30.md) §4 E5). This protocol is committed before any stage-34 code exists.

## Configurations

| | n | cutoff | system qubits | clock bits | total | P = 0 support | labels L |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 4 | 2 | 16 | 5 | 21 | 85 | 9 |
| B | 3 | 3 | 18 | 5 | 23 | 37 | 7 |
| control | 3 | 2 | 12 | 4 | 16 | 19 | 7 |

The circuit is the stage-26/29 code-preserving construction: the joint state from `graph.weights_and_vectors(n, cutoff)` with τ = π/2; the hop $R_q(\varepsilon)$ on the source bit; the clock phase and the additive phase diagonal; the hop $R_q(-\sigma\varepsilon)$ on the return bit; clock Hadamards. The joint event is ⟨reference ⊗ clock 0⟩. Shifts are (0, 0.60), the bias is 1.25, and the classes are `extension.classes(cutoff)`: same bit, conjugate, other axis same sign, other axis opposite sign. The new direct-amplitude code is the stage-32 partial-flip implementation with the cutoff-c active sets.

## Predictions (all must pass)

- **E1 (paths).** The partial-flip path counts equal the stage-26 formula `predicted_counts(n, cutoff)` and the stage-26 enumeration:
  - A (37, 0, 8, 10), as recorded in stage 26;
  - B (13, 0, 2, 2), the formula evaluated before this protocol.
- **E2 (two independent sparse models).** The stage-32 direct amplitude agrees with the stage-26 `analytic_probability` terms, combined as |diagonal + σ s² transfer|² / 2^clock. The comparison covers the full grid, the four classes, σ = ±1 and ε ∈ {0.83, 2.0}; max abs ≤ 1e-15.
- **E3 (Aer).** Aer statevector runs of the full circuit agree with the direct amplitude: max abs ≤ 1e-12.
  - Runs: 16 per configuration (4 classes × σ = ±1 × block 0/1 at axis 0, label 0, ε = 2.0).
  - In the same runs, the code-invalid probability mass right after the source hop is ≤ 1e-12.
- **E4 (stage-32 consequences).** For each configuration and ε ∈ {0.83, 2.0}:
  - odd terms ≤ 1e-15;
  - max |p(σ_a,σ_b) − p(−σ_a,−σ_b)| ≤ 1e-16;
  - the block contrast of |A_D|² ≤ 1e-17;
  - the conjugate contrast ≤ 1e-17 under all four sign pairs;
  - |Δ_twirl − s⁴Δ[|A_G|²]| ≤ 1e-17.

Contrasts use the skewed label weights generalized to L labels (`model15.frozen_label_weights(L)`).

## Scouting (recorded, no criteria)

For each configuration and ε ∈ {1.2, π/2, 2.0, 2.4}, record:

- the coherent (plus) and twirled contrast magnitudes per class;
- Λ of S1–S3 and W1–W3 at 2^20 shots per label (skewed allocation, shots per label × L in total per cell row);
- the minimum W;
- the smallest 2^k, k ≤ 30, at which every positive Λ ≥ 20.

For comparison, the control at ε = 2.0 had a minimum W of 1.92 at 2^20, which set 2^24 in stage 29a. Statevector memory and acceptance 2^{−clock} are reported for a later finite-shot stage. No finite-shot stage is run here.

## Outputs

- Code: `src/relational_atlas_i01/holdout/qiskit_rank_holdout34_code_preserving_extension.py`.
- Results: `results/qiskit_rank_holdout34_code_preserving_extension.json`.
