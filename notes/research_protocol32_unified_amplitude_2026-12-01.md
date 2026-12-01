# I01 stage 32 (E4) — One amplitude law for both encodings (exact; frozen before computation)

Date 2026-12-01. Shot-free theory stage ([handoff](handoff_stage26_code_preserving_extension_2026-11-30.md) §4 E4). This protocol is committed before any stage-32 code exists.

## Proposition

Let $G$ be Hermitian with $G^3=G$, so its eigenvalues lie in {−1, 0, 1} and $G^2$ is the projector onto its support. Then

$$R(\theta)=e^{-i\theta G/2}=D-i\sin\tfrac\theta2\,G,\qquad D=I+(\cos\tfrac\theta2-1)G^2.$$

Take two such generators $G_a$, $G_b$, a diagonal phase layer $U$, a prepared state $w$ and a reference $r$, both supported in one charge sector $S_0$. Assume:
- $U$ and $G_q^2$ preserve every charge sector;
- $G_q$ maps every sector into other sectors.

Then for pulse signs $\sigma_a,\sigma_b$, with $c=\cos\frac\varepsilon2$ and $s=\sin\frac\varepsilon2$:

$$\langle r|R_b(-\sigma_b\varepsilon)\,U\,R_a(\sigma_a\varepsilon)|w\rangle=\underbrace{\langle r|D_bUD_a|w\rangle}_{A_D}+\sigma_a\sigma_b\,s^2\underbrace{\langle r|G_bUG_a|w\rangle}_{A_G}.$$

Consequences:

1. **Sign dependence.** The detection probability depends on the signs only through σ = σ_aσ_b.
2. **Twirl law.** $p_\sigma=|A_D|^2+s^4|A_G|^2+2\sigma s^2{\rm Re}(A_D^*A_G)$. Averaging σ leaves $|A_D|^2+s^4|A_G|^2$.
3. **Diagonal term carries no contrast.** Suppose $G_q^2$ is diagonal and the block shift is a global phase on $S_0$. Then $|A_D|^2$ has zero block contrast, and $\Delta_\sigma=2\sigma s^2\,\Delta[{\rm Re}(A_D^*A_G)]+s^4\,\Delta[|A_G|^2]$.
4. **Paths.** $A_G$ is a sum over two-hop paths $w\to G_aw\to G_bG_aw\in{\rm supp}(r)$. With no path, $\Delta_\sigma\equiv0$; this is the conjugate null.
5. **Angle law.** Expanding $D$ gives $A_D=\sum_{k=0}^{2}(c-1)^kC_k$ with angle-independent $C_k$. Hence $\Delta_\sigma(\varepsilon)$ is fixed for every ε by the angle-independent quantities $\Delta[{\rm Re}(C_k^*A_G)]$ and $\Delta[|A_G|^2]$.
6. **Cutoff one.** For $G=X$ ($X^2=I$), $D=cI$ and $A_D=c^2\langle r|U|w\rangle$. Item 3 becomes the cutoff-one law $\Delta_\sigma=\sigma\cdot\tfrac12\sin^2\varepsilon\,C+\sin^4\tfrac\varepsilon2\,D$.

Both encodings are covered by one generator family, the partial flip $G_{q,A}=\sum_{x\in A}|x\oplus e_q\rangle\langle x|$ with $A$ closed under $\oplus e_q$:
- the cutoff-one bit flip takes $A$ = all words;
- the cutoff-two code-preserving hop $H_q$ takes $A$ = words whose local code word is 0 or the one-hot target of $q$.

## Frozen checks

A new, independent vector implementation evaluates the amplitude directly as $\langle r|R_bUR_a|w\rangle$ (not through the proposition) and through the proposition. Settings:
- **Cutoff one.** Stage 27b: n = 3, ε = π/2, the four classes and the 42-setting grid. Probabilities carry the clock factor $2^{-2}$.
- **Cutoff two.** Stage 29a: n = 3, ε = 2.0, the four classes and the 42-setting grid. Probabilities carry the clock factor $2^{-4}$.

| Check | Statement | Tolerance |
|---|---|---|
| C1 identity | $\|e^{-i\theta G/2}-(D-is\,G)\|$ for X, a cutoff-two hop $H_j$ (16×16), and 5 random Hermitian G of size 8 with spectrum in {−1, 0, 1} (numpy seed 2026123200); θ ∈ {0.83, π/2, 2.0} | ≤ 1e-14 |
| C2 cutoff-one reproduction | direct amplitude vs `stage27b.exact_probabilities()` (plus, minus), all classes | max abs ≤ 1e-15 |
| C3 cutoff-two reproduction | (i) direct amplitude vs `qiskit_rank_holdout29a_code_preserving_design.sparse_model(2.0)`; (ii) direct vs the stored 29a exact Aer joint probabilities | (i) ≤ 1e-15; (ii) ≤ 1e-11 |
| C4 odd terms | $\|\langle r\|D_bUG_a\|w\rangle\|$ and $\|\langle r\|G_bUD_a\|w\rangle\|$ on every setting, class and encoding | ≤ 1e-15 |
| C5 sign dependence | max \|p(σ_a,σ_b) − p(−σ_a,−σ_b)\| from the direct amplitude, both encodings | ≤ 1e-16 |
| C6 diagonal contrast | max \|Δ[\|A_D\|²]\| at the 27b and 29a design weights | ≤ 1e-17 |
| C7 path counts | nonzero two-hop terms equal the recorded counts: cutoff one n = 3 (7, 0, 2, 2) from 27a; cutoff two n = 2, 3, 4 (2, 0, 0, 2), (9, 0, 2, 2), (37, 0, 8, 10) from stage 26 | exact |
| C8 angle law | $C_k$ and $A_G$ computed once predict the direct Δ_σ at ε ∈ {0.4, 0.83, 1.2, π/2, 2.0, 2.8}, both encodings, both σ | max abs ≤ 1e-16 |

All eight must pass. A failure is reported with the observed value, and the proposition is then restated or limited accordingly.

## Outputs

- Code: `src/relational_atlas_i01/holdout/qiskit_rank_holdout32_unified_amplitude.py`.
- Results: `results/qiskit_rank_holdout32_unified_amplitude.json`.
- Note: the result note states the proposition with its proof, and is meant to replace the encoding-specific derivations in the revised manuscript.
