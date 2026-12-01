# I01 32단계(E4) 결과 — 두 인코딩을 하나로 묶는 진폭 법칙

[사전 프로토콜](research_protocol32_unified_amplitude_2026-12-01.md)은 코드보다 먼저 `c332de6`로 고정했다. 계산은 11초 걸렸다. **사전 판정 8개가 모두 통과했다.** [원자료](../results/qiskit_rank_holdout32_unified_amplitude.json), [코드](../src/relational_atlas_i01/holdout/qiskit_rank_holdout32_unified_amplitude.py)

## 명제

$G$가 에르미트이고 $G^3=G$라고 하자. 고윳값은 {−1, 0, 1}이고, $G^2$는 $G$의 지지 공간 위 사영이다. 이때 다음이 성립한다.

$$e^{-i\theta G/2}=D-i\sin\tfrac\theta2\,G,\qquad D=I+(\cos\tfrac\theta2-1)G^2.$$

**증명.** 지수함수를 급수로 전개하고 $G^{2k+1}=G$, $G^{2k}=G^2$ ($k\ge1$)를 대입하면 바로 나온다. ∎

두 생성자 $G_a$, $G_b$, 대각 위상층 $U$, 같은 전하 섹터 $S_0$ 위의 준비 상태 $w$와 기준 $r$를 생각한다. 다음 두 가정을 둔다.
- $U$와 $G_q^2$는 모든 전하 섹터를 보존한다.
- $G_q$는 모든 섹터를 다른 섹터로 보낸다.

그러면 펄스 부호 $\sigma_a,\sigma_b$에 대해 다음이 성립한다($c=\cos\frac\varepsilon2$, $s=\sin\frac\varepsilon2$).

$$\langle r|R_b(-\sigma_b\varepsilon)UR_a(\sigma_a\varepsilon)|w\rangle=\langle r|D_bUD_a|w\rangle+\sigma_a\sigma_b\,s^2\,\langle r|G_bUG_a|w\rangle\equiv A_D+\sigma s^2A_G.$$

**증명.** 곱을 전개하면 네 항이 나온다. 그 가운데 $\sigma_a$만 또는 $\sigma_b$만 곱해진 두 항은 $\langle r|D_bUG_a|w\rangle$와 $\langle r|G_bUD_a|w\rangle$에 비례한다.
- 각 항에서 $G$가 정확히 한 번 작용해 상태를 $S_0$ 밖으로 보낸다.
- $D$와 $U$는 섹터를 보존한다.
- 따라서 이 상태는 $r\in S_0$와 직교하고, 두 항은 0이다. ∎

**따름정리.**
1. **부호 의존.** 검출 확률은 부호에 $\sigma=\sigma_a\sigma_b$로만 의존한다.
2. **twirl 법칙.** $p_\sigma=|A_D|^2+s^4|A_G|^2+2\sigma s^2{\rm Re}(A_D^*A_G)$이다. σ를 평균하면 $|A_D|^2+s^4|A_G|^2$가 남는다.
3. **대각항은 대비를 만들지 않는다.** $G^2$가 대각이고 블록 이동이 $S_0$ 위에서 전역 위상이면, $|A_D|^2$의 블록 대비는 0이다. 따라서 $\Delta_\sigma=2\sigma s^2\Delta[{\rm Re}(A_D^*A_G)]+s^4\Delta[|A_G|^2]$이다.
4. **경로.** $A_G$는 두 번 건너는 경로 $w\to G_aw\to G_bG_aw\in{\rm supp}(r)$의 합이다. 부분 반전 생성자는 부분 순열이므로 경로와 항이 일대일로 대응한다. 경로가 없으면 $\Delta_\sigma\equiv0$이다(켤레 영).
5. **각도 법칙.** $A_D=C_0+(c-1)C_1+(c-1)^2C_2$이고, $C_k$는 각도와 무관하다. 따라서 모든 ε에서의 대비가 각도와 무관한 다섯 가지 양으로 정해진다.
6. **cutoff 1.** $G=X$이면 $D=cI$이고 $A_D=c^2\langle r|U|w\rangle$이다. $2s^2c^2=\frac12\sin^2\varepsilon$이므로 기존 식 $\Delta_\sigma=\sigma\cdot\frac12\sin^2\varepsilon\,C+\sin^4\frac\varepsilon2\,D$로 돌아간다.

**두 인코딩을 하나의 생성자로.** 부분 반전 $G_{q,A}=\sum_{x\in A}|x\oplus e_q\rangle\langle x|$를 쓴다. 여기서 $A$는 $\oplus e_q$에 닫힌 단어 집합이다.
- cutoff-1 비트 반전은 $A$가 모든 단어인 경우이고, $G^2=I$다.
- cutoff-2 코드 보존 접근 $H_q$는 $A$가 "국소 코드 단어가 0이거나 $q$의 one-hot"인 단어들인 경우이고, $G^2$는 그 집합 위 사영이다.

두 경우 모두 $G^3=G$이고, $G^2$는 대각이다. 단일 접근은 전하를 ±1(또는 ±j)만큼 바꾸므로 가정이 성립한다.

## 사전 판정

| 판정 | 내용 | 관측값 | 기준 |
|---|---|---:|---:|
| C1 | 지수 항등식: X, 코드 접근 $H$, 무작위 $G^3=G$ 5개 × 각도 3개 | 3.5×10⁻¹⁶ | ≤ 10⁻¹⁴ |
| C2 | 직접 진폭이 27b 정확 확률(cutoff 1, ε=π/2)을 재현 | 6.9×10⁻¹⁷ | ≤ 10⁻¹⁵ |
| C3 | 직접 진폭이 29a 희소 모형 / 저장된 Aer 확률(cutoff 2, ε=2.0)을 재현 | 5.2×10⁻¹⁸ / 1.5×10⁻¹⁷ | ≤ 10⁻¹⁵ / 10⁻¹¹ |
| C4 | 홀수 항 $\langle r\|D_bUG_a\|w\rangle$, $\langle r\|G_bUD_a\|w\rangle$ | 0 (정확히) | ≤ 10⁻¹⁵ |
| C5 | $p(\sigma_a,\sigma_b)=p(-\sigma_a,-\sigma_b)$ | 0 (정확히) | ≤ 10⁻¹⁶ |
| C6 | $\|A_D\|^2$의 블록 대비 | 9.5×10⁻²⁰ | ≤ 10⁻¹⁷ |
| C7 | 경로 수: cutoff 1 (7,0,2,2); cutoff 2 n=2/3/4 (2,0,0,2)/(9,0,2,2)/(37,0,8,10) | 모두 일치 | 정확 |
| C8 | 각도 법칙: 한 각도에서 구한 $C_k$와 $A_G$가 ε 6개 × σ 2개의 대비를 예측 | 4.3×10⁻¹⁷ | ≤ 10⁻¹⁶ |

C2와 C3의 직접 계산은 새로 짠 벡터 구현이다. 비교 대상인 27b의 `signed_cutoff_one`과 26/29a의 `analytic_probability`는 인코딩마다 따로 짠 코드다. 세 구현이 서로 독립적으로 같은 값을 냈다.

## 의미

- 24–29단계의 인코딩별 결과는 모두 이 명제의 사례다: cutoff 1의 부호·twirl 법칙(27a·27b), 코드 보존 회로의 법칙(26·27a B5·29a), 경로 수 표(24–26).
- **31a와의 관계.** 31a의 패리티 규칙은 같은 구조를 검출기 쪽에서 본 것이다. 홀수 항은 $r$가 $S_0$ 안에 있어서가 아니라, 검출 효과가 "G 한 번" 성분과 "G 0번 또는 두 번" 성분을 섞지 않아서 사라진다. 그 조건이 패리티 교환이다.
- **원고.** 수정 원고의 "Encoding dependence" 절은 이 명제 하나와 두 사례로 압축할 수 있다.
- **범위.** 이상적 회로의 정확 계산이다. 가정(섹터 보존 U, 섹터를 바꾸는 G, 같은 섹터의 w와 r)이 깨지는 경우는 이 명제 밖에 있다. 예를 들어 잡음이 있으면 28a·31a처럼 따로 다뤄야 한다.
