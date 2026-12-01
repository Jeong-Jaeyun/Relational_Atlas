# 인수인계: 26단계 코드 보존 회로를 twirl on/off 검정으로 확장하기

작성 2026-11-30. 이 저장소에 처음 온 사람(연구자 또는 AI 에이전트)이 이 문서 하나만 읽고 다음 단계를 시작할 수 있게 쓴 문서다. 수식의 출처, 현재 증거, 예산 추정, 코드 위치, 작업 규칙, 알려진 함정을 모두 여기에 모았다. 예산 수치는 설계용 정확 계산이며, 사전등록 결과가 아니다.

---

> **현황 갱신 (2026-12-01).** E1과 E2는 끝났다.
> - 29a가 ε=2.0과 라벨당 2²⁴샷을 골랐다.
> - 29a2가 다항 표본기 동등성 감사를 통과했다.
> - 29b(8,455,716,864회 모의 준비)에서 양성 6개와 방향 검사 3개는 통과했지만, 영 예측 Z2가 p=0.0403으로 실패해 **확증 판정은 실패**다.
> - [사후 검토](posthoc_review29_2026-12-01.md)는 이 실패를 우연 변동으로 해석한다. 근거는 세 가지다: 검정 보정 5.6%/4.85%, 잔차 정상, Z2 방향의 잔존 비율 −0.17±0.13. 가족 단위 기준과 잔존 상한 기준을 사후로 적용하면 통과다. 이 기준은 다음 프로토콜부터 쓴다([사전등록 가이드](../docs/PREREGISTRATION_GUIDE.md)).
> - [29c](research_result29c_replication_2026-12-01.md)는 새 기준(영 가족 판정, 잔존 상한)으로 29b를 독립 재현했다. 양성·잔존 상한·보정은 통과했지만 N2(켤레 minus)가 p=0.0012로 가족 기준을 넘어 **확증 판정은 다시 실패**다. 사후 파이프라인 영 점검(1,000회)에서 가족 실패율은 5.2%였다. 재실행(29d)은 하지 않는다.
> - **E3(잡음)는 연기한다.** 16큐비트 밀도행렬은 이 PC에서 Aer가 거부한다(필요 65,536MB, 최대 32,611MB). 필요 사양과 대안은 [30단계 판별](research_result30_e3_feasibility_2026-12-01.md)에 있다.
> - **E4(이론)는 끝났다.** [32단계](research_result32_unified_amplitude_2026-12-01.md)가 $G^3=G$ 명제 하나로 두 인코딩을 묶었다(사전 판정 8/8).
> - **E5(확장)는 정확 구조 검증과 스카우팅까지 끝났다.** [34단계](research_result34_code_preserving_extension_2026-12-01.md)에서 n=4(21큐비트)와 cutoff 3(23큐비트)을 다뤘다. 유한 샷 단계는 아직 없다.
> - 같은 날 cutoff-1 회로에서 [31a](research_result31a_detector_parity_2026-12-01.md)·[31b](research_result31b_detector_shots_2026-12-01.md)(검출기 패리티와 읽기 오류 누출)와 [33](research_result33_repetition_aliasing_2026-12-01.md)(반복 블록의 표지 에일리어싱)을 마쳤다.
> - **남은 일은 하드웨어 대기 중인 E3뿐이다.** 아래 본문 가운데 E1–E2를 다룬 부분은 계획 당시의 기록으로 남겨 둔다.

## 0. 3분 요약 (2026-11-30 작성 당시)

- **무엇을 확장하나.** 26단계의 "코드 보존 접근" 회로다. cutoff 2, one-hot 국소 코드, 접근 연산이 유효 코드 안의 0↔±1만 회전한다. 이 회로에서도 cutoff-1 회로(27b)처럼 **부호 반전·twirl 판별을 유한 샷으로 검증**하는 것이 목표다.
- **지금까지 확인된 것.** 모두 정확 계산이다. 경로 수, 코드 밖 위상에 대한 불변성, 희소 진폭식–Aer 일치(26단계), 부호·twirl 법칙(27a B5)이 확인되었다. 유한 샷 검증과 잡음 검증은 **아직 없다.**
- **본보기는 이미 있다.** 같은 검정 설계를 cutoff-1 회로에서 이미 통과시켰다. 27b(이상 회로)와 28a·28b(조합 잡음 p=0.03)에서 사전 예측 12개가 모두 통과했다. 그 코드와 절차를 그대로 옮겨 쓰면 된다.
- **가장 큰 장애물은 예산이다.** 시계 비트가 4개라 결합 확률이 0.001–0.004이고, 대비는 10⁻⁵ 수준이다. 현재 각도 ε=0.83에서는 라벨당 2²⁶샷(3.4×10¹⁰회 준비)을 써도 가장 약한 검정의 Λ가 18.6이다.
- **권장 첫 단계는 29a 설계 검증(샷 없음)이다.** 각도를 ε≈2.0으로 다시 정하고 Λ를 재계산한다(§3). 그다음 빠른 표본기의 동등성을 확인하고, 예산과 검정군을 사전등록한다. 이후 29b 유한 샷을 실행한다.

## 1. 배경: 코드 보존 회로란

각 축의 운동량 $k\in\{-2,\dots,2\}$를 비트 4개짜리 one-hot 코드로 넣는다. $k=0$은 모든 비트가 0인 단어다. 준비 상태와 복귀 기준은 모두 $P=\sum_i k_i=0$ 위에 있다.

**24–25단계: 비트 반전 접근.** 접근을 무조건 비트 반전 $R_x$로 하면, 펄스 사이에 코드 밖(multi-hot) 단어를 지나는 경로가 생긴다. 그러면 같은 비트 클래스의 복귀 확률이 코드 밖 단어에 매긴 위상에 따라 달라진다(25단계, 점별 최대 3.42×10⁻⁴).

**26단계: 코드 보존 접근.** 접근을 $R_j(\varepsilon)=\exp(-i\varepsilon H_j/2)$, $H_j=|0\rangle\langle j|+|j\rangle\langle0|$로 바꾸었다. 이 연산은 국소 단어 0과 one-hot $j$ 사이만 회전하고 나머지 단어는 그대로 둔다. 회로에서는 "다른 세 비트가 0일 때만 작동하는 제어 RX"인데, Aer가 이 게이트를 조립하지 못해 16×16 `UnitaryGate`로 넣었다. 결과는 세 가지다.
- 코드 밖 위상에 대한 민감도가 사라졌다(두 위상 연장 사이 확률 차이 0).
- 경로 수는 n=2,3,4에서 (2,0,0,2), (9,0,2,2), (37,0,8,10)이다. 순서는 같은 접근 / 켤레 / 다른 축·같은 부호 / 다른 축·반대 부호다. 다른 축·같은 부호가 n=3에서 처음 열리는 것은 유지된다.
- 진폭식은 다음과 같다($c=\cos\frac\varepsilon2$, $s=\sin\frac\varepsilon2$, $D_j=I+(c-1)H_j^2$, 복귀 펄스 각도 $-\sigma\varepsilon$).

$$\langle r|R_b(-\sigma\varepsilon)\,U\,R_a(\varepsilon)|w\rangle=\langle r|D_bUD_a|w\rangle+\sigma s^2\langle r|H_bUH_a|w\rangle$$

첫 항은 대각이라 공통 위상에 불변이다. 따라서 블록 대비는 cutoff-1과 같은 구조를 가진다. 간섭항은 부호 σ에 따라 뒤집히고, σ를 평균(twirl)하면 $s^4D'$만 남는다. 이 성질은 27a에서 Aer로 확인했다(B5, 오차 ≤ 10⁻¹⁸).

**참고.** 위 식은 $G^3=G$인 모든 생성자 $G$에 대해 성립하는 일반식의 한 사례다. $X^3=X$이므로 비트 반전도 같은 식에 들어가며, 이때 $D=cI$가 되어 cutoff-1 식 $c^2A_0+\sigma s^2A_{ab}$로 돌아간다. 두 회로의 각도 법칙을 하나의 명제로 정리하는 것은 남은 이론 과제다(§4 E4).

## 2. 현재 증거 (모두 정확 계산, 이상적 회로)

| 항목 | 결과 | 출처 |
|---|---|---|
| 경로 수 예측과 열거의 일치 | n=2,3,4 모두 일치 | [26단계 결과](research_result26_physical_access_2026-10-15.md) |
| 희소 진폭식 대 Aer (336개 복귀 확률) | 최대 차이 2.17×10⁻¹⁸ | 26단계 |
| 코드 밖 위상 두 연장 사이 차이 | 0 | 26단계 |
| 접근 직후 코드 밖 확률 | ≤ 2.22×10⁻¹⁶ | 26단계 |
| 부호 반전 / twirl 법칙 / 켤레 영 (Aer) | 3.5×10⁻¹⁸ / 5.1×10⁻¹⁹ / 1.3×10⁻¹⁹ | [27a 결과](research_result27a_exact_design_2026-11-13.md) B5 |
| 유한 샷 검정 | 29b: 양성 6/6, 방향 3/3, 영 5/6 (Z2 p=0.0403 실패, 사후 해석상 우연 변동) | [29b 결과](research_result29b_code_preserving_twirl_shots_2026-11-30.md), [사후 검토](posthoc_review29_2026-12-01.md) |
| 독립 재현 (새 기준) | 29c: 양성 6/6, 잔존 상한 3/3, 보정 통과, 영 가족 실패(N2 p=0.0012) | [29c 결과](research_result29c_replication_2026-12-01.md) |
| 잡음 아래 거동 | **없음** (E3, 하드웨어 부족으로 연기) | [30단계 판별](research_result30_e3_feasibility_2026-12-01.md) |

## 3. 예산 추정 (설계용 정확 계산)

아래 수치는 저장소의 스크립트로 재현한다: `python scripts/scout_code_preserving_design.py`. 결과 파일은 `results/scout_code_preserving_design_2026-11-30.json`이다. Λ는 27b와 같은 정의를 쓴다. 비교 검정은 $\sum_{\rm axes}(\Delta_A-\Delta_B)^2/(V_A+V_B)$, 단일 검정은 $\sum\Delta^2/V$이며, 라벨당 샷 수는 skewed 배분이다.

**이 회로의 기본 수치 (ε=0.83, τ=π/2).**
- 시계 4비트(수락률 1/16), 결합 확률 0.0013–0.0037.
- 코히런트 대비 최대값: 같은 접근 5.7×10⁻⁵, 다른 축·같은 부호 1.3×10⁻⁵, 다른 축·반대 부호 7.3×10⁻⁵.
- twirl 후 대비는 10⁻¹¹대, 켤레 클래스는 10⁻¹⁹다.

**현재 각도 ε=0.83에서 예산별 Λ** (S: plus 대 minus, W: plus 대 twirl).

| 라벨당 샷 | 총 준비 (12조건) | S 같은 접근 | S 같은 부호 | S 반대 부호 | W 같은 접근 | W 같은 부호 | W 반대 부호 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2²⁰ | 5.3×10⁸ | 21.5 | 1.2 | 34.8 | 5.2 | **0.3** | 8.6 |
| 2²² | 2.1×10⁹ | 85.8 | 4.7 | 139.0 | 21.0 | **1.2** | 34.4 |
| 2²⁴ | 8.5×10⁹ | 343.3 | 18.9 | 556.1 | 83.8 | **4.7** | 137.6 |
| 2²⁶ | 3.4×10¹⁰ | 1373.4 | 75.5 | 2224.4 | 335.3 | **18.6** | 550.6 |

**각도별 최소 Λ (라벨당 2²⁰샷).** Λ는 예산에 선형이므로 다른 예산으로 그대로 환산하면 된다.

| ε | 0.83 | 1.20 | π/2 | **2.00** | 2.40 | 2.80 |
|---|---:|---:|---:|---:|---:|---:|
| 최소 W | 0.29 | 0.92 | 1.64 | **1.92** | 1.46 | 1.01 |
| 최소 S | 1.18 | 3.77 | 6.82 | **7.98** | 6.05 | 4.21 |

**읽는 법.**
- ε≈2.0에서 가장 약한 W가 현재보다 약 6.6배 커진다. 이 각도에서 Λ≥20을 얻으려면 라벨당 약 2²⁴샷이 필요하다(최소 W≈31, 총 약 8.5×10⁹회 준비).
- 27b에서 쓴 Λ≥20 기준을 그대로 쓰면 ε=0.83은 사실상 불가능하다. **ε를 다시 정하는 일 자체를 29a 사전 프로토콜에 명시해야 한다.** 26단계의 ε=0.83은 다른 목적(구조 검증)으로 정한 값이다.
- 위의 ε 탐색은 정확 계산으로 각도를 고른 것이고, 샷 결과를 보고 고른 것이 아니다. 그래도 29a 프로토콜에 "후보 각도 집합과 선택 규칙(최소 W를 최대화)"을 먼저 적어 두고 선택하는 것이 깔끔하다.

**계산 비용.** cutoff-1 회로(8큐비트)는 Aer 측정 샘플링이 샷당 약 1µs다. 27b의 5.3×10⁸회 준비가 1,297초 걸렸는데, 이는 단일 코어로 실행한 시간이다(§7). 16큐비트 코드 보존 회로의 비용은 §8에 측정값을 적었다. 선택지는 두 가지다.
1. **병렬 실행.** `holdout/_parallel_shots.py`로 회로를 프로세스 풀에서 돌린다. 회로별 시드가 그대로이므로 결과가 비트 단위로 같다. 이 PC는 물리 코어가 4개라 약 3배 빨라진다.
2. **빠른 표본기 (10⁹–10¹⁰회 규모면 권장).** 회로마다 Aer로 정확 확률을 한 번 계산하고, 필요한 사건(결합 0, 시계 0, 나머지)의 다항 표본을 numpy로 뽑는다. 샷 수와 거의 무관하게 빠르다. 다만 표본기를 바꾸는 것이므로 사전 프로토콜에서 정당화해야 한다. 작은 예산에서 Aer 샘플링과 분포가 같다는 동등성 검사(예: 셀별 빈도의 z 분포, χ² 적합)를 함께 고정한다.

## 4. 권장 확장 경로

**E1. 29a 설계 검증 (샷 없음).** *완료: 29a·29a2.*
1. 사전 프로토콜에 다음을 적는다: 후보 각도 집합, 선택 규칙, 목표 Λ(≥20), 예산 상한, 검정군.
2. 선택한 ε에서 부호·twirl 법칙을 Aer로 다시 확인한다(27a B5 방식).
3. 확률이 정확히 0인 셀이 있는지 확인한다. 약한-null 검정의 logit 적합은 0인 셀에서 깨진다. ε=0.83에서는 0인 셀이 없었다.
4. 빠른 표본기를 쓸 계획이면 동등성 검사를 넣는다.
5. 결과를 보고 29b 예산을 고정한다.

**E2. 29b 유한 샷 twirl on/off.** *완료: 29b, 영 예측 하나 실패.* 27b의 검정군을 그대로 썼다.
- 양성 6개: 세 클래스의 S와 W, Bonferroni 0.05/6.
- 영 예측 6개: twirl 후 대비 Z와 켤레 클래스 N, 각각 명목 0.05.
- 보조 예측: 차이 벡터와 간섭 벡터의 방향 일치.
- 취득 전 보정 감사.
- **결정할 것:** 다른 축·같은 부호 클래스의 W가 예산을 지배한다. 이 검정을 남길지(예산 증가), 별도 단일 검정으로 분리할지(18단계처럼)를 프로토콜에서 정한다.

**E3. 잡음 강건성 (28단계와 같은 방식). 연기 (2026-12-01).** 16큐비트 밀도행렬이 64GiB(단정밀도 32GiB)라 이 PC의 Aer가 거부한다. RAM 96GB 이상의 기계나 80GB급 GPU가 필요하다. 궤적 방식은 29b 예산에 약 3,500일이 걸린다. 자세한 내용은 [30단계 판별](research_result30_e3_feasibility_2026-12-01.md)에 있다. 새 프로토콜에서는 영 예측을 [사전등록 가이드](../docs/PREREGISTRATION_GUIDE.md) 2절의 가족 단위 판정과 잔존 상한 검정으로 설계한다. 코드 보존 회로에서는 잡음 효과가 cutoff-1과 다를 수 있다.
- 코드 보존 접근은 multi-hot 단어를 만들지 않으므로, 유효한 국소 단어는 켜진 비트가 많아야 하나다.
- 따라서 amplitude damping의 감쇠 Kraus 연산자는 켜진 비트를 끄는 일, 즉 ±j를 0으로 옮기는 일만 하며 **상태는 코드 안에 머문다.**
- 대신 전하가 ∓j(크기 1 또는 2)만큼 바뀌므로, 섹터를 바꾸는 홀수 경로가 열릴 수 있다.

cutoff-1 회로에서는 비트 반전 펄스 자체가 (1,1) 같은 무효 단어를 만들 수 있었다는 점이 다르다. 28단계의 유도([28a 프로토콜](research_protocol28a_noisy_twirl_2026-11-30.md)의 "Derivation" 절)를 이 코드에 맞게 다시 하고 나서 예측을 고정해야 한다.

**E4. 이론 정리 (계산 비용이 거의 없다). 완료: [32단계](research_result32_unified_amplitude_2026-12-01.md).** $G^3=G$인 생성자에 대해 두 펄스 진폭을 하나의 명제로 쓴다:

$$\langle r|D_bUD_a|w\rangle+\sigma s^2\langle r|G_bUG_a|w\rangle,\qquad D=I+(c-1)G^2.$$

홀수 항이 사라지는 조건(접근이 지지 집합 $S$를 $S$ 밖으로 보낸다)과, 경로 수가 $G_bG_a$의 연결성으로 정해진다는 점을 함께 적는다. 24–26단계 표와 27a B5 결과를 재현하는지 확인한다. 수정 원고의 "Encoding dependence" 절을 이 명제로 압축할 수 있다.

**E5. 그 밖.** n=4로 확장(경로 수 37/0/8/10, 대비 크기 재계산 필요)하거나 cutoff 3을 시도할 수 있다. 둘 다 E1–E2 이후에 할 일이다. *정확 단계 완료: [34단계](research_result34_code_preserving_extension_2026-12-01.md). 유한 샷 예산은 그 노트의 스카우팅 표를 본다.*

## 5. 코드 지도 (재사용할 것)

| 위치 | 내용 |
|---|---|
| `src/relational_atlas_i01/holdout/qiskit_rank_holdout24_charge_graph.py` | `N=3`, `CUTOFF=2`, `ANGLE=0.83`, `TAU=π/2`, `SHIFTS`, `BIAS`, `weights_and_vectors`, `clock_bits`, `settings`, `coefficient_count`, `prior.frozen_label_weights` |
| `..._25_invalid_extension.py` | `classes(cutoff)`, `phase_diagonal(n, cutoff, angles, extension)`, `joint_preparation` |
| `..._26_physical_access.py` | `analytic_probability(prepared, reference, phases, source, return_, cutoff, clock, angle)` (diagonal·transfer 항 반환), `code_preserving_rx`, `aer_circuit`, `valid_code_indices`, `invalid_mass`, `enumerate_counts` |
| `..._27a_exact_design.py` | `signed_physical` (부호 포함 희소식), `physical_circuit`·`aer_physical` (부호 포함 Aer 회로), 그리고 cutoff-1 쪽 `insert_at_barriers`, `pulses`, `merge_slots` |
| `holdout/_twirl_family.py` | **유한 샷 파이프라인 전체 (공용)**: 검정군 `POSITIVE`·`NULLS`, `contrast(counts, shots, weights)`, `wald`, `exact_contrast`, `split_table(seed)`, `seed_for(base, ...)`, 보정 감사 `calibration(exact, seed)`, 병렬 체크포인트 취득 `acquire(build=..., method=..., noise_model=..., ...)`, 분석 `analyze(..., direction_reference=...)`. 단, 예산(`SHOTS_PER_LABEL`)과 설정 격자는 cutoff-1 회로 기준이므로, 코드 보존 회로(L=7, 시계 4비트)에 쓰려면 격자와 예산을 매개변수로 빼는 작업이 먼저 필요하다 |
| `..._27b_twirl_shots.py` | 단계 정의의 본보기: 회로 생성(`build_circuit`), 시드, 정확 모형, 동결 Λ. 공용 함수 이름도 다시 내보낸다 |
| `..._28a_noisy_twirl.py` | 잡음 시나리오 삽입(`error_slots`, `signed_pulses`), 밀도행렬 격자, 시나리오별 Λ 평가(`pair_lambda`, `single_lambda`) |
| `..._28b_noisy_twirl_shots.py` | 잡음이 있는 유한 샷 파이프라인: 정확 잡음 모형 묶음 계산, 구현 점검(`implementation_gate`), Aer `ReadoutError` 모형 |
| `holdout/_parallel_shots.py` | `run_jobs([(circuit, shots, seed, method, noise_model), ...], processes)`: 회로별 시드를 유지한 프로세스 풀 실행. 순차 실행과 결과가 같은지 `tests/test_parallel_shots.py`에서 확인한다 |
| `..._4b_weaknull.py` | `weak_null_test(first, second, shots_by_label, bootstraps, rng)` (축 3 × 라벨 7 고정 형태) |
| `scripts/scout_code_preserving_design.py` | §3의 수치 |
| `..._29a_code_preserving_design.py` | 코드 보존 회로의 각도·예산 선택, 희소 역준비 판독(`inverse_readout`, `AerMultiControlledRY`), 정확 Aer 사건 확률, 다항 표본기와 Pearson 감사(`multinomial_events`, `pilot_statistics`) |
| `..._29a2_sampler_audit.py` | 해시로 고정한 29a 설계 위에서 독립 표본기 감사(`frozen_design`) |
| `..._29b_code_preserving_twirl_shots.py` | 다항 표본 취득과 앞 단계 재검증(`validated_inputs`). 잡음 확장(E3)은 이 모듈과 28b를 함께 본보기로 삼는다 |
| `_twirl_family` 설계 도구 (2026-12-01) | `null_family_decision`, `twirl_retention`, `retention_power`, `binomial_calibration_check`, `pilot_shots_for_expected_count`. 쓰는 법은 [사전등록 가이드](../docs/PREREGISTRATION_GUIDE.md)에 있다 |
| `scripts/posthoc_review29.py` | 29단계 사후 검토(보정 진단, 사후 기준 적용) |
| `..._29c_replication.py`, `scripts/posthoc_pipeline_null_29c.py` | 새 기준(가족 판정, 잔존 상한, 이항 보정)의 본보기와 취득 경로 전체 영 점검 |
| `scripts/feasibility_e3_density_matrix.py` | E3 하드웨어 판별(밀도행렬 메모리, Aer 거부, 궤적 비용) |
| `..._32_unified_amplitude.py` | 부분 반전 생성자(`generator`, `rotation`, `code_active`)와 인코딩 일반 직접 진폭(`direct_grid`, `terms`, `path_counts`). n과 cutoff에 무관하다 |
| `..._34_code_preserving_extension.py` | 임의 (n, cutoff) 코드 보존 회로의 Aer 상태벡터 회로와 L-라벨 대비·Λ 스카우팅 |

새 실험 모듈은 `qiskit_rank_holdout29a_<이름>.py` 형태로 `holdout/`에 둔다. 파일 이름이 곧 CLI 실행 이름이며, `scripts/run.py <이름>`으로 실행된다. 반드시 `main()`이 있어야 한다(패키지 구조 테스트가 검사한다).

## 6. 작업 규칙 (이 저장소의 관례)

1. **사전등록 순서를 지킨다.**
   - 프로토콜 md를 `notes/`에 쓰고 **코드보다 먼저 커밋**한다.
   - 유한 샷이면 분석 코드를 **데이터 취득 전에** 다시 커밋한다.
   - 그다음 실행하고, 결과를 커밋한다.
   - 기준을 바꾸거나 결과를 재해석하지 않는다. 실패는 실패로 보고한다.
2. **결과를 남긴다.**
   - 원자료 JSON은 `results/`에 저장한다.
   - 결과 노트 `notes/research_resultNN_<이름>_<날짜>.md`를 쓴다.
   - `tests/test_<모듈명>.py`에 회귀 테스트를 추가한다. 빠른 단위 검사와, 저장 원자료에서 판정을 재현하는 검사를 둔다.
   - `README.md`와 `RESEARCH_STATUS.md`에 한 단락씩 추가한다.
3. **git.** 원격은 `Jeong-Jaeyun/Relational_Atlas`이고, `main`에 바로 커밋·푸시한다. force-push는 하지 않는다. `tmp/`, `code/`, `.vscode/`는 추적하지 않는다.
4. **주장 범위.** 기준 문서는 [수정 원고](topic_decision_revised_2026-11-13.tex)다. 메커니즘의 일반형은 선행연구(게이지 위반의 2차 과정, 대칭 보호)에 속한다. 이 프로젝트의 기여는 "이 회로의 정확 관측량과 사전등록 검정"이다. 차원 선택을 주장하지 않는다.

## 7. 알려진 함정

- **Windows + Aer 0.17.2.**
  - 합성된 `multiplexer`(StatePreparation)를 그대로 넘기면 접근 위반으로 죽는다. 상태 준비는 `SetStatevector`로 하거나, u3/cx로 transpile한다.
  - 제어 RX 생성자가 내는 `c3rx_o0` 명령을 조립하지 못한다. 26단계처럼 16×16 `UnitaryGate`를 쓴다.
  - `RYGate(θ).control(11)`(이름 `c11ry`)도 받지 못한다. 다중 제어 RY는 Aer 고유 명령 `mcry`를 쓰는 `AerMultiControlledRY`(29a 모듈)를 쓴다. 이 클래스는 표준 분해를 정의로 갖고 있어 transpile할 수 있다. 이름만 붙인 불투명 `Gate("mcry", ...)`는 쓰지 않는다.
- **`contrast()`는 횟수를 받는다.** 확률을 넘기면 비율이 p/n이 되어 Λ가 0이 된다. 27b에서 사전 점검이 이 버그를 잡았다. 정확 확률에는 `exact_contrast()`를 쓴다.
- **시계 수락률.** cutoff-1은 1/4, 코드 보존 회로는 1/16(시계 4비트)이다. 결합 확률과 분산이 작아지는 주된 이유다.
- **확률 0인 셀.** 27b의 같은 큐비트·σ=−1에는 완전 상쇄로 0인 셀이 두 개 있었다. Wald 비교에는 문제없지만 약한-null 검정에 넣으면 안 된다.
- **회로를 하나씩 순서대로 실행하면 사실상 코어 하나만 쓴다.** 27b–28b가 그랬다(측정 약 1.1코어). `--workers`나 `max_parallel_threads`는 회로 한 개의 내부 스레드에만 영향을 주는데, 작은 회로와 측정 샘플링은 거의 병렬화되지 않는다. 게다가 실행 관례의 `OMP_NUM_THREADS=1`이 Aer의 OpenMP 스레드도 1로 묶는다. 대책은 두 가지다.
  - 샷이 있는 실행은 `_parallel_shots.run_jobs`로 프로세스 병렬화한다.
  - 정확 확률 계산은 회로들을 한 번에 묶어 `max_parallel_experiments`로 실행한다. 28a는 회로를 하나씩 돌려(회로당 약 0.45초) 66분이 걸렸다. 28b는 같은 정확 확률을 묶음으로 계산했고, 결과가 28a 값과 일치했다(W2 Λ=25.2831…).
  - 이 PC(i5-8350U)는 물리 4코어, 논리 8코어다. 긴 실행을 시작하면 몇 분 안에 CPU 사용률부터 확인한다.
- **시드.** 회로마다 고유한 시드를 쓴다(27b `seed_for`). 묶음 실행 하나에 시드 하나를 주면 실험 사이의 독립성이 분명하지 않다.
- **라벨 가중치.** `graph.prior.frozen_label_weights(7)`과 `shots3.shot_allocation(spl, "skewed")/합`은 같은 skewed 배분에서 나오지만, 반올림 때문에 아주 작게 다를 수 있다. 유한 샷 분석에서는 실제 배분에서 나온 가중치를 쓴다.

## 8. 실행 명령과 비용 측정

프로젝트 루트에서 PowerShell로 실행한다:

```powershell
$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
& 'C:\Users\user\anaconda3\Library\bin\conda.bat' run --no-capture-output -n quantum python scripts/run.py --list
& 'C:\Users\user\anaconda3\Library\bin\conda.bat' run --no-capture-output -n quantum python scripts/scout_code_preserving_design.py
& 'C:\Users\user\anaconda3\Library\bin\conda.bat' run --no-capture-output -n quantum python scripts/test.py
```

다른 환경에서는 Python 3.12에서 `pip install -r requirements-research.txt`와 `pip install --no-deps -e .`를 실행한다([개발 안내](../docs/DEVELOPMENT.md)).

**측정한 비용** (2026-11-30, 이 PC, 6스레드, 다른 작업이 없을 때).

| 회로 | 샷당 시간 | 2²⁴ 예산(8.5×10⁹회 준비)의 순수 샘플링 시간 |
|---|---:|---:|
| 코드 보존 16큐비트, 이상적 statevector, 측정 샘플링 최적화 사용 | 1.45–1.55µs | 약 3.5시간 |
| 비교: cutoff-1 8큐비트, statevector | 약 1.1µs | — |
| 비교: cutoff-1 8큐비트, 밀도행렬 + 잡음 + 읽기 오류(28b) | 약 5µs | — |

위 수치는 단일 프로세스 기준이다. `_parallel_shots`로 병렬화하면 이 PC에서 약 3배 빨라진다(27b 표 하나를 다른 작업과 함께 돌렸을 때 1.9배를 측정했다). 회로를 하나씩 실행할 때의 오버헤드는 별도다(statevector 회로당 1초 미만). 체크포인트 저장과 이어서 실행하는 기능은 27b의 `acquire`를 그대로 따르면 된다.

## 9. 다음 사람이 결정할 것

*1–3번은 29단계에서 결정되었다: ε=2.0(최소 W 최대화), 다항 표본기와 29a2 동등성 감사, W2를 같은 가족에 유지. 4번(잡음)은 하드웨어가 마련될 때까지 연기되었다(30단계 판별).*


1. 각도 ε를 다시 정할지, 그리고 선택 규칙은 무엇으로 할지. 권장은 후보 집합 {1.2, π/2, 2.0, 2.4}에서 최소 W를 최대화하는 것이다.
2. 예산과 표본기: Aer 직접 샘플링으로 갈지, 동등성 검사를 갖춘 빠른 표본기를 쓸지.
3. 다른 축·같은 부호 클래스의 W를 같은 가족에 둘지, 따로 분리할지.
4. 잡음 확장(E3)을 유한 샷 전에 할지 후에 할지. 28단계의 결과를 참고한다.

## 10. 관련 문서

- 회로와 경로: [24·25단계 결과·증명](research_results24_25_charge_graph_2026-10-06.tex), [26단계 프로토콜](research_protocol26_physical_access_2026-10-15.md)·[결과](research_result26_physical_access_2026-10-15.md)
- 선행연구와 범위: [문헌 검토](literature_review_2026-11-13.md), [수정 원고](topic_decision_revised_2026-11-13.tex)
- 방법의 본보기: [27a 결과](research_result27a_exact_design_2026-11-13.md), [27b 프로토콜](research_protocol27b_twirl_shots_2026-11-13.md)·[결과](research_result27b_twirl_shots_2026-11-13.md), [28a 프로토콜](research_protocol28a_noisy_twirl_2026-11-30.md)·[결과](research_result28a_noisy_twirl_2026-11-30.md), [28b 프로토콜](research_protocol28b_noisy_twirl_shots_2026-11-30.md)·[결과](research_result28b_noisy_twirl_shots_2026-11-30.md)
- 전체 현황: [RESEARCH_STATUS.md](../RESEARCH_STATUS.md)
