# I01 연구 현황 (작성 2026-10-04, 최종 갱신 2026-12-01)

핵심 질문은 “어떤 조건에서 **실제 큰 공간방향의 개수**가 3으로 선택되며, 그것을 단순한 관측기 Fisher rank 3과 어떻게 구별하는가?”이다. 현재 답은 아직 없다. 이 폴더의 계산은 후보 메커니즘을 걸러내는 토이 실험이며, 기존 끈 감김 기작을 I01의 경쟁 기준선으로 사용한다.

## 확보한 결과

| 모형 | 확인한 현상 | 남은 간극 |
|---|---|---|
| 대각 제약 $P=0$ | $T^4/U(1)\cong T^3$ | 제약을 가정했고 $n=5,6$이면 4,5방향을 남김 |
| 순열대칭 활성화 | $2<-a/b<3$의 유한 구간에서 세 활성 축 | 모수 비율의 기원, 유한 온도 및 한 분기 고정의 문제 |
| 국소 끈 조우 | 독립 접선·상대 운동에서 $d=3$ 임계 | 곧은 평행 끈 또는 상대 운동 0이면 영두께 3D 교차가 사라짐 |
| 주기적 $T^d$ 반대 감김쌍 | 굴곡 진폭 0.15에서 $d=3$ 영두께 교차율 0.05775; $d=4,5$는 표본에서 0 | 실제 끈의 재연결률, 팽창 방정식 없음 |
| Qiskit 회로/검출기 대조군 | $P=0$ 상태와 전하-위상 평균 검출기는 $n=4$에서 모두 Fisher rank 3이나, 비제약 상태는 rank 4 | 전자는 제약을 가정했고 후자는 측정 정보 손실; 어느 쪽도 3의 보편 선택이 아님 |

Qiskit 2.4.2/Aer 0.17.2 첫 회로 연구는 [LaTeX 노트](notes/why_three_qiskit1.tex), [조건 검출기 코드](src/relational_atlas_i01/phase_reference/qiskit_condition_probe.py), [조건 검출기 원자료](results/qiskit_condition_probe.json)에 있다. 정확 QFI는 $n=3,4,5,6$에서 $P=0$이면 각각 rank $2,3,4,5$다. $n=4$의 8큐비트 회로와 396개 유한-shots 측정 회로는 제약/검출기 효과를 분리했다. 전하-위상 평균 검출기의 rank 3은 물리적 상태공간 축소가 아니다. 위상 기준의 99%를 잃은 검출기는 정확 rank 4이면서도 1% 고유값 판정에서는 겉보기 rank 3이다. 이 임계는 모델·측정·판정선에 의존한다.
유한-shots의 rank 판정은 안정성도 달랐다. 회로별 이진 확률을 재표본화한 300회 bootstrap에서 비제약 rank 4는 300회, $P=0$ rank 3은 285회, 전하-평균 검출기의 rank 3은 235회였다. 이는 임계값 판정의 안정도이지 정확 rank의 확률이 아니다.

[유한 시계 코드](src/relational_atlas_i01/phase_reference/qiskit_clock_probe.py)와 [시계 원자료](results/qiskit_clock_probe.json)는 10큐비트 에너지 매칭 상태를 준비했다. 시계 결과에 조건화한 복귀 충실도는 $\tau/\pi=0,1/4,1/2,3/4,1$에서 정확히 $1,0.502,0.170,0.502,1$이고, 16,384 shots Aer 측정은 이에 근접했다. $\pi$ 재귀는 $P=0$일 때 이 cutoff 모형의 에너지가 짝수라는 성질에 의해 강제된다. 같은 가중치의 비제약 상태에서는 $\pi$ 복귀 충실도가 $6.95\times10^{-7}$이다. 제약과 시계는 모형에 미리 준비한 것이며 동역학적으로 유도되지 않았다.

새 [위상 표지 개입 노트](notes/why_three_qiskit2.tex), [코드](src/relational_atlas_i01/phase_reference/qiskit_phase_label_intervention.py), [raw counts와 분석 JSON](results/qiskit_phase_label_intervention.json)은 동일한 위상 표본과 측정 횟수에서 표지를 유지/삭제한 결과를 직접 비교한다. 비제약 상태의 정확 CFI rank는 유지 시 4, 삭제 시 3이며 $P=0$ 대조군은 둘 다 3이다. 공통 위상 $0\to0.3$ rad 변화의 2000회 조건부 재배분 검정에서 비제약/표지 사용 $p\le0.00050$, 비제약/표지 삭제 $p=0.755$, 제약/표지 사용 $p=0.550$, 제약/표지 삭제 $p=0.414$였다. 외부에서 보정된 위상 표지라는 자원 가정이 필요하다. 부분 손실 $\epsilon=1-\eta\to0$에서는 표지 없는 혼합의 공통 정보가 $\epsilon^2$, 어느 시행의 표지가 있는지 알면 $\epsilon$으로 감소함을 구분했다(수치 기울기 1.987, 1.000). 자발적 차원 선택 판정은 보류다.

[영점 보정·드리프트 노트](notes/why_three_qiskit3.tex), [코드](src/relational_atlas_i01/phase_reference/qiskit_phase_anchor_audit.py), [원자료](results/qiskit_phase_anchor_audit.json)는 위상 표지가 기록돼도 블록별 미지 영점 $\delta_b$가 있으면 과학계의 공통 위상과 정확히 혼동됨을 보였다. 과학 데이터만의 nuisance-profiled Fisher rank는 3이고, 알려진 위상 anchor를 각 블록에 추가하면 비제약 상태의 rank는 4, $P=0$ 상태는 여전히 3이다. 과학위상 0.300 rad, 블록 영점 $-0.150,+0.350$ rad를 넣은 Aer 216회로 실험을 5개 seed로 반복했다. 영점을 0으로 오해하면 블록별 과학 위상 추정은 0.1480/0.6515 rad로 갈라지지만, 기준 측정 보정 후 0.2975/0.3035 rad로 모였다. 다섯 결합 추정치는 0.2980–0.3022 rad였다. 블록 내 기록되지 않은 위상 지터 $\sigma=0\to0.8$ rad의 정확-확률 수치 적분에서는 공통 방향 정보가 0.2763에서 0.0457로 약화됐다. 별도 위상 기준 자원 없이는 표지만으로 rank 4를 회복했다고 해석할 수 없다.

[유한 시계·표지·기준 위상 개입 노트](notes/why_three_qiskit4.tex), [코드](src/relational_atlas_i01/phase_reference/qiskit_clock_anchor_intervention.py), [원자료](results/qiskit_clock_anchor_intervention.json)는 같은 검출기 판별을 5준위 에너지 매칭 시계의 조건부 측정 아래 재시험했다. 비제약 상태의 정확 rank는 표지 보존/삭제/미지 영점/기준 보정에 대해 $4/3/3/4$, $P=0$ 대조군은 $3/3/3/3$이다. $0\le\tau\le\pi$의 201점 스캔에서 이 rank는 유지됐지만, $\tau\simeq\pi/2$에서 비제약 공통방향 Fisher 정보는 $\tau=0$ 대비 약 15배 작았다. 432회로×4096 shots의 Aer 실험에서 기준 보정 공통 위상은 $\tau=0$에서 0.2956 rad(근사 95% 구간 [0.2846,0.3067]), $\tau=\pi/2$에서 0.3123 rad([0.2703,0.3544])로, 주입값 0.300 rad와 일치했다. 표지 보존 비제약 대조군의 두 블록 차이만 두 위상에서 유의했다(2000회 재배분 $p\le0.00050$). 후선택 성공률은 약 0.2이므로 조건부 정보는 회로 준비 비용을 감안해야 한다. 시계와 제약 및 기준 위상은 여전히 설계된 자원이다.

[기준 측정 사이의 드리프트 노트](notes/why_three_qiskit5.tex), [코드](src/relational_atlas_i01/phase_reference/qiskit_clock_drift_intervention.py), [원자료](results/qiskit_clock_drift_intervention.json)는 기준 위상 자원의 **시간 해상도**를 검증했다. $\delta(u)=\beta_0+\beta_1u+4\gamma u(1-u)$에서 과학 측정을 $u=1/2$, 기준 측정을 $u=0,1$에 놓으면 곡률 $\gamma$와 공통 과학 위상이 정확히 혼동된다. 비제약 정확 Fisher rank는 곡률을 0으로 고정하면 4, 곡률을 허용하고 양 끝 기준만 쓰면 3, 가운데 기준을 추가하면 4다. $P=0$ 대조군은 모두 3이다. 주입 $\alpha=0.300$, $\gamma=0.220$ rad의 Aer 432회로×4096 shots에서는 $\tau=0$에서 양 끝 선형 보정 추정 0.5180 rad가 중간 기준 보정 후 0.2975 rad로 바뀌었다. $\tau=\pi/2$에서는 각각 0.5035, 0.2960 rad였다. 곡률은 기준 데이터만으로 각각 0.2205, 0.2075 rad로 추정됐다. 따라서 잘못된 선형 가정 아래 계산된 rank 4와 좁은 오차구간도 올바른 과학 위상을 보장하지 않는다.

[기준점 에일리어싱 노트](notes/why_three_qiskit6.tex), [코드](src/relational_atlas_i01/phase_reference/qiskit_clock_alias_audit.py), [원자료](results/qiskit_clock_alias_audit.json)는 미지의 빠른 진동을 가진 시간 드리프트에서 균일한 기준점이 놓칠 수 있는 현상을 검사했다. 과학 시점 $u=3/8$과 다섯 기준점 $u=0,1/4,1/2,3/4,1$을 정해 두고 $A\sin(4\pi u)$, $A=0.180$ rad를 주입했다. 이 모드는 다섯 기준점에서 모두 0이므로, 사인 진폭을 미지 nuisance로 허용한 비제약 Fisher rank는 3이다. 사이의 $u=1/8$ 검증점은 사인 모형 아래 rank를 4로 복원하지만 그 모형을 알아야 한다. 아홉 점 격자에 포함된 과학 시점 $u=3/8$의 기준 측정은 그 모형을 적합하지 않고도 직접 영점을 보정한다. Aer 864회로×4096 shots에서 $\tau=0$의 다섯 점 보간 과학 위상 추정은 0.1150 rad, 과학 시점 기준 보정은 0.2940 rad였다(참값 0.300). $\tau=\pi/2$에서는 0.1348/0.3230 rad로 신호가 약해져 오차구간이 넓다. $P=0$ 정확 불변성과 별개로 Aer 초기 16 seed×2 위상 대조검정 32개 중 5개가 명목 $p\le0.05$였고, 정확 확률로 만든 독립 이항표본 1000쌍에서는 각 위상 53개였다. 이후 20 seed를 추가한 품질 감사 결과는 아래에 따로 기록했다.

[확률적 드리프트 브리지 노트](notes/why_three_qiskit7.tex), [코드](src/relational_atlas_i01/phase_reference/qiskit_clock_stochastic_bridge.py), [원자료](results/qiskit_clock_stochastic_bridge.json)는 기준/과학 시점이 일치하지 않을 때의 정보 비용을 분리했다. 영평균 지수상관 가우스 토이 모형에서 완벽하게 알려진 양쪽 기준점 사이 과학 시점의 조건부 분산은 $v=\sigma^2\tanh(h/\ell)$이다. $\sigma=0.120$ rad, $h/\ell=0.05,1.0$에서 블록당 잔차 SD는 0.0268, 0.1047 rad다. 개별 잔차를 자유 nuisance로 프로파일하면 비제약 Fisher rank는 $\tau=0,\pi/2$ 모두 3이다. 영평균 법칙과 독립 블록을 추가 가정한 20,000-ensemble 지도에서 $\tau=0$, 8블록의 ``샷만'' 근사 95% 구간 포괄률은 간격에 따라 0.380/0.095였고 브리지 분산을 포함하면 0.948/0.950이었다. Aer 1728회로×4096 shots의 각 8블록 평균은 참값 0.300 rad에 대해 0.2954/0.3745 rad였다. 넓은 간격의 한 실현은 브리지 포함 95% 구간도 0.0018 rad 차이로 참값을 놓쳤으며 사전 seed를 바꾸지 않았다. 반복적 포괄률은 개별 구간 포함을 보장하지 않는다.

[사전 고정 선검증 프로토콜](notes/prevalidation_protocol_2026-10-04.tex)과 [결과 노트](notes/why_three_prevalidation1.tex)는 원래의 $n=4$, 9표지 설정 밖으로 개입 판별을 홀드아웃했다. $n=3,4,5,6$, 두 가중치·두 검출기 바이어스·두 시계 위상·두 표지 수·비제약/$P=0$의 128행에서 상태 QFI 패턴 실패는 0개였고, 충분한 표지 $L=2n+1$의 64행에서는 사전 선언한 CFI rank 패턴 실패가 0개였다. 반면 짧은 $L=2n-1$의 비제약 32행 중 16행은 표지를 지워도 공통 위상 정보가 남았다(모두 $\tau=0$). 이는 일반화의 반례이자 표지 해상도의 적용 경계다. [정확 격자](results/qiskit_rank_holdout_grid.json), [독립 Statevector/Aer density-matrix 회로 대조](results/qiskit_rank_holdout_circuit.json), [288회로·각 4096 shots의 Aer 원자료](results/qiskit_rank_holdout_shots.json)를 저장했다. $n=3$ 유한 샷에서 정확 null인 조건도 명목 $p<0.05$를 냈고, 정확 양수인 약한 신호는 검출되지 않았다. 따라서 정확 rank, 운영적 rank, 유한 샷 검정력을 혼동하지 않는다. 16검정 Bonferroni 비교는 결과를 본 뒤 추가한 탐색적 진단이며 확증 검정이 아니다.

[선검증 2 사전 프로토콜](notes/prevalidation_protocol2_2026-10-04.tex)과 [결과 노트](notes/why_three_prevalidation2.tex)는 단일 복귀 프로젝터와 원래 시계 스펙트럼 밖을 시험했다. 기준 상태 폭을 바꾼 프로젝터, 두 프로젝터의 비투영 혼합 POVM, 전하 twirl 효과와 세 스펙트럼, 균일/비균일 표지 분포를 432행에서 교차했다. 균일 표지 삭제·$P=0$·전하 twirl 중 하나가 공통 위상 불변성을 보장하는 360행에서는 불변성 및 삭제 rank $n-1$ 실패가 0개였다. 반대로 비균일 표지의 비제약 coherent 검출 72행에서는 표지 삭제 후 잔여 공통 위상 반응과 rank $n$이 72개 모두에서 나왔다. 즉 실제 표본 분포를 무시하고 ``표지를 버렸으므로 한 방향이 소실됐다''고 결론내릴 수 없다. [정확 격자](results/qiskit_rank_holdout2_grid.json)의 미분은 중앙차분 최대 오차 $1.71\times10^{-11}$로 대조했고, [독립 Qiskit 회로](results/qiskit_rank_holdout2_circuit.json)의 Statevector/Aer density-matrix 확률 차이는 최대 $2.43\times10^{-15}$/$3.05\times10^{-15}$였다. 이는 구조 및 구현 검증이고 유한 샷 검정력·다른 cutoff·기준 분포 추정 오차까지 검증한 것은 아니다.

[선검증 3 사전 프로토콜](notes/prevalidation_protocol3_2026-10-04.tex)과 [정정이 포함된 결과 노트](notes/why_three_prevalidation3.tex)는 비균일 표지의 정확 양수가 Aer 유한 샷에서 보이는지 시험했다. $n=3$, 7표지, 두 시계 위상, 균일/비균일 배분, 비제약/$P=0$의 336회로를 workers 6으로 실행해 [raw counts](results/qiskit_rank_holdout3_shots.json)를 보존했다. 하지만 원래의 층별 재배분 검정은 **각 표지별 두 블록 확률이 같다는 강한 null**을 가정했다. 균일 표지의 비제약 상태에서는 표지별 확률이 달라도 합산 확률이 같을 수 있으므로, 구 $p$값과 Bonferroni 판정은 약한 합산 null의 확증 검정에서 철회한다. [사후 이항·재가중 감사](results/qiskit_rank_holdout3_audit.json)는 기록된 표지를 균일 가중치로 다시 합치면 차이가 사라지는 방향과 일치함을 보였지만 탐색적 진단일 뿐이다. 새 통계량과 독립 Aer seed를 [선검증 4b 프로토콜](notes/prevalidation_protocol4b_2026-10-04.tex)에 먼저 고정했다. 이 회로는 에너지 대각 위상 유니터리이며 별도 시계 레지스터 후선택은 구현하지 않았다.

[선검증 4b 결과 노트](notes/why_three_prevalidation4b.tex)는 구 검정을 철회한 뒤 경계 보존 합산-null bootstrap을 사전 고정하고 독립 Aer seed 20261020으로 336회로를 재실행했다. 10000 bootstrap 패널과 8검정 Bonferroni 문턱 $0.00625$에서 비균일/비제약/$\tau=0$만 검출됐다(Monte Carlo 해상도 바닥 $p=1/10001\approx0.00010$). 균일 표지와 $P=0$ 여섯 정확-null 조건은 검출되지 않았고, 비균일/비제약/$\tau=\pi/2$의 정확 양수는 $p=0.12249$로 검출되지 않았다. [새 raw counts와 주 검정](results/qiskit_rank_holdout4b_weaknull.json), [사후 정확-이항 감사](results/qiskit_rank_holdout4b_audit.json), [구 raw counts의 사후 재분석](results/qiskit_rank_holdout3_weaknull_logistic_diagnostic.json)을 구분해 보관했다. 최초 가법 null 투영은 낮은 확률을 $[0,1]$ 밖으로 보내 [원래 4 프로토콜](notes/prevalidation_protocol4_2026-10-04.tex)의 중단 규칙대로 새 Aer를 실행하지 않았고, 그 실패도 [4b 사전 정정](notes/prevalidation_protocol4b_2026-10-04.tex)에 남겼다. 이 성공은 선택된 토이 회로의 통계 보정과 한 독립 seed의 재현이며, 유한 시계 일반론은 아니다.

[약한-null 검정의 사후 정확-이항 calibration](results/qiskit_rank_holdout4b_calibration.json)은 정확 합산 null이지만 표지별 블록 확률은 다른 균일/비제약 두 조건과 $P=0$ null을 각 200패널로 평가했다. 명목 5% 양성은 각각 7/200, 7/200, 9/200이고 가족 문턱 0.00625 양성은 1/200, 3/200, 1/200이었다. 강한 양수의 가족 문턱 검출은 197/200, 약한 양수는 9/200이었다. 따라서 $\tau=\pi/2$의 새 Aer 미검출은 이 예산의 낮은 검정력과 양립한다. calibration은 선택한 정확 토이 모형에서 사후에 한 방법 감사이지, 일반적인 오류율 보장은 아니다.

[선검증 5 사전 프로토콜](notes/prevalidation_protocol5_2026-10-04.tex)과 [결과 노트](notes/why_three_prevalidation5.tex)는 무작위 표지 수 요동과 목표 표지 분포의 블록 간 변화를 구분했다. 과학 위상은 세 블록 모두 0으로 고정하고, $A,B$는 각각 독립적인 균일 표지 추출, $C$는 비균일 목표에서 표지를 추출해 Aer 252회로를 실행했다. 사전 8검정 표지 삭제 가족에서는 $A-C$ 비제약의 $\tau=0,\pi/2$만 문턱 $0.00625$를 통과했다(둘 다 재배분 해상도 바닥 $1/10001$); $A-B$ 및 $P=0$ 여섯 대조군은 통과하지 않았다. 같은 [raw counts](results/qiskit_rank_holdout5_random_labels.json)에서 표지를 사용해 균일 목표로 표준화한 8검정 가족은 모두 문턱을 넘지 않았으나, $A-C$ 비제약/$\tau=\pi/2$의 명목 $p=0.0461$은 기록했다. [사후 20000패널 감사](results/qiskit_rank_holdout5_allocation_audit.json)에서 균일 목표의 무작위 표지 분산은 고정 배분보다 비제약/$\tau=0,\pi/2$에서 약 1.35/1.16배 컸다. 고정 배분 분산을 잘못 쓰면 명목 5% 양성이 $\tau=0$에서 12.44%로 부풀었고, 올바른 무작위 설계 분산에서는 4.92%였다. $P=0$에서는 두 분산이 같았다. 목표 분포가 알려져 있다는 가정과 독립 표지 생성은 남는다.

[기존 $P=0$ Aer 대조군의 별도 점검](results/qiskit_pzero_sampling_audit.json)은 초기 16 seed 뒤 추가한 독립 20 seed를 포함한다. 추가 40검정에서는 명목 양성이 1개였고 전체 72검정에서는 6개였다. 36 seed의 raw-count 차이 표준화 평균은 0.0205, 분산은 1.0359다. 5000개 정확 이항 패널의 95% 분산 범위 $[0.9457,1.0540]$ 안에 들고 분산 상측 꼬리는 0.0998이다. 전체 명목 양성 6/72의 독립 5% 이항 상측확률은 0.151이다. 추가 실행은 초기 이상을 본 뒤 결정했으므로 통합 수치를 확증적 $p$값으로 사용하지 않는다. 초기 높은 양성 비율은 추가 seed에서 반복되지 않았고, Aer 결함이나 물리적 변화로 단정할 근거는 현재 없다.

토러스 계산의 접촉 반지름 0.02에서는 $d=3$의 쌍 접촉률이 굴곡 0일 때 0.0100, 굴곡 0.15일 때 0.0818이었다. $d=4$는 각각 0.00026, 0.0067이었다. 구간별 선형 근사 6/12/24분할 및 Wilson 표본구간은 [실험 3 LaTeX 노트](notes/why_three_stage3.tex)에 기록했다.

접촉 후 소멸 및 반지름 팽창을 **별도 규칙으로 가정**하고, 세 축 단계에 이미 도달했다는 조건에서 평균 접촉 기회 30회·축당 감김쌍 1개·접촉 시 소멸률 1을 넣으면 굴곡 0.15의 3단계 정지확률은 0.763이다. 소멸률 0.1이면 0.010이다. 이 값들은 우주가 세 공간방향을 갖게 될 확률이 아니다.

[선검증 6 사전 프로토콜](notes/prevalidation_protocol6_2026-10-04.tex), [독립 반복 프로토콜](notes/prevalidation_protocol6b_2026-10-04.tex), [결과 노트](notes/why_three_prevalidation6.tex)는 에너지-상관 2-qubit 시계를 회로에 명시적으로 붙였다. 같은 회로 구조의 독립 seed 두 번에서 각각 336회로·44,040,192 준비를 실행했고, 합산 주 판정에서 비균일 표지·비제약 상태·$\tau=0$의 작은 양수만 견고하게 검출했다($p=0.0001$). $\tau=\pi/2$는 합산에서 $p=0.0039$였으나 단독 결과가 $0.2013/0.0058$로 엇갈려 안정적인 독립 재현으로 해석하지 않는다. 정확 영으로 예측된 여섯 조건은 가족 문턱을 넘지 않았다. 원자료는 [첫 실행](results/qiskit_rank_holdout6_clock.json), [반복](results/qiskit_rank_holdout6_clock_replicate.json), [합산](results/qiskit_rank_holdout6_clock_combined.json)에 보존했다. 코드 구조는 [개발 안내](docs/DEVELOPMENT.md)를 따른다.

[선검증 7 사전 프로토콜](notes/prevalidation_protocol7_2026-10-04.tex)과 [결과 노트](notes/why_three_prevalidation7.tex)는 명시적 2-qubit 시계 회로에서 국소 오류가 구조적 영을 작은 양수로 바꾸는지 시험했다. 상태 준비 직후 8 qubit amplitude damping, 과학 위상 뒤 6 system qubit phase damping, 모든 qubit의 독립 대칭 readout flip을 각각 단독으로 0.001/0.01/0.03에서 Aer density-matrix로 계산했다. 균일 표지에서 생기는 영과 $P=0$ 제약 영, 네 pooled null은 모든 scenario에서 $5.6\times10^{-17}$ 이하로 유지됐다. 강한 비제약 signal은 p=0.03에서 이상값의 0.933/0.954/0.849배로 감쇠했으나, 약한 $\tau=\pi/2$ signal은 대칭 readout 오류에서 1.858배로 커졌다. 이는 information recovery가 아니라 all-zero event가 전체 output bit-string의 가중합으로 바뀌는 관측 contrast 재가중이다. 다음 오류 검증은 phase-covariantㆍlabel-independent 채널의 범위를 넘는 coherent 준비 오류와 label-dependent 수락/측정 오류를 분리한다.

## 선검증 8--11: paired coherent reference mechanism

선검증 8은 한쪽 coherent $R_x$ fault와 label-dependent readout 오류를 분리했다. 한쪽 $R_x$는 sector 밖의 amplitude leakage만 만들고 $P=0$ constraint를 누설시키지 않았다. 반면 준비 직후 $R_x(\epsilon)$와 과학 위상 뒤 $R_x(-\epsilon)$를 같은 qubit에 두는 paired intervention(선검증 9)은 누설 amplitude를 reference sector로 되돌려 간섭시키며 constraint null을 $epsilon^2$에 가깝게 깨뜨렸다. exact Aer boundary scan(선검증 10)은 구조적 separation screen을 $epsilon=0.2$ rad에서, 기존 shot allocation의 detection screen을 $epsilon=1.0$ rad에서 처음 통과함을 사전 고정했다.

선검증 11은 이 두 amplitude로 finite-shot family를 실행했다: workers 6, label당 131072 shots, 10000 bounded weak-null bootstraps, Aer seed 20261104, 4-test Bonferroni threshold 0.0125, 총 22,020,096 preparations. paired constraint $\epsilon=1.0$은 $\chi^2_3=15.136$, bootstrap $p=0.00180$로 검출됐고, 강한 unrestricted positive control도 $p=0.00010$로 검출됐다. 반대로 exact-null uniform distribution control은 $p=0.72073$, subthreshold $\epsilon=0.2$ constraint는 $p=0.87751$이었다. raw joint-zero counts는 모두 corresponding clock-acceptance counts 이하임을 확인했다. 따라서 이 toy circuit에서의 coherent-reference leakage mechanism과 예측한 power boundary는 지지되지만, 차원 선택 또는 일반 이론의 주장은 여전히 보류한다. 결과와 사전등록 순서는 [9단계](notes/why_three_prevalidation9.tex), [10단계](notes/why_three_prevalidation10.tex), [11단계](notes/why_three_prevalidation11.tex), [raw output](results/qiskit_rank_holdout11_paired_shots.json)에 고정했다.

## 선검증 12--15: support-transfer selection rule and dimension boundary

선검증 12는 paired transverse intervention의 필요조건을 한쪽 pulse, 축($X/Y/Z$), 부호, q0-to-q1 support control로 분해했다. 한쪽 및 $Z$ intervention은 영을 보존하고 transverse paired intervention은 누설을 만들었으나, ``같은 qubit support가 필요''하다는 최초의 잠정 해석은 선검증 13에서 기각됐다. 여섯 same-support rows는 모두 $1.4421688575454\times10^{-3}$이고 q0-to-q1 conjugate partner는 영이지만, q0에서 다른 momentum pair로의 return은 $3.87617\times10^{-4}$ 또는 $6.97812\times10^{-4}$였다.

선검증 14의 36개 exact Aer transfer matrix는 symmetric error $1.6\times10^{-16}$ 안에서 네 encoding class로 닫힌다: same support $1.4421688575454\times10^{-3}$, conjugate partner $\leq1.6\times10^{-16}$, 다른 pair의 같은 sign bit $3.876167517154\times10^{-4}$, 다른 pair의 반대 sign bit $6.978119628691\times10^{-4}$. 선검증 15는 generalized energy-correlated clock에서 $n=3$ result를 $1.43\times10^{-17}$까지 재현했다. conjugate-partner zero와 same-support/opposite-sign leakage는 $n=2,3,4$에서 남지만, different-pair same-sign class는 $n=2$에서 영, $n=3,4$에서 비영이다. 따라서 관찰 현상은 dimension-independent universal law가 아니라 **이 toy family의 dimension-dependent reference-access interference rule**이다.

이 결과는 dimension selection 주장에 유리한 방향으로 과장하지 않는다. 오히려 ``왜 3인가''에 대해 현 시점에 말할 수 있는 것은: $n=3$에서 특이한 interference class가 존재하지만 $n=4$에서도 그 class가 남고, $n=2$에서만 한 class가 붕괴한다는 조건부 관찰뿐이다. 이후 검증은 이를 closed-form amplitude identity와 다른 cutoff/thermal weighting에서 분리 재현하고, finite-shot sampling은 새로운 조건과 family-wise criterion을 사전 고정한 뒤에만 사용한다.

## 선검증 16--18: angle law and finite-shot transfer-class confirmation

선검증 16은 $n=3$ 네 support class의 $epsilon$ response를 $0.1$부터 $\pi$까지 exact Aer로 지도화했다. three nonzero classes는 non-endpoint에서 leading $\sin^2\epsilon$ scale을 보이며 relative spread가 $2.61\times10^{-5}$, $9.41\times10^{-6}$, $9.52\times10^{-6}$였다. 그러나 $\pi$ endpoint의 $9.74\times10^{-8}$ (same support) 등 작은 residual은 raw Qiskit Statevector와 Aer가 probability $7.6\times10^{-15}$ 이내로 일치해, transpilation error로 지우지 않았다. 따라서 현 판정은 dominant $\sin^2\epsilon$ response이지 exact one-term identity가 아니다.

선검증 17은 $\epsilon=\pi/2$, 131072 shots/label, 10000 weak-null bootstraps의 새 4-test family로 support selection을 finite-shot 확인했다. same-support와 different-pair opposite-sign은 $p=0.00010$으로 0.0125 Bonferroni threshold를 통과했고, conjugate-partner null은 $p=0.84162$였다. different-pair same-sign은 exact $\Lambda=9.90$, observed $p=0.02640$으로 familywise cutoff를 넘지 못했다. 이는 observed zero가 아니라 경계 power로 해석했고, 선검증 18의 독립 doubled-budget (262144 shots/label, 새 seed) one-test replication으로 $\Lambda=19.80$, $\chi^2_3=37.51$, $p=0.00010$ 검출을 얻었다. 두 family는 합산하지 않는다. 세 nonzero class와 conjugate null class의 finite-shot 분리는 이제 이 fixed toy circuit에서 재현됐다.

당시 다음 우선 검증으로 잡은 finite-shot selection pattern의 국소 noise 민감도는 이후 선검증 19--23에서 exact density-matrix와 독립 경로 계산으로 수행했다. 현재 판정은 문서 끝의 2026-10-06 주제 결정에 따른다.

## 2026-10-04 당시의 연구 게이트 (역사적 기록)

1. 감김수 $W_i$, 반지름 $R_i(t)$, 팽창/마찰 및 재연결률을 함께 가진 모형을 정의한다. 선택 결과를 보고 매개변수를 고르지 않도록 초기조건과 탐색 범위를 먼저 고정한다.
2. 같은 초기조건 ensemble에서 최종 큰 반지름 수, 물질/파동의 전파 차원, 관측기 Fisher 차원을 **각기 독립적으로** 측정한다.
3. 끈 속도·굴곡 스펙트럼·접촉 두께·소멸률·밀도·초기 요동·격자 해상도를 바꾸어 3이 안정적인 상인지 확인한다. 3이 특별 초기조건에서만 나오거나 측정기 교체로 사라지면 우주적 차원 선택 주장에서는 탈락시킨다.
4. Qiskit의 다음 판별 게이트는 드리프트의 상관시간·평균을 미지수로 놓거나 비가우스/비정상 성분을 넣어, 확률 법칙의 오가정이 추정 편향과 구간 포괄률에 미치는 영향을 시험하는 것이다. 기준 측정 자체의 위상 오차도 아직 넣지 않았다. 다른 에너지 스펙트럼·시계 해상도에서 rank와 재귀가 어떻게 변하는지도 남았다. 201점 스캔의 비영 정보는 유한 격자 결과이지 연속 구간의 비영 정리가 아니다. 추가 구조 검증을 계속한다.
5. 선검증 2–6은 혼합/twirl POVM, 스펙트럼 변화, 비균일·무작위 표지, 수정된 약한-null 검정, 독립 2-qubit 시계 후선택 회로까지 확인했다. 다음 검증은 준비·위상·측정 오류를 분리해 구조적 영과 작은 양수가 언제 혼동되는지 살피고, 목표 표지 분포의 추정 오차·블록 내 상관·다른 cutoff를 평가하는 것이다. 약한 $\tau=\pi/2$ 신호는 합산 검출만으로 안정적으로 재현됐다고 판정하지 않는다. 현 판정은 **설계된 토이 계열의 부분 검증; 발전연구 주제와 일반 이론 주장은 모두 보류**다.

문헌상 이 분야의 선택 메커니즘과 상호작용률에는 이미 조건·반례가 있다: [String windings in the early universe](https://arxiv.org/abs/hep-th/0409121), [Dynamical Decompactification and Three Large Dimensions](https://arxiv.org/abs/0908.0955), [Interaction Rates in String Gas Cosmology](https://arxiv.org/abs/hep-th/0409162), [On three dimensions as the preferred dimensionality of space](https://arxiv.org/abs/1212.2115). 지금 단계의 기하학적 임계 자체는 새로운 발견으로 주장하지 않는다.

## 2026-10-06 주제 결정: 전하 섹터 경로 지문

사용자가 요청한 ``충분한 실험 후 주제 선정'' 게이트에 대해, 선검증 19--23과 정확 진폭 항등식을 완료했다. [정량 기여·선행연구 대비 LaTeX 원고](notes/topic_decision_2026-10-06.tex), [PDF](output/pdf/topic_decision_2026-10-06.pdf), [코드](src/relational_atlas_i01/holdout/qiskit_rank_holdout20_sector_paths.py), [수치 결과](results/qiskit_rank_holdout20_sector_paths.json)를 현재 판단의 기준으로 삼는다. 기존의 ``발전연구 주제 보류'' 문구는 이전 시점의 기록이며, 이제 작업 주제를 **제약 위상 간섭계에서 코히런트 기준 접근 오류의 전하 섹터 경로 지문**으로 채택한다.

핵심은 $P=0$ 입력과 복귀 기준의 사이에 짝지은 transverse 접근을 넣으면 복귀 진폭이 직접 경로와 두 번 반전된 경로로 정확히 분해된다는 것이다. 허용 경로 수는 same-support $T_n(0)$, 켤레쌍 0, 다른 쌍 같은 부호 $2T_{n-2}(-1)$, 다른 쌍 반대 부호 $2T_{n-2}(0)$이다. 이 수식은 $n=3$이 같은 부호 전이의 첫 개방 차원일 뿐 $n=4,5,6$에서도 열려 있음을 드러낸다. 두 항의 간섭과 제곱 항으로 이루어진 각도 법칙은 기존 Aer 36조건을 $1.16\times10^{-16}$까지 재현한다. 시계 $\tau=\pi/2$의 미사용 위상 설정에서도 raw Qiskit Statevector 대조가 통과했고, 균일 표지는 대비를 지운다. 따라서 관측 결과에는 비균일 위상 표지라는 자원 조건이 붙는다.

[19단계 잡음 스캔](results/qiskit_rank_holdout19_transfer_noise.json)에서 오류율 0.03의 켤레 null 누출은 준비 amplitude damping $7.21\times10^{-6}$, 위상 damping $2.56\times10^{-17}$, 대칭 읽기 오류 $1.65\times10^{-5}$이다. [21단계](results/qiskit_rank_holdout21_fault_locality.json)와 [23단계](results/qiskit_rank_holdout23_remote_faults.json)는 준비 감쇠 누출이 접근쌍 밖의 $q_2$--$q_5$에서 발생함을 보였고, [22단계](results/qiskit_rank_holdout22_readout_paths.json)는 읽기 누출의 1차 항이 거의 $q_1$의 한 비트 결과에서 옴을 보였다. 두 메커니즘은 구별되지만, 17단계 샷 예산에서 켤레 누출의 근사 noncentrality는 최대 0.0068이라 오류 위치를 실용적으로 판정했다고 주장하지 않는다.

선행연구 대비 기여는 **이 명시된 cutoff-one, $P=0$ 준비·복귀, 두 접근 pulse, 시계 투영, 위상 표지 배분에서 관측 대비를 정량적으로 예측**하는 것으로 좁힌다. 구체적으로 support-pair별 허용 경로 수와 $n=3$의 한 class 최초 개방, 두 항의 정확 각도 법칙, 독립 finite-shot 판별, 오류 채널·위치별 conjugate null 누출량이다. reference frame/초선택, 불완전 기준의 추정 정밀도, Abelian 대칭 회로, coherent 오류 방향성, 복귀 검증·대칭 후선택 자체는 이미 선행연구의 대상이다. 이 계산은 그 일반 개념들의 우선권이나 모든 문헌에 대한 독창성을 주장하지 않으며, 위치를 실용적으로 판정하거나 물리적 3차원 선택을 보인 것도 아니다. 다음 개발 과제는 일반 전하 그래프 정리, 다른 cutoff·검출기에 대한 사전 예측, 잡음 아래 샷 효율을 이 선정 주제의 범위 안에서 다루는 것이다. 이전 전체 회귀 테스트는 `scripts/test.py`에서 134개 통과했다.

## 2026-10-06 본연구 24--25: cutoff-two 경로 법칙과 중간 코드 위상 개입

완료 문서 PDF: [24단계 사전 예측](output/pdf/research_protocol24_charge_graph_cutoff2_2026-10-06.pdf), [25단계 사전 예측](output/pdf/research_protocol25_invalid_phase_extension_2026-10-06.pdf), [결과·증명](output/pdf/research_results24_25_charge_graph_2026-10-06.pdf). 새 단계 추가 후 전체 회귀 테스트는 `conda run -n quantum python scripts/test.py`에서 139개 통과했다.

[24단계 사전 프로토콜](notes/research_protocol24_charge_graph_cutoff2_2026-10-06.tex), [25단계 사전 프로토콜](notes/research_protocol25_invalid_phase_extension_2026-10-06.tex), [통합 결과·증명 노트](notes/research_results24_25_charge_graph_2026-10-06.tex)를 기록했다. 24단계는 각 축의 cutoff를 2로 늘린 one-hot 부호별 비트 코드에서 끝점 경로 수를 계수식과 독립 열거로 대조했다. 같은 비트/켤레/다른 축 같은 부호/다른 축 반대 부호의 $n=2,3,4$ 경로 수는 각각 $(5,0,0,2)$, $(19,0,2,2)$, $(85,0,8,10)$이었다. 즉 같은 부호의 첫 개방 $n=3$은 유지되지만 $n=4$ 경로 수는 cutoff-one의 4에서 8로 변한다. 고정된 $n=3$의 168개 복귀확률에 대해 희소 진폭 계산과 독립 Aer statevector의 최대 차이는 $4.77\times10^{-18}$로 사전 문턱 $10^{-11}$을 통과했다. [코드](src/relational_atlas_i01/holdout/qiskit_rank_holdout24_charge_graph.py), [원자료](results/qiskit_rank_holdout24_charge_graph.json).

25단계는 준비·복귀의 물리적 코드와 끝점 그래프를 고정하고, pulse 사이에서만 방문 가능한 유효하지 않은 multi-hot 코드에 부여한 위상을 바꿨다. cutoff-one에서는 모든 종류의 42점 확률 지도가 동일했다. cutoff-two에서는 같은 비트 종류의 지도가 최대 $3.4211169\times10^{-4}$ 달라졌지만, 켤레 및 다른 축 두 종류는 점별로 정확히 불변이었다. 사후 관찰된 같은 비트의 합산 대비 변화 최대값은 $2.440\times10^{-6}$이다. 24개 Aer spot check의 최대 오차는 $5.21\times10^{-18}$였다. 일반 유한 지지 명제는 닫힌 경로 $x\to X_ax\to X_bX_ax$를 중간 코드가 물리적인 경로와 그렇지 않은 경로로 분할한다. 서로 다른 축의 허용 경로는 중간 코드가 물리적이므로 코드 밖 위상 연장에 보호되지만, 같은 비트 경로 일부는 그렇지 않다. **경로 수는 구조적 허용 조건이지 신호 크기 결정식 자체가 아니다.** [코드](src/relational_atlas_i01/holdout/qiskit_rank_holdout25_invalid_extension.py), [원자료](results/qiskit_rank_holdout25_invalid_extension.json). 이 두 단계는 유한-shots 검출력·노이즈 안정성·우주적 차원 선택을 검증하지 않았다.

## 2026-10-15 본연구 26: 코드 보존 접근

[사전 예측](notes/research_protocol26_physical_access_2026-10-15.md)과 [간결한 결과](notes/research_result26_physical_access_2026-10-15.md)를 기록했다. 유효한 국소 코드의 $0\leftrightarrow\pm1$만 회전하는 접근을 사용하자 cutoff 2의 같은 접근/켤레/다른 축 같은 부호/다른 축 반대 부호 경로 수는 $n=2,3,4$에서 각각 $(2,0,0,2)$, $(9,0,2,2)$, $(37,0,8,10)$이었다. 다른 축 같은 부호의 첫 개방 $n=3$은 유지되고, $n=3$ 같은 접근 경로는 이전의 19개에서 9개로 줄었다. 336개 정확 복귀확률의 희소 진폭식-Aer 최대 차이는 $2.17\times10^{-18}$, 두 코드 밖 위상 연장 사이의 확률 차이는 0, 접근 후 코드 밖 확률은 최대 $2.22\times10^{-16}$이었다. 이 결과는 끝점 경로의 구조와 중간 코드의 위상 민감도를 분리한다. [코드](src/relational_atlas_i01/holdout/qiskit_rank_holdout26_physical_access.py), [원자료](results/qiskit_rank_holdout26_physical_access.json). 전체 회귀 테스트 141개 통과.

## 2026-11-13 저장소 정비

2026-10-06에 `notes/` 폴더가 휴지통으로 이동된 뒤 다시 만들어져, 이 문서와 README의 노트 링크 38개가 깨져 있었다. 원본 49개(선검증 1--18의 프로토콜과 결과, Qiskit 1--7, stage 1--3, `main.tex`)를 바이트 단위로 동일하게 복원했고, 그 뒤에 갱신된 `topic_decision_2026-10-06.tex`는 현재 판을 유지했다. 이제 프로젝트를 git으로 관리한다([원격 저장소](https://github.com/Jeong-Jaeyun/Relational_Atlas)). 주제 결정 원고의 잡음 누출 수치를 뒷받침하는 21--23단계에 회귀 테스트를 추가해 전체 154개가 통과한다. 새 테스트는 인용 수치, 19단계와의 교차 일치, 단일 큐비트 오류의 2차 비가법성, 두 관전 축의 대칭을 고정하고 21·22단계 일부를 재계산한다. 과학적 판정은 바뀌지 않았다.

## 2026-11-13 문헌 검토: 27단계 설계 전

[문헌 검토 노트](notes/literature_review_2026-11-13.md)는 주제 결정의 기여 범위를 선행연구에 비추어 다시 좁혔다. 섹터 밖을 거쳐 돌아오는 2차 전이 항은 게이지 위반의 2차 유효 과정(Halimeh–Hauke 2020)과 코히런트 게이지 드리프트(Lamm 외 2020)의 디지털 사례다. 균일 표지가 대비를 지우는 현상은 대칭 변환 평균(Tran 외 2021)과 같은 Z_L twirl이다. 경로 수는 삼항계수이며, 다른 축·같은 부호 클래스가 $n=3$에서 처음 열리는 것은 "보상 전하 −1을 담을 관전 축이 하나 필요하다"는 전하 균형 때문이다(무차별 열거로 $n=2$–6 재확인). 이 프로젝트에 고유하게 남는 기여는 정확한 두 항 진폭·각도 공식, 경로 클래스별 구조적 영과 그 보호 조건, 사전등록 유한 샷 검정이다. 켤레 누출을 샷 수만으로 Λ≈20까지 올리려면 $10^{10}$–$10^{11}$ 준비가 필요하므로, 27단계는 샷 없는 정확 계산(27a: 표지 에일리어싱 가설, twirl 예측 $\Delta^{\rm tw}=\sin^4(\epsilon/2)D$, 반복 증폭)을 먼저 하고, 그 결과로 유한 샷 예산(27b)을 정한다.

## 2026-11-13 본연구 27a: 샷 없는 설계 검증

[사전 프로토콜](notes/research_protocol27a_exact_design_2026-11-13.md)을 코드 작성 전에 커밋(`406b27d`)했고, [결과](notes/research_result27a_exact_design_2026-11-13.md)에서 사전 판정 17개가 모두 통과했다. (A) 선검증 1의 짧은 표지 실패 16행은 Z_L 평균에서 살아남은 전하 차이 $\pm(2n-1)$ 성분으로 128행 전체가 $3.3\times10^{-16}$ 이내로 재현되었다. τ=0에서만 실패가 나타난 것은 에일리어싱 항이 $\cos\tau$에 비례하기 때문이다(사후 유도, $1.7\times10^{-18}$ 확인). (B) 접근 펄스를 twirl하면(부호 무작위화) 간섭항이 정확히 소거되고, twirl 후 대비는 코히런트 대비보다 4–5자릿수 작다. 관측 대비는 거의 전부 간섭이며 17단계 예산의 Λ는 코히런트 10–49, twirl 약 0이다. (C) 블록을 k≥2번 반복하면 자기복귀 경로 14개가 열려 켤레 영이 $5.3\times10^{-4}$로 깨지고, 깨끗한 증폭도 일어나지 않는다. (D) 계산 기저에서 대각인 잡음(코히런트 Z, phase damping)은 켤레 영을 보존하고, 원격 $R_x$ 하나는 영을 깬다. 27b의 주 검정 후보는 σ=±1과 twirl을 비교하는 "twirl on/off"이고, 켤레 누출 위치 판정은 범위에서 제외한다. 전체 회귀 테스트 163개 통과.

## 2026-11-13 주장 수정

현재 주장의 기준 문서는 [수정 원고](notes/topic_decision_revised_2026-11-13.tex)([PDF](output/pdf/topic_decision_revised_2026-11-13.pdf))다. 10-06 원고는 기록으로 보존한다. 수정 사항은 다음과 같다.
- 메커니즘의 일반형은 선행연구(게이지 위반의 2차 과정, 코히런트 게이지 드리프트, 대칭 보호)에 속한다고 명시했다.
- 기여를 다섯 가지로 좁혔다: 이 회로의 정확한 진폭·각도 공식(부호와 twirl 극한 포함), 경로 클래스 표와 구조적 영, 대각 잡음 명제, 표지 자원의 에일리어싱 설명, 사전등록 유한 샷 판별.
- "n=3 최초 개방"은 관전 축 하나가 필요하다는 전하 균형 사실로 다시 썼다.
- 켤레 누출 위치 판정은 범위에서 제외했다.
- 24–26단계의 인코딩 의존성을 추가했다.

다음 단계는 27b(twirl on/off) 사전 프로토콜이다.

## 2026-11-13 본연구 27b: 유한 샷 twirl on/off

[사전 프로토콜](notes/research_protocol27b_twirl_shots_2026-11-13.md)(`316f0f1`)과 분석 코드(`5f8b8cd`)를 데이터 취득 전에 커밋했다. 4개 클래스 × 3개 조건(σ=+1, σ=−1, 샷별 무작위 σ)에서 라벨당 1,048,576샷, 총 528,482,304회 준비를 Aer로 실행했다.

[결과](notes/research_result27b_twirl_shots_2026-11-13.md):
- 취득 전 보정 감사를 통과했다.
- **사전 예측 12개와 보조 예측 3개가 모두 통과했다.** 부호 의존성은 χ²₃ = 182–625, 코히런트 대 twirl 차이는 77–127로 검출되었다(p ≤ 10⁻¹⁶).
- twirl 대비와 켤레 영은 모두 비검출이었다(p = 0.056–0.81). 켤레·twirl 조건의 p=0.0557은 기준선 0.05에 가깝다.
- 탐색 결과: 버린 twirl 기록을 다시 쓰면 간섭이 회수된다(χ²₃ = 92–338).

수정 원고에 이 결과를 반영했다. 전체 회귀 테스트 171개 통과.

## 2026-11-30 본연구 28a·28b: 잡음 아래 twirl on/off

**28a (정확 계산).** [사전 프로토콜](notes/research_protocol28a_noisy_twirl_2026-11-30.md)(`35eb334`)의 13개 시나리오를 계산했다: 이상 회로와, amplitude damping·phase damping·읽기 오류 및 그 조합을 p=0.001/0.01/0.03으로 넣은 경우. [결과](notes/research_result28a_noisy_twirl_2026-11-30.md)는 사전 판정 5개 모두 통과다.
- 양성 검정의 최소 Λ는 25.3, 영 예측의 최대 Λ는 0.087이다.
- phase damping 아래 twirl 후 대비는 8.4×10⁻¹⁰, 켤레 대비는 3×10⁻¹⁷이다.
- 사후 관찰: 복귀 부호만 twirl해도 amplitude damping 누출은 완전히 사라진다. 읽기 오류 누출은 두 펄스를 모두 twirl해야 사라진다.

**28b (유한 샷).** 28a의 사전 규칙이 고른 COMB_0.030에서 27b 검정군을 다시 실행했다. [사전 프로토콜](notes/research_protocol28b_noisy_twirl_shots_2026-11-30.md)(`0f2100f`)과 분석 코드(`8c93dac`)는 취득 전에 커밋했다. [결과](notes/research_result28b_noisy_twirl_shots_2026-11-30.md):
- 528,482,304회 준비, 밀도행렬 Aer.
- 구현 점검(z=0.47)과 보정 감사를 통과했다.
- **사전 예측 12개와 보조 예측 3개가 모두 통과했다.** 양성 χ²₃ = 30–442(가장 약한 W2는 p=1.3×10⁻⁶), 영 예측 p = 0.11–0.99.

**실행 효율.** 27b–28b는 회로를 하나씩 순서대로 실행해 사실상 코어 하나만 썼다. 회로별 시드를 유지한 프로세스 풀 도구 `holdout/_parallel_shots.py`를 추가했고, 27b 저장 계수를 비트 단위로 재현하는 것을 확인했다.

**인수인계.** 26단계 코드 보존 회로를 확장하는 방법은 [인수인계 문서](notes/handoff_stage26_code_preserving_extension_2026-11-30.md)에 정리했다. 설계 수치는 [scripts/scout_code_preserving_design.py](scripts/scout_code_preserving_design.py)로 재현한다. 전체 회귀 테스트 184개 통과.

## 2026-11-30 코드 정리 (동작 보존)

- **27b·28b 공용 모듈.** 두 단계가 함께 쓰는 검정군 정의, 통계, 보정 감사, 취득, 분석을 `holdout/_twirl_family.py`로 합쳤다. 두 단계 모듈에는 회로, 잡음, 시드, 정확 모형만 남았다. 취득은 회로별 시드를 유지한 채 프로세스 풀(`_parallel_shots`)로 병렬 실행할 수 있다.
- **4/4b 중복 제거.** 똑같은 분석 루프를 4단계 함수 하나로 합치고, 검정 함수와 프로토콜을 인자로 받게 했다.
- **죽은 코드 제거.** 쓰지 않는 함수 하나(15단계 `statevector_probabilities`)와 쓰지 않는 import 9개를 지웠다.
- **검증.** 다음을 모두 확인했다.
  - 이전 코드와 새 코드가 같은 입력에서 같은 결과를 낸다(4는 같은 기록된 오류로 멈춤, 4b는 출력 동일).
  - 27b·28b의 저장 분석과 보정 감사를 원시 계수에서 그대로 재현한다(bootstrap p값 포함).
  - 병렬 취득 경로가 저장 계수를 비트 단위로 재현한다.
  - 실험 파일 이름(CLI 이름)과 노트의 코드 링크는 바꾸지 않았다.
- 전체 회귀 테스트 186개 통과.

## 2026-11-30 본연구 29a·29a2·29b: 이상적 코드 보존 회로의 twirl on/off

[29a 정확 검증](notes/research_result29a_code_preserving_design_2026-11-30.md)은 336개 부호 지정 셀에서 희소식과 Aer의 결합 확률이 최대 $1.47\times10^{-17}$ 차이로 일치함을 확인했다. 사전 각도 선택 규칙은 $\varepsilon=2.0$을 골랐다. 라벨당 $2^{24}$에서 가장 약한 W2의 $\Lambda$는 30.64였다. 첫 표본기 파일럿은 최소 기대도수 기준에 미달했다. [29a2 독립 감사](notes/research_result29a2_sampler_audit_2026-11-30.md)는 셀당 262,144샷으로 같은 기준을 모두 통과했고, Aer 직접 측정과 다항 표본기의 Pearson 비교는 $p=0.4180$이었다.

[29b 유한 샷 결과](notes/research_result29b_code_preserving_twirl_shots_2026-11-30.md)는 정확 Aer 확률에서 8,455,716,864회 모의 준비를 다항 표본으로 집계했다. 취득 전 보정 감사와 양성 검정 6개, 방향 검사 3개가 모두 통과했다. 가장 약한 W2도 $p=8.45\times10^{-7}$로 검출됐다. 영 예측 6개 중 다른 축·같은 부호의 twirl 후 Z2가 $p=0.04030$으로 실패해 **전체 확증 판정은 실패**다. 29a에서 검증한 Z2 정확 대비의 최대 절댓값은 $4.07\times10^{-12}$다. [29b 원자료](results/qiskit_rank_holdout29b_code_preserving_twirl_shots.json)

전체 회귀 테스트 193개가 통과했다. 29b의 시드로 계수를 다시 생성하면 저장 원자료와 일치하고, 저장 계수로 보정 감사와 확증 판정을 재현했다.

## 2026-12-01 29단계 사후 검토와 설계 규칙 정비

[사후 검토](notes/posthoc_review29_2026-12-01.md)는 사전등록 분석이 아니며, 기록된 판정을 바꾸지 않는다.

**Z2 실패의 해석.** 우연한 위양성으로 보는 것이 가장 자연스럽다.
- 29b 예산에서 패널 2,000개로 다시 잰 약한-null 1종 오류율은 Z2 모형 5.6%(이항 p=0.22), 켤레 plus 4.85%다. 사전 감사의 0.090은 패널 200개의 변동이었다.
- 36개 잔차의 제곱합은 38.3이다.
- Z2 방향의 잔존 비율은 R=−0.17±0.13으로, 간섭의 잔재가 아니다.

**새 기준의 사후 적용.** 27b·28b·29b 모두에서 두 기준을 통과한다.
- 영 예측 가족 단위 판정(α/6)
- twirl 잔존 상한 R<0.5. 가장 큰 상한은 0.30이고, 설계 예산 검정력은 0.93 이상이다.

**함께 고친 것.**
- [사전등록 가이드](docs/PREREGISTRATION_GUIDE.md)를 새로 썼다: 영 예측의 이중 설계, 파일럿 예산 사전 계산, 보정 패널 1,000개 이상과 이항 판정, 시드·해시·실행 효율·Aer 주의.
- `_twirl_family`에 설계 도구 다섯 개를 추가했다. 기존 분석 출력은 그대로다.
- 29a의 불투명 `Gate("mcry")`를 표준 분해를 가진 `AerMultiControlledRY`로 바꿨다. 저장된 정확 확률을 비트 단위로 재현한다.
- 인수인계 문서와 수정 원고에 29단계를 반영했다.

재현: `python scripts/posthoc_review29.py`. 전체 회귀 테스트 203개 통과.

## 2026-12-01 본연구 29c: 새 기준으로 29b 독립 재현

[사전 프로토콜](notes/research_protocol29c_replication_2026-12-01.md)(`dbc972a`)과 분석 코드(`4d4bf77`)를 취득 전에 커밋했다. 설계·예산·표본기는 29b와 같고 시드만 새것이다. [결과](notes/research_result29c_replication_2026-12-01.md)는 **확증 판정 실패**다.
- 통과한 기준은 세 가지다. 양성 가족(S 1123.9 / 122.2 / 6437.2, W 304.2 / 31.4 / 1600.3), twirl 잔존 상한(0.044 / 0.255 / 0.051, 모두 0.5 미만), 보정 이항 판정(비교 97·111·86/2000, 약한-null 41·54/1000).
- 영 예측 가족은 실패했다. N2(켤레, minus)가 p=0.0012 ≤ 0.05/6이었다. 나머지 다섯 개는 p ≥ 0.092였다.
- 사후 파이프라인 영 점검을 했다(사전등록 아님). 셀별 다항 표본부터 약한-null 검정까지 실제 취득 경로 전체를 진짜 영 아래에서 1,000번 다시 돌렸다. 개별 기각률은 4.3–6.3%, 가족 실패율은 5.2%였다. 파이프라인은 보정되어 있고, 29c 실패는 우연 사건과 양립한다. 통과할 때까지 반복하지 않으려고 29d는 하지 않는다.
- 29b와 29c를 합쳐 읽으면 다음과 같다. 부호 반전과 twirl 소거라는 양성 예측은 두 번 모두 강하게 지지되었다. 영 예측은 두 번 모두 하나씩 기각되었으므로 확증되지 않았다.

[원자료](results/qiskit_rank_holdout29c_replication.json), [사후 점검](results/posthoc_pipeline_null_29c_2026-12-01.json)

## 2026-12-01 30단계(E3) 판별: 코드 보존 회로 잡음 실험 연기

[판별 노트](notes/research_result30_e3_feasibility_2026-12-01.md)와 [원자료](results/feasibility_e3_density_matrix_2026-12-01.json)를 남겼다.
- 16큐비트 밀도행렬은 배정밀도 64GiB, 단정밀도 32GiB가 필요하다.
- 이 PC(31.85GiB)에서 Aer는 두 경우 모두 거부했다(최대 32,611MB). 단정밀도는 메모리가 맞더라도 10⁻¹¹ 이하의 영 예측 정확 검사에 쓸 수 없다.
- 궤적 방식은 샷당 144ms다. 29b 예산을 4코어로 돌리면 약 3,500일이 걸리고, 정확 확률도 주지 못한다.
- E3는 RAM 96GB 이상의 기계나 80GB급 GPU가 마련될 때까지 연기한다.

## 2026-12-01 본연구 31a·31b: 검출기 패리티와 읽기 오류 누출

**31a (정확).** [사전 프로토콜](notes/research_protocol31a_detector_parity_2026-12-01.md)(`65f9465`)을 코드보다 먼저 커밋했고, [결과](notes/research_result31a_detector_parity_2026-12-01.md)는 사전 판정 6개 모두 통과다.
- 패리티 규칙: 접근 펄스 하나는 계의 해밍 패리티를 뒤집는다. 그래서 검출 효과가 패리티와 교환하면 확률은 σ_aσ_b에만 의존한다. 15종 검출기에서 최대 5.2×10⁻¹⁶이었다.
- 섹터 규칙: 효과가 P=0 코드 위에 있으면 켤레 대비가 정확히 0이다(10종, ≤9×10⁻¹⁸). 패리티만 맞는 무작위 효과에서는 켤레 대비가 2.6–8.6×10⁻⁴로 나타났다.
- D0(27b 읽기, Qiskit `StatePreparation` 역)의 패리티 교환자 노름은 2.0이다. 계 비트의 읽기 오류가 σ_a에 선형인 누출을 만든다(RO 0.03에서 1.65×10⁻⁵, 91%는 비트 하나가 틀린 결과에서). 시계 비트의 오류는 누출을 만들지 않는다.
- D1(2준위 회전 읽기)은 대칭·비대칭 읽기 오류 모두에서 누출이 ≤3×10⁻¹⁸이다.

**31b (유한 샷).** [사전 프로토콜](notes/research_protocol31b_detector_shots_2026-12-01.md)(`7ccfb99`)과 분석 코드(`824475c`)를 취득 전에 커밋했다. [결과](notes/research_result31b_detector_shots_2026-12-01.md)는 **확증 판정 통과**다.
- 실행 규모: 켤레 클래스, RO 0.03, 라벨당 2²⁹샷, 135,291,469,824회 모의 준비.
- 게이트: Aer `ReadoutError` 표본기 파일럿(p=0.24/0.68/0.25)과 보정(52/1000, 51/1000)을 통과했다.
- L1: D0 복귀 부호 twirl 누출을 검출했다(χ²₃=29.6, p=10⁻⁴).
- 영 가족 5개(D0 두 펄스 twirl, D1 네 조건)는 최소 p 0.032로 기준 0.01을 넘었다.
- 2차 제거 상한(사전 검정력 0.75/0.74): D1은 0.464로 통과, D0 두 펄스 twirl은 0.504로 여백을 0.004 넘었다.
- **이탈 기록.** 시드 기준값을 10⁶ 간격으로 두어, 파일럿 다항 표본 시드 3개가 SPLIT/BOOTSTRAP/CALIBRATION 시드와 같아졌다. Aer 파일럿 시드 42개도 D1/plus 다항 시드와 같다. 같은 통계 판단에 함께 들어가는 난수열은 없다. 겹침 집합을 테스트에 고정했고, 가이드 6절에 간격 규칙과 `_twirl_family.seed_set`을 추가했다.

## 2026-12-01 본연구 32 (E4): 통합 진폭 법칙

[사전 프로토콜](notes/research_protocol32_unified_amplitude_2026-12-01.md)(`c332de6`)과 [결과](notes/research_result32_unified_amplitude_2026-12-01.md)를 남겼다. 사전 판정 8개 모두 통과다.
- 명제: $G^3=G$이면 $e^{-i\theta G/2}=D-i\sin\frac\theta2G$, $D=I+(\cos\frac\theta2-1)G^2$다. 섹터 보존 U와 섹터를 바꾸는 G 아래에서 두 펄스 진폭은 $A_D+\sigma_a\sigma_bs^2A_G$다.
- 부분 반전 생성자 하나로 cutoff-1 비트 반전과 cutoff-2 코드 보존 접근을 모두 나타냈다.
- 새 벡터 구현이 다음을 재현했다: 27b(6.9×10⁻¹⁷), 29a 희소 모형(5.2×10⁻¹⁸), 저장된 Aer 확률(1.5×10⁻¹⁷), 24–27a의 경로 수, 6개 각도의 각도 법칙(4.3×10⁻¹⁷).

## 2026-12-01 본연구 33: 반복 블록의 표지 에일리어싱

[사전 프로토콜](notes/research_protocol33_repetition_aliasing_2026-12-01.md)(`693d736`)과 [결과](notes/research_result33_repetition_aliasing_2026-12-01.md)를 남겼다. 사전 판정 4개 모두 통과다.
- 27a C의 탐색 관찰(균일 표지 소거가 k≥3에서 실패)은 누적 전하 지수 Q=Σₜ P(xₜ)의 Z₇ 에일리어싱이다. 균일 대비는 Q−Q′ ∈ 7ℤ∖{0} 쌍의 합과 1.1×10⁻¹⁶ 이내로 같다.
- 표지를 53개로 늘리면 대비가 사라진다(≤2×10⁻¹⁷). 영향받는 세 클래스 모두 간격 7이 처음 열리는 k=3에서 대비도 처음 나타난다.
- 사후: 같은 접근 클래스는 블록이 $R(-\varepsilon)\Phi^kR(\varepsilon)$로 상쇄되어 Q ∈ {0, ±k}만 남는다. 그래서 k=7에서만 실패하고 k=8에서 다시 0이 된다(새 계산으로 확인).

## 2026-12-01 본연구 34 (E5): 코드 보존 회로를 n=4, cutoff 3으로 확장

[사전 프로토콜](notes/research_protocol34_code_preserving_extension_2026-12-01.md)(`9f27233`)과 [결과](notes/research_result34_code_preserving_extension_2026-12-01.md)를 남겼다. 사전 판정 4개 모두 통과다.
- 경로 수: 구성 A(n=4, cutoff 2, 21큐비트)는 (37,0,8,10), 구성 B(n=3, cutoff 3, 23큐비트)는 (13,0,2,2)다. 부분 반전 계수, 26단계 공식, 26단계 열거가 모두 일치했다.
- 32단계 직접 진폭은 26단계 희소 항과 ≤3.5×10⁻¹⁸, Aer 상태벡터(구성마다 16회로)와 ≤3.0×10⁻¹⁸ 차이였다. 코드 밖 확률은 ≤1.1×10⁻¹⁶이다.
- 홀수 항, 부호 의존, |A_D|² 대비, 켤레 대비, twirl 법칙이 모두 ≤10⁻¹⁸이다.
- 스카우팅(판정 없음): 최적 ε=2.0에서 A는 라벨당 2²⁴샷(약 1.45×10¹⁰회 준비), B는 다른 축·같은 부호 W2(코히런트 대비 8.6×10⁻⁶) 때문에 2²⁶샷이 필요하다. 대조(n=3, cutoff 2)의 최소 W 1.915는 29a 값과 일치했다.

**현재 상태 (2026-12-01).** 29c, E3 판별, 31a·31b, 32, 33, 34를 마쳤다. 계획된 실험 가운데 남은 것은 하드웨어를 기다리는 E3뿐이다. 전체 회귀 테스트 230개 통과.
