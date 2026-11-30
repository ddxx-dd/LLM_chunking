# 음악 구조 분석·영상 장면 분할 → 문서 계층 트리 이식 조사

작성: 2026-11-18. 목적: 문단 임베딩 열(코사인 자기유사 행렬, SSM)에서 **연속 구간(contiguous)**으로 된
다단계 트리를 학습 없이 만드는 아이디어를 음악 구조 분석(MSA)·영상 장면 분할(VSD)에서 가져오기.

표기 규칙
- **[원문 확인]**: 이번 조사에서 논문 본문(PDF 텍스트)을 직접 읽고 확인한 내용
- **[초록/2차 확인]**: 초록·출판사 페이지·다른 논문의 인용으로만 확인
- **[미확인]**: 기억에 의존했거나 원문을 찾지 못함 → 인용 전 원문 확인 필요
- **[추론]**: 우리 문서 문제로 옮겼을 때의 내 판단(논문에 없는 내용)

---

## 0. 한 줄 대응표 (도메인 차이)

| 음악/영상 | 문서 |
|---|---|
| 프레임/비트, 샷 | 문단(또는 문장) |
| chroma(반복용), MFCC(국소 음색 일관성) | 문단 임베딩(bge-m3) / 인접 문단 연속성 |
| **반복**(후렴이 여러 번 나옴)이 핵심 단서 | 반복은 약함. 문서는 대부분 **단조 진행**(A B C D…), 같은 주제 재등장은 일부(서론↔결론, 반복 정의) |
| 섹션 수 수 개~수십 개, n ≈ 수백 비트 | 문서당 문단 수십~수천 |

[추론] 음악 방법 중 "반복을 비연속 클러스터로 묶는" 부분(라벨 공유)은 문서에서 필요 없거나 해롭다.
우리가 원하는 것은 **연속 구간의 중첩 트리**이므로 경계(boundary) 쪽 기법과 **연속성 제약 최적화**(OSG 계열)가 더 직접적이다.

---

## 1. Foote novelty (체커보드 커널)

- 출처: J. Foote, "Automatic audio segmentation using a measure of audio novelty", ICME 2000, pp. 452–455. [초록/2차 확인]
- 목적: SSM 대각선을 따라 가우시안으로 감쇠시킨 체커보드 커널을 상관(correlate)시켜 novelty 곡선을 만들고, 피크를 경계로. [초록/2차 확인]
  - 직관: 경계 직전 블록끼리·직후 블록끼리는 유사(+), 교차 블록은 비유사(−).
- 단계/개수 선택: 피크 선택 임계값·커널 크기로 결정. 원 논문에 무감독 개수 선택 규칙은 없음. [미확인: 원문 미독]
- 다중 스케일: 커널 폭을 바꾸면 거친/세밀한 경계가 나옴. 여러 폭을 쓰는 "multi-scale novelty"는 후속 문헌·튜토리얼(Müller FMP)에서 표준적으로 다룸. [초록/2차 확인 — 커널 크기 의존이 핵심 한계로 지적됨]
- 전역 유사도 사용: **아니오**. 대각선 주변 L×L 창만 본다(국소 대비).
- 복잡도: O(nL²) (커널 폭 L). [추론, 계산상 자명]
- 한계: 커널 크기에 강하게 의존, 반복 구조 무시, 스케일 간 경계가 중첩된다는 보장 없음.
- [추론] 이식: 문단 SSM에 그대로 적용 가능. 이미 우리 쪽 "인접 코사인 낙차"(TextTiling류)의 2D 일반화.
  다중 폭 L ∈ {2,4,8,16,…}에서 novelty 피크를 뽑아 **피크가 몇 개 스케일에서 살아남는지(지속성)**로 경계 강도를 매기면
  자연스러운 계층(강한 경계 = 상위 절)이 된다. 단, 스케일 간 경계 위치가 ±1~2 문단 흔들려 중첩을 강제하는 후처리가 필요.

## 2. Serrà et al. 구조 특징(structure features, time-lag)

- 출처: J. Serrà, M. Müller, P. Grosche, J. Ll. Arcos, "Unsupervised music structure annotation by time series structure features and segment similarity", IEEE TMM 16(5):1229–1240, 2014 (경계 단계는 AAAI 2012). [원문 확인]
- 방법 [원문 확인]:
  1. 지연 임베딩(delay coordinates, m, τ)으로 과거 문맥을 붙인 특징 x̂.
  2. **상호 kNN 재현 행렬** R (K = κN, κ < 0.05 권장 — 길이 비례 이웃 수).
  3. 행을 원형 이동해 **circular time-lag 행렬** L 생성 → 대각선 반복이 수평선으로 바뀜.
  4. L에 2D 가우시안 커널 G를 합성곱(밀도 추정) → 열 p_i가 "구조 특징".
  5. novelty c_i = ‖p_{i+1} − p_i‖, 정규화 후 피크 선택(δ=0.05, 창 λ=6s → 최소 길이 3s).
- 핵심: 각 시점의 특징에 **곡 전체에 대한 반복 관계(전역)**가 담긴다 → "국소 + 전역"을 함께 본다.
- 파라미터: 주로 SF(m, κ, s_t) 세 개. δ ∈ [0,0.25]는 결과에 영향 없다고 보고. [원문 확인]
- 결과: 5개 벤치마크·7개 사람 주석에서 당시 기존 방법보다 우수하다고 보고(구체 수치는 노트에 옮기지 않음). [초록 확인]
- 한계: 계층(다단계)을 직접 만들지 않음(평면 분할). 반복이 적은 신호에서는 time-lag 특징 이점이 줄어든다. [추론]
- [추론] 이식: 문서에는 반복이 드물어 time-lag 변환 이점이 작다. 다만 **"각 문단을 자기유사 행렬의 행(전 문서와의 관계 프로필)으로 표현하고 그 변화로 경계를 찾는다"**는 아이디어는 유효:
  임베딩 직접 비교보다 행 프로필 비교가 잡음(문단 길이·문체)에 강할 수 있음. 경계 후보 점수의 보조 신호 정도.

## 3. McFee & Ellis 2014 — 라플라시안 구조 분해(LSD)

- 출처: B. McFee, D. P. W. Ellis, "Analyzing song structure with spectral clustering", ISMIR 2014. [원문 확인]
- 그래프 구성 [원문 확인]:
  - R: 상호 kNN 재현(k = 1+⌈2 log₂ n⌉, 3비트 이내 자기 연결 금지), 대각선 방향 다수결 필터(w=17).
  - Δ: 인접(i, i±1) 순차 간선. 가중 S_loc(MFCC 가우시안).
  - **A = μ·R'∘S_rep + (1−μ)·Δ∘S_loc**, μ는 "순차로 갈 확률 = 반복으로 갈 확률"이 되도록 차수 균형 이차식의 **닫힌 해** μ* = ⟨d(Δ), d(R')+d(Δ)⟩ / ‖d(R')+d(Δ)‖² (튜닝 불필요).
  - 정규화 라플라시안 L = I − D^{-1/2} A D^{-1/2}.
- 다단계: m = 2..M(기본 10)마다 하위 m개 고유벡터 → 행 정규화 → k-means(k=m) → 라벨이 바뀌는 곳이 경계. [원문 확인]
  - **주의: 각 m의 k-means가 독립 → 단계 간 중첩(nested) 보장 없음.** 후속 de Berardinis 2020이 단조성(monotonic) 잘라낸 LSD(LSDM)가 L-measure 0.46 → 0.30으로 급락했다고 보고 → LSD 단계들은 실제로 많이 비중첩. [2차 확인]
- 단계 선택(무감독) [원문 확인]: 평균 구간 길이 ≥ 10초인 후보 중 **프레임 라벨 엔트로피 최대** m 선택.
- 결과 [원문 확인] (F0.5 / F3 / F_pair):
  - Beatles-TUT: 자동 L 0.312/0.579/0.628, 오라클 L* 0.414/0.684/0.694, Serrà(SMGA) 0.293/0.699/0.715.
  - SALAMI functions: L 0.304/0.455/0.546, L* 0.406/0.579/0.652, SMGA 0.224/0.550/0.553.
  - 저자 결론: 후보 집합 안에는 좋은 해가 있으나 **자동 선택기가 고르지 못함**. 지표별 최적 m도 서로 다름.
- 한계: 비연속 라벨(반복) 중심, 비중첩, 긴 곡에서 짧은 불연속을 과대평가해 대부분을 한 성분으로 묶는 실패(McFee 외 2017 보고). [2차 확인]
- 복잡도: 고유분해 O(n³)(희소·부분 고유분해면 더 싸다) + k-means. [추론]
- [추론] 이식:
  - 문서에서는 R(반복 간선)의 의미가 약하므로 A를 **"코사인 kNN 간선 + 인접 간선"**으로 바꾸고 μ*를 그대로 닫힌 해로 쓰면 파라미터 없는 균형이 된다(이 부분이 가장 가치 있음).
  - 연속 구간을 원하면 k-means 대신 **피들러 벡터(2번째 고유벡터) 1차원 열에서 최적 연속 분할**(아래 OSG DP)로 바꾸고, 재귀 이분(recursive Ncut)으로 중첩 트리를 강제.

## 4. Kaiser & Sikora — SSM의 NMF

- 출처: F. Kaiser, T. Sikora, "Music structure discovery in popular music using non-negative matrix factorization", ISMIR 2010. [미확인: 원문 미독; McFee&Ellis 2014가 "NMF를 SSM에 직접 적용해 반복 블록을 찾음"이라 인용한 것만 확인]
- 개념: SSM ≈ W Hᵀ 저랭크 비음수 분해 → 각 성분이 블록(반복 구간 유형)에 대응, 프레임별 활성으로 라벨링. [미확인 세부]
- 단계/개수: 랭크 r을 정해야 함. [미확인]
- 한계: 랭크 선택, 초기화 의존, 비연속 라벨. McFee&Ellis는 "라플라시안이 다단계 블록 구조를 더 직접 드러낸다"고 주장. [원문 확인(McFee 측 주장)]
- [추론] 이식: 문서 SSM은 대각 블록이 주이므로 NMF 성분 = 주제 블록. 연속성 강제가 없어 이식 가치는 낮음.
  다만 **"블록 대각 행렬의 랭크 = 블록 수"** 아이디어는 OSG의 log-elbow와 같은 근거(아래 7).

## 5. Nieto & Bello MSAF (비교 프레임워크)

- 출처: O. Nieto, J. P. Bello, "Systematic exploration of computational music structure research", ISMIR 2016, pp. 547–553; 코드 github.com/urinieto/msaf. [초록 확인]
- 내용: 특징 계산·경계/라벨 알고리즘(Foote, Serrà SF, LSD(scluster), OLDA, CNMF, 2D-FMC 등)·평가를 한 패키지로 묶음. 주 결론: **곡당 주석이 여러 개 있어야 모호성을 다룰 수 있다.** [초록 확인; 알고리즘 목록은 MSAF 저장소 기억 기반 → 미확인]
- 알고리즘별 수치 표: [미확인 — 원문 미독]
- [추론] 시사점: 우리 실험도 "구조 정답 하나"보다 **여러 수준 기준(제목 계층의 여러 깊이)**과 비교해야 공정. MSAF 구조(특징/경계/라벨/평가 분리)는 실험 코드 설계 참고용.

## 6. 계층 평가: L-measure (McFee, Nieto, Farbood, Bello 2017)

- 출처: "Evaluating hierarchical structure in music annotations", Frontiers in Psychology 8:1337, 2017. [원문(웹판) 확인]
  (사용자가 말한 "McFee et al. hierarchical evaluation"은 이것. ISMIR 2015 "Hierarchical evaluation of segment boundary detection"(T-measure, McFee·Nieto·Bello)도 있음 [미확인].)
- 정의 [원문 확인]: meet M(u,v|H) = u,v가 같은 구간에 속하는 **가장 깊은 수준**. 세 시점 (t,u,v)에 대해 M(t,u) > M(t,v)인 삼중쌍 집합을 기준·추정에서 비교 → L-precision / L-recall / 조화평균. 깊이가 다른 계층끼리도 비교 가능.
- 결과 [원문 확인]: LSD(깊이 10)가 OLDA-2DFMC보다 사람 간 일치 분포에 가까움. 둘 다 recall > precision(사람보다 더 세밀). 긴 곡에서 LSD 실패.
- [추론] 이식: **우리 트리 평가 지표로 바로 쓸 수 있음.** 문서의 제목 계층(장/절/소절) = 기준 계층, 청커 트리 = 추정 계층. 문단 단위 L-measure는 깊이·분기 수가 달라도 비교되므로 "몇 단계로 자를지" 문제를 피한다. 구현은 mir_eval.hierarchy.lmeasure에 있음 [미확인: 함수명 기억 기반].

## 7. 계층 확장·다중 해상도 커뮤니티 탐지

- de Berardinis, Vamvakaris, Cangelosi, Coutinho, "Unveiling the hierarchical structure of music by multi-resolution community detection", TISMIR 3(1), 2020. [원문(웹판) 확인]
  - 그래프는 McFee&Ellis와 동일(반복 kNN + 인접, μ). Arenas 외 2008의 **저항 파라미터 r**(각 노드에 무게 r 자기고리)로 모듈러리티 최적화.
  - r을 r_min(전체 1개 군집)부터 Δr=0.1씩 올리며, **이전 수준의 각 군집 안에서만 다시 분할** → **엄격히 중첩된 계층**.
  - 수준 선택 없음(전체 계층을 L-measure로 평가).
  - 결과(SALAMI, L-measure 원/확장): DMSCOM 0.480/0.500, MSCOM 0.460/0.478, LSD 0.462/0.480, OLDA 0.398/0.415, LSD 단조화 0.301/0.309, 사람 간 0.640/0.678.
  - 한계: 계층이 기준보다 훨씬 깊음(압축 후처리 필요), Δr·λ 경험적 선택, SALAMI만.
- Tralie & McFee, "Enhanced hierarchical music structure annotations via feature level similarity fusion", ICASSP 2019 (arXiv 1902.01023). [초록 확인] 여러 특징(음색·화성·리듬)의 친화 행렬을 **Similarity Network Fusion**으로 합친 뒤 LSD 스펙트럴 클러스터링 → L-measure 향상.
- McFee & Kinnaird, "Improving structure evaluation through automatic hierarchy expansion", ISMIR 2019. [2차 확인(de Berardinis가 인용)] 라벨 이름에서 계층 수준을 자동 확장.
- Kinnaird, "Aligned hierarchies: a multi-scale structure-based representation for music-based data streams", ISMIR 2016. [초록 확인] 임계 처리한 자기비유사 행렬의 대각선(반복)을 모두 찾아 **가능한 모든 반복 계층을 하나의 객체**로 결합. 구현 repytah. 목적은 분할보다 곡 비교(커버곡). [세부 미확인]
  - [추론] 반복 기반이라 문서 이식성 낮음.
- 사용자가 말한 "Shibata / ultrametric 계층 분할": **찾지 못함 [미확인]**. Shibata 외 2019/2020은 계층 HSMM·LSTM-HSMM 기반 통계적 구조 분석(학습/생성모형)이며 ultrametric과 무관. ultrametric(= 덴드로그램 거리) 관점은 일반 계층 군집 이론으로는 성립: 연속성 제약 응집 군집(Ward 등)의 병합 높이가 ultrametric을 정의한다. [추론]
- 기타 맥락: Grill & Schlüter (EUSIPCO 2015, 두 수준 주석으로 학습한 CNN 경계 검출, 지도학습) [미확인 세부], Buisson 외 ISMIR 2022 "Learning multi-level representations for hierarchical music structure analysis"(대조학습, 다중 시간 척도) [초록 확인]. 둘 다 학습 필요 → 맥락용.
- "오디오 novelty의 scale-space/지속성(persistence)" 계열: 원문 확인 실패 [미확인]. 개념 자체는 1절 [추론] 참조.

## 8. 영상: Rasheed & Shah 2005 (샷 유사 그래프 + Normalized Cut)

- 출처: Z. Rasheed, M. Shah, "Detection and representation of scenes in videos", IEEE TMM 7(6):1097–1105, 2005. [초록/서지 확인]
- 방법: 샷 = 노드, 색·움직임 유사도 = 간선(**시간 거리로 감쇠**시켜 먼 샷 연결 약화 [미확인 세부]), **Normalized Cut 재귀 분할** → 장면. 할리우드 영화·시트콤 실험. [초록 확인]
- 개수: 재귀 Ncut 정지 기준(Ncut 값 임계) [미확인].
- 전역 유사도: 예(그래프 전체), 단 시간 감쇠로 사실상 근방 중심.
- 한계: Ncut 분할이 연속이라는 보장 없음(시간 감쇠로 유도할 뿐) [추론], 임계값 의존.
- [추론] 이식: **재귀 2분할 = 자연스러운 중첩 트리**. 단, 문서에서는 연속 2분할만 허용하면 Ncut의 이산 최적해를 O(n)~O(n²)로 정확히 구할 수 있다(경계 한 개 위치만 고르면 됨) → 스펙트럴 근사 불필요. 이 "연속 재귀 Ncut"이 가장 단순한 원칙적 트리.

## 9. 영상: Rotman 외 Optimal Sequential Grouping(OSG)

- 출처 계열 [원문 확인: Learnable OSG의 참고문헌·3절]:
  - [26] Rotman, Porat, Ashour, "Robust and efficient video scene detection using optimal sequential grouping", IEEE ISM 2016, 275–280.
  - [27] 동 저자, "...multimodal fusion of optimally grouped features", IEEE MMSP 2017.
  - [28] Rotman, Porat, Ashour, Barzelay, "Optimally grouped deep features using normalized cost for video scene detection", ACM ICMR 2018, 187–195.
  - Rotman, Yaroker, Amrani, Barzelay, Ben-Ari, "Learnable optimal sequential grouping for video scene detection", ACM MM 2020 (arXiv 2205.08249).
- 목적함수 [원문 확인]: 연속 분할 t̄ = (t₁..t_K)에 대해 **H_add(t̄) = Σ_k Σ_{j1,j2 ∈ 구간k} D(x_{j1}, x_{j2})** (블록 대각 안 거리 합 최소). D = 0~1 정규화 코사인 거리.
- 풀이 [원문 확인]: DP C(n,k) = min_i [Σ_{j1,j2=n..i} D + C(i+1, k−1)], C(n,1)=꼬리 전체 비용. **정확한 전역 최적**(주어진 K에서).
  - 복잡도: 표 크기 N×K, 각 칸 N개 후보 → O(KN²) (블록 합은 2D 누적합으로 O(1)) [추론 — 논문은 "실행 시간 무시 가능" 정도만].
- 개수 K 선택 [원문 확인, 부록 B]: **log-elbow** — 거리 행렬의 특이값 로그 곡선에서 첫·끝점을 잇는 직선에서 가장 먼 점. 근거: 이상적 블록 대각 행렬의 랭크 = 블록 수, 잡음은 작은 특이값. 파라미터 없음.
- 정규화 비용 H_nrm(ICMR 2018) [초록 확인]: 수학적 성질이 우월(가산 비용의 편향 — 블록 크기 불균형 선호 — 을 고침 [세부 미확인]), 단 부분문제 간 의존 때문에 DP가 더 비쌈. 같은 논문에 **"비탐욕적, 합의(consensus) 기반 다단계 분할 트리"** 절차가 있음 [초록 확인, 알고리즘 세부 미확인 — 원문 확인 필요, 최우선 확인 대상].
- 다중 모달 [원문 확인]: 모달별 DP 표의 후보 비용을 z-정규화해 더 뚜렷한 쪽 경계를 채택.
- 결과 [원문 확인, OVSD 평균 F(Coverage/Overflow)]: 학습 없는 OSG 선행 [28] 0.64, [27] 0.60, [26] 0.52; 비OSG 무감독 선행 [32] 0.46, [2] 0.33; 지도 슬라이딩창 0.55, BiLSTM 0.49; **Learnable OSG-Prob 0.71**.
  → 학습 없는 OSG(정규화 비용+딥 특징)가 지도 기준선보다 높음. 강한 결정적 구조(DP)의 가치가 크다는 증거.
- 한계: K 추정이 특이값 elbow 하나에 의존, 가산 비용은 큰 블록 편향, 평면 분할(계층은 ICMR 2018 확장), O(KN²).
- [추론] 이식 — **가장 직접적**:
  - 문단 SSM → D = (1 − cos)/2. 블록 내 거리 합 최소 연속 분할 = 우리 "θ 크기 제약 안의 최적 경계"와 같은 문제 꼴. 토큰 상한을 DP의 허용 구간 조건으로 넣으면 **하드 제약 + 전역 최적**이 동시에 된다.
  - 계층: (a) K를 log-elbow로 고른 상위 분할 후 각 블록 안에서 재귀(하향식), 또는 (b) K=1..K_max 해를 모두 구한 뒤 경계가 여러 K에서 반복 등장하는 빈도로 합의 트리 구성(ICMR 2018 아이디어의 우리식 재구성 [추론]).
  - 비용 정규화: 가산 비용은 블록 크기에 따라 이차로 커져 큰 블록을 피하므로, 블록 평균 거리 × 크기(= Σ/|b|) 같은 정규화 변형이 문서 길이 불균형에 맞음 [추론].

## 10. 영상: Baraldi 외 2015

- (a) "A deep siamese network for scene detection in broadcast videos", ACM MM 2015 (arXiv 1510.08893). [원문(웹판) 확인]
  - 샴 네트워크(시각 CNN + 자막 텍스트 + **샷 중앙 프레임 시각을 입력에 결합**) 거리 → 가우시안 친화 → 스펙트럴 클러스터링 → 다른 군집 사이에 경계.
  - 군집 수 선택 규칙 명시 없음(학습셋에서 파라미터 선택), 연속성 강제 방법도 한 문장뿐.
  - BBC Planet Earth 11편(약 4,900샷, 670장면). M_iou/F_co: 제안 0.48/0.62, 색+스펙트럴(무학습 기준선) 0.46/0.52, STG 0.41/0.54. 새 지표 M_iou(대칭 IoU) 제안.
- (b) "Shot and scene detection via hierarchical clustering for re-using broadcast video", CAIP 2015. [서지 확인, 세부 미확인] 시간 제약 계층 군집 계열.
- (c) "Measuring scene detection performance", IbPRIA 2015 [서지 확인]: Coverage/Overflow 비대칭 문제 지적.
- [추론] 이식: 무학습 "색+시간 스펙트럴"이 학습 모델과 0.02 M_iou 차이 → **시간(위치) 항을 친화도에 넣는 단순 처리**가 강한 기준선. 문서: 친화 = cos(e_i,e_j) × exp(−|i−j|²/2σ²) (σ는 문서 길이 비례). 지표 M_iou는 우리 경계 평가 보조 지표로 쓸 만함.

---

## 11. 종합 비교

| 방법 | 연속성 | 중첩 계층 | 개수/수준 무감독 선택 | 전역 유사도 | 파라미터 | 복잡도 |
|---|---|---|---|---|---|---|
| Foote novelty | 예(경계) | 아니오(다중 폭은 별개) | 임계값 | 국소 | 커널 폭, 임계 | O(nL²) |
| Serrà SF | 예 | 아니오 | 피크 선택 | 국소+전역 반복 | m, κ, s_t | O(n²) |
| LSD (McFee&Ellis) | 아니오(라벨) | **아니오** | 엔트로피 최대 m(성능↓ vs 오라클) | 전역 | μ 닫힌 해, k, w | O(n³) |
| 다중해상도 커뮤니티 | 아니오(라벨) | **예** | 없음(전체 계층) | 전역 | Δr, λ | 반복 최적화 |
| NMF | 아니오 | 아니오 | 랭크 | 전역 | r | 반복 |
| Rasheed&Shah Ncut | 유도(시간감쇠) | 예(재귀) | Ncut 임계 [미확인] | 전역(감쇠) | 감쇠, 임계 | 고유분해 |
| OSG | **예(정확)** | 확장판만 | **log-elbow(무파라미터)** | 블록 내 전 쌍 | 거의 없음 | O(KN²) |
| Baraldi SC | 경계 후처리 | 아니오 | 학습셋 | 전역+시간 | σ, k | O(n³) |

관찰 [추론]:
1. 음악 쪽 계층 방법은 **반복 라벨링**이 중심이라 연속 중첩 트리를 바로 주지 않는다. 가져올 것은 (i) μ 닫힌 해 균형, (ii) L-measure, (iii) "이전 수준 군집 안에서만 재분할"로 중첩 강제(de Berardinis).
2. 영상 쪽 OSG가 문제 꼴이 가장 같다(연속 그룹, 블록 대각 SSM, 전역 최적 DP, 무파라미터 K).
3. 공통 교훈: 후보 계층 안에는 좋은 해가 있으나 **단일 수준 자동 선택이 약점**(LSD L vs L*). → RAG에서는 수준을 고르지 말고 트리 전체를 두고 질문 시점에 올라가기(우리 climb 설계)가 이 약점을 피한다.

## 12. 이식 아이디어 순위 [추론]

### 1순위: OSG-트리 (연속 분할 DP + log-elbow + 재귀/합의)
- 입력: 문단 SSM. D_ij = (1 − cos_ij)/2. 2D 누적합으로 블록 비용 O(1).
- 상위 수준: 특이값 log-elbow로 K₁ 추정 → DP로 전역 최적 K₁ 분할. 각 블록에 대해 같은 절차를 재귀(블록 내 SSM의 elbow가 1이거나 토큰 ≤ θ면 정지).
- 토큰 상한은 DP의 허용 구간 조건(구간 토큰 > θ_max면 비용 ∞)으로 하드 제약.
- 장점: 학습 없음, 파라미터 거의 없음(θ만), 각 수준 전역 최적, 연속·중첩 자동 보장.
- 위험: 가산 비용의 큰-블록 회피 편향 → 평균 거리 정규화 변형 비교 필요; elbow 불안정(문단 수 적은 블록).

### 2순위: 연속 제약 재귀 Normalized Cut (+ μ* 균형 친화 그래프)
- 친화 A = μ*·(코사인 kNN) + (1−μ*)·(인접 간선·인접 코사인), μ*는 McFee&Ellis 닫힌 해.
- 각 노드(구간)에서 **연속 2분할만** 허용 → 가능한 경계 n−1개의 Ncut 값을 정확히 계산해 최소 선택(스펙트럴 근사 불필요, 구간당 O(n²) 이하).
- 정지: Ncut 최솟값이 임계 이상이거나 토큰 ≤ θ. 결과는 이진 트리 → 인접 형제의 Ncut 차이가 작으면 합쳐 다분기(multi-way)로 압축(de Berardinis가 지적한 "너무 깊은 계층" 문제 대응).
- 장점: 원칙적(그래프 컷), 전역 친화 사용, 중첩 보장.

### 3순위: 다중 스케일 Foote novelty의 경계 지속성(persistence) → 경계 강도 트리
- 커널 폭 L = 2,4,8,…,n/2에서 novelty 피크를 구하고, 경계가 살아남는 최대 스케일(± 허용 오차로 추적)을 그 경계의 "강도"로.
- 강도 내림차순으로 경계를 넣으면 자동으로 중첩 트리(상위 = 강한 경계). 수준 수 = 서로 다른 강도 군 수.
- 장점: 매우 싸고 단순, 파라미터 거의 없음. 단점: 국소만 봄 → 1·2순위의 경계 후보 생성기나 앙상블 신호로 쓰는 편이 적합.

평가 제안: 세 방법 모두 제목 계층 대비 **L-measure**(+ 경계 F@±1문단)로 비교하고, 최종은 우리 검색 지표(근거 F1@5·MRR@10)로 판단.

## 13. 원문 확인이 필요한 목록 (우선순위)
1. Rotman 외 ICMR 2018: H_nrm 정의, 합의 기반 다단계 분할 트리 알고리즘 (1순위 아이디어의 직접 선행).
2. Rasheed & Shah 2005: 시간 감쇠 식, Ncut 정지 기준.
3. Foote 2000 원문, Kaiser & Sikora 2010 원문, MSAF 2016 수치 표.
4. "Shibata ultrametric", "scale-space/persistence 오디오 novelty" — 존재 자체 미확인.

## 출처 (이번에 접근한 것)
- McFee & Ellis ISMIR 2014 PDF: https://brianmcfee.net/papers/ismir2014_spectral.pdf
- Learnable OSG (arXiv 2205.08249): https://arxiv.org/pdf/2205.08249
- Rotman 외 ICMR 2018 페이지: https://research.ibm.com/publications/optimally-grouped-deep-features-using-normalized-cost-for-video-scene-detection
- Serrà 외 TMM 2014 PDF: https://www.iiia.csic.es/media/filer_public/9b/ee/9bee5993-4959-44b9-8b0c-a68412cb3b08/4766.pdf
- McFee 외 2017 (L-measure): https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2017.01337/full
- de Berardinis 외 TISMIR 2020: https://transactions.ismir.net/articles/10.5334/tismir.41
- Baraldi 외 ACM MM 2015: https://ar5iv.labs.arxiv.org/html/1510.08893
- Tralie & McFee 2019: https://arxiv.org/abs/1902.01023
- Kinnaird ISMIR 2016: https://archives.ismir.net/ismir2016/paper/000020.pdf
- Nieto & Bello ISMIR 2016: https://archives.ismir.net/ismir2016/paper/000043.pdf
- Rasheed & Shah 2005 서지: https://stars.library.ucf.edu/facultybib2000/5574
