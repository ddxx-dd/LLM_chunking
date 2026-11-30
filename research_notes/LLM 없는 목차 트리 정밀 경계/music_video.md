# 음악 구조 분석·영상 장면 분할 → 문서 줄 유사 행렬의 계층·정밀 경계 (학습 없는 방법)

작성: 2026-11-23. 앞선 노트 `research_notes/LLM 없는 문서 계층 트리 구축/xdomain_music_video.md`, `verification.md`에서 이미 확인한 내용은 **짧게 다시 적고 "앞 노트" 표시**만 한다. 이번 조사로 새로 확인한 것은 **[신규]**로 표시한다.

표기: [원문 확인] 논문 본문 직접 확인 / [2차 확인] 초록·리뷰·다른 논문 인용 / [미확인] 원문 못 봄 / [추론] 우리 문제로 옮긴 내 판단(논문에 없음).

우리 상황(요약): bge-m3 줄 임베딩 → 코사인 SSM → kNN(10) 그래프(인접 줄 간선 거의 0) → 순서 보존 구조 엔트로피 최소 분할 DP + 엘보 → 하향 재귀. 진단: 줄 단위 경계 신호 약함(AUC 0.60–0.65), 정확 경계 19%, 절 한가운데 자름 28%, 자식 수 맞음 36%. 실패: 그래프를 지수 거리 감쇠로 교체(전역 구조 손실), TextTiling식 창 비교(절이 ~90–155토큰으로 작음), 설정 합의.

---

## 질문 1. McFee & Ellis 2014 LSD: 그래프 구성, 균형 가중 μ, 계층이 나오는 방식, 결과와 후속 연구

### Takeaway
LSD의 핵심은 "반복(전역) kNN 그래프 + 인접(순차) 경로 그래프"를 **차수 균형 닫힌 해 μ**로 섞는 것이며, 이는 우리 그래프의 약점(인접 줄 간선 ≈ 0)을 파라미터 없이 고치는 가장 직접적인 처방이다. 반면 LSD의 다단계는 단계마다 독립 k-means라 중첩되지 않고, 자동 단계 선택도 오라클보다 크게 낮아 그대로는 쓰지 말아야 한다.

### Cited Findings
- (앞 노트, 원문 확인) 반복 그래프 R: 상호 kNN, k = 1+⌈2 log₂ n⌉(길이 의존), 3비트 이내 자기 연결 제외, 대각선 방향 다수결 필터(w=17)로 반복 줄무늬만 남김. 경로 그래프 Δ: (i, i±1) 인접 간선, 가중은 국소 특징(MFCC) 가우시안 S_loc. — [McFee & Ellis, ISMIR 2014](https://brianmcfee.net/papers/ismir2014_spectral.pdf)
- (앞 노트, 원문 확인) **A = μ·R'∘S_rep + (1−μ)·Δ∘S_loc**. μ는 "랜덤 워크가 순차 간선으로 갈 확률 = 반복 간선으로 갈 확률"이 되도록 노드 차수를 맞추는 최소제곱 문제의 닫힌 해 **μ* = ⟨d(Δ), d(R')+d(Δ)⟩ / ‖d(R')+d(Δ)‖²** (d(·)는 차수 벡터). 튜닝 파라미터가 아님. — [McFee & Ellis 2014](https://brianmcfee.net/papers/ismir2014_spectral.pdf)
- (앞 노트, 원문 확인) 계층: 정규화 라플라시안의 하위 m개 고유벡터(m = 2..10)를 행 정규화 → k-means(k=m) → 라벨이 바뀌는 곳이 경계. 단계 선택은 평균 구간 길이 ≥10초 후보 중 프레임 라벨 엔트로피 최대. — [McFee & Ellis 2014](https://brianmcfee.net/papers/ismir2014_spectral.pdf)
- (앞 노트, 원문 확인) 결과(경계 F0.5 / F3 / 쌍 F): Beatles-TUT 자동 0.312/0.579/0.628 vs 오라클 단계 0.414/0.684/0.694 vs Serrà 0.293/0.699/0.715; SALAMI 자동 0.304/0.455/0.546 vs 오라클 0.406/0.579/0.652. 저자 결론: 후보 안에 좋은 해가 있으나 자동 선택기가 못 고름. — [McFee & Ellis 2014](https://brianmcfee.net/papers/ismir2014_spectral.pdf)
- (앞 노트, 2차 확인) 단계를 단조(중첩)되게 잘라낸 LSD는 SALAMI L-measure 0.462 → 0.301로 급락 → LSD 단계들은 실제로 많이 비중첩. 같은 그래프(R+Δ, μ)에 저항 파라미터 r을 올리며 **이전 수준 군집 안에서만** 모듈러리티 재분할하면 엄격 중첩 계층(L-measure 0.480). — [de Berardinis et al., TISMIR 2020](https://transactions.ismir.net/articles/10.5334/tismir.41)
- (앞 노트, 원문 확인) L-measure: 세 시점 (t,u,v)에서 "t와 u가 같이 있는 가장 깊은 수준 > t와 v"인 삼중쌍을 기준·추정 계층에서 비교하는 precision/recall. 깊이가 달라도 비교 가능. — [McFee, Nieto, Farbood, Bello 2017](https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2017.01337/full)
- [신규, 2차 확인] Nieto 외 2020 리뷰는 L-measure를 "정렬(경계 위치) 오차에는 비교적 덜 민감하고, 진짜로 양립 불가능한 주석에 더 민감"하다고 설명. 다단계 방법 계보로 McFee & Ellis 2014(라플라시안 고유벡터), Grill & Schlüter 2015(CNN으로 거친·세밀 경계 동시 모델링, SALAMI), Kinnaird 2016(정렬 계층), Seetharaman & Pardo 2016(NMF 기저 활성으로 다단계), Tralie & McFee 2019(유사 네트워크 융합)를 든다. — [Nieto et al., TISMIR 3(1):246–263, 2020](https://transactions.ismir.net/articles/10.5334/tismir.54)
- (앞 노트, 초록 확인) Tralie & McFee 2019: 여러 특징의 친화 행렬을 Similarity Network Fusion으로 합친 뒤 LSD → L-measure 향상. — [arXiv 1902.01023](https://arxiv.org/abs/1902.01023)

### Inferences
- [추론] 우리 kNN(10) 그래프는 LSD 용어로 "R만 있고 Δ가 사실상 없는" 상태다. 그래서 그래프가 순서를 거의 모르고, 엔트로피 DP가 연속성 제약만으로 경계를 정한다. 이것이 "절 한가운데 자름 28%"의 한 원인일 수 있다. 처방: A = μ*·(코사인 kNN, 가중 cos) + (1−μ*)·(인접 i,i±1 간선, 가중 cos(e_i,e_{i+1})). μ*는 닫힌 해라 **새 파라미터가 0개**다.
- [추론] 지수 거리 감쇠로 **교체**하면 전역 구조를 잃는다(우리 실패). 반면 LSD는 전역 kNN을 **그대로 두고** 인접 간선만 **더한다**. 두 방법은 다르다. 우리 실패는 LSD 방식의 반례가 아니다.
- [추론] LSD의 k-means 다단계는 가져오지 않는다. 중첩은 de Berardinis처럼 "부모 구간 안에서만 재분할"로 강제한다. 이는 우리 하향 재귀와 같다.
- [추론] "자식 수 맞음 36%"는 LSD의 "자동 L vs 오라클 L*" 격차와 같은 종류의 문제다. 음악에서도 단계/개수 자동 선택이 가장 약한 고리로 보고된다.

### Gaps
- McFee & Ellis 원문의 S_rep 대역폭 등 세부 상수는 이번에 다시 확인하지 않았다(앞 노트 기준).
- McFee, Nieto, Bello ISMIR 2015 "Hierarchical evaluation of segment boundary detection"(T-measure): URL을 추정해 열었으나 다른 논문이었다. 정의·결과는 [미확인].
- 문서(줄 단위)에 μ* 균형을 적용한 선행 사례는 찾지 못했다.

---

## 질문 2. Serrà 구조 특징, Foote 다중 스케일 novelty, Kaiser & Sikora NMF: 어느 것이 경계 정밀도에 도움이 되나

### Takeaway
경계 위치의 정밀도(±0.5초급)는 음악에서도 가장 어려운 부분이다. MIREX 최고치도 F@0.5가 F@3보다 약 14–21점 낮다. 학습 없는 방법 중 경계에 가장 강한 것은 Serrà의 구조 특징(지연 임베딩 + 상호 kNN + time-lag + 가우시안 평활 → 행 차분 novelty)이다. 다만 Serrà의 핵심 이득은 "반복"에서 오므로, 문서로 옮길 때는 **지연 임베딩(문맥 쌓기)과 행 프로필 차분**만 가져오는 것이 현실적이다.

### Cited Findings
- (앞 노트, 원문 확인) Serrà 외: (1) 지연 좌표(m, τ)로 과거 문맥을 이어붙인 특징 → (2) 상호 kNN 재현 행렬(K = κN, κ<0.05) → (3) 원형 time-lag 행렬 → (4) 2D 가우시안 평활, 열 = 구조 특징 → (5) novelty c_i = ‖p_{i+1} − p_i‖, 피크 선택. 실질 파라미터는 m, κ, s_t 셋이며, 피크 임계 δ ∈ [0, 0.25]는 결과에 영향이 없다고 보고. — [Serrà et al., IEEE TMM 2014](https://www.iiia.csic.es/media/filer_public/9b/ee/9bee5993-4959-44b9-8b0c-a68412cb3b08/4766.pdf)
- (앞 노트, 원문 확인) 같은 McFee & Ellis 표에서 Serrà(SMGA)는 F3에서 LSD보다 높고(Beatles 0.699 vs 0.579), F0.5에서는 비슷하거나 낮다(0.293 vs 0.312). → 거친 위치(±3초)는 Serrà가 강하고, 정밀 위치는 둘 다 약하다. — [McFee & Ellis 2014](https://brianmcfee.net/papers/ismir2014_spectral.pdf)
- [신규, 2차 확인] MIREX 데이터셋별 최고 성능(방법별이 아님, %): MIREX 2009 Beatles F@0.5 56.42 / F@3 70.35; RWC(AIST) 52.37 / 73.80; SALAMI 부분 54.09 / 68.94. 리뷰는 **경계 검출 최고 알고리즘은 심층 CNN(Grill & Schlüter 2015, Ullrich 외 2014)**이고, 구간 유사도 쪽 최고는 Serrà 외 2014라고 쓴다. 또 "지각적으로 precision이 recall보다 중요하다"(Nieto 외 2014)고 인용한다. — [Nieto et al., TISMIR 2020](https://transactions.ismir.net/articles/10.5334/tismir.54)
- [신규, 2차 확인] 같은 리뷰는 체커보드 커널의 길이가 보는 문맥의 양을 정한다고 설명한다. "multi-scale novelty"라는 이름의 표준 방법은 리뷰에 없다. — [Nieto et al. 2020](https://transactions.ismir.net/articles/10.5334/tismir.54)
- (앞 노트, 2차 확인) Foote 2000: SSM 대각선에 가우시안 감쇠 체커보드 커널을 상관 → novelty 피크 = 경계. 국소 L×L 창만 본다. — Foote, ICME 2000 [원문 미확인]
- Kaiser & Sikora 2010(SSM의 NMF): 이번에도 원문을 확보하지 못했다(추정 URL이 다른 논문이었음). McFee & Ellis가 "SSM에 NMF를 직접 적용해 반복 블록을 찾는다"고 인용한 것만 확인. [미확인]
- Grill & Schlüter 2015: 두 수준(거친·세밀) 주석으로 학습한 CNN이며, 입력으로 자기유사 지연 행렬을 쓴다고 알려져 있음. 지도학습이라 우리 제약 밖. [입력 세부 미확인; 계보는 Nieto 2020 리뷰에서 2차 확인]

### Inferences
- [추론] 우리 "줄 단위 경계 신호 약함(AUC 0.60–0.65)"은 음악의 프레임 단위 특징이 약한 것과 같은 상황이다. 음악의 학습 없는 방법은 모두 **원 특징을 그대로 비교하지 않는다.** Serrà는 지연 임베딩으로 과거 m개를 이어붙이고, LSD는 대각선 필터로 반복만 남기며, Malioutov(질문 4)는 이웃 문장을 지수 가중 합으로 평활한다. 문서판: 줄 i의 표현을 [e_{i−m+1..i}] 연결 또는 평균으로 바꾸고, 경계 점수는 "앞 문맥 표현 vs 뒤 문맥 표현"으로 계산한다. 단, 이것은 우리가 실패한 TextTiling 창 비교와 닮았다. 차이는 Serrà가 **SSM 행 프로필(전체 문서와의 관계)**을 비교한다는 점이다. 그래서 작은 절(~100토큰)이어도 창 크기에 덜 묶일 수 있다. 다만 효과가 있을지는 검증이 필요하다.
- [추론] 문서에는 반복(후렴)이 드물다. time-lag 변환과 대각 필터의 이득은 작을 것이다. NMF는 연속성 제약이 없다. → 경계 정밀도를 높이는 용도로는 우선순위가 낮다.
- [추론] 다중 스케일 Foote의 "지속성 = 경계 강도"는 여전히 단순한 계층 생성기다. 하지만 국소만 보므로 절이 작은 우리 데이터에서는 TextTiling 실패를 반복할 위험이 크다.

### Gaps
- Foote 2000, Kaiser & Sikora 2010, Grill & Schlüter 2015의 원문은 이번에 확보하지 못했다(PDF 추출 도구 없음, 추정 URL 오류).
- 같은 조건에서 학습 없는 방법별로 F@0.5를 비교한 표(MSAF 비교)는 찾지 못했다. Nieto 2020 리뷰의 표 1은 데이터셋별 최고치만 싣는다.

---

## 질문 3. 영상: OSG와 계층·합의 변형, Rasheed & Shah 정규화 컷, Baraldi 2015 — 장면 수와 경계를 어떻게 고르나

### Takeaway
OSG는 "연속 구간 + 블록 대각 비용 + 주어진 K에서 정확한 전역 최적 DP + 특이값 log-elbow로 K 선택"이다. 우리 엔트로피 DP + 엘보와 골격이 거의 같다. 차이는 목적함수(블록 내 거리 합 vs 구조 엔트로피)와 K 선택 근거(SSM 특이값 랭크 vs 목적함수 곡선의 엘보)에 있다. ICMR 2018의 "비탐욕적 합의 다단계 분할 트리"는 이번에도 원문을 확보하지 못했다.

### Cited Findings
- (앞 노트, 원문 확인) H_add(t̄) = Σ_k Σ_{j1,j2∈구간k} D(x_{j1}, x_{j2}). D는 0–1로 정규화한 코사인 거리. 점화식 C(n,k) = min_i[블록 비용(n..i) + C(i+1, k−1)]. — [Rotman et al., Learnable OSG, ACM MM 2020](https://arxiv.org/pdf/2205.08249)
- (앞 노트, 원문 확인) K 선택은 log-elbow이다. 거리 행렬 특이값의 로그 곡선에서 첫 점과 끝 점을 잇는 직선에서 가장 먼 점을 고른다. 근거: 이상적 블록 대각 행렬의 랭크 = 블록 수. — [Learnable OSG 부록 B](https://arxiv.org/pdf/2205.08249)
- (앞 노트, 원문 확인) OVSD 평균 F: 학습 없는 OSG(ICMR 2018, 정규화 비용) 0.64, MMSP 2017 0.60, ISM 2016 0.52, 지도 슬라이딩창 0.55, BiLSTM 0.49, Learnable OSG 0.71. — [Learnable OSG](https://arxiv.org/pdf/2205.08249)
- (앞 노트, 2차 확인) ICMR 2018 초록: 부분문제 간 의존에도 정규화 비용을 효율적으로 최적화하는 DP와 "a new non-greedy procedure for creating a hierarchical consensus-based division tree spanning multiple levels of granularity". **절차 세부는 [미확인].** — [IBM Research 페이지](https://research.ibm.com/publications/optimally-grouped-deep-features-using-normalized-cost-for-video-scene-detection)
- [신규, 2차 확인] 저널판 "Optimal sequential grouping for robust video scene detection using multiple modalities"(Rotman, Porat, Ashour, International Journal of Semantic Computing, 2017): 초록은 일반 최적화 문제 + 새 DP, "시간적으로 일관된 분할", "튜닝 파라미터 없음", 여러 모달 적용을 말한다. 계층·합의 트리·K 추정·정규화 비용은 초록에 없다. — [IBM Research, IJSC 2017](https://research.ibm.com/publications/optimal-sequential-grouping-for-robust-video-scene-detection-using-multiple-modalities)
- [신규, 2차 확인] ISM 2016 소개: DP, 파라미터 없는 정식화, **SVD로 장면 수 추정**. — [IBM Research, ISM 2016](https://research.ibm.com/publications/robust-and-efficient-video-scene-detection-using-optimal-sequential-grouping)
- (앞 노트, 2차 확인) 재구현 코드 기준 정규화 비용 H_nrm = Σ_i(블록 i 거리 합) / Σ_i(블록 i 크기)². ICMR 원문 식과 같은지는 [미확인]. — [verification.md 앞 노트; ivi-ru/video-scene-detection]
- [신규, 2차 확인] Rasheed & Shah 2005(IEEE TMM 7(6):1097–1105, DOI 10.1109/TMM.2005.858392): 샷 = 노드, 색·움직임 유사도 = 가중 무향 그래프, Normalized Cut으로 분할 → 각 분할이 장면, 장면마다 대표 키프레임 선택. 할리우드 영화 여러 편과 시트콤 1편으로 실험. — [UCF STARS](https://stars.library.ucf.edu/scopus2000/3481), [dblp](https://dblp.dagstuhl.de/rec/journals/tmm/RasheedS05.html)
- [신규] 앞 노트에 적었던 "시간 거리 감쇠" 간선 가중이 2005 논문에 있는지는 확인되지 않았다. 검색 결과에서는 별개의 2011 ICME 논문이 "기억 감쇠(memory-fading) 모델"로 먼 샷 간선을 약화한다고만 확인된다. Ncut 정지 기준도 [미확인]. — [ICME 2011 paper 622](https://projet.liris.cnrs.fr/imagine/pub/proceedings/ICME2011/HTML/Papers/MainConference/paper_622.pdf)
- (앞 노트, 원문 확인) Baraldi 외 ACM MM 2015: 샴 네트워크 거리 → 가우시안 친화 → 스펙트럴 클러스터링. 무학습 "색 + 스펙트럴" 기준선 M_iou/F_co 0.46/0.52 vs 제안 0.48/0.62. 군집 수 규칙은 명시되지 않음. — [Baraldi et al. 2015](https://ar5iv.labs.arxiv.org/html/1510.08893)

### Inferences
- [추론] 우리 DP와 OSG의 차이 중 시험할 가치가 큰 것은 **K 선택 근거**다. 지금은 목적함수 값 곡선의 엘보를 쓴다. OSG는 목적함수와 **독립인** SSM 특이값 스펙트럼의 엘보를 쓴다. "자식 수 맞음 36%"를 고치려면 같은 DP를 두고 K 선택 규칙만 바꿔 보는 어블레이션이 가장 싸다. 비교 대상: (a) 현재 엘보, (b) 부모 구간 SSM 특이값 log-elbow, (c) 라플라시안 고유값 간격(eigengap).
- [추론] 부모 구간이 작으면(줄 수십 개) 특이값 elbow가 불안정할 수 있다. 하향 재귀 깊은 곳에서는 정지 규칙(토큰 ≤ θ)이 먼저 걸리게 하는 편이 안전하다.
- [추론] 가산 비용(H_add)은 블록 크기에 대해 이차로 커져 큰 블록을 피한다. 우리 문서는 절 크기 불균형이 크므로 정규화 비용 쪽이 맞을 가능성이 있다. ICMR 원문이 없어서 확정하지 못한다.

### Gaps
- **ICMR 2018 합의 트리 알고리즘 세부**(어떤 K들을 합치는지, 중첩 보장 여부): 앞 조사에 이어 이번에도 원문(ACM DL)에 접근하지 못했다. 가장 중요한 미해결 항목이다.
- Rasheed & Shah 2005 본문(시간 감쇠 식, 재귀 여부, 정지 기준) [미확인].
- Baraldi CAIP 2015(시간 제약 계층 군집) 세부 [미확인].

---

## 질문 4. 우리 진단에 가장 단순하고 유망한 아이디어, 그리고 텍스트 분할에 적용된 적이 있는가

### Takeaway
"연속성 제약을 건 정규화 컷을 DP로 정확히 푼다"는 아이디어는 **텍스트에 이미 적용돼 있다.** Malioutov & Barzilay 2006(ACL)의 Minimum Cut 분할이다. 이 논문은 간선을 **거리 상한(cutoff)으로 자르는** 실험에서 "너무 국소(10문장)는 나쁘고, 중간 범위(100문장)가 최고, 전 범위는 약간 나쁨"을 보였다. 이는 우리 실패(지수 감쇠로 전역 구조 손실)와 맞는다. 가장 단순한 다음 시도는 (1) kNN 그래프에 μ* 균형 인접 간선 더하기, (2) K 선택을 SSM 스펙트럼 기반으로 바꾸기, (3) 줄 표현 평활이다.

### Cited Findings
- [신규, 원문 확인(텍스트 변환본)] Malioutov & Barzilay, "Minimum Cut Model for Spoken Lecture Segmentation", ACL 2006 — [ACL Anthology P06-1004](https://aclanthology.org/P06-1004.pdf)
  - 노드 = 문장(또는 고정 길이 단어 블록). 간선 가중 w(s_i,s_j) = exp(cos(s_i,s_j)). 단어 빈도 벡터, 스테밍·불용어 제거, 강의 안을 N등분해 문서처럼 쓰는 tf-idf 변형.
  - **평활**: 각 문장 벡터를 창 안 이웃 벡터의 합으로 바꾼다. 가중은 exp(−α(j−i))이고, α가 평활 정도를 정한다.
  - **거리 상한**: 상한보다 멀리 떨어진 노드 사이 간선은 제거한다(상한 10/25/50/100/200/없음 실험).
  - 목적: k-way 정규화 컷 Ncut_k = Σ_i cut(A_i, V−A_i)/vol(A_i). 일반 Ncut은 NP-완전이지만 **구간이 연속(선형)이어야 한다는 제약** 때문에 정확히 풀 수 있다. DP C[i,k] = min_{j<k} C[i−1,j] + cut(A_{j,k}, V−A_{j,k})/vol(A_{j,k}), 복잡도 O(K·N²).
  - **K는 입력**이다. 논문은 분할 단위 자동 결정을 하지 않고 향후 과제로 남겼다. 평가에서는 시스템과 기준선 모두 정답 개수를 썼다.
  - 거리 상한 효과(Physics 수동 전사 Pk): 10 → 0.394, 25 → 0.373, 50 → 0.341, **100 → 0.295**, 200 → 0.311, 없음 → 0.330. AI 강의는 200(0.393)과 없음(0.397)이 최상위권, 10이 최악(0.480). Choi 합성 데이터에서는 상한 효과가 거의 없다(0.202–0.222). 저자 해석: 장거리 간선은 도움이 되지만, 너무 멀면 화자가 앞 주제로 돌아가는 것이 거짓 의존을 만든다. 합성 데이터에는 진짜 장거리 구조가 없다.
  - 기준선 비교(Pk / WindowDiff): Physics 수동 Min Cut 0.298/0.311 vs C99 0.372/0.385 vs UI(Utiyama & Isahara) 0.310/0.323; Physics ASR 0.322/0.340 vs 0.361/0.376 vs 0.352/0.364; AI 0.383/0.417 vs 0.445/0.478 vs 0.374/0.420; **Choi 합성 0.212/0.234 vs C99 0.110/0.121 vs UI 0.105/0.116 (Min Cut이 크게 짐)**. 사람 간 Pk(Physics)는 0.24–0.42.
  - 결론: 어휘 분포의 전역 분석이 정확도를 높이고 인식 오류에 강하다.
- [신규, 2차 확인] 다른 텍스트 쪽 스펙트럴 적용: ACL 2013 단문 논문 P13-2034는 잠재 주제 분포 위에서 Laplacian Eigenmaps로 텍스트 블록을 임베딩해 분할을 개선했다고 검색 요약에 나온다(L = C − S). 원문은 404로 열지 못함 [세부 미확인]. BATS(arXiv 2008.02218)는 문장×단어 행렬의 스펙트럴 이중군집으로 단일 문서 주제 모델링과 분할을 함께 한다. [초록 수준 확인] — [P13-2034](https://preview.aclanthology.org/fix_video/P13-2034.pdf), [BATS](https://ar5iv.labs.arxiv.org/html/2008.02218)
- (앞 노트) OSG형 블록 대각 DP를 RAG 청킹에 쓴 단일 단계 사례로 Chroma의 ClusterSemanticChunker가 있다. "optimal sequential grouping"이라는 이름으로 텍스트에 적용한 사례, LSD의 μ* 균형 그래프를 텍스트에 적용한 사례는 찾지 못했다. — [verification.md 앞 노트]
- [신규, 2차 확인] 음악 경계 정밀도의 최고치는 지도 CNN이 차지한다(Nieto 2020 리뷰). 학습 없는 방법의 F@0.5는 F@3보다 크게 낮다. 정밀 위치 맞추기는 어느 분야에서나 학습 없는 방법의 약점이다. — [Nieto et al. 2020](https://transactions.ismir.net/articles/10.5334/tismir.54)

### Inferences
- [추론] **진단별 대응**(단순한 순서, 모두 학습 없음·새 파라미터 0–1개):
  1. *인접 줄 간선 ≈ 0 → 절 중간 자름(28%)*: LSD식으로 A = μ*·kNN + (1−μ*)·인접 간선을 만든다. μ*는 닫힌 해다. 우리 구조 엔트로피는 그래프 차수·부피에 의존하므로 인접 간선을 넣으면 "연속 구간 내부 부피"가 커져 절 내부에서 자르는 비용이 올라간다. 교체(지수 감쇠)가 아니라 **추가**이므로 kNN의 전역 구조는 남는다. Malioutov의 상한 실험(10은 나쁨, 100은 최고)과도 맞는다.
  2. *줄 신호 약함(AUC 0.6)*: Malioutov의 exp(−α·거리) 이웃 평활이나 Serrà의 지연 임베딩처럼 **그래프를 만들기 전에 줄 벡터를 평활**한다(파라미터 1개: α 또는 m). 창 비교로 경계를 직접 찾는 TextTiling과 달리, 경계 결정은 여전히 전역 DP가 한다. 단, 평활은 경계 위치를 흐리게 만들어 "정확 경계 19%"를 더 낮출 수 있다. 그래서 **평활 그래프로 거친 분할을 하고, 최종 경계 위치는 원 줄 임베딩으로 ±몇 줄 안에서 다시 맞추는** 2단계가 필요할 수 있다(음악의 F3 vs F0.5 격차와 같은 구조).
  3. *자식 수 맞음 36%*: 같은 DP에 K 선택만 바꾸는 어블레이션. OSG log-elbow(부모 구간 SSM 특이값), 라플라시안 eigengap. Malioutov는 K를 고르지 않았고, LSD 자동 선택은 오라클보다 크게 낮았다. → 어느 분야도 K 선택을 잘 풀지 못했다는 점을 한계로 솔직히 적는다.
  4. *목적함수*: 우리 구조 엔트로피 대신 **연속 Ncut(Malioutov)**이나 **H_add/H_nrm(OSG)**을 같은 DP 틀에 넣어 비교하는 것은 코드 변경이 작다(블록 비용 함수만 교체). 동일 조건 비교가 쉬운 어블레이션이다.
- [추론] 주의: Malioutov의 Min Cut은 짧고 장거리 구조가 없는 Choi 합성 데이터에서 C99·UI에 크게 졌다(0.212 vs 0.110). 우리 문서의 절이 작다(~90–155토큰)는 점을 생각하면, 전역 그래프 방법이 작은 구간 경계에서 불리할 수 있다는 경고로 읽어야 한다.

### Gaps
- Malioutov & Barzilay 원문은 PDF를 텍스트 변환 서비스로 읽어 요약한 것이다. 식의 정확한 표기(특히 Ncut 2-way 식)는 원 PDF로 한 번 더 대조할 필요가 있다.
- 계층(다단계) 텍스트 분할에 연속 Ncut을 재귀로 쓴 사례는 이번 조사에서 확인하지 못했다.
- μ* 균형 그래프, OSG log-elbow를 텍스트(줄·문장 임베딩)에 적용한 결과 수치는 찾지 못했다. 직접 실험해야 한다.
