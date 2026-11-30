# 문장 유사도 신호가 약할 때 경계를 정확히 놓는 비지도·계층 텍스트 분할 기법 (학습 없음, 기성 문장 임베딩 사용)

작성 2026-11-23. 범위: 이전 노트(`LLM 없는 문서 계층 트리 구축/nlp_hier_segmentation.md`, `llm_free_segmentation.md`, `verification.md`)에 **없던 내용이나 더 깊이 확인한 사실**만 적는다. HAPS·APS·Eisenstein 2009·BayesSeg·MinCut·U&I·C99·Hearst·Yaari·Du 2013·GraphSeg의 기본 정리와 수치는 `nlp_hier_segmentation.md` 1장을 그대로 참조한다(여기서 반복하지 않음).
이번에 원문을 직접 읽은 것: Embed-KCPD 본문·부록(arXiv HTML), Solbiati 2021 본문(arXiv HTML + PDF), TopicTiling 2012 본문(ACL PDF), Ghinassi 외 2024 서베이(arXiv PDF), Maraj 외 2024 Coherence(CoNLL PDF). Ghinassi 외 2023(PeerJ)은 본문 접근이 막혀(403·브라우저 검사) 검색 결과의 초록 요약만 봤다 → 해당 항목 **[미확인]** 표기.
지표: Pk·WindowDiff(WD)는 낮을수록 좋음. 원 논문 표기(0~1 또는 %)를 그대로 옮김.

우리 상황 요약(입력 조건): bge-m3 줄/문단 임베딩, kNN(10) 코사인 그래프, 순서 보존 구조 엔트로피 최소 분할(DP) + elbow로 자식 수, 재귀. HiCBench 제목 제거 시 줄 단위 의미 경계 AUC 0.60~0.65, 자식 수 정답 36%, 정확 절단 19%, 절 중간 절단 28%. 64~256토큰 블록 TextTiling은 AUC 0.49~0.56(절이 ~90~155토큰으로 작음).

---

## 1. 약한 쌍별 유사도에서 강한 경계를 만드는 방법들 — 메커니즘, 개수·레벨 결정, 보고 수치

### Takeaway
약한 쌍별 유사도를 강한 경계로 바꾸는 장치는 세 가지 계열로 정리된다. (a) **구간 전체 적합 비용 + 전역 DP**(Embed-KCPD, BayesSeg, U&I, Fragkou): 이웃 두 문장이 아니라 구간 내부 분산을 최소화한다. (b) **문서 내부 분포로 정규화한 국소 신호**(C99 rank, TextTiling/TopicTiling의 depth score와 μ−σ/2 문턱, Solbiati의 μ−σ 문턱). (c) **대표점/키워드 기억**(HAPS centre, Coherence의 Keyword Map). 학습 없이 위키 계열에서 가장 강한 것은 Embed-KCPD 코사인 커널(Wiki-300 Pk 32.4~33.9)이고, 같은 문장 임베딩을 쓴 TextTiling(MPNet 38.1)과 GraphSeg(50.7)보다 낫다. 다만 Wiki-50에서는 임베딩 TextTiling(38.9)이 일부 KCPD 변형보다 낫다. 블록 창이 구간 길이보다 크면 성능이 크게 떨어진다는 점은 TopicTiling 원문에서 직접 확인된다(우리 64~256토큰 블록 실패와 같은 현상).

### Cited Findings
**Embed-KCPD (Jia & Diaz-Rodriguez, arXiv 2601.18788, 2026-01) — 구간 분산 비용 + 벌점 + 전역 DP/PELT**
- 구간 비용: Ĉ(s,e) = Σ_{t=s..e} k(Y_t,Y_t) − (1/(e−s+1)) Σ_{i,j∈[s,e]} k(Y_i,Y_j). 즉 RKHS에서 구간 내부 분산. 목적함수 = Σ 구간 비용 + β_T·K′ — [arXiv 2601.18788](https://arxiv.org/html/2601.18788v1)
- 커널: RBF와 코사인. 저자는 코사인 커널이 특성 커널이 아니라서 "violates Assumption 4.2 (it is non-characteristic)"라고 적었지만, 실험에서는 코사인이 대부분 더 좋다. Choi에서 "Embed-KCPD with a cosine kernel consistently outperforms the RBF kernel". Wiki-300·Wiki-50·arXiv에서도 코사인이 낫고, RBF는 Elements에서만 낫다 — [arXiv 2601.18788](https://arxiv.org/html/2601.18788v1)
- 최적화: "can be optimized exactly with dynamic programming and efficiently with pruning (PELT)". 코사인(선형) 커널은 누적합(prefix sum)으로 구간 비용을 임베딩 차원에 비례하는 시간에 계산하므로 Gram 행렬이 필요 없고, PELT는 실제로 "close to linear in n in practice" — [arXiv 2601.18788 부록 B](https://arxiv.org/html/2601.18788v1)
- **구간 수 결정**: β_T = C·√(T log T). C는 데이터셋마다 문서 6개를 뽑아 C를 10⁻²~10⁰ 로그 간격으로 바꾸고, "the number of detected change points to C" 곡선의 elbow를 문서별로 잡은 뒤 6개 값을 평균해 정한다. 결과적으로 모든 실험에 RBF C=0.06, 코사인 C=0.088 하나만 쓴다. 성능은 "remains stable across a range of C values"(그림 11) — [arXiv 2601.18788 부록 D.3](https://arxiv.org/html/2601.18788v1)
- 최소 구간 길이: 이론 가정 4.6에서 δ_T ≍ √(T log T)를 요구하고, 가정 4.4는 "excludes degenerate cases where boundaries occur after only a few sentences". 실험에서는 최소 길이 제약을 두지 않았다("No explicit minimum segment length constraint is imposed", 합성 데이터 D.5) — [arXiv 2601.18788](https://arxiv.org/html/2601.18788v1)
- 위치 정확도 이론(정리 4.12): 확률이 1로 갈 때 모든 실제 경계는 δ_T 창 안에서 추정 경계와 짝지어진다(max_k min_j |τ̂_j − τ*_k| = O_p(δ_T)). 저자 스스로 "a conservative sanity guarantee... rather than a practical tuning rule"이라고 한정했다 — [arXiv 2601.18788](https://arxiv.org/html/2601.18788v1)
- Pk(Wiki-300 / Wiki-50 / Elements / arXiv), 코사인 커널: sBERT 33.9 / 42.4 / 40.0 / 7.9, MPNet 33.2 / 40.5 / 41.1 / 9.1, text-embedding-3-small 32.8 / 38.0 / 44.9 / 9.2, RoBERTa 32.4 / 39.5 / 37.8 / 8.3. 기준선: TextTiling 60.3 / 47.6 / 49.6 / 47.9, TextTiling(MPNet) 38.1 / 38.9 / 60.8 / 27.1, GraphSeg 50.7 / 50.2 / 52.9 / 29.0, Coherence 50.2 / 53.5 / 42.4 / 43.0. 지도 참고치: CATS Wiki-50 16.5 — [arXiv 2601.18788 표 2](https://arxiv.org/html/2601.18788v1) (표 배치가 깨져 일부 칸은 원 PDF와 대조 필요)
- 인코더 차이는 작다: "performance differences across embeddings are modest" — [arXiv 2601.18788](https://arxiv.org/html/2601.18788v1)
- Choi 3-11 Pk: Embed-KCPD 코사인 5.0~5.7, Coherence 4.0, GraphSeg 7.2, C99 12.0, Fragkou 2004(DP) 7.0. 평가 창은 "half the average true segment length" — [arXiv 2601.18788 표 1](https://arxiv.org/html/2601.18788v1)
- arXiv 데이터셋: 2025-08 이후 논문 1000편에서 초록 5~20개를 무작위로 골라 섞어 이어 붙인 문서 20개(합성 경계) — [arXiv 2601.18788 부록 D.6](https://arxiv.org/html/2601.18788v1)
- 계층 분할은 다루지 않는다(평면 분할만). 이전 노트 `llm_free_segmentation.md`의 기록과 같다.

**TopicTiling (Riedl & Biemann 2012, ACL SRW, W12-3307) — 블록 창 크기와 개수 추정의 실증**
- 메커니즘: LDA 추론 중 단어마다 가장 자주 나온 주제 ID(mode)를 붙인다. 위치 p 좌우 w문장 블록(s_{p−w..p}, s_{p+1..p+w+1})을 주제 빈도 벡터로 만들어 코사인 c_p를 계산하고, 국소 최소점에서 depth score(좌우 최고점까지 높이)를 구한다. 개수 n이 주어지면 depth 상위 n개를 쓰고, 아니면 "depth score is larger than µ − σ/2"를 문턱으로 쓴다. 계산량은 문장 수에 선형 — [ACL W12-3307](https://aclanthology.org/W12-3307.pdf)
- 창 크기: "we cannot state a recommended value for w, as this parameter is dependent on the number of sentences a segment should contain". w=5는 3~11문장 구간에서 오히려 나빴다. "A window of 5 sentences therefore leads to blocks that contain segment boundaries" — [ACL W12-3307](https://aclanthology.org/W12-3307.pdf)
- Choi Pk(개수 주어짐, 3-5 / 6-8 / 9-11 / 3-11): mode+w=2 1.24 / 0.76 / 0.56 / 0.95, mode+w=5 2.34 / 1.17 / 4.39 / 3.20 — [ACL W12-3307 표 1](https://aclanthology.org/W12-3307.pdf)
- **개수 자동 추정(문턱)에서는 짧은 구간이 무너진다**. mode+w=2: 3-5 구간 Pk 14.65(개수가 주어졌을 때 1.24), 6-8 구간 0.62. 원문: "for small segments, the number of segments is not correctly estimated", "As the window parameter has a smoothing effect on the coherence score function, less possible boundary candidates are detected" — [ACL W12-3307 표 2](https://aclanthology.org/W12-3307.pdf)
- 문턱 방식이 개수를 준 경우보다 나은 칸도 있다. 이유: "not recognizing a segment produces less error in the measures than predicting a wrong segment"(Pk/WD가 과소 분할에 관대함) — [ACL W12-3307](https://aclanthology.org/W12-3307.pdf)
- Choi 데이터의 누수: "We could detect reoccurring snippets in up to 10% of the documents provided by Choi" — [ACL W12-3307](https://aclanthology.org/W12-3307.pdf)

**Solbiati et al. 2021 (arXiv 2106.12978) — BERT TextTiling(회의록)**
- 발화마다 RoBERTa 끝에서 두 번째 층을 max pooling하거나(또는 stsb-roberta-base 평균), 발화 블록을 "block-wise max pooling"해 블록 임베딩 R_i를 만들고 인접 블록 코사인 sim_i를 구한다. sim_i < μ_s − σ_s이면 경계다(개수는 문턱이 정함). 블록 크기와 평활 여부는 본문에 수치가 없다 — [arXiv 2106.12978](https://arxiv.org/html/2106.12978v1)
- 전처리: 채움말 제거, 소문자화, "filtering captions shorter than 20 characters"(짧은 발화를 아예 버림) — [arXiv 2106.12978](https://arxiv.org/html/2106.12978v1)
- Pk / WD: AMI에서 BERT 0.331 / 0.333, S-BERT 0.339 / 0.334, TextTiling 0.391 / 0.410, BiLSTM(위키 지도) 0.447 / 0.473. ICSI에서 BERT 0.337 / 0.345, TextTiling 0.382 / 0.408, Even 0.601 / 0.660 — [arXiv 2106.12978](https://arxiv.org/html/2106.12978v1)

**Coherence (Maraj, Vargas Martin & Makrehchi, CoNLL 2024) — 임베딩 키워드 기억**
- KeyBERT로 문장마다 문장 임베딩과 가까운 단어를 키워드로 뽑아 문맥 임베딩으로 표현한다. 현재 문장을 이전 문장들의 키워드를 모아 둔 "Keyword Map"(구간 표현)과 비교한다. 즉 비교 대상이 직전 문장이 아니라 "구간 누적 표현"이다. 미세조정은 없다 — [ACL 2024.conll-1.1](https://aclanthology.org/2024.conll-1.1)
- Embed-KCPD 표에서 Coherence는 Choi에서 가장 좋고(3-11 Pk 4.0) 위키 계열에서는 약하다(Wiki-300 50.2, Wiki-50 53.5) — [arXiv 2601.18788](https://arxiv.org/html/2601.18788v1)

**Ghinassi 외 2023 (PeerJ CS 9:e1593) — 인코더 비교 [본문 미확인, 검색 결과의 초록 요약 기준]**
- 일반 문장 유사도(STS)에 강한 인코더가 주제 분할에도 강하지는 않다. STS나 분할 과제로 미세조정해도 일관되게 좋아지지 않고, 결과는 방법과 도메인에 따라 다르다. 일부 도메인은 국소 단서에 더 의존해 분류 과제에 가깝다. 다주제 문서의 어휘 응집도를 인코더별로 재는 새 지표를 제안했다 — [PeerJ cs-1593](https://peerj.com/articles/cs-1593) **[미확인: 본문 403으로 표·지표 정의 미독]**

**서베이 수치(Ghinassi 외 2024, arXiv 2411.16613, 표 2·3; 원 논문 보고치 재인용)**
- TopicTiling Pk: Choi 0.95, WikiSection en_city 30.5, en_disease 43.4. C99: Choi 12, en_city 36.8, en_disease 37.4 — [arXiv 2411.16613](https://arxiv.org/pdf/2411.16613)
- 대화 데이터에서는 TextTiling+BERT ICSI Pk 33.6, SuperDialseg 49.9이고 ChatGPT 제로샷은 SuperDialseg 31.8이다. 저자: BayesSeg가 작은 ICSI에서 비교적 좋아 "unsupervised systems are still relevant" — [arXiv 2411.16613](https://arxiv.org/pdf/2411.16613)

**이전 노트에서 이미 확인된 것(재확인 없이 참조만)**: C99 rank 변환(11×11, "absolute value of sim(x,y) is unreliable" for short segments)과 μ+1.2√v 정지 규칙, MinCut 장거리 간선의 효과, HAPS의 레벨별 preference(중앙값/0/음수), Eisenstein 2009의 레벨 공동 DP(WD 평균 .303 vs greedy .356), U&I의 기술 길이 사전(1~2문장 작은 구간을 자주 만든다는 관찰) → `nlp_hier_segmentation.md` 1.1~1.7.

### Inferences
- 우리 진단(줄 AUC 0.60~0.65)은 "인접 쌍 신호가 약하다"는 뜻이다. 문헌에서 이를 극복한 방법은 거의 모두 **경계 하나를 국소 쌍으로 판정하지 않고, 구간 전체의 적합도로 판정**한다(KCPD 구간 분산, BayesSeg 구간 우도, C99 구간 밀도, Coherence 구간 키워드 기억). 우리 구조 엔트로피 분할도 구간 단위 목적이지만, kNN(10) 희소 그래프 위에서 계산하므로 가까운 줄 사이의 약한 차이가 kNN 선택 단계에서 사라질 수 있다. 반면 코사인 KCPD 비용은 **조밀한(모든 쌍) 구간 평균 적합**이므로 이 손실이 없다.
- 코사인 커널 KCPD 비용은 L2 정규화 임베딩에서 Ĉ(s,e) = n − ‖Σ y_t‖²/n, 즉 구간 평균에 대한 제곱오차(Ward/k-means SSE와 같은 양)다. 정의에서 바로 따라 나오는 대수적 사실이며, 논문이 이렇게 명시하지는 않았다. 따라서 누적합으로 O(d)에 계산된다.
- TopicTiling의 "창이 구간보다 크면 블록 안에 경계가 들어간다" + "문턱 개수 추정은 짧은 구간에서 실패"는 우리 64~256토큰 블록 실패(절 90~155토큰)와 자식 수 정답 36%를 같은 원인으로 설명한다. 이는 추론이며 직접 검증이 필요하다.

### Gaps
- 2차(profile) 유사도, 곧 "두 줄의 유사도 대신 두 줄이 문서 전체와 맺는 유사도 벡터끼리의 상관"을 텍스트 분할에 직접 쓴 논문은 이번에 찾지 못했다. C99 rank 변환이 가장 가까운 형태다. 존재하지 않는다고 단정하지 않는다.
- Ghinassi 2023의 표·새 응집 지표 정의, Solbiati의 블록 크기는 본문에서 확인하지 못했다.
- Embed-KCPD와 C99·BayesSeg·U&I를 같은 위키 조건에서 비교한 표는 없다(Embed-KCPD 표에 C99·BayesSeg 없음).
- 임베딩 시대 비지도 **계층** 분할(위키 절/소절을 정량 평가) 논문은 이번에도 TreeSeg 외에 찾지 못했다.

---

## 2. 경계 "위치"를 정확히 맞추는 데 특히 도움이 되는 메커니즘

### Takeaway
문헌상 위치 정밀도는 "어디서 유사도가 가장 낮은가"(국소 최소)보다 **"경계를 어디에 두면 양쪽 구간이 각자의 평균/대표점에 가장 잘 맞는가"(구간 적합 DP·대표점 배정)**에서 나온다. KCPD는 이를 이론적으로 보장하는 유일한 사례다(δ_T 창 안 위치 일관성). TopicTiling의 mode 배정(추론 반복 간 안정화)과 C99 rank 변환은 신호를 정규화·안정화하는 보조 장치다.

### Cited Findings
- KCPD 위치 일관성: 모든 실제 경계가 추정 경계와 δ_T 안에서 짝지어진다(정리 4.12, O_p(√(T log T)) 비율). 문장 임베딩이 m-의존이어도 성립하도록 가정을 두었다 — [arXiv 2601.18788](https://arxiv.org/html/2601.18788v1)
- 정확 DP vs 근사: Embed-KCPD는 DP로 정확해를 구하고, PELT 가지치기로 속도를 확보한다 — [arXiv 2601.18788](https://arxiv.org/html/2601.18788v1)
- Fragkou 2004(동적계획, 구간 내부 단어 유사도 + 구간 길이 사전정보)는 Choi 3-11 Pk 7.0, 9-11 1.3이다 — [arXiv 2601.18788 표 1](https://arxiv.org/html/2601.18788v1). 설명: "relied upon within-segment word similarity and prior information about segment length, but does not incorporate inter-sentence comparisons" — [Maraj 외 2024](https://aclanthology.org/2024.conll-1.1)
- TopicTiling mode 배정: 개수가 주어진 Choi 3-11에서 Pk가 3.81(w=1, mode 없음) → 2.00(mode 있음)으로 내려간다. 다만 짧은 3-5 구간(w=1)에서는 오히려 2.71 → 3.71로 나빠진다 — [ACL W12-3307 표 1](https://aclanthology.org/W12-3307.pdf)
- 대표점 기반: HAPS는 구간마다 centre를 두고 "net similarity(centre-구성원 유사도 합)"를 최대화하며 연속 블록을 강제한다(`nlp_hier_segmentation.md` 1.1). Coherence는 구간 키워드 기억과 비교한다 — [ACL 2024.conll-1.1](https://aclanthology.org/2024.conll-1.1)
- Coherence 논문은 John et al. 2017을 TopicTiling의 사후 "boundary adjustment"(경계 보정)로 언급한다 — [Maraj 외 2024](https://aclanthology.org/2024.conll-1.1) **[미확인: John 2017 원문 미독, 보정 방식 모름]**

### Inferences
- **경계 미세 보정(제안 1, 단순)**: 구조 엔트로피 트리가 정한 각 경계 b를 ±r줄(r=2~3) 안에서 옮기면서, 부모 구간 안의 두 형제 구간 코사인 SSE(n − ‖Σy‖²/n)의 합이 최소인 위치로 바꾼다. 이는 k-means의 배정 단계를 연속 제약 아래에서 1회 수행하는 것과 같다. 파라미터는 r 하나이고, 누적합으로 O(r·d)다. "절 중간 절단 28%"가 경계를 몇 줄 빗나간 경우라면 직접 줄어들 수 있다. 반대로 절 하나를 통째로 놓친 경우라면 효과가 없다. 진단을 거리 분포(정답 경계와의 줄 거리)로 먼저 나눠 볼 것을 권한다.
- **자식 구간 배정을 SE 대신 KCPD로(제안 2)**: SE 트리는 "어느 정점(줄) 집합이 한 덩어리인가"만 정하고, 정확한 위치는 같은 노드 안에서 코사인 KCPD DP(자식 수 K 고정)로 다시 푼다. K가 같으면 DP는 정확해가 있으므로 위치만 SSE 기준으로 최적화된다(O(K·n²) 또는 PELT).
- 대표점(centre) 변형: 구간 평균 대신 medoid(구간 안 다른 줄들과 평균 유사도가 가장 큰 줄)를 대표로 두면 짧은 이질 줄(전환 문장)이 평균을 흔드는 효과가 줄어든다. HAPS의 직관이며, 효과는 미검증이다.

### Gaps
- "임베딩 + 경계 국소 보정(refinement)"을 정량적으로 평가한 비지도 논문은 찾지 못했다. John 2017의 보정 방식은 미확인이다.
- SE(그래프) 분할과 KCPD(분산) 분할을 같은 입력에서 비교한 연구는 없다(우리 실험으로만 답할 수 있음).

---

## 3. 짧은·전환 문장과 경계 모호성, 평가 관례(Pk, WindowDiff, 허용 오차)

### Takeaway
문헌은 짧은 문장을 대개 **전처리에서 버리거나**(Solbiati: 20자 미만 제거) **이론 가정에서 배제**(KCPD: 몇 문장 뒤 경계는 퇴화 사례)할 뿐, 짧은/전환 문장을 경계 위치 결정에 원리적으로 다룬 비지도 방법은 찾지 못했다. 평가에서는 사람도 정확한 위치에 동의하지 않는다는 이유로 정확 일치 대신 **창 기반(Pk/WD, 창 = 실제 평균 구간 길이의 절반)**이나 **허용 오차(WinPR, Boundary Similarity)**를 쓰는 것이 관례다. 우리 "정확 절단 19%"는 문헌 관례보다 엄격한 지표이므로, 허용 오차 지표를 함께 보고해야 비교할 수 있다.

### Cited Findings
- 짧은 발화 제거: "filtering captions shorter than 20 characters" — [Solbiati 2021](https://arxiv.org/html/2106.12978v1)
- KCPD 가정 4.4: "excludes degenerate cases where boundaries occur after only a few sentences". 실험에서는 최소 길이를 강제하지 않았다 — [arXiv 2601.18788](https://arxiv.org/html/2601.18788v1)
- 짧은 구간(3-5문장)에서 개수 자동 추정이 실패한다(Pk 14.65 vs 개수가 주어지면 1.24) — [TopicTiling](https://aclanthology.org/W12-3307.pdf)
- Pk/WD 창: "By default, the window size for both metrics is set to half the average true segment length" — [arXiv 2601.18788](https://arxiv.org/html/2601.18788v1)
- 정확 일치 지표의 문제: 전통적 분류 지표는 "over-penalize near misses (i.e. a topic boundary placed close to a real one), while evidence suggests human annotators tend to disagree where exactly to place topic boundaries (Purver, 2011)" — [Ghinassi 외 2024 서베이](https://arxiv.org/pdf/2411.16613)
- WinPR은 F1/정밀도/재현율에 "tolerance window"를 넣는다(Scaiano & Inkpen 2012). Boundary Similarity(Fournier 2013)는 각 원소를 소속 구간 ID로 표현하고 편집 거리로 오류를 잰다. Pk/WD는 "penalizing certain types of errors more than others", 경계 사례에서 일관성이 없다(Georgescul 2006). Pk는 최근 문헌에서 WD·F1과 함께 쓰이고, B와 함께 쓰인 적은 없다 — [Ghinassi 외 2024 서베이](https://arxiv.org/pdf/2411.16613)
- Pk/WD는 과소 분할에 관대하다: "not recognizing a segment produces less error in the measures than predicting a wrong segment" — [TopicTiling](https://aclanthology.org/W12-3307.pdf)
- 사람 불일치(이전 노트): Moonstone 계층 불일치의 47.56%가 "같은 위치, 다른 레벨", 6.31%만 위치 어긋남(HAPS 2014). MinCut 2006 주석자 간 Pk 0.24~0.42 → `nlp_hier_segmentation.md` 1.1, 1.5.

### Inferences
- HiCBench 문서는 제목이 지워진 자리 바로 다음 줄이 경계다. 제목이 사라지면 짧은 도입 줄(예: 목록 머리말·한 줄 요약)이 앞 절에 붙을지 뒤 절에 붙을지 임베딩으로는 모호하다. 정확 절단 19% 중 상당수가 ±1줄 차이일 가능성이 있다(미검증). 먼저 ±1/±2줄 허용 F1 또는 B를 계산해 "위치 근접 실패"와 "완전 누락"을 나눠야 한다. 이 분리가 제안 1(경계 보정)의 효과 상한을 알려 준다.
- 짧은 줄 길이 신호(AUC 0.77)를 쓰지 않는다는 제약 아래, 원리적 대안은 짧은 줄의 **임베딩 신뢰도를 낮추는 것**이다. 예를 들어 KCPD 비용에서 줄마다 토큰 수 가중치 w_t를 두면 가중 SSE는 Σ w_t‖y_t − ȳ_w‖²가 된다. 이는 서식 휴리스틱이 아니라 "짧은 단위의 임베딩은 잡음이 크다"는 C99의 동기("absolute value of sim is unreliable for short segments")와 같은 논리다. 문헌에서 이렇게 쓴 사례는 찾지 못했다(추론, 새로움 후보). 다만 길이를 신호로 쓰는 셈이므로 금지 규칙에 걸리는지 사용자 판단이 필요하다.

### Gaps
- "전환 문장(transitional sentence)"을 경계 위치 결정에 명시적으로 모델링한 비지도 논문은 찾지 못했다.
- Fournier 2013 B의 원문 정의(경계 편집 거리의 근접 오류 가중 n_t)는 원문을 읽지 못해 세부는 [미확인]이다.

---

## 4. 구조 엔트로피 트리와 결합 시 단순·효과 가능·새로운 조합 (모두 추론)

### Takeaway
가장 단순하고 진단에 직접 맞는 조합은 **"SE 트리는 그대로 + 각 노드에서 코사인 KCPD(구간 SSE)로 경계 위치 보정 + KCPD 벌점 elbow로 자식 수 결정"**이다. 기존 실패 목록(블록 창, 거리 감쇠, 평균/PC 제거, 노드별 중심화, 합의)과 겹치지 않는다. 동일 임베딩·출력을 유지하고 파라미터는 r(보정 반경)과 C(벌점 상수) 둘이다. "임베딩 KCPD의 계층 확장"과 "그래프 엔트로피 분할 + 분산 기반 위치 보정"을 한 논문은 이번 조사에서 찾지 못했으므로 새로움 후보다.

### Cited Findings (근거 재정리)
- 코사인 KCPD = 학습 없는 비지도 최고권(Wiki-300 Pk ~33), 누적합 O(d) 비용, 정확 DP/PELT — [arXiv 2601.18788](https://arxiv.org/html/2601.18788v1)
- 벌점 elbow(변화점 수 vs C 곡선)로 C를 하나만 정하며, 데이터셋 전체에 C를 고정해도 안정적이다 — [arXiv 2601.18788 부록 D.3](https://arxiv.org/html/2601.18788v1)
- 계층은 레벨 공동 최적화가 탐욕보다 균형이 좋다(Eisenstein 2009) → `nlp_hier_segmentation.md` 1.3
- 짧은 구간에서는 문턱 기반 개수 추정이 무너진다(TopicTiling) — [W12-3307](https://aclanthology.org/W12-3307.pdf)

### Inferences (후보, 우선순위 순)
1. **경계 보정(SE → SSE refine)**: 노드마다 SE 분할 경계를 ±r줄 안에서 형제 구간 SSE 합이 최소인 위치로 옮긴다. 비용이 거의 없다. 기대 효과: 정확 절단↑, 절 중간 절단↓(근접 실패 비중이 클 때). 어블레이션은 r ∈ {0,1,2,3}.
2. **자식 수 = KCPD 벌점 경로**: 노드 구간 길이 n에 β = C·√(n log n)을 쓰고, 코사인 KCPD의 최적 K를 자식 수로 삼아 현재 elbow 규칙과 비교한다. C는 논문 방식(개발 문서 몇 개의 elbow 평균)으로 한 번만 고정한다. 재귀 단계마다 n이 줄어들므로 √(n log n) 스케일이 레벨 간 세분도를 자동으로 조절한다. 다만 저자는 이 스케일을 "practical tuning rule"이 아니라고 했으므로 검증이 필요하다.
3. **SE 그래프 vs 조밀 SSE 혼합 비용**: 같은 DP에서 구간 비용 = SE 구간 항 + λ·SSE. λ 하나가 추가되고, λ=0이면 현재와 같다. 1번이 효과가 있으면 시도한다.
4. **2단 공동 DP(Eisenstein 재귀 + SSE 비용)**: 부모·자식 레벨을 동시에 푸는 것이 원리적으로는 가장 강하다. 그러나 HiCBench 레벨 수가 문서마다 달라 L을 정해야 하고, 단순성 제약 때문에 후순위다.
- 기대하지 말 것: 블록 창 확대(TopicTiling에서 확인된 실패 원인과 동일), 인코더 교체(Embed-KCPD "modest", Ghinassi [미확인]: STS 성능 ≠ 분할 성능).
- 평가: 정확 절단과 함께 ±1줄 허용 F1, Pk/WD(창 = 평균 절 길이 절반), 가능하면 B를 함께 보고한다(문헌 관례, 서베이 권고).

### Gaps
- KCPD를 계층(재귀)으로 쓴 사례, β 스케일의 재귀 적합성에 대한 문헌 근거는 없다.
- 위 후보들의 HiCBench 효과는 전부 미검증이다. 특히 정확 절단 실패 중 "±1~2줄 근접" 비율을 먼저 재야 1번의 기대치를 정할 수 있다.

## 출처
- Embed-KCPD: https://arxiv.org/html/2601.18788v1
- Solbiati et al. 2021: https://arxiv.org/html/2106.12978v1
- TopicTiling (Riedl & Biemann 2012): https://aclanthology.org/W12-3307.pdf
- Ghinassi et al. 2024 서베이: https://arxiv.org/pdf/2411.16613
- Coherence (Maraj et al., CoNLL 2024): https://aclanthology.org/2024.conll-1.1
- Ghinassi et al. 2023 (PeerJ, 초록만): https://peerj.com/articles/cs-1593
- 이전 노트(고전 방법 상세): research_notes/LLM 없는 문서 계층 트리 구축/nlp_hier_segmentation.md, llm_free_segmentation.md
