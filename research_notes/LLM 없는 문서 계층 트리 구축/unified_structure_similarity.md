# 구조 정보와 의미 유사도를 "하나의 목적함수"로 합치는 방법 조사 (2026-11-19)

목적: 지금은 소제목(heading)이 뼈대, 임베딩 유사도(잎은 구조 엔트로피, 절 안 부모는 Ward)가 나머지를 채우는 **두 메커니즘 결합**이다.
이를 **하나의 원리·목적함수**(구조 + 유사도가 함께 들어가고, 모든 레벨을 만들며, 파라미터 적고, 학습/LLM 없음)로 바꿀 근거를 찾는다.

표기: **[확인]** 원문(전문/본문) 직접 확인, **[초록/2차]** 초록·패키지 문서·2차 자료만 확인, **[미확인]** 기억 의존, **[추론]** 우리 문제로 옮긴 설계 제안(원문 내용 아님).
관련 기존 노트: `xdomain_clustering_stats.md`(adjclust·broken-stick·slope heuristic 상세), `xdomain_genomics_tad.md`.

---

## 1. 방법별 정리

### 1.1 ClustGeo — 특징 거리 + 공간(구조) 거리를 α 하나로 섞은 Ward (Chavent et al. 2018)
- 출처: Chavent, Kuentz-Simonet, Labenne, Saracco, "ClustGeo: an R package for hierarchical clustering with spatial constraints", arXiv 1707.03897, DOI 10.1007/s00180-018-0791-1 (Computational Statistics 2018) [확인: ar5iv 본문. 저널명은 DOI로만 확인 → 초록/2차].
- 정식화 [확인]: 두 비유사도 D0(특징), D1(제약 공간), α∈[0,1].
  혼합 의사 관성 I_α(C) = (1−α) Σ_{i,j∈C} (w_i w_j / 2μ_C) d0_ij² + α Σ_{i,j∈C} (w_i w_j / 2μ_C) d1_ij².
  병합 기준 δ_α(A,B) = I_α(A∪B) − I_α(A) − I_α(B) (Ward). Lance–Williams 갱신은 일반 Ward와 동일, 초기 행렬 Δ_α=(1−α)Δ0+αΔ1.
  저자 주의: "D_α=(1−α)D0+αD1 위에서 Ward 돌리기"와는 다르다(제곱 비유사도 기준의 관성을 섞는 것).
- 구조가 들어가는 방식: D1 = 1 − A (A=인접 행렬, 경계 공유 시 1) 또는 지리 거리. **연속성은 '부드러운' 유도**이지 보장 아님(비인접끼리도 묶일 수 있음) [확인].
- α 선택 기준 [확인]: K(군집 수)를 D0만의 덴드로그램에서 먼저 정함 → α 격자마다 Q_β = 1 − W_β(P_K^α)/W_β(P_1) (β=0,1) 계산 → 정규화 Q0* = Q0(α)/Q0(0), Q1* = Q1(α)/Q1(1) 두 곡선을 α에 대해 그리고 절충점 선택. 예: α=0.2에서 특징 동질성 7% 손실 / 공간 동질성 17% 이득. **자동 규칙이 아니라 그림 보고 고르는 절충**(논문 그대로).
- 파라미터: α 1개 (+K). 복잡도: 논문에 분석 없음(일반 Ward = O(n²) 메모리, O(n² log n) 수준 [미확인]).
- 근거: R 패키지·실데이터(프랑스 지자체) 사례. 벤치마크 비교는 없음.

### 1.2 adjclust / CONISS — 연속(인접) 제약 Ward (Grimm 1987; Ambroise et al. 2019)
- 출처: Ambroise et al., "Adjacency-constrained hierarchical clustering of a band similarity matrix with application to genomics", Algorithms Mol. Biol. 14:22 (2019) [초록/2차 이번 확인, 전문은 기존 노트에서 확인].
- 정식화: 인접 군집끼리만 병합하는 Ward. **유사도(커널) 행렬 S만으로** δ(C,C′) = S(C)/|C| + S(C′)/|C′| − S(C∪C′)/|C∪C′| (기존 노트 [확인]). 띠(h) 가정 시 O(p(h+log p)).
- 구조 결합: 순서(위치)가 **딱딱한 제약**(contiguity), 유사도는 목적. 즉 '선형 순서'라는 구조 하나만 들어간다. 소제목 계층은 안 들어감.
- 레벨: 덴드로그램(이진) → broken-stick / slope heuristic으로 자르기.

### 1.3 제약 계층 군집: must-link / cannot-link (Davidson & Ravi 2005), COP-KMeans (Wagstaff et al. 2001)
- Davidson & Ravi, "Agglomerative Hierarchical Clustering with Constraints: Theoretical and Empirical Results", PKDD 2005, LNAI 3721:59–70 [초록/2차].
  복잡도 표 [초록/2차]: must-link만 → 다항(전이 폐포로 미리 합침), cannot-link → k 주어지면 NP-완전, k 미지정이면 다항이나 dead-end 발생, ML+CL 혼합 → NP-완전.
- COP-KMeans(Wagstaff, Cardie, Rogers, Schrödl, ICML 2001): k-means 할당 단계에서 제약 위반 할당 금지 [미확인: 원문 대조 안 함]. 평면 군집이라 우리에겐 개념 참고만.
- 구조 결합 방식: 구조는 **제약(하드)**, 유사도는 목적. 파라미터 0개지만 구조가 틀리면(가짜 소제목) 그대로 따라감.

### 1.4 구조 제약 계층 군집: 삼중항 제약 + Dasgupta 비용 (Chatziafratis, Niazadeh, Charikar, ICML 2018)
- **주의: 요청문에 "NeurIPS 2018"이라 되어 있으나 실제는 ICML 2018 (PMLR v80, pp.774–783), arXiv 1805.09476** [확인].
- Dasgupta 비용 (STOC 2016, arXiv 1510.05043) [초록/2차]: cost(T) = Σ_{i,j} w_ij · |leaves(T[i∨j])| (LCA 아래 잎 수). 유사한 쌍은 가능한 한 작은(깊은) 부분트리에서 합쳐져야 비용이 작다. 최적화 NP-hard, 재귀 sparsest cut이 O(log^{3/2} n) 근사(이후 O(√log n)).
- 제약 [확인]: 삼중항 ab|c = "a,b가 c보다 먼저 묶임(must-link-before)". **뿌리 있는 부분트리(사전 계층) 제약은 선형 시간에 ≤k개 삼중항으로 변환 가능(Prop. 1)** → 소제목 트리를 그대로 제약으로 넣을 수 있다는 근거.
- 충돌하는 제약용 정규화 목적 [확인]:
  min_T Σ w_ij |T_ij| + λ Σ_{ab|c∈K} c_{ab|c} |T_ab| · 1{ab|c 위반}. λ 1개로 "구조 vs 데이터" 절충.
  하이퍼그래프로 환원(삼각형 가젯: ab 간선 가중치 λ·c_{ab|c}) → HRSC 알고리즘, O(k·α_n) 근사.
- 알고리즘: 하향식 CRSC(제약 삼중항의 a,b를 슈퍼노드로 묶고 sparsest cut). 근사비가 제약 수 k에 비례 → 제약 많으면 보장 약함.
- 시사점: "구조 = 위반 벌점 항, 유사도 = Dasgupta 항, λ 하나"라는 **단일 목적함수 틀**이 논문으로 존재.

### 1.5 초거리(ultrametric) 맞춤 = 계층 트리 최적화 (Chierchia & Perret, NeurIPS 2019)
- "Ultrametric Fitting by Gradient Descent", arXiv 1905.10566 [초록/2차]: 초거리 제약을 비용 안의 min-max(최소 신장 트리 기반 subdominant 초거리)로 바꿔 경사하강. 비용 = 데이터 충실도 + 정규화 항(여러 비용 실험). 전역 최적 보장 없음. Dasgupta 비용과의 관계·구체 정규화 식은 [미확인].
- 시사점: 구조 항을 정규화로 추가하는 틀은 가능하나 미분 가능 구현·초기화 의존 → 우리 목적(간단·결정적)에는 과함.

### 1.6 정보 흐름/모듈성 계열: 메타데이터 맵 방정식, 다층 모듈성, 다관계 구조 엔트로피
- Emmons & Mucha, "Map equation with metadata: Varying the role of attributes in community detection", Phys. Rev. E 100, 022301 (2019), arXiv 1810.10433 [초록/2차]:
  맵 방정식 기술 길이에 **메타데이터 코드북 항**을 추가하고 η로 가중. η=0이면 일반 Infomap, η=1이면 Smith et al.의 content map equation. Infomap에 구현됨(문서 확인). 메타데이터가 구조와 맞으면 검출 한계를 넘는 데 도움.
  → 우리 경우 "소제목 소속"을 노드 메타데이터로 줄 수 있음. 단 Infomap은 연속 구간 보장 없음.
- 요청문의 "Infomap module priors"라는 이름의 기능 → **[미확인]** (찾지 못함; 위 메타데이터 맵 방정식이 가장 가까운 공식 기능).
- Mucha et al., "Community structure in time-dependent, multiscale, and multiplex networks", Science 328:876 (2010): 층별 모듈성 + 층간 결합 ω로 다층 모듈성 [미확인: 원문 대조 안 함].
- Hao & Yu, "Multi-Relational Structural Entropy", arXiv 2405.07096 (2024) [초록/2차]: 여러 관계 유형 그래프로 구조 엔트로피 일반화, 2차원 MrSE 최소화로 커뮤니티 검출. 고차원(계층) 트리·연속성은 [미확인].
- Wei et al., "T-Retriever", arXiv 2601.04945 (2026-01, 비심사 preprint) [초록/2차]: **Semantic-Structural Entropy(S²-Entropy)** 로 구조 응집 + 의미 일관성을 함께 최적화한 인코딩 트리를 RAG용 계층 분할에 사용. 식·혼합 파라미터는 초록에 없음 [미확인]. **가장 가까운 선행 연구 → 차별점 설명 필요**(우리는 텍스트 문서·연속 구간·소제목 구조).

### 1.7 영상 분할: SLIC (Achanta et al., TPAMI 2012) [미확인: 원문 대조 안 함]
- 거리 D = d_color + (m/S)·d_xy. 색(특징)과 위치(구조)를 **하나의 거리**로 합치고 압축도 m 하나로 조절. 지역 k-means. 평면(1레벨)이라 우리에겐 "결합 거리 + 파라미터 1개" 관행의 근거로만 인용.

### 1.8 텍스트 분할에서 구조 단서를 한 모델에 넣기
- Eisenstein, "Hierarchical Text Segmentation from Multi-Scale Lexical Cohesion", NAACL-HLT 2009, pp.353–361 (N09-1040) [초록/2차]: 어휘 응집을 다중 스케일로 보는 베이지안 생성 모형으로 **계층 분할을 한 번에** 추론. 비지도.
- Eisenstein & Barzilay, "Bayesian Unsupervised Topic Segmentation", EMNLP 2008: 단서 구(cue phrase)를 생성 모형에 포함 [미확인: 세부 대조 안 함].
- 시사점: "구조 단서 = 사전분포/특징"이라는 단일 확률 모형 관행은 있음. 단 단어 분포 기반이라 임베딩으로 옮기려면 가우시안/vMF 우도 등 새 모형 필요 → 파라미터·구현 부담.

---

## 2. 비교 요약

| 방법 | 구조가 들어가는 곳 | 파라미터 | 레벨 결정 | 연속성 | 복잡도 | 근거 수준 |
|---|---|---|---|---|---|---|
| ClustGeo | 두 번째 비유사도 D1(부드러움) | α (+K) | 덴드로그램 자르기 | 유도(보장 X) | Ward급 | 실데이터 사례 |
| adjclust/CONISS | 순서 = 하드 제약 | 0 (+자르기) | broken-stick/slope | 보장 | O(p(h+log p)) | 유전체 표준 도구 |
| ML/CL HAC | 하드 제약 | 0 | 덴드로그램 | - | 다항~NP-완전 | 이론+실험 |
| Chatziafratis 18 | 삼중항 위반 벌점 | λ | 트리 자체 | 없음 | 근사 O(k√log n) | 이론 |
| 초거리 맞춤 | 정규화 항 | 여러 개 | 트리 자체 | 없음 | 경사하강 | 실험 |
| 메타데이터 맵방정식 | 메타데이터 코드북 | η | 다단계 Infomap | 없음 | 근선형 | 합성+실데이터 |
| MrSE / S²-Entropy | 관계 층 / 의미 항 | [미확인] | 인코딩 트리 | 없음 | - | preprint |
| SLIC | 결합 거리 | m | 1레벨 | 지역 | 선형 | 표준 |
| BayesSeg 계열 | 사전/특징 | 사전 하이퍼파라미터 | 생성 모형 | 보장 | DP | NLP 고전 |

공통 관행: **"(1−α)·의미 + α·구조"를 하나의 기준에 넣고 α 하나로 조절**(ClustGeo α, Chatziafratis λ, Emmons–Mucha η, SLIC m). 우리 설계도 이 관행을 따르면 설명이 쉽다.

---

## 3. 우리 문서 트리용 단일 메커니즘 설계 3안 [추론]

공통 정의 [추론]:
- S_sem(i,j) = cos(x_i, x_j) (bge-m3, 정규화).
- **절 공동소속 커널** S_str(i,j) = (i와 j를 함께 포함하는 소제목 절의 수)/L_max = Σ_s 1[i∈s]1[j∈s] / L_max. 블록 지시 행렬의 합이라 **양의 준정부호(PSD)** → Ward의 커널 형태에 그대로 쓸 수 있음. 소제목이 없는 문서는 S_str=0(=순수 의미 Ward로 퇴화).
- 순서 연속성은 하드 제약(adjclust)으로 고정 → 모든 노드가 연속 구간.

### 안 A. 혼합 커널 연속 Ward ("ClustGeo + adjclust") — 가장 단순
- S_α = (1−α)·S_sem + α·S_str, 이것 하나로 adjclust(인접 제약 Ward) 실행 → 잎부터 뿌리까지 **모든 레벨이 한 번의 병합 과정**에서 나옴.
- 핵심 근거: adjclust의 Ward 연결값 δ는 S에 **선형**이므로 δ_{S_α} = (1−α)δ_sem + αδ_str = ClustGeo의 혼합 관성 기준과 정확히 같은 형태(ClustGeo의 "관성을 섞는다"는 요구를 만족). 즉 "연속 제약이 걸린 ClustGeo"이며 새 알고리즘을 만들 필요 없음.
- α=1이면 소제목 트리 그대로(같은 절끼리 먼저 병합), α=0이면 순수 의미 연속 Ward. 그 사이에서 구조가 사전(prior) 역할.
- α 선택: ClustGeo 방식 Q0*(의미 관성 보존율)–Q1*(구조 관성 보존율) 곡선 절충, 또는 개발셋 검색 지표로 고정(논문 관행대로 하나만).
- 레벨/다진 트리: 덴드로그램 높이 간격으로 접기(기존 노트의 broken-stick / slope heuristic) 또는 기존 θ(400토큰) 크기 규칙으로 잎 결정.
- 파라미터: α 1개 (+ 기존 크기 θ). 복잡도: 띠 h 사용 시 근선형.
- 약점: Ward는 이진 병합 → 다진 트리로 접는 후처리 필요. 구조 커널 정규화(L_max) 선택이 α 해석에 영향.

### 안 B. 2층(구조 층 + 유사도 층) 구조 엔트로피 인코딩 트리
- 그래프 G_α: 가중치 W = (1−α)·W_sem(kNN 또는 띠 내 코사인) + α·W_str(인접 문단 + 절 공동소속). 연속 구간 제약 아래 k차원 구조 엔트로피를 최소화하는 인코딩 트리(지금 잎 단계에서 쓰는 구조 엔트로피를 전 레벨로 확장).
- 근거: Emmons–Mucha η, MrSE(다관계), T-Retriever S²-Entropy와 같은 계열. 지금 코드 자산(구조 엔트로피)을 재사용.
- 약점: 구조 엔트로피는 W에 비선형이라 α 의미 해석이 어렵고, 고차원 최소화는 탐욕적(최적 보장 없음). **T-Retriever와 직접 겹쳐 신규성 방어가 어려움.**

### 안 C. 연속 구간 Dasgupta 비용의 정확 최적 트리 + 소제목 정합 제약
- 트리를 연속 구간만으로 제한하면 Dasgupta 비용이 분해됨: 구간 [a,b]를 m에서 나눌 때
  C(a,b) = min_m [ C(a,m) + C(m+1,b) + (b−a+1)·W([a,m],[m+1,b]) ], W는 2D 누적합으로 O(1).
  → 구간 DP로 **전역 최적 트리**를 O(n³)에 구함 (NP-hard인 일반 경우와 달리 연속 제약에서는 다항) [추론: 연속 구간 Dasgupta DP를 다룬 선행 문헌 존재 여부 [미확인]].
- 구조 결합: (i) 하드: 소제목 절 경계를 가로지르는 구간 금지(Chatziafratis의 부분트리→삼중항 제약과 같은 뜻) 또는 (ii) 소프트: W 대신 W_α = (1−α)W_sem + αW_str, 혹은 λ·(절 경계 위반 벌점) 항(Chatziafratis 정규화 목적의 연속판).
- 장점: "하나의 비용, 전역 최적, 근사 아님"이라는 강한 주장. 제약이 오히려 계산을 쉽게 함.
- 약점: O(n³)(n=수천 문단이면 무거움 → 절 단위 분할정복 필요), 결과가 이진 트리, Dasgupta 비용은 양수 유사도에서 균형 분할 편향 가능 [미확인] → 코사인 중심화/음수 처리 필요.

### 어떤 안이 가장 단순·방어적인가 [추론]
1. **안 A가 가장 단순하고 방어하기 쉽다.** 이미 심사 통과한 두 방법(ClustGeo, adjclust)의 직접 결합이고, 커널 선형성 덕에 "하나의 Ward 목적 = 의미 관성 + α·구조 관성"이 수식 한 줄로 보인다. 파라미터 α 하나, 구현은 기존 Ward 코드 교체 수준. α=0/1 끝점이 각각 순수 의미 / 순수 구조 기준선이 되어 **어블레이션이 자동으로 생긴다.**
2. **안 C는 이론적 매력이 가장 크다**(전역 최적, Dasgupta 비용이라는 인정받은 목적). 상위 학회용 "원리" 주장을 원하면 A를 주 방법, C를 "같은 혼합 유사도의 전역 최적판" 비교로 두는 구성이 좋다.
3. 안 B는 기존 자산 재사용 장점이 있으나 비선형·탐욕적이고 T-Retriever와 겹쳐 신규성 방어가 가장 약하다.

---

## 4. 출처
- ClustGeo: https://arxiv.org/abs/1707.03897 , https://ar5iv.labs.arxiv.org/html/1707.03897
- adjclust: https://pdf.arxiv.org/pdf/1902.01596 , https://cran.r-project.org/web/packages/adjclust/refman/adjclust.html
- Chatziafratis et al. ICML 2018: https://proceedings.mlr.press/v80/chatziafratis18a.html , https://ar5iv.labs.arxiv.org/html/1805.09476
- Dasgupta STOC 2016: https://ar5iv.arxiv.org/html/1510.05043
- Davidson & Ravi PKDD 2005: https://link.springer.com/content/pdf/10.1007/11564126_11.pdf
- Chierchia & Perret NeurIPS 2019: https://arxiv.org/pdf/1905.10566
- Emmons & Mucha PRE 2019: https://arxiv.org/abs/1810.10433v1 , https://mapequation.org/infomap-python-docs/flow-models/metadata.html
- Multi-Relational Structural Entropy: https://arxiv.org/html/2405.07096v1
- T-Retriever: https://arxiv.org/abs/2601.04945
- Eisenstein NAACL 2009: https://aclanthology.org/N09-1040/
