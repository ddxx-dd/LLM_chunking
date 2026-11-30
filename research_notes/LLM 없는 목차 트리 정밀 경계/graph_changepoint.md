# 그래프 계층 군집(구조 엔트로피)·그래프 표현 보강·변화점 해 경로 — 줄 임베딩으로 목차 트리 만들기 위한 조사

범위: 이전 노트(`LLM 없는 문서 계층 트리 구축/` 의 xdomain_clustering_stats.md, verification.md, xdomain_genomics_tad.md, t_retriever.md, unified_structure_similarity.md, embedding_modifications.md)에 **이미 적힌 사실은 반복하지 않고 참조만** 한다.
이미 있는 것: Li–Pan 정의(deDoc 원문 경유), HCSE stretch/compress·높이 변곡점 규칙, deDoc 연속 버전이 "느려서 안 씀", KCP 알고리즘·slope heuristic, WBS1, e.divisive, Armatus γ 훑기·지속성 합의, OnTAD, T-Retriever 코드 분석, Embed-KCPD.
이번에 새로 원문 확인한 것: **SuperTAD 전문**(연속 구간 구조 엔트로피 정확 DP), **WBS2 + SDLL 원문**(포개진 완전 해 경로 + 팔꿈치 없는 개수 선택), **CROPS 원문**(벌점 경로의 성질), **Chen & Zhang 2015 그래프 기반 변화점**(kNN 그래프 절단 수 통계량), **Schnitzer et al. 2012 JMLR**(SNN·상호 근접도로 hub 완화).

우리 시스템(요약): bge-m3 줄/문단 임베딩 → kNN(10) 코사인 그래프 → 순서 보존 구조 엔트로피 최소 분할 DP(k=1..12) → elbow로 k → 위에서 아래로 재귀. 진단: 줄 단위 경계 AUC 0.60–0.65, 자식 수 정답 36%, 정확 절단 19%, 절 중간 절단 28%, 레벨 혼동 13%, 위에서 생긴 오류를 아래에서 못 고침.

---

## Q1. 2단계 이상의 구조 엔트로피 계층: 높이·자식 수를 어떻게 정하나, 연속 구간 제약 변형, 텍스트 적용

### Takeaway
연속 구간(순서 보존) 제약 아래 구조 엔트로피 **최적 부호화 트리를 정확히 푸는 DP는 이미 있다(SuperTAD, Genome Biology 2021)**. 이 논문이 증명한 두 보조정리 — (i) 잎 수 k를 늘리면 최적 엔트로피는 절대 늘지 않고, (ii) 높이 제한이 없으면 **항상 이진 트리가 최적** — 때문에 "구조 엔트로피만으로 자식 수(다진 분기)를 정한다"는 것은 원리적으로 불가능하고, 반드시 k 선택 규칙과 높이 제한이 따로 필요하다. 우리 elbow 문제는 구조 엔트로피 고유의 한계이며, SuperTAD도 k 선택에 BIC·정규화 elbow·배경 모형 정규화·"잎 엔트로피 합 최소" 네 가지를 제안했을 뿐 원리적 해법은 없다.

### Cited Findings
- SuperTAD(Zhang, Wang, Li, Genome Biology 2021, DOI 10.1186/s13059-020-02234-6): 일반 그래프의 최적 트리는 NP-hard지만 "the vertices in a contact map are ordered. As a result, the leaf nodes of the coding tree form a partition of the bins according to the order" → 다항 시간 풀이 가능함을 증명. 모든 노드는 "a consecutive set of bins"(연속 구간). — [PMC7831269 전문(Europe PMC XML)](https://pmc.ncbi.nlm.nih.gov/articles/PMC7831269)
- **Lemma 2(원문)**: "The structural entropy of an optimal coding tree with k+1 leaves is always no more than that of an optimal tree with k leaves." 따라서 "we need to restrict the number of leaves". — [같은 원문](https://pmc.ncbi.nlm.nih.gov/articles/PMC7831269)
- **Lemma 3(원문)**: "For every contact matrix M, there exists a binary coding tree of minimum structural entropy." 증명: 자식 ℓ≥3인 노드 v에서 c₂..c_ℓ을 새 노드 u로 묶으면 엔트로피 차이가 (g(u)−Σg(c_i))/2m · log₂(V(u)/V(v)) ≥ 0. 원문: "Note that both Lemmas 2 and 3 hold for general graphs." — [같은 원문](https://pmc.ncbi.nlm.nih.gov/articles/PMC7831269)
- 이진 최적 트리 DP(식 5): S(1:n,k) = min_{i, k₁} S(1:i,k₁) + S(i+1:n,k−k₁) + H_l(1:n,i) + H_r(1:n,i). Theorem 1: **O(k²n³)**. — [같은 원문](https://pmc.ncbi.nlm.nih.gov/articles/PMC7831269)
- 높이 제한 다진 트리 SuperTAD(h): "The tree may not be binary and a node can have more than two children." 상태 T(l:r, p, k, h)(루트가 [l,r], 자식들이 [l,p]까지 분할, 잎 k개, 높이 ≤h). Theorem 2: **O(n⁴k²h)**, "can be reduced by extracting a candidate set of TAD boundaries prior to applying the algorithm". — [같은 원문](https://pmc.ncbi.nlm.nih.gov/articles/PMC7831269)
- 두 모드: 높이를 주면 SuperTAD(h), 안 주면 "the optimal tree among all the possible heights"(= Lemma 3에 따라 이진). 실험의 deDoc 비교는 SuperTAD(2). — [같은 원문](https://pmc.ncbi.nlm.nih.gov/articles/PMC7831269)
- **k(잎 수) 선택 원문**: "First, we propose a Bayesian Information Criteria (BIC) approach. Second, we normalize the elbow point at the structural entropy vs. k curves. Third, ... compare the structural entropy to a background model ... Fourth ... as k increases, the sum of the structural entropy of the leaf nodes drops at first, but increases after a minimum is reached. We explore using the k value which corresponds to this minimal entropy for the leaves." 어느 것이 최종 기본값인지는 본문에서 명시 못 찾음 [미확인: 보충자료]. — [같은 원문](https://pmc.ncbi.nlm.nih.gov/articles/PMC7831269)
- 이진 트리의 거짓 노드 가지치기 SuperTAD(F): 부모·자식 영향을 뺀 "inherent density"로 노드를 2군집(무작위 초기화 1000회)하고, "low probability, lower structure entropy than their parent and close to equally split from their parent"인 후보를 버림. 가지치기 후 해상도 간 일관성은 다소 떨어짐(원문 "Node filtering in SuperTAD(F) degrades the consistency to some extent"). — [같은 원문](https://pmc.ncbi.nlm.nih.gov/articles/PMC7831269)
- deDoc 대비: deDoc은 "top-down greedy recursion ... heuristic and does not guarantee optimal results"; 모의 잡음 실험에서 "deDoc deteriorating faster than SuperTAD", deDoc 해의 엔트로피가 더 높음. 해상도(25/50/100kb) 간 일관성 "SuperTAD shows the highest consistency". 원저자 한계: "the complexity of the dynamic programming used in SuperTAD remains relatively high". — [같은 원문](https://pmc.ncbi.nlm.nih.gov/articles/PMC7831269)
- HCSE의 높이 변곡점 규칙, deDoc 연속 버전 미사용, T-Retriever 높이 고정(TREE_DEPTH=5) 등은 이전 노트(verification.md 2절, t_retriever.md)에 원문 확인되어 있음.

### Inferences
- [추론] 우리가 하는 "레벨마다 k=1..12 DP + elbow + 재귀"는 SuperTAD(h)를 h=1 단위로 탐욕 적용한 것에 해당한다. **SuperTAD(h)식 공동 DP(전 레벨 동시 최적)** 는 "위 오류를 아래에서 못 고침"을 정면으로 없앤다. 다만 O(n⁴k²h)라 줄 단위(수백~수천)에서 그대로는 무겁다 → 원문 권고처럼 **후보 경계 집합(m ≪ n)** 으로 줄이면 O(m⁴…)이 된다. 후보 경계는 아래 Q2의 해 경로 지속성 상위 m개로 뽑으면 자연스럽게 결합된다.
- [추론] Lemma 3 때문에 "엔트로피 최소"만으로는 자식 수가 정해지지 않는다는 사실은 논문에서 우리 elbow 의존을 정당화·대체하는 근거로 쓸 수 있다: "구조 엔트로피는 분기 수에 대해 단조 → 분기 수는 별도 모형 선택 문제"라고 명확히 쓰고, 그 선택을 Q3의 SDLL/볼록 껍질 규칙으로 바꾸는 것이 기여가 된다.
- [추론] SuperTAD의 넷째 규칙("잎 노드 엔트로피 합이 k에 대해 U자 → 최소점")은 파라미터 0개 규칙이라 elbow 대체 후보로 바로 시험 가능. 단 우리 kNN 코사인 그래프에서도 U자가 나타나는지는 미확인.
- 텍스트 적용: 이전 노트(verification.md 5절)대로 MoC(평가 지표로 1차원 엔트로피), MRGSEM-Sum(연속성 없는 2차원), T-Retriever(그래프 RAG) 외에 **텍스트 순서열에 연속 제약 구조 엔트로피 트리를 쓴 사례는 이번에도 찾지 못함**. SuperTAD가 가장 가까운 방법론 선행이므로 반드시 인용해야 함(우리 "순서 보존 DP 정확해" 주장은 SuperTAD가 이미 Hi-C에서 했음 → 신규성은 "텍스트·kNN 의미 그래프·목차 트리·k 선택 규칙" 쪽으로 좁혀야 함).

### Gaps
- SuperTAD 보충자료(S2, S3 그림, 노드 필터 상세, 실제 기본 k 선택 규칙)는 열람 못 함 [미확인].
- 2021년 이후 SuperTAD 후속(속도 개선판, 다른 그래프 적용)은 조사하지 못함.
- Li & Pan 2016 IEEE TIT 원문은 여전히 직접 열람 못 함(이전 노트와 동일).

---

## Q2. 모든 k의 최적 분할(해 경로)로 경계 지속성을 재는 것의 선례, 최적 k-분할의 포개짐(nestedness)

### Takeaway
선례는 두 갈래다. (a) **포개진 해 경로를 일부러 만드는 방법**(WBS2: 0..T−1개 변화점의 포개진 모형 열을 만들고 CUSUM 크기순으로 정렬) — 경계 강도가 곧 경로 순서이고, 개수는 "가장 가파른 하락"으로 정한다. (b) **포개지지 않는 전역 최적 해들의 경로**(CROPS/KCP 벌점 경로: 어떤 m은 어떤 벌점에서도 최적이 아님) — 벌점 구간 길이를 지속성으로 볼 수 있다. Armatus γ 지속성(이전 노트)은 (b)형. "DP 최적 k-분할 k=1..K 전체에서 각 경계가 몇 번 살아남는지를 경계 강도로 쓰는" 텍스트 사례는 찾지 못함.

### Cited Findings
- WBS2(Fryzlewicz, J. Korean Stat. Soc. 49(4) 2020, arXiv 1812.06880): "a sequence of estimated nested models containing 0,…,T−1 change-points"(완전 해 경로). 각 구간에서 무작위 부분구간 M̃개의 |CUSUM| 최대점을 후보로 기록하고 좌우로 재귀; 구간 길이 1에서만 멈춤; 후보를 |CUSUM| 내림차순 정렬. 해 경로는 M̃ 외에 파라미터 없음, 실험 전부 M̃=100. — [ar5iv 1812.06880](https://ar5iv.labs.arxiv.org/html/1812.06880); [arXiv 초록](https://arxiv.org/abs/1812.06880v2)
- SDLL(steepest drop to low levels) 원문 정의: 정렬된 크기 |X̃_k|에서 Y_k = log|X̃_k|, Z_k = Y_k − Y_{k+1}. 문턱 ζ̃_T = C̃·σ̂·√(2 log T)는 "이산적 보조 점검"으로만 쓰고, Z_k(로그 비율 하락)가 최대인 k를 개수로 고름. 저자: SDLL은 "not penalty-based". C̃, β 기본값은 4.1절(열람 범위 밖) [미확인]; 예시는 문턱 ≈1.2·σ̂·√(2 log T). — [ar5iv 1812.06880](https://ar5iv.labs.arxiv.org/html/1812.06880); [LSE 기록](https://researchonline.lse.ac.uk/id/eprint/103430)
- 반론·답변(rejoinder): 날카로운 CUSUM만 쓰는 "Sharp WBS2"는 위치를 더 잘 잡지만 SDLL의 개수 추정을 약하게 할 수 있음 → 저자 결론 "개수 추정과 위치 추정 사이에 trade-off". — [rejoinder PDF](https://stats.lse.ac.uk/fryzlewicz/wbs2/wbs2_rejoinder.pdf) (검색 요약 경유, 본문 직접 열람 못 함 [부분 미확인])
- CROPS(Haynes, Eckley, Fearnhead, JCGS 2017, arXiv 1412.3617): 모든 벌점 β∈[β_min,β_max]의 최적 분할을 구하며 PELT 실행 횟수 상한 m(β_min)−m(β_max)+2. 관계식 P_m(β)=Q_m+(m+1)β, Q(β)=min_m P_m(β). **원문 예에서 m=9, 11, 12, 14, 15는 "never optimal choices for any β"** (Lavielle: (m,Q) 최적점을 잇는 선 위에 놓인 m은 최적 아님 = 볼록 껍질). 포개짐에 대한 명시적 진술은 없음; m(β)가 감소함수라는 것만 언급. 선택은 비용-개수 그림의 elbow를 눈으로("12-segment fit looks most sensible"), SIC는 예제에서 218개로 과분할. 저자: 단일 벌점보다 범위 전체를 보는 것이 "more appropriate". — [ar5iv 1412.3617](https://ar5iv.labs.arxiv.org/html/1412.3617)
- 최적 k-분할이 포개지지 않는다는 점: 시계열 분할 강의 자료에 "top-down은 최적이 아니다, 2-분할 최적 경계가 k-분할 최적 경계에 들어 있을 필요가 없어서"라는 취지가 있다고 검색 요약이 전함 — 원문 PDF 텍스트 추출 실패 [미확인: 2차]. — [Helsinki 강의 자료](https://www.cs.helsinki.fi/group/aprill/asp/set2.pdf); DP O(n²k) 표준은 [Terzi & Tsaparas 2006](https://www.cs.uoi.gr/~tsap/publications/TT06.pdf) (검색 요약 경유).
- 음악 구조 분석 쪽 근거(이전 노트 xdomain_music_video.md): 단계별 독립 해는 실제로 많이 비포개짐(LSD → 단조 강제 시 L-measure 0.46→0.30)이 2차 확인되어 있음.

### Inferences
- [추론] 우리 DP는 이미 k=1..12의 전역 최적 분할을 모두 계산한다 → 추가 비용 0으로 두 가지 지표가 나온다.
  1. **경계 지속성 p(b)** = b가 등장하는 최적 k-분할의 개수(또는 볼록 껍질 위 k들에 대해 각 k가 최적인 β-구간 길이로 가중). 줄 단위 AUC 0.60–0.65인 국소 신호보다 **전역 최적화를 거친 누적 신호**라 정확 절단·절 중간 절단 판정에 더 강할 것으로 기대(검증 필요).
  2. **볼록 껍질 위 k만 후보**: 껍질에 없는 k는 어떤 선형 벌점에서도 선택되지 않음(CROPS 원문 사실). 자식 수 후보를 껍질 꼭짓점으로 줄이고, 그 안에서 β-구간이 가장 긴 k(지속성 최대)를 고르면 **elbow 없이** 자식 수가 정해진다. 이는 이전 노트 D3(KCP 벌점 경로+지속성)과 같은 원리지만 "구조 엔트로피 비용"에 적용하는 것은 새로움.
- [추론] WBS2+SDLL은 "포개진 경로를 먼저 만들고 → 경로 위 강도의 로그 하락이 가장 가파른 곳에서 자른다"는 구조라, **트리(포개짐)와 개수 선택을 한 번에** 준다. 우리에게 옮기면: 경계 강도 s(b)(예: 지속성 또는 구간 2분할 엔트로피 감소량)를 내림차순 정렬 → log s의 인접 차이가 최대인 지점까지를 이 노드의 자식 경계로 채택. 파라미터 0(문턱 점검 제외). 같은 정렬 목록의 **다음 가파른 하락**이 다음 레벨 → 레벨 혼동(13%) 감소 기대.
- [추론] 포개짐 강제 방법 두 가지: (i) WBS2식 위→아래 재귀(포개짐 자동, 하지만 탐욕), (ii) 지속성 내림차순으로 경계를 넣으며 각 경계의 레벨 = 처음 나타나는 k의 순위 구간(scale-space식). (ii)는 전역 최적 해들을 쓰면서 포개짐을 보장.

### Gaps
- "최적 k-분할 해 경로의 경계 지속성"을 텍스트 분할·문서 구조에 쓴 논문: 찾지 못함(이전 노트 llm_free_segmentation.md 결론과 동일).
- 구조 엔트로피 비용이 k에 대해 볼록인지(껍질 꼭짓점이 많을지)는 이론 근거 없음 → 실측 필요.
- WBS2 4.1절 기본 C̃, β 값 [미확인].

---

## Q3. 약한 노드를 강하게 하는 그래프 표현(SNN·2차 근접·확산·RWR)과 순서열 분할 적용 근거

### Takeaway
kNN 그래프 자체를 쓰는 **비모수 변화점 검정(Chen & Zhang 2015)** 이 있고, 여기서 "조밀한 그래프(3-MST, 3-NNG)가 검정력이 더 높다", "차원이 커져도 검정력이 크게 줄지 않는다"는 원문 근거가 있다. 이 통계량은 우리 구조 엔트로피 절단 항(g_α, 경계를 가로지르는 간선)과 같은 대상을 세며 **해석적 귀무 평균·분산**을 준다 → elbow 대신 유의성으로 자식 수를 정할 수 있다. SNN/상호 근접도(MP)는 고차원 kNN의 hub·비대칭을 줄여 군집·분류를 개선한다는 원문 근거가 있으나, **순서열 분할에 쓴 사례는 찾지 못함**. 확산 맵·RWR을 변화점/텍스트 분할에 쓴 원문도 찾지 못함.

### Cited Findings
- Chen & Zhang, "Graph-based change-point detection", Ann. Statist. 43(1):139–176, 2015 (arXiv 1209.1625): R_G(t) = 시점 t 앞과 뒤 관측을 잇는 그래프 간선 수; 작을수록 변화 증거. 순열 귀무에서 평균·분산은 t, n, 간선 수, **차수 제곱합**에만 의존(해석적). 표준화 Z_G(t) 최대로 단일 변화점, R_G(t₁,t₂)(구간 안 vs 밖)로 **"changed-interval" 대안**을 함께 다룸(창 길이 l₀..l₁ 제약). 그래프: MST, MDP, NNG와 k-버전(k-MST 등). 원문 "The fact that denser graphs lead to higher power is also evident", "MST and NNG have comparable power, and dominate MDP". 가우스 모의에서 d ≥ 150이면 Hotelling T²를 앞서며, 그래프 검정의 검정력은 "mainly depends on the size of the change and not decrease much as the dimension increases". 실데이터로 *Tirant lo Blanc* 단어 사용 벡터(d=10, 25) 분할. 다중 변화점은 "can be decomposed into these two types of simple alternatives"라고만 적음(재귀 절차는 열람 범위에서 미확인). — [ar5iv 1209.1625](https://ar5iv.arxiv.org/html/1209.1625); [Project Euclid](https://projecteuclid.org/journals/annals-of-statistics/volume-43/issue-1/Graph-based-change-point-detection/10.1214/14-AOS1269.full); R 패키지 [gSeg](https://anorien.csc.warwick.ac.uk/CRAN/web/packages/gSeg/gSeg.pdf)
- Schnitzer, Flexer, Schedl, Widmer, "Local and Global Scaling Reduce Hubs in Space", JMLR 13, 2012: hub 때문에 "many nearest neighbor relations ... are asymmetric". 대칭화 방법 두 부류 — SNN(Jarvis & Patrick 1973)·local scaling(Zelnik-Manor & Perona 2005) — 와 새 전역 변형 **Mutual Proximity** MP(d_xy) = P(X > d_xy ∩ Y > d_yx)(x, y 각자의 거리 분포에서 서로가 가까울 확률; 경험분포로 세면 됨) 제안. local scaling은 NICDM(d_xy)=d_xy/√(μ_x μ_y), μ_x = x의 k-NN 평균 거리. 30개 공개 데이터셋 평가: "Both methods lead to a strong decrease of hubness ... while at the same time improving properties like classification accuracy", "Local and global methods perform at about the same level", 고차원·고hub 데이터에서 특히 효과. 텍스트 검색에서도 hub 현상이 관측됨(Radovanović et al. 2010 인용). — [JMLR PDF 전문(PyMuPDF 추출)](https://jmlr2020.csail.mit.edu/papers/volume13/schnitzer12a/schnitzer12a.pdf)
- SNN 군집(Ertöz, Steinbach, Kumar 2003 SIAM SDM): k-NN 목록 겹침으로 유사도를 정의하면 "alleviates problems with varying densities and high dimensionality"; 잡음·외톨이 제거 후 핵심점 중심 군집. — [SIAM SNN PDF](https://www-users.cs.umn.edu/%7Ekumar001/papers/siam_hd_snn_cluster.pdf) (검색 요약 경유, 본문 직접 열람 못 함 [부분 미확인])
- 텍스트 분할에서 SNN을 쓴 사례: 검색으로 찾지 못함. 가장 가까운 것은 GraphSeg(Glavaš et al. 2016, 문장 관련성 그래프 최대 클릭)와 Malioutov & Barzilay 2006(min-cut) — [GraphSeg](https://preview.aclanthology.org/fix_video/S16-2016.pdf). 2026 일본 ANLP 발표는 SNN+적응 국소 척도로 **주제 추출**(경계 아님) — [ANLP P2-2](https://www.anlp.jp/proceedings/annual_meeting/2026/pdf_dir/P2-2.pdf) (제목·요약 수준만 확인 [부분 미확인]).
- 확산 맵을 변화점에 쓴 원문: 검색에서 찾지 못함. 가까운 것은 고차원 시계열을 2차원으로 사상 후 PELT(Grundy, Killick, Mihaylov, arXiv 2001.05241) — [arXiv 2001.05241](https://arxiv.org/pdf/2001.05241) (초록 수준).

### Inferences
- [추론] 우리 kNN(10) 코사인 그래프에서 bge-m3 임베딩은 1024차원이라 hub가 생기기 쉽다 → hub 줄이 여러 절의 이웃을 독식하면 절단 간선이 늘어 경계 신호가 흐려진다. **MP 또는 SNN으로 간선 가중치를 바꾸는 것**은 임베딩·그래프 구조를 그대로 두고 1단계 전처리로 끝나며 파라미터는 k 하나(기존과 같음). 이전 실패(mean/PC 제거, per-node centering)는 벡터 공간 변형이었고 MP/SNN은 **순위(이웃 관계) 공간 변형**이라 다른 축이다.
- [추론] Chen–Zhang 통계량은 "경계 t를 가로지르는 kNN 간선 수"라 구조 엔트로피의 절단 항과 같은 정보를 쓰되 **차수 제곱합으로 hub 효과를 귀무에서 보정**한다. 자식 하나하나를 "Z_G가 귀무 대비 유의한가"로 남기거나 버리면 elbow가 사라지고, changed-interval 통계량 R_G(t₁,t₂)는 **절 중간에 낀 짧은 하위 절**(우리 오류 28%의 '절 중간 절단' 판정)을 직접 검정하는 도구가 된다.
- [추론] 2차 근접(SNN)은 약한 노드(짧은 줄, 제목 줄)가 자기 이웃 목록을 통해 절 이웃과 연결되게 하므로, 제목 줄처럼 내용이 짧은 줄이 잘못된 절로 붙는 문제를 줄일 가능성이 있다 — 근거 없음, 실험 필요.

### Gaps
- 확산 맵/RWR/2차 근접 표현이 **순서열 경계를 선명하게 한다**는 정량 근거: 찾지 못함.
- Chen–Zhang 원문의 다중 변화점 재귀 절차, k-NNG의 k 권장값: 열람 범위 밖 [미확인].
- SNN·MP를 문장 임베딩 kNN에 적용한 hubness 수치: 찾지 못함.

---

## Q4. 우리 진단에 가장 간단·유망·신규한 2–3개 아이디어 (위 근거의 종합, 모두 [추론])

### Takeaway
① **해 경로 지속성 + 가파른 하락(SDLL식)으로 경계 강도·자식 수·레벨을 한 번에** 정하기, ② **SuperTAD(h)식 공동 DP를 지속성 상위 후보 경계에서만** 돌려 위→아래 오류 제거, ③ **MP/SNN 간선 + Chen–Zhang 유의성**으로 elbow를 귀무 검정으로 대체. ①이 가장 싸고(추가 계산 0) 신규성이 크다.

### Cited Findings
- ①의 근거: WBS2 포개진 완전 경로 + SDLL 로그 비율 최대 하락([ar5iv 1812.06880](https://ar5iv.labs.arxiv.org/html/1812.06880)), CROPS "어떤 m은 어떤 β에서도 최적 아님"([ar5iv 1412.3617](https://ar5iv.labs.arxiv.org/html/1412.3617)).
- ②의 근거: 순서 제약 → 다항 시간, 다진 트리는 높이 제한 h에서만, O(n⁴k²h), 후보 경계로 축소 권고([SuperTAD](https://pmc.ncbi.nlm.nih.gov/articles/PMC7831269)); 공동 DP가 탐욕 대비 WD 개선(Eisenstein 2009, 이전 노트 verification.md 4절).
- ③의 근거: hub 완화로 kNN 관계 대칭화·분류 개선([Schnitzer et al. 2012](https://jmlr2020.csail.mit.edu/papers/volume13/schnitzer12a/schnitzer12a.pdf)), 그래프 절단 수 통계량의 해석적 귀무·고차원 강건([Chen & Zhang 2015](https://ar5iv.arxiv.org/html/1209.1625)).

### Inferences
- **① 지속성 사다리(persistence ladder)** — 절(노드) [a,b)에서 이미 계산한 최적 k-분할 k=1..K를 모은다. 경계 b의 강도 s(b) = (b가 최적인 β-구간 길이의 합, 볼록 껍질 k만) 또는 단순히 등장 횟수. s 내림차순 정렬 → log s 인접 차이 최대 지점에서 끊어 그 위를 이 노드의 자식 경계로. 같은 목록의 두 번째 가파른 하락은 손자 레벨 후보로 넘김. 장점: 파라미터 0, 추가 계산 0, 자식 수(36%)·정확 절단(19%)·레벨 혼동(13%)을 같은 신호로 다룸. 신규성: 구조 엔트로피 DP 해 경로를 문서 목차 트리에 쓴 선례 없음(SuperTAD는 k를 BIC/elbow 등으로 고름).
- **② 후보 제한 공동 DP** — ①의 s 상위 m개(예: 절당 2~3×예상 자식 수, 파라미터 아닌 상한) 경계만 남기고 SuperTAD(h) 재귀식(h=문서 목차 최대 깊이, 예 3)으로 전 레벨 동시 최적. 위에서 잘못 자른 경계를 아래 레벨 비용이 되돌릴 수 있음. 단 Lemma 2·3 때문에 여전히 잎 수 k 선택이 필요 → ①의 SDLL 규칙 또는 SuperTAD "잎 엔트로피 합 최소" 규칙을 그대로 씀. 위험: 계산량(m⁴), 구현 복잡도.
- **③ 귀무 보정 그래프** — kNN 가중치를 MP(또는 SNN 겹침 수)로 교체(학습 없음, k 동일), 자식 경계 채택은 Chen–Zhang 표준화 통계량 Z_G의 유의 수준(예: 0.05 하나)로. 위험: 문단 임베딩은 독립이 아니라 순열 귀무가 낙관적(이전 노트 e.divisive 지적과 동일) → 유의 수준보다 "Z 순위"를 ①의 s 대신 쓰는 쪽이 안전.
- 우선순위: ①(가장 간단·신규) → ③의 MP 간선만 먼저(1줄 변경, 기존 실패와 다른 축) → ②(①이 경계 후보를 잘 고를 때만).

### Gaps
- 세 아이디어 모두 우리 데이터 실측이 없다. 특히 ①은 줄 단위 AUC 0.60–0.65 신호가 k-경로를 거치며 얼마나 증폭되는지가 관건이며 이론 보장은 없음.
- 구조 엔트로피 비용-k 곡선이 볼록 껍질 꼭짓점을 충분히 갖는지, SDLL의 "가파른 하락"이 짧은 절(자식 2~3개)에서도 안정한지 미확인.
