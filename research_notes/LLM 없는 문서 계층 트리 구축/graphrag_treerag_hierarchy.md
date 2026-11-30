# 그래프·트리 RAG의 계층 구축 방식 조사 + "하나의 원리로 트리 만들기" 제안

작성: 2026-11-19. 목적: 지금 우리 트리는 잎 = 문단 kNN 코사인 그래프의 순서 제약 구조 엔트로피 최소화,
부모 = 제목 계층 + 절 안 Ward로 **두 메커니즘이 섞여 있다**. 문서 구조(제목·순서·절)와 임베딩 유사도를
**한 그래프/한 목적함수**에서 함께 쓰는 선행 사례를 찾고, 단일 메커니즘 설계안을 낸다.

표기: [원문] = 이번 세션에 논문 HTML/PDF 본문을 직접 읽음, [초록] = 초록만, [코드] = GitHub 코드 확인,
[미확인] = 기억·2차 자료, [추론] = 우리 판단. 인용은 원문 그대로(영어).
기존 노트와 겹치는 부분(구조 엔트로피·deDoc·adjclust·Hi-C)은 `verification.md`, `xdomain_clustering_stats.md`,
`xdomain_genomics_tad.md`를 참고하고 여기서는 다시 적지 않는다.

---

## 1. 시스템별 정리

### 1.1 Microsoft GraphRAG (Edge et al., arXiv 2404.16130, 2024) [원문 + 코드]
- 노드/간선: LLM이 뽑은 엔티티 = 노드, 관계 = 간선. "nodes correspond to key entities in the corpus and edges represent relationships between those entities." 가중치: "the number of duplicates for a given relationship becomes edge weights." **유사도 간선 없음, 문서 구조 간선 없음.**
- 계층 알고리즘: Leiden을 재귀 적용. "recursively detecting sub-communities within each detected community until reaching leaf communities." 각 단계는 "mutually exclusive, collectively exhaustive" 분할.
- 단계 수: 논문 실험은 C0(루트)~C3. **단계 수를 정하는 규칙은 논문에 없다.** 코드 기본값 [코드: `packages/graphrag/graphrag/config/defaults.py`]: `max_cluster_size: int = 10`, `use_lcc: bool = True`, `seed: int = 0xDEADBEEF`. 즉 실제로는 "크기가 10을 넘는 공동체를 다시 쪼갠다"는 **크기 상한 재귀**가 단계 수를 결정한다(graspologic `hierarchical_leiden` 동작 [미확인: 코드 본문 미열람]).
- 요약: 공동체마다 LLM 요약. 상위 공동체는 문맥 창이 차면 하위 공동체 요약으로 대체.
- 검색: 전역 질의는 map-reduce(공동체 요약별 중간 답 + helpfulness 점수 → 정렬·결합).
- LLM: 필수(추출·요약·답·평가, gpt-4-turbo).
- 결과: 포괄성 승률 72–83%(Podcast), 다양성 75–82%(Podcast)/62–71%(News). C0 요약은 원문 요약보다 토큰 97% 이상 적음.
- 한계(6.1절): "focused on sensemaking questions specific to two corpora each containing approximately 1 million tokens"; "more work is needed to understand how performance generalizes ..."
- 우리와의 관계 [추론]: Leiden 재귀 + 크기 상한은 우리 "θ 토큰 상한 아래로 재귀 분할"과 같은 꼴. 그러나 **순서/연속성 개념이 전혀 없다.**

### 1.2 RAPTOR (Sarthi et al., ICLR 2024, arXiv 2401.18059) [원문]
- 잎: "segmenting the retrieval corpus into short, contiguous texts of length 100"(문장 경계 유지). SBERT 임베딩.
- 계층: UMAP 차원 축소(n_neighbors를 바꿔 전역→국소) + GMM **soft** 군집, 군집 수는 BIC. "Should a local cluster's combined context ever exceed the summarization model's token threshold, our algorithm recursively applies clustering within the cluster." 정지: "until further clustering becomes infeasible."
- 연속성: 없음. 군집은 "based on semantic similarity not just order in the text". **문서 구조 간선/정보 없음.**
- LLM: 필수(gpt-3.5-turbo 요약, 압축률 ≈0.28).
- 단계 수: 데이터마다 다름(NarrativeQA에서 4층까지).
- 검색: collapsed tree(모든 층 노드를 평탄하게 놓고 2,000토큰까지 ≈ top-20)가 tree traversal보다 좋음(QASPER 20편 기준).
- 결과: QASPER F1 55.7(GPT-4; DPR 53.0, BM25 50.2), QuALITY 82.6%.
- 한계: "may not perfectly align"(가우시안 가정 vs 희소·치우친 텍스트), collapsed tree는 "requires cosine similarity search to be performed on all nodes in the tree". 환각 노드 약 4%(150개 중 6개).

### 1.3 HippoRAG 2 (Gutiérrez et al., arXiv 2502.14802, ICML 2025 [미확인: 게재처]) [원문]
- 노드: 구(phrase) 노드 + 문단(passage) 노드. 간선 세 종류를 **한 그래프**에 둔다:
  - relation edge: OpenIE 삼중항(주어–목적어).
  - synonym edge: 임베딩 유사도가 문턱 이상인 구 쌍, "detecting those with vector similarity above a predefined threshold". 문턱 0.8(Table 13).
  - context edge: 문단 ↔ 그 문단에서 뽑힌 구("contains").
  - 간선 가중치는 명시되지 않음.
- **계층 없음**(평탄 그래프). 검색은 PPR: 구 시드는 필터된 삼중항 점수, 문단 시드는 "reset probabilities proportional to their embedding similarity scores", 문단 가중 계수 0.05, 감쇠 0.5.
- LLM: 필수(Llama-3.3-70B OpenIE, recognition memory 필터).
- 결과: 평균 F1 59.8(NV-Embed-v2 57.0), recall@5 78.2.
- 한계: 오류의 주원인은 삼중항 필터와 그래프 탐색; "the precision of the triple filter has room for further improvement"; 18% 샘플은 필터 후 삼중항 0개.
- 의미 [추론]: **"관계(구조) 간선 + 유사도 간선을 한 그래프에 섞는다"의 대표 선례.** 단, 공동체·계층 형성에는 쓰지 않았다.

### 1.4 LightRAG (Guo et al., arXiv 2410.05779) [원문 일부]
- LLM이 엔티티·관계 추출 → 프로파일링(키-값) → 중복 제거. 이중 수준 검색(질의에서 LLM이 low-level/high-level 키워드 추출, 엔티티/관계와 매칭 후 1-hop 이웃 추가).
- **공동체 탐지·계층 없음**(GraphRAG와 대조). LLM 필수.

### 1.5 NodeRAG (Xu et al., arXiv 2504.11544, 2025) [원문]
- 이종 그래프 7종 노드: Entity, Relationship, Semantic unit, Attribute, High-level element, Overview, Text.
- 계층/공동체: 그래프에 Leiden → 공동체마다 LLM이 High-level element 작성. S·A·H 임베딩에 K-means(K = √개수). H는 "같은 공동체 + 같은 군집"인 S·A와 연결.
- **유사도 간선을 구조 그래프에 합침**: HNSW 기저층 유사도 간선을 그래프에 추가하고, "이미 간선이 있으면 가중치 +1"(합산 방식).
- 검색: 정확 매칭 + HNSW 진입점 → shallow PPR(α=0.5, 2회 반복).
- LLM 필수. 결과: MuSiQue 46.29%(GraphRAG 41.71%), 색인 21분(GraphRAG 66분).
- 한계: 전용 Limitations 절 없음. 단일 LLM·LLM 판정, 표본 부분집합 평가.

### 1.6 HiRAG (Huang et al., arXiv 2503.10150, 2025) [원문]
- 0층 = LLM 추출 KG. 층마다 엔티티 임베딩에 GMM(RAPTOR 방식) → LLM이 군집별 "summary entity" 생성(메타 개념 안내) → 다음 층과 연결. "there is no relation between the summary entities in each layer except the 0-th layer."
- 단계 수: 데이터 주도. **cluster sparsity(CS) 변화율이 ε=5% 미만이면 정지.**
- 그 위에 Leiden(층을 가로지르는 공동체, 엔티티가 여러 공동체에 속할 수 있음) + LLM 보고서.
- 검색: local(엔티티 top-20) / global(공동체 보고서) / bridge(공동체 간 최단 경로 삼중항).
- 결과: Mix에서 NaiveRAG 대비 87.6%, GraphRAG 대비 64.1% 승률. HiIndex 제거 시 57.6%.
- 한계(원문): 층마다 LLM 요약이라 토큰·시간 비용이 큼; 관계 순위가 LLM 생성 가중치에 의존.
- 의미 [추론]: **"단계 수를 정지 기준(변화율 문턱)으로 데이터가 정한다"**의 선례.

### 1.7 ArchRAG (Wang et al., arXiv 2502.09891, 2025) [원문] — 단일 그래프 융합의 가장 가까운 선례
- 그래프: LLM 추출 KG(속성 = 텍스트 설명).
- **구조 + 유사도 결합(핵심)**: "augment the KG by linking entities if their attribute similarities are larger than a threshold". 결합된 쌍의 가중치는 "update the weight of e′ as 1−cos(z_u, z_v)". 증강은 KNN 또는 CODICIL, 군집은 weighted Leiden / weighted spectral / SCAN 아무거나.
- 계층: 반복 — 군집 → LLM이 공동체 요약 → **공동체를 노드로 하는 새 그래프**(멤버끼리 연결돼 있으면 연결) → 다시 군집. 정지: 노드가 너무 적거나 층 상한. 부록: 깊이는 보통 5 이하.
- 색인: C-HNSW(층 내 M-최근접 + 아래층 최근접 링크), 위→아래 검색, 층당 k=5.
- LLM 필수(Llama 3.1-8B 기본). 결과: Multihop-RAG 68.8(Vanilla 58.6), HotpotQA 토큰 1,394M→5.1M.
- 한계: 전용 절 없음; 공동체 요약 때문에 HippoRAG보다 색인 비용 큼.
- 주의 [추론]: 원문 표기 "1−cos"를 가중치로 쓰면 유사할수록 가중치가 작아진다. 거리처럼 읽히므로 정확한 의미는 본문 식을 다시 확인해야 한다 [미확인].
- 의미 [추론]: **"위상(관계) 간선 + kNN 유사도 간선 → 한 그래프 → Leiden → 공동체를 노드로 축약 → 반복"이 바로 우리 (a)안의 뼈대.** 차이: 연속성 없음, LLM 요약 필요, 구조 간선이 문서 구조가 아니라 KG 관계.

### 1.8 KG²RAG (Zhu et al., arXiv 2502.06864, NAACL 2025 [미확인: 게재처]) [원문]
- 오프라인: 청크(문장·문단 구조 기준) → LLM 삼중항 추출, 삼중항마다 출처 청크 연결.
- 온라인: 의미 검색 시드 → 삼중항 부분그래프 BFS m-hop(m=1) 확장 → 질의–청크 유사도 가중 그래프의 연결 성분마다 **최대 신장 트리** → cross-encoder로 트리 점수 → 청크 한도까지 조립.
- **계층 없음.** 결과: HotpotQA distractor 응답 F1 0.663(Hybrid 0.653), 검색 F1 0.436(0.357).
- 의미 [추론]: "유사도 가중 그래프 위 최대 신장 트리로 정리"는 단일 연결 군집과 같은 원리(MST = single-linkage 덴드로그램).

### 1.9 StructRAG (Li et al., arXiv 2410.08815, ICLR 2025 [미확인: 게재처]) [초록 + 미확인]
- 초록: "identify the optimal structure type for the task at hand", "reconstruct original documents into this structured format". 세부(라우터가 표/그래프/알고리즘/카탈로그/청크 중 선택, LLM 구조화기, DPO 학습 라우터)는 [미확인].
- 고정 계층 구축 알고리즘이 아님. 우리 문제와 거리 멂.

### 1.10 TreeRAG (Tao et al., Findings ACL 2025, pp. 356–371) [원문 PDF]
- Tree-Chunking: "an LLM with strong comprehension capabilities, like GPT-4o, is used to hierarchically categorize and add titles to the document while respecting semantic coherence and the original document's structure." 제목 번호(예: 1.2.3)가 트리를 이룬다.
- 청크 임베딩 때 상위 제목들을 접두어로 붙임: P(N_i) = 상위 제목 내용 연결.
- 검색: Bidirectional Traversal Retrieval(LLM이 질의 의도 판정 → 루트→잎 / 잎→루트).
- **군집 없음, LLM이 계층 자체를 만든다.** 데이터: DragonBall.
- 한계(원문): "TreeRAG does not have a particular advantage when it comes to recalling chunks from different documents due to the independence of each constructed tree."

### 1.11 MemTree (Rezazadeh et al., arXiv 2410.14052, ICLR 2025) [원문]
- 온라인 삽입: 루트부터 자식들과 코사인 비교, "If a child node's similarity exceeds a depth-adaptive threshold θ(dv), traversal continues along that path"; 모두 문턱 미만이면 새 잎. 문턱 θ(d)=θ0·e^{λd}(부록: base 0.4, rate 0.5, 깊이/최대깊이로 정규화).
- 조상 노드 내용은 LLM이 합쳐 갱신(삽입당 평균 3.27회 호출).
- 검색: collapsed(전 노드 평탄 코사인 top-k)가 traversal보다 좋음.
- 결과: MultiHop RAG 80.5(RAPTOR 81.0, GraphRAG 78.3), QuALITY 59.8.
- 한계(본문에서 드러남): 삽입 순서 의존, 최근 편향, 누적 비용 RAPTOR의 1.4배.
- 의미 [추론]: 깊이별 유사도 문턱이 단계를 만드는 방식. 순서는 "삽입 순서"로만 들어오고 연속성은 보장하지 않는다.

### 1.12 SiReRAG (Zhang et al., ICLR 2025, arXiv 2412.06206) [원문]
- 유사도 트리: RAPTOR 그대로("follows RAPTOR ... to build a recursive tree based on chunk similarity"), 4층, GMM soft.
- 관련성(relatedness) 트리: LLM으로 엔티티·명제 추출 → 같은 엔티티(정확 일치)를 공유하는 명제를 묶은 "proposition aggregates" → 다시 RAPTOR 군집·요약.
- **두 트리를 따로 만든 뒤** "Flattening all tree nodes, we place them into a unified retrieval pool." 즉 결합은 그래프/목적함수 수준이 아니라 **검색 풀 수준**.
- 결과: 평균 EM/F1 53.93/65.83(RAPTOR 49.40/61.21), 평균 F1 +1.9%. 2Wiki에서는 HippoRAG가 더 강함.
- 한계: 검색 풀이 RAPTOR의 약 3배, 질의당 2.315초(RAPTOR 1.500초), 트리 간 상호작용 추가는 이득 없음.
- 의미 [추론]: "유사도와 관련성을 하나로" 하려 했지만 실제로는 **두 메커니즘을 병렬로 둔 것**. 우리가 피하려는 "섞인 설계"의 예.

### 1.13 GraphReader (Li et al., arXiv 2406.14550, Findings EMNLP 2024 [미확인]) [초록 + 미확인]
- 초록: 긴 텍스트를 그래프로 만들고 에이전트가 "a set of predefined functions to read node content and neighbors"로 탐색, 4k 문맥으로 LV-Eval에서 GPT-4-128k를 능가.
- 노드 = LLM이 뽑은 key element + atomic facts, 같은 청크에서 함께 나온 key element끼리 연결 [미확인].
- 계층 없음, LLM 필수.

### 1.14 KohakuRAG (Yeh et al., arXiv 2603.07612, 2026) [원문]
- 트리: 문서–절–문단–문장 4층, **규칙 파싱**(글꼴 크기 ≥ 중앙값 1.2배 + 번호 패턴 → 절, 세로 간격 < 줄높이 1.5배 → 문단, NLTK+약어 → 문장).
- 부모 임베딩 = 자식 임베딩의 토큰 수 가중 평균("length-weighted aggregation"). **군집 없음, 색인에 LLM 없음**(그림 캡션만 VLM).
- 검색: 문장·문단 노드만 매칭 → 부모·형제로 확장, 조상이 이미 있으면 중복 제거.
- 결과: WattBot 2025 1위(0.861). 한계: 불규칙 레이아웃에서 파서 실패, 참조 불일치가 실패의 23.6%.
- 의미 [추론]: 구조만 쓰는 쪽의 극단(우리 struct 기준선과 같은 계열).

### 1.15 문서 구조 간선을 가진 문단 그래프
- **KGP** (Wang et al., AAAI 2024, arXiv 2308.11730) [초록]: 노드 = 문단 또는 문서 구조(페이지/표), 간선 = "the semantic/lexical similarity between passages or intra-document structural relations". 즉 **구조 간선 + 유사도 간선을 한 그래프에** 넣은 이른 선례. 탐색은 LLM 에이전트. 유사도 종류(TF-IDF/KNN 등) 세부는 [미확인].
- **DocNavRAG** (Xie et al., arXiv 2608.01565, 2026) [원문 PDF]:
  - 문서마다 레이아웃·제목·읽기 순서로 "rooted, ordered hierarchy tree"를 복원(문단 = 잎, 절/장/문서 = 구조 노드).
  - 구조 간선 E_struct = E_hier(부모–자식) ∪ E_local("connecting consecutive regions within the same parent scope").
  - 측면 간선 E_lat = 인용 ∪ 엔티티 공유 ∪ 의미 유사도("Matched-granularity nodes with high semantic similarity") ∪ 공동체 소속.
  - 공동체: "we build topical communities with Leiden community detection", 긴 문서에서는 "major-section profiles" 위에서.
  - 넓은 범위 노드(R_d: 높이 ≥ τ_h 또는 길이 ≥ τ_ℓ)만 LLM 요약. 검색은 LLM 에이전트.
  - 의미 [추론]: 우리가 원하는 간선 종류(부모–자식, 같은 부모 안 인접, 유사도)를 **정확히 다 가진 그래프**다. 그러나 **계층은 파싱으로 정해지고 유사도는 계층을 바꾸지 않는다**(탐색용 지름길일 뿐). 공동체도 상위 노드끼리의 측면 연결용.
- **GraphSeg** (Glavaš et al., *SEM 2016) [검색 요약]: 문장 노드, 임베딩 관련도가 높으면 간선, **인접 문장들의 최대 클리크**로 연속 구간을 만든 뒤 휴리스틱으로 합침. 유사도 그래프 + 순서 제약의 고전 선례(계층 아님, 구조 간선 아님).
- 공간 전사체 쪽 [검색 요약, 2차 자료]: 공간 인접 그래프와 발현 유사도 그래프를 각각 정규화해 **가중 평균으로 합친 행렬을 Leiden 인접행렬로 넣는** 실무 패턴이 있음(Squidpy/Scanpy 튜토리얼). 공간만 쓰면 연속 영역, 발현만 쓰면 위치 무시. 동료 심사 논문으로 확인한 정식 방법은 아님. BANKSY·SpaGCN은 그래프 융합 대신 이웃 특징 결합/GCN [미확인].

### 1.16 Leiden 연결성 보장 (Traag et al., Sci. Rep. 2019, arXiv 1810.08473) [초록]
- "We prove that the Leiden algorithm yields communities that are guaranteed to be connected." 반복 시 "all subsets of all communities are locally optimally assigned."
- [추론] 그래프가 **인접(경로) 간선만** 있으면 "연결됨 = 연속 구간"이므로 Leiden 공동체는 자동으로 연속이다. 유사도 간선을 섞으면 이 등가가 깨진다 → 연속성을 따로 강제해야 한다(아래 (b)).

---

## 2. 비교 요약표

| 시스템 | 노드 | 구조 간선 | 유사도 간선 | 계층 형성 | 단계 수 결정 | 연속성 | LLM |
|---|---|---|---|---|---|---|---|
| GraphRAG | 엔티티 | KG 관계(중복 수 가중) | 없음 | 재귀 Leiden | 크기 상한(max_cluster_size=10) 재귀 | 없음 | 필수 |
| RAPTOR | 100토큰 청크→요약 | 없음 | 암묵(UMAP+GMM) | 재귀 GMM soft | BIC + 군집 불가 시 정지 | 없음 | 필수 |
| HippoRAG 2 | 구+문단 | 관계·포함 | synonym(≥0.8) | 없음(평탄 PPR) | – | – | 필수 |
| LightRAG | 엔티티 | 관계 | 없음 | 없음 | – | – | 필수 |
| NodeRAG | 7종 | 관계 등 | HNSW 간선(+1 가중) | Leiden + K-means | 1단(공동체) | 없음 | 필수 |
| HiRAG | 엔티티+요약엔티티 | 관계 | 암묵(GMM) | 층별 GMM + Leiden | CS 변화율 <5% | 없음 | 필수 |
| ArchRAG | 엔티티→공동체 | 관계 | kNN/문턱 유사도 간선 | Leiden → 축약 → 반복 | 노드 수/층 상한(≤5) | 없음 | 필수 |
| KG²RAG | 청크+삼중항 | 삼중항 | 질의 유사도 가중 | 최대 신장 트리(질의 시) | – | – | 필수 |
| TreeRAG | 청크 | LLM 제목 번호 | 없음 | LLM이 제목 부여 | LLM | 있음(문서 순서) | 필수 |
| MemTree | 기억 노드 | 없음 | 깊이별 문턱 코사인 | 온라인 삽입 | 깊이 문턱 | 없음 | 필수 |
| SiReRAG | 청크·명제 묶음 | 엔티티 공유 | GMM | RAPTOR ×2, 풀에서 결합 | 4층 고정 | 없음 | 필수 |
| KohakuRAG | 문서/절/문단/문장 | 파싱 트리 | 없음 | 규칙 파싱 | 4층 고정 | 있음 | 없음(색인) |
| DocNavRAG | 문단+구조 노드 | 부모–자식 + 같은 부모 인접 | 의미 유사도·엔티티·인용 | 파싱(유사도는 지름길) | 파싱 | 있음 | 상위 요약·에이전트 |
| KGP | 문단+페이지/표 | 문서 내 구조 | 의미/어휘 유사도 | 없음 | – | – | 탐색 에이전트 |

**관찰 [추론]**
1. 구조 간선과 유사도 간선을 **한 그래프에 넣는 것**은 선례가 많다(KGP, HippoRAG 2, NodeRAG, ArchRAG, DocNavRAG).
2. 그 융합 그래프에서 **계층 자체를 하나의 알고리즘으로 만드는 것**은 ArchRAG(반복 Leiden)뿐이다. 그런데 ArchRAG의 구조 간선은 문서 구조가 아니라 KG 관계이고, 연속성이 없으며, LLM 요약이 필요하다.
3. 문서 구조 간선(부모–자식, 같은 절 인접)을 가진 시스템(DocNavRAG, KohakuRAG, TreeRAG)은 **계층을 파싱/LLM으로 고정**하고, 유사도는 계층 형성에 관여하지 않는다.
4. **"문서 구조 간선 + 유사도 간선 → 연속성 제약 하나의 계층 목적함수 → 전 단계 노드"는 RAG 쪽에서 선례를 찾지 못했다.** 가장 가까운 것은 Hi-C TAD(접촉 그래프에 거리 감쇠가 강해 공동체가 거의 연속; deDoc·3DNetMod, 기존 노트 참고)와 공간 전사체의 "공간+발현 그래프 융합 후 Leiden" 실무 패턴이다.
5. 모든 LLM 기반 계층(GraphRAG·RAPTOR·HiRAG·ArchRAG·MemTree)의 비용 한계가 원문에 적혀 있다 → LLM 없는 단일 메커니즘이라는 동기는 정당하다.

---

## 3. 단일 메커니즘 제안 3가지 [추론]

공통 표기: 문단 i=1..n(문서 순서), e_i = 문단 임베딩, h(i) = i가 속한 제목 경로(깊이 0..L),
lca(i,j) = 두 문단의 가장 깊은 공통 제목 깊이. θ = 노드 토큰 상한(현재 400).

### (a) 다중 관계 그래프 하나 + 연속 제약 계층 구조 엔트로피(전 단계)
- 그래프 W = W_sim + W_adj + W_sec
  - W_sim(i,j) = 문단 kNN 코사인(지금 잎 그래프 그대로).
  - W_adj(i,i+1) = 인접 간선. 사이에 깊이 ℓ 제목 경계가 있으면 가중을 줄인다(예: w_adj·ρ^{L−ℓ+1}, 얕은 제목일수록 더 많이 끊음).
  - W_sec(i,j) = 같은 절 간선, 공통 제목이 깊을수록 크게(예: β·lca(i,j)/L). n²개를 다 넣지 않고 같은 절 안 kNN에만 더하면 희소성 유지.
- 알고리즘: **지금 잎에 쓰는 순서 제약 구조 엔트로피 최소화를 모든 높이로 확장**. 인코딩 트리 T의 모든 노드가 연속 구간이라는 제약 아래 H^T(G)를 최소화. 실용 구현: (1) 2차원(잎 분할) DP/탐욕 → (2) 잎을 슈퍼노드로 축약해 같은 그래프의 축약 그래프 위에서 다시 연속 2차원 최소화 → 반복(ArchRAG의 "공동체를 노드로 축약 후 반복"과 같은 구조). 또는 deDoc(k)′ 연속 버전 / HCSE의 stretch–compress를 인접 형제만 허용하게 바꿈.
- 단계 수: HCSE식 "엔트로피 감소가 멈추는 높이" 또는 HiRAG식 변화율 문턱(5%). θ는 하드 제약(넘는 노드는 계속 분할).
- 선례: 융합 그래프 = KGP/HippoRAG 2/NodeRAG/ArchRAG/DocNavRAG, 축약 반복 = ArchRAG·GraphRAG, 구조 엔트로피 계층 = deDoc/HCSE(Hi-C).
- 새로운 점: 문서 구조 간선(제목 깊이 의존 가중)을 유사도 그래프에 넣고, **연속성 제약 하나의 구조 엔트로피 목적으로 잎과 부모를 모두** 만든다. 우리 잎 알고리즘을 그대로 쓰므로 "두 메커니즘" 문제가 가장 깔끔하게 사라진다.
- 위험: 가중치 3개(w_adj, ρ, β)를 고르는 규칙이 필요. 정직한 비교를 위해 데이터셋별 튜닝 대신 하나의 규칙(예: 구조 간선 가중을 W_sim 간선 가중의 분위수에 맞춤)으로 고정하는 편이 낫다. 제목 없는 문서(자막 등)에서는 W_sec=0이 되어 자연스럽게 순수 유사도+순서로 퇴화한다(장점).

### (b) 연속 제약 계층 Leiden(또는 1차원 모듈러리티 정확 DP)
- 같은 융합 그래프 W 위에서 Leiden을 돌리되 **노드 이동 후보를 순서상 왼쪽/오른쪽 이웃의 공동체로만 제한**하고, refinement도 인접 병합만 허용. 축약하면 슈퍼노드도 순서를 유지하므로 각 패스가 한 단계가 된다(Louvain/Leiden "패스 = 단계").
- 단계 수: GraphRAG처럼 "토큰 > θ인 공동체만 재귀 분할"(max_cluster_size=10 대신 θ), 또는 해상도 γ를 훑어 평탄 구간(3DNetMod식)마다 한 단계.
- 더 원칙적인 대안: 1차원 연속 분할에서는 모듈러리티/CPM이 구간 합으로 분해되므로 **구간 DP로 정확히** 풀 수 있다(xdomain_clustering_stats.md 1.5의 추론과 같음). 그러면 Leiden 휴리스틱도 필요 없다.
- 선례: 계층 Leiden = GraphRAG(재귀)·ArchRAG(반복), 모듈러리티 TAD = 3DNetMod·MrTADFinder(Hi-C), 연결성 보장 = Leiden(Traag 2019; 경로 그래프만이면 연속 자동).
- 새로운 점: 이동 집합 제한으로 연속성을 강제한 Leiden을 문서에, 토큰 예산 재귀와 함께 쓰는 것. 구현은 쉬우나 모듈러리티의 해상도 한계(작은 절이 합쳐짐)와 γ 선택 문제를 안는다. 우리가 이미 구조 엔트로피로 잎을 만들기 때문에 목적함수를 바꾸면 "한 메커니즘"이 아니라 "다른 한 메커니즘"이 된다는 점도 고려.

### (c) 구조를 커널에 넣은 연속 제약 Ward 하나(ClustGeo/adjclust 계열)
- 유사도 커널 K = (1−λ)·K_cos + λ·K_tree. K_tree(i,j) = lca(i,j)/L(제목 트리의 공통 조상 깊이). 이 트리 커널은 "루트→문단 경로의 제목 지시 벡터의 내적"이므로 **양의 준정부호**(Ward 커널 트릭 조건 충족). K_cos도 PSD라 볼록 결합도 PSD.
- 알고리즘: adjclust식 **인접 군집끼리만 병합하는 Ward HAC 하나**를 문단 전체에 돌린다 → 이분 덴드로그램 → 단계는 θ 상한 + 병합 높이 간격(또는 slope heuristic)으로 압축. 잎도 같은 덴드로그램의 "θ 이하 최대 노드"로 자른다.
- 선례: 연속 Ward = CONISS/adjclust(Hi-C), 특징 거리 + 공간 거리 혼합 Ward = ClustGeo(Chavent et al. 2018) [미확인: 원문 미열람], 지금 우리 "절 안 Ward". 
- 새로운 점: 제목 계층을 PSD 트리 커널로 만들어 **λ 하나로 구조↔유사도의 비중을 조절**하고 잎·부모를 한 덴드로그램에서 얻는 것. 현재 코드에서 변경이 가장 작다(struct 뼈대 + 절 안 Ward → λ>0인 단일 Ward). λ=1이면 순수 구조(struct 기준선과 거의 같음), λ=0이면 순수 유사도 연속 Ward → **λ가 곧 어블레이션 축**이 되어 정직한 비교에 유리.
- 위험: Ward는 탐욕이라 최적성 보장 없음, 높이 역전 가능(기존 노트). 잎을 지금의 구조 엔트로피 대신 Ward로 바꾸면 잎 품질이 달라질 수 있어 따로 측정 필요.

### 정리 [추론]
- "한 그래프 + 한 목적"의 순수성: (a) > (b) ≈ (c). (a)는 현재 잎 알고리즘을 확장하므로 서술이 가장 일관적.
- 구현 비용·어블레이션 명확성: (c) > (b) > (a). (c)의 λ는 구조/유사도 기여를 한 축으로 보여 준다.
- 선례가 있는 부분: 융합 그래프(다수), 축약 반복 계층(ArchRAG/GraphRAG), 연속 계층 군집(Hi-C). 선례를 찾지 못한 부분: 문서 제목 깊이 의존 구조 간선 + 연속성 제약 단일 계층 목적 + LLM 없음 + 토큰 예산 올라가기의 결합.

---

## 4. 미확인 목록
- GraphRAG `hierarchical_leiden`의 재귀 규칙(graspologic 코드 본문 미열람).
- ArchRAG 가중치 "1−cos" 표기의 정확한 의미(거리인지 유사도인지).
- StructRAG·GraphReader 세부 구성(초록만 확인), 각 논문의 정식 게재처 일부.
- KGP 유사도 간선 종류(TF-IDF/KNN/MDR 등) — 본문 미열람.
- ClustGeo(Chavent et al. 2018) 원문, 공간 전사체 그래프 융합 방법의 동료 심사 출처.
- HippoRAG 2 간선 가중치(논문에 명시 없음, 코드 미확인).

## 출처
- GraphRAG: https://arxiv.org/html/2404.16130 ; defaults: https://raw.githubusercontent.com/microsoft/graphrag/main/packages/graphrag/graphrag/config/defaults.py
- RAPTOR: https://arxiv.org/html/2401.18059
- HippoRAG 2: https://arxiv.org/html/2502.14802
- LightRAG: https://arxiv.org/html/2410.05779
- NodeRAG: https://arxiv.org/html/2504.11544
- HiRAG: https://arxiv.org/html/2503.10150
- ArchRAG: https://arxiv.org/html/2502.09891
- KG²RAG: https://arxiv.org/html/2502.06864
- StructRAG: https://arxiv.org/abs/2410.08815
- TreeRAG: https://aclanthology.org/2025.findings-acl.20
- MemTree: https://arxiv.org/html/2410.14052v3
- SiReRAG: https://arxiv.org/html/2412.06206
- GraphReader: https://arxiv.org/abs/2406.14550
- KohakuRAG: https://arxiv.org/html/2603.07612
- KGP: https://arxiv.org/abs/2308.11730
- DocNavRAG: https://arxiv.org/pdf/2608.01565
- GraphSeg: https://aclanthology.org/S16-2016/
- Leiden: https://arxiv.org/abs/1810.08473
- 공간 전사체 그래프 융합(2차): https://bioconductor.org/books/release/OSTA/pages/ind-clustering.html
