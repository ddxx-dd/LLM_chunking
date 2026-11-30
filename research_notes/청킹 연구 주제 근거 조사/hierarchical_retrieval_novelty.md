# 계층·트리 검색과 적응 단위 방법: 한계·향후 과제와 우리 설계와의 겹침 (2026-11-18 조사)

조사 방법: arXiv HTML 전문(10편)을 받아 텍스트로 바꾼 뒤 방법·실험·한계 절을 직접 읽음. TreeRAG는 ACL Anthology PDF 전문, Yaari 1997·Embed-KCPD·adjclust(1902.01596)는 `papers/` 안 로컬 PDF 전문을 읽음. HiSem-RAG(MDPI는 자동 접근 차단), AdaGReS, ACC-RAG는 검색 요약만 봤으므로 **미검증**으로 표시함. 인용문은 원문 그대로(영어)이고 절 이름을 함께 적음.

우리 설계(비교 기준): LLM도 학습도 쓰지 않는 청커. (1) 파서 제목을 사전 정보로 쓰고, 소제목이 없는 큰 절 안에서만 Ward(임베딩 SSE) 분할(DP)을 함. (2) 절 안의 Ward 병합과 그 위의 제목 단계를 하나의 계층으로 묶음. (3) 질문 시점에 검색된 잎에서 부모로 올라가는 조건은 세 가지를 모두 만족할 때임: 부모 코사인 ≥ 잎 코사인 − δ, 부모 코사인 ≥ 바깥에서 다음으로 좋은 잎의 코사인 + ε(기회비용 검사), 토큰 예산 안. 예산만 막을 때는 "넘침(overflow)" 창을 둠.

---

## 질문 1. 각 논문은 계층을 어떻게 만들고, 질문 시점 단위를 어떻게 고르며, 무엇으로 평가하고, 비용·한계·향후 과제는 무엇인가

### Takeaway
계층을 만드는 방식은 크게 넷으로 나뉜다. (a) LLM 요약·LLM 구조화: RAPTOR, TreeRAG, TreeFuse, HiChunk(미세조정 LLM), DISRetrieval(내부 노드 LLM 요약), DocNavRAG(상위 노드만 LLM 요약). (b) 학습된 모델: SproutRAG(어텐션), HiChunk, DISRetrieval(RST 파서), HTS-2507(지도학습 분할기). (c) 문서 제목·규칙: KohakuRAG, DocNavRAG. (d) 임베딩 군집: RAPTOR(GMM), HTS(클리크). **제목을 사전 정보로 쓰고, 소제목 없는 큰 절 안에서만 임베딩 SSE 분할을 해서 하나의 트리로 쌓는 방식은 찾지 못했다.** 토큰 예산을 명시적으로 쓰는 곳은 RAPTOR(collapsed tree 2,000토큰), HiChunk Auto-Merge(예산 T가 병합 조건에 들어감), SpectRAG(평평한 청크에 대한 예산 knapsack 근사) 정도다.

### Cited Findings

**RAPTOR (ICLR 2024, 2401.18059)**
- 계층 구축 (§3 Overview): 100토큰 잎을 SBERT로 임베딩한 뒤 군집, 요약, 재임베딩을 반복한다. 원문: "the cycle of embedding, clustering, and summarization continues until further clustering becomes infeasible". 군집은 GMM, 요약은 gpt-3.5-turbo ("Model-Based Summarization") — [RAPTOR](https://arxiv.org/html/2401.18059)
- 질문 시점 (§3 Querying, collapsed tree): "Keep adding nodes to the result set until you reach a predefined maximum number of tokens". 본 실험 설정은 "collapsed tree with 2000 maximum tokens, which approximately equates to retrieving the top-20 nodes"이고, 이유는 "it retrieves information that is at the correct level of granularity for a given question" — [RAPTOR](https://arxiv.org/html/2401.18059)
- 비용 (Appendix A): 토큰 사용량과 구축 시간이 문서 길이에 선형으로 늘어난다고 보고. 요약의 약 4%에서 "minor hallucinations"가 나왔다 ("Model-Based Summarization") — [RAPTOR](https://arxiv.org/html/2401.18059)
- 평가: NarrativeQA, QASPER, QuALITY. 스스로 밝힌 단점은 collapsed tree가 "requires cosine similarity search to be performed on all nodes in the tree"라는 점. **본문에 별도 Limitations 절은 없다**(grep 확인) — [RAPTOR](https://arxiv.org/html/2401.18059)

**HIRO (2406.09979)** — RAPTOR 트리 위에서 질문 시점 단위를 고르는 방법
- 계층: RAPTOR 트리를 그대로 쓴다 (§4.2 "RAPTOR with SBERT ... GPT-3.5 Turbo") — [HIRO](https://arxiv.org/html/2406.09979)
- 질문 시점 (§3.2 Branch Pruning): 자식과 부모의 유사도 차이 Δ로 내려갈지 정한다. 원문: "The child nodes' similarity scores are compared to their respective parent nodes' scores ... If a child node does not meet this criterion, the parent node is retained for context." 위에서 아래로 DFS를 하며, Selection Threshold S로 시작 노드를 거른다(§3.1). **토큰 예산은 쓰지 않고**, 대신 정규화 점수를 "adjusted by the logarithm of the context length" (§4.2)로 보고한다 — [HIRO](https://arxiv.org/html/2406.09979)
- 하이퍼파라미터는 데이터셋마다 맞춘다: "we fine-tune the values of the two hyperparameters ... Bayesian Optimization" (§4.3) — [HIRO](https://arxiv.org/html/2406.09979)
- 평가: NarrativeQA, QuALITY. 결론에서 "on the QuALITY dataset shows slightly lower accuracy" (§5)를 인정. 별도 Limitations 절은 없다 — [HIRO](https://arxiv.org/html/2406.09979)

**TreeRAG (Findings of ACL 2025, pp. 356–371)**
- 계층 (Tree-Chunking): "an LLM with strong comprehension capabilities, like GPT-4o, is used to hierarchically categorize and add titles to the document while respecting semantic coherence and the original document's structure" — [TreeRAG PDF](https://aclanthology.org/2025.findings-acl.20.pdf)
- 질문 시점 (Bidirectional Traversal Retrieval): LLM이 먼저 질문 의도를 판정한다("Summarization" 같은 나열형인지). 그 뒤 "From Leaf to Roots" / "From Root to Leaves"로 형제·자식 잎을 모으고 재순위화한다. 예산 기준은 없고 Top-3/5/10으로 평가 — [TreeRAG PDF](https://aclanthology.org/2025.findings-acl.20.pdf)
- 평가: Dragonball(Finance/Law/Medical). Limitations: "TreeRAG does not have a particular advantage when it comes to recalling chunks from different documents due to the independence of each constructed tree." 향후 과제: "knowledge aggregation" and "generation enhancement" — [TreeRAG PDF](https://aclanthology.org/2025.findings-acl.20.pdf)

**DISRetrieval (2506.06313)**
- 계층 (§3.1–3.2): 문장 단위 RST 담화 파싱으로 트리를 만든다. 파서는 학습시킨다("We train our language-universal discourse parser on RST-DT", Implementation details). 내부 노드에는 "bottom-up LLM enhancement strategy"로 텍스트를 생성한다 — [DISRetrieval](https://arxiv.org/html/2506.06313)
- 질문 시점 (§3.3 Dual-Selection): "For leaf nodes with high relevance, we select them directly. For internal nodes, we perform controlled subtree expansion by selecting the top-k most relevant unused leaves from their subtrees." 즉 내부 노드가 뽑히면 부모 전체가 아니라 그 서브트리 안의 상위 잎만 가져온다. 총량은 "evidence limit"로 제한하며, "We fix the retrieved context length across methods for fair comparison" (§4.1) — [DISRetrieval](https://arxiv.org/html/2506.06313)
- 평가: QASPER, QuALITY, NarrativeQA, MultiFieldQA-zh — [DISRetrieval](https://arxiv.org/html/2506.06313)
- Limitations: "our discourse parser's performance inherently bounds the overall system effectiveness". 요약 임계값이 "relatively simple"하다는 점, 평가 지표가 "may not fully capture ... structural coherence preservation"한다는 점도 적음. 향후 과제: "domain-adaptive parsers, and investigating multi-granularity discourse analysis" — [DISRetrieval](https://arxiv.org/html/2506.06313)

**TreeFuse (2610.34146, "Training-Free Semantic Trees for Adaptive Context Construction")**
- 계층 (§3.2): "A pretrained language model receives the full document and jointly proposes semantic boundaries and parent–child relations in one main generation." 각 노드는 자기 몫의 원문 구간만 갖는다 ("Each node owns a local source span rather than the concatenation of its descendants") — [TreeFuse](https://arxiv.org/html/2610.34146)
- 질문 시점 (§3.3–3.4): LLM이 모든 노드에 관련도 점수를 매기고(semantic cutoff), BM25로 하위 단위를 찾아 해당 노드에 귀속시킨다(P90 cutoff). 두 집합의 합집합에 조상을 채워 넣고 가지친다. **고정 토큰 예산은 없고**, 베이스라인 쪽 예산을 "approximately matched character budget"으로 맞춘다(§4.3) — [TreeFuse](https://arxiv.org/html/2610.34146)
- 평가: LongBench(Qasper, HotpotQA, 2WikiMultihopQA), LaRA-32K — [TreeFuse](https://arxiv.org/html/2610.34146)
- "Training-free"이지만 LLM은 쓴다 (트리 구축 + 노드 점수). Limitation: "selection still depends on generated structure and descriptions". 향후 과제: 멀티모달, "incremental tree updates as documents evolve" — [TreeFuse](https://arxiv.org/html/2610.34146)

**SproutRAG (2606.18381)**
- 계층 (§3.1): 문장 잎에서 시작해 상향 이진 병합. "we merge the pair of active nodes with the highest mutual attention score", 갱신은 "single-linkage update". 어텐션 가중치는 학습한다 (§3.3 Joint Training). 우리 Ward 병합 트리와 *형태*(상향 응집 병합 트리)가 가장 비슷하지만, 병합 기준이 학습된 어텐션이고 인접 제약이 없다 — [SproutRAG](https://arxiv.org/html/2606.18381)
- 질문 시점 (§3.2): 루트에서 시작하는 hierarchical beam search로 여러 단계의 후보를 모은 뒤 "similarity reranking selects the top-k" — [SproutRAG](https://arxiv.org/html/2606.18381)
- 평가: SCI-DOCS, LegalBench-RAG, Dragonball, MS MARCO, HotpotQA, WebQuestions (Appendix A.1) — [SproutRAG](https://arxiv.org/html/2606.18381)
- Limitations: "the hierarchy is currently built as a binary tree, which may be restrictive", "requires an upfront training stage", "tree construction is offline and fixed during retrieval". 향후 과제: "richer node composition functions beyond mean pooling ... query-dependent traversal policies" — [SproutRAG](https://arxiv.org/html/2606.18381)

**HiChunk + Auto-Merge (2509.11552)**
- 계층 (§4): 미세조정 LLM이 청킹 지점과 단계를 생성한다 ("Through prompt, HiChunk converts these two subtasks into text generation task"). 학습 데이터는 Gov-report, Qasper, Wiki-727. 그 위에 고정 크기 분할을 덧붙인다 — [HiChunk](https://arxiv.org/html/2509.11552)
- 질문 시점 (§4 Auto-Merge): 순위 순으로 훑으면서, 다음 세 조건을 모두 만족하면 부모로 병합한다. Cond1 "intersection between the children of p and node_ret contains at least two elements". Cond2 회수된 자식 길이 ≥ θ* = len(p)/3 × (1 + tk_cur/T). Cond3 "The remaining token budget is greater than the length of the chunk corresponding to p" — [HiChunk](https://arxiv.org/html/2509.11552)
- 평가: HiCBench, LongBench, Qasper, GutenQA, OHRBench. 예산 2k–4k를 비교(§5.6)했고 "it is necessary to compare different chunking methods under the same retrieval token budget"라고 씀. 최대 단계 L1에서는 Auto-Merge가 오히려 성능을 떨어뜨린다고 보고 ("due to the overly coarse-grained semantics", §5.7) — [HiChunk](https://arxiv.org/html/2509.11552)
- 별도 Limitations 절은 없음 (목차 확인) — [HiChunk](https://arxiv.org/html/2509.11552)

**SpectRAG (2610.36991)** — 계층은 아니지만 예산 기반 집합 선택
- §3.8: "constructs the final context set under a fixed token budget rather than selecting a fixed number of chunks". 그리디 효용 U(c|C) = 관련도 + 근접 + ClusterGain + DocGain − λ·Red에 길이 정규화 "U(c_i|C_q)/ℓ(c_i)^ρ"를 씀. 실제로는 "approximately 10–15 chunks under a context budget of about 12k tokens" — [SpectRAG](https://arxiv.org/html/2610.36991)
- Limitations (§7): "retrieval gains do not always lead to proportional improvements in generated answers", "Signal-weight sensitivity", "Chunking sensitivity ... chunking should be treated as an experimental variable", 스펙트럼 계산 비용 — [SpectRAG](https://arxiv.org/html/2610.36991)

**KohakuRAG (2603.07612)**
- 계층 (§4.1): 규칙 기반 4단계 트리(문서/절/문단/문장)와 상향 임베딩 전파. 부록 Document Parsing: "apply heuristics based on font size, spacing, and formatting to identify section boundaries" — [KohakuRAG](https://arxiv.org/html/2603.07612)
- 질문 시점 (§4.2 Hierarchical Context Expansion): "For each matched node v, we include its parent node ... and sibling sentences". 확장은 **무조건** 일어나고 판정 기준이 없다. 섹션 노드는 "too coarse"라서 검색에서 뺀다 — [KohakuRAG](https://arxiv.org/html/2603.07612)
- Limitations: "rule-based document parsing relies on heuristics for section detection and may fail on irregular layouts". 향후 과제: "learned document parsing ... confidence-based adaptive retrieval that predicts when additional context is needed". 평가는 WattBot 2025 — [KohakuRAG](https://arxiv.org/html/2603.07612)

**Enhancing RAG with Hierarchical Text Segmentation Chunking (2507.09935, 이하 HTS)**
- 계층 (§3.2): 지도학습 분할기(Koshorek BiLSTM, Wiki727k)로 세그먼트를 만들고, 클리크 그래프 군집으로 묶는다 ("τ = μ + k·σ", 인접 세그먼트 병합). 원문: "due to the limitations of current text segmentation models ... we propose a bottom-up approach" — [HTS](https://arxiv.org/html/2507.09935)
- 질문 시점 (§3.1): "cos(q,C_i)=max(cos(q,E_s1),…,cos(q,E_c))"로 점수를 매겨 top-k를 고르고, 청크 수를 조절해 약 4,096토큰으로 맞춘다(§4.2). 단계 사이의 적응 선택은 없다 — [HTS](https://arxiv.org/html/2507.09935)
- 별도 Limitations 절은 없음 — [HTS](https://arxiv.org/html/2507.09935)

**DocNavRAG (2608.01565)**
- 계층 (§4.2.1): "recover a rooted, ordered hierarchy tree ... using its layout, headings, and reading order". 상위 routing scope 노드에만 "LLM-generated summary"를 붙인다 (§4.2.2) — [DocNavRAG](https://arxiv.org/html/2608.01565)
- 질문 시점 (§4.3): LLM 에이전트가 그래프 행동을 여러 라운드 반복한다 — [DocNavRAG](https://arxiv.org/html/2608.01565)
- Limitations: "focuses on source-document collections with recoverable organization", "Agentic graph retrieval also adds query-time computation". 향후 과제: "caching, adaptive budgets, and smaller controller models" — [DocNavRAG](https://arxiv.org/html/2608.01565)

**HiSem-RAG (MDPI Applied Sciences 16(2):903, 2026) — 미검증(요약만)**
- 검색 요약에 따르면 문서 절·문단에서 다단계 색인을 만들고, 제목·요약으로 양방향 의미 보강을 하며, "distribution-aware adaptive threshold"로 검색 범위를 정한다. EleQA 82.00% 보고. MDPI 페이지는 자동 접근이 막혀(406바이트 응답) 전문을 확인하지 못했다 — [MDPI](https://www.mdpi.com/2076-3417/16/2/903), [Synapse 요약](https://www.synapsesocial.com/papers/696b2655d2a12237a9349999)

**LlamaIndex AutoMergingRetriever (업계 기준선)**
- 소스 코드: 부모의 자식 중 회수된 비율이 임계값을 넘으면 병합한다. `ratio = len(parent_cur_children) / parent_num_children`, `if ratio > self._simple_ratio_thresh:`, 기본값 `simple_ratio_thresh: float = 0.5`. 유사도 비교도 예산도 없다 — [llama_index auto_merging_retriever.py](https://raw.githubusercontent.com/run-llama/llama_index/main/llama-index-core/llama_index/core/retrievers/auto_merging_retriever.py)

### Inferences
- LLM 비용·요약 환각(RAPTOR 4%), 학습 비용(SproutRAG, HiChunk, DISRetrieval 파서), 파서·생성 구조에 대한 의존(DISRetrieval, TreeFuse, KohakuRAG, DocNavRAG)이 반복되는 한계다. 우리 설계는 LLM과 학습이 없으므로 앞의 두 가지는 피한다. 반면 "깨끗한 구조 의존"(KohakuRAG·DocNavRAG의 한계)은 우리도 일부 공유한다. 우리는 제목이 없는 큰 절에서 Ward로 보완하는데, 이것이 KohakuRAG의 "may fail on irregular layouts"에 대한 직접적인 응답으로 내세울 수 있다.
- 토큰 예산을 병합 판정에 직접 넣는 방법은 HiChunk Auto-Merge뿐이고, 판정 기준은 길이 비율이지 유사도가 아니다.

### Gaps
- HIRO의 정량 결과 수치는 추출하지 않았다(표가 이미지·수식으로 되어 있음).
- HiSem-RAG 전문은 확인하지 못했다(MDPI 차단). "adaptive threshold"가 부모/자식 선택 규칙인지 알 수 없다.
- RAPTOR·HiChunk·HTS에는 Limitations 절이 없어서, 이 논문들의 한계는 본문 서술에서 추론한 것이다.

---

## 질문 2. 우리 세 구성요소 각각에 가장 가까운 논문은 무엇이고, 정확히 무엇이 다른가 (사용자 추가 요청: 알고리즘(Ward 분할·트리 구축) 중심)

### Takeaway
**(1) Ward 분할**: 목적함수 자체는 새롭지 않다. Embed-KCPD(2026)는 정규화 임베딩에 선형 커널을 쓴 KCPD이고, 이 비용은 정확히 "구간 내 SSE(= Ward 목적)"를 DP/PELT로 최소화한 것이다. 인접 제약 Ward HAC는 유전체 분야(adjclust)에서 정식화되어 있고, 텍스트 HAC 분할은 Yaari(1997)가 있다. 우리 쪽 차이는 목적함수가 아니라 **제목을 사전 정보로 써서 분할할 영역을 "소제목 없는 큰 절"로 한정하고, 그 결과를 제목 단계 아래에 쌓는 결합 방식**에 있다. **(2) 통합 계층**: KohakuRAG·DocNavRAG는 제목/규칙 트리만 쓰고, RAPTOR·SproutRAG·HTS는 임베딩/학습 트리만 쓴다. 제목 단계와 임베딩 병합 트리를 하나로 붙인 학술 논문은 찾지 못했다(비학술 GitHub 예는 있음: 제목 분할 후 절 안에서 의미 청킹을 하지만 트리 병합은 없음). **(3) 올라가기**: HIRO가 "부모 대 자식 유사도 차이"를 쓰는 가장 가까운 선행이고(방향은 반대: 위에서 아래), HiChunk Auto-Merge가 "예산 안에서 부모로 병합"하는 가장 가까운 선행이다(기준은 길이 비율).

### Cited Findings

**구성요소 (1) — Ward / SSE 기반 분할의 선행 연구**
- Embed-KCPD (2601.18788, 로컬 PDF 전문): "We use cosine similarity implemented as a dot product on unit-normalized embeddings (i.e., a linear kernel on normalized features)". 이 경우 within-segment scatter cost가 "the linear kernel yields the closed form C(s,e) = L⁻¹… ‖Σ y_t‖²"가 된다(부록). 즉 구간 SSE를 페널티와 함께 PELT/DP로 최소화하는 것이다("PELT achieves linear expected time"). 평평한 분할이고 계층·제목 사전 정보는 없다. 단일 전역 페널티를 쓴다("single global penalty") — [Embed-KCPD](https://arxiv.org/abs/2601.18788)
- Arlot et al. (1202.3878, 로컬): 커널 다중 변화점 + 모델 선택. KCPD의 이론적 원형이다 (로컬 PDF 첫머리 "A Kernel Multiple Change-point Algorithm via Model Selection"만 확인, 세부 인용은 하지 않음) — [arXiv 1202.3878](https://arxiv.org/abs/1202.3878)
- Ambroise et al. (1902.01596, adjclust, 로컬 전문): "Ward's linkage between two clusters C and C′ is the increase in the error sum of squares ... We focus on a modification of HAC where only adjacent clusters are allowed to be merged." Ward HAC를 "a greedy algorithm for least square minimization"으로 본다. 적용 분야는 Hi-C·GWAS 유전체이고 텍스트가 아니다 — [adjclust](https://arxiv.org/abs/1902.01596)
- Yaari 1997 (cmp-lg/9709015, 로컬 전문): "Segmentation of Expository Texts by Hierarchical Agglomerative Clustering". 근접도는 어휘 코사인이다. 향후 과제로 "A more radical approach is using concept vectors" 그리고 "Another research direction is table-of-content production. The clustering produced by the HAC algorithm provides the necessary structure information." 즉 HAC 트리를 목차 구조로 쓰는 아이디어 자체는 1997년에 나와 있다 — [Yaari 1997](https://arxiv.org/abs/cmp-lg/9709015)
- Superlinked 의미 청킹 가이드: 문장 임베딩 계층 군집 예시에 linkage를 'ward'로 바꿀 수 있다는 주석만 있고 인접 제약은 없다 (검색 요약 기준, 미검증) — [Superlinked](https://superlinked.com/vectorhub/articles/semantic-chunking)
- Max–Min semantic chunking (Springer 2025): 연속 문장을 유사도로 묶는 "dynamic clustering" (검색 요약 기준, 미검증) — [Springer](https://link.springer.com/article/10.1007/s10791-025-09638-7)

**구성요소 (2) — 제목 + 임베딩 군집을 하나의 계층으로**
- KohakuRAG: 규칙 기반 제목/문단/문장 트리. 임베딩 군집 단계는 없다 (§4.1) — [KohakuRAG](https://arxiv.org/html/2603.07612)
- DocNavRAG: "layout, headings, and reading order"로 만든 트리 + 가로 방향 의미 엣지(lateral edges, 그래프). 트리 자체에 임베딩 병합 단계를 넣지는 않는다 (§4.2.1, §4.2.3) — [DocNavRAG](https://arxiv.org/html/2608.01565)
- HTS (2507.09935): 학습 분할기 세그먼트 → 클리크 군집, 2단계뿐이고 제목은 쓰지 않는다. 다음 문장 참고: "a hierarchical structure would naturally suit a top-down segmentation approach ... due to the limitations of current text segmentation models ... we propose a bottom-up approach" (§3.2) — [HTS](https://arxiv.org/html/2507.09935)
- TreeRAG·TreeFuse: LLM이 제목·계층을 생성한다. "respecting ... the original document's structure"라고 하지만 실제 파서 제목을 사전 정보로 쓰는 알고리즘은 아니다 — [TreeRAG](https://aclanthology.org/2025.findings-acl.20.pdf), [TreeFuse](https://arxiv.org/html/2610.34146)
- RAPTOR: 군집이 순서를 무시한다("allows nodes to be grouped based on semantic similarity not just order in the text"). 제목 정보도 쓰지 않는다 — [RAPTOR](https://arxiv.org/html/2401.18059)
- 비학술 예: "The document is first split into sections using heading-based pattern matching, and each parent section is further divided into smaller chunks using semantic chunking with embeddings" (부모-자식 2단계, 병합 트리 없음; 검색 요약 기준) — [GitHub hierarchical-rag-chunking](https://github.com/Sowmya9826/hierarchical-rag-chunking)
- 특허 US 12517941: 제목 단계 경로를 따라 chunkset을 만든다(검색 요약 기준, 미검증) — [USPTO](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/12517941)

**구성요소 (3) — 질문 시점 올라가기**
- HIRO §3.2: 자식 유사도 − 부모 유사도 > Δ일 때만 내려가고, 아니면 "the parent node is retained". 우리 조건 "부모 ≥ 잎 − δ"는 이것을 아래에서 위로 뒤집은 것과 사실상 같은 형태다. 차이: HIRO에는 예산이 없고, 바깥 후보와 비교하지 않으며, 트리가 RAPTOR(LLM 요약)이다 — [HIRO](https://arxiv.org/html/2406.09979)
- HiChunk Auto-Merge: 예산 조건(Cond3) + 회수된 형제 ≥ 2개(Cond1) + 길이 비율 θ*(Cond2). 유사도는 쓰지 않는다 — [HiChunk](https://arxiv.org/html/2509.11552)
- LlamaIndex: 회수된 자식 비율 > 0.5. 유사도도 예산도 쓰지 않는다 — [llama_index](https://raw.githubusercontent.com/run-llama/llama_index/main/llama-index-core/llama_index/core/retrievers/auto_merging_retriever.py)
- DISRetrieval: 내부 노드가 상위에 오르면 부모 전체 대신 서브트리의 top-k 잎만 가져온다. 길이 고정 비교다 — [DISRetrieval](https://arxiv.org/html/2506.06313)
- KohakuRAG: 무조건 부모를 붙인다 — [KohakuRAG](https://arxiv.org/html/2603.07612)

### Inferences
- **(1)에 대한 정직한 서술**: "Ward SSE 분할"은 새로운 목적함수가 아니다. 선형 커널 KCPD(Embed-KCPD) = 구간 SSE 최소화이고, 인접 제약 Ward HAC는 adjclust에 있다. 논문에서는 이를 명시하고, 새로움을 다음 세 가지로 좁히는 것이 안전하다. (i) 파서 제목을 강한 사전 정보(경계 고정)로 쓴다. (ii) 소제목이 없고 θ보다 큰 절에만 분할을 적용한다(조건부 적용). (iii) 절 안의 인접 제약 Ward 병합 트리를 제목 단계 아래에 이어 붙여 하나의 다단계 트리를 만든다. Yaari(1997)가 "HAC 결과를 목차 구조로" 쓰자는 향후 과제를 남겼으므로, 우리 설계를 그 방향을 실제 파서 제목과 결합해 실현한 것으로 위치시킬 수 있다.
- **(2)**: 제목 트리(KohakuRAG/DocNavRAG)와 임베딩 병합 트리(SproutRAG/RAPTOR)를 한 트리로 이은 학술 논문은 이번 조사 범위에서 찾지 못했다. 이것이 가장 방어하기 쉬운 새로움 주장으로 보인다. 다만 "없음"은 이번 검색 범위 안에서 그렇다는 것이다.
- **(3)**: HIRO의 Δ 규칙과 형태가 매우 비슷하므로 δ 조건만으로는 새롭다고 주장하기 어렵다. 새로운 것은 δ + ε(바깥 후보 비교) + 예산을 함께 쓰는 점과 넘침 창이다.
- 1–2단계 진행 중 실수로 시스템 python3(`-I`)로 HTML을 텍스트로 바꿨다(다운로드 파일 파싱만 했고 설치는 없었음). 이후 PDF 처리는 `.venv311`을 썼다.

### Gaps
- Alemi & Ginsparg 2015(로컬 `papers/`)도 임베딩 기반 DP 분할 선행일 가능성이 높지만, 이번에는 열어 보지 않았다.
- "contiguity-constrained Ward + 텍스트 분할 + RAG"를 직접 다룬 논문은 검색에서 나오지 않았다. 검색 범위의 한계일 수 있다.
- HiSem-RAG가 제목 트리에 임베딩 군집을 결합하는지는 전문을 못 봐서 알 수 없다. **가장 큰 남은 위험 요소**다.

---

## 질문 3. 부모를 펼치는 것과 다음 후보를 가져오는 것을 비교하는 기회비용형 기준을 쓰는 논문이 있는가

### Takeaway
"부모 확장 vs 바깥의 다음 후보"를 명시적으로 비교하는 규칙은 찾지 못했다. 가장 가까운 것은 두 가지다. (a) RAPTOR collapsed tree는 모든 단계의 노드를 한 순위표에 섞어 예산이 찰 때까지 담는다. 그래서 부모는 다른 잎보다 코사인이 높을 때만 들어가며, 기회비용이 **암묵적으로** 들어 있다. (b) SpectRAG는 한계 효용 ÷ 길이^ρ의 그리디 knapsack을 쓰지만 평평한 청크에 대해서이고, 부모/자식 개념이 없다.

### Cited Findings
- RAPTOR collapsed tree: "calculate the cosine similarity between the query embedding and the embeddings of all nodes present in the collapsed set ... pick the top-k nodes ... until you reach a predefined maximum number of tokens" (§3 Querying) — [RAPTOR](https://arxiv.org/html/2401.18059)
- SpectRAG: "c* = argmax U(c_i|C_q)/ℓ(c_i)^ρ ... when ρ=1, the method favors candidates with higher utility per token", 그리고 "Equation (7) scores each chunk in isolation: the marginal value of a chunk does not depend on what has already been selected" (§2.5, §3.8) — [SpectRAG](https://arxiv.org/html/2610.36991)
- HiChunk Auto-Merge: 병합 판정이 이미 사용한 예산 tk_cur에 따라 달라진다. "As tk_cur increases, θ* gradually increases ... higher-ranking chunks are more likely to merge upward" — 예산이 남은 정도를 반영하지만 바깥 후보와 비교하지는 않는다 — [HiChunk](https://arxiv.org/html/2509.11552)
- AdaGReS(2025-12): 관련도-중복을 맞바꾸는 토큰 예산 그리디 선택 (검색 요약 기준, 미검증) — [ResearchGate](https://www.researchgate.net/publication/399276683_AdaGReSAdaptive_Greedy_Context_Selection_via_Redundancy-Aware_Scoring_for_Token-Budgeted_RAG)
- ACC-RAG (Findings EMNLP 2025): "hierarchical adaptive selector"로 다중 단위 압축 임베딩을 고른다 (검색 요약 기준, 미검증) — [ACL Anthology](https://aclanthology.org/2025.findings-emnlp.1307.pdf)
- AdaGATE (2605.05245): 다중 홉 증거의 gap-aware 토큰 효율 조립 (제목만 확인, 미검증) — [arXiv](https://arxiv.org/pdf/2605.05245)
- 수리 계획 분류 논문: 문맥 선택을 "multidimensional multiple-choice knapsack problem (MMKP)"로 본다 (검색 요약 기준, 미검증) — [arXiv 2609.07254](https://arxiv.org/pdf/2609.07254)

### Inferences
- 우리의 ε 조건(부모 ≥ 바깥 다음 후보 + ε)은 RAPTOR collapsed tree의 "모든 단계를 한 순위에 섞기"를 지역 결정 규칙으로 만든 것으로 해석할 수 있다. 차이는 세 가지다: 부모로 올라갈 때 잎이 부모에 흡수되어 중복이 없다는 점, δ로 잎 대비 손실을 제한한다는 점, 넘침 창. 이 관계를 논문에 밝혀 두면 리뷰어의 "collapsed tree와 무엇이 다른가" 질문에 미리 답할 수 있다.
- 다중 단위 MMKP(부모 또는 자식 중 하나 선택)가 형식상 정확한 틀이다. 우리 규칙은 그 그리디 근사의 한 형태로 설명할 수 있다(이것은 추론이다).

### Gaps
- AdaGReS, ACC-RAG, AdaGATE, MMKP 문맥 선택 논문은 전문을 읽지 못했다. 이 중 하나가 계층 노드 사이의 선택을 다룬다면 (3)의 새로움이 줄어든다.
- 업계 블로그에 나온 "Optimal Context Budgeting for Retrieval-Augmented LLMs"(Databricks 2026 귀속)는 원문을 찾지 못해 확인하지 못했다.
