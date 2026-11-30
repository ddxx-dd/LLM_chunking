# 트리·계층 RAG의 질문 시점 노드 점수·선택 규칙 (논문 + 공개 코드)

작성 2026-11-28. 직접 읽은 것만 적었다(arXiv HTML 본문, ACL PDF 본문, GitHub 원본 코드). 초록만 읽은 것은 "(초록만)", 읽지 못한 것은 [미확인]으로 표시했다.
우리 상황: LLM·학습 없이 bge-m3 코사인으로 트리의 모든 칸 점수를 매김, 잎 점수 = mean(잎, 부모, 조부모), 칸 평균 우선순위로 1k~4k 예산 채우기. 병목: 질문과 닮지 않은 흩어진 근거(사람 목록·절차·숫자)에 닿지 못하고 요약 같은 문단이 이김.

## 1. 논문별 점수·선택 규칙과 측정 효과

### Takeaway
논문에 나온 질문 시점 규칙은 사실상 다섯 가지뿐이다. ① 모든 노드를 펼쳐 놓고 코사인 top-k/예산 채우기(RAPTOR collapsed), ② 위에서 아래로 층마다 top-k(RAPTOR traversal), ③ 부모와 자식 점수의 차이 Δ로 내려갈지 정하기(HIRO), ④ 자식이 충분히 잡히면 부모로 합치기(HiChunk Auto-Merge), ⑤ 잡힌 노드를 구조로 넓히기(TreeRAG의 형제 전부 추가, MacRAG의 h-hop 이웃). 흩어져 있고 질문과 닮지 않은 근거 문제를 정면으로 다룬 것은 TreeRAG의 "형제 잎 채우기"(Bidirectional Traversal)뿐이다. 이 방법은 LLM이 질문 의도를 판별하는 단계를 거치지만, 규칙 자체는 LLM 없이 옮겨 쓸 수 있다.

### Cited Findings
**RAPTOR (Sarthi et al., ICLR 2024)**: Sarthi et al.은 RAPTOR 논문 자체이므로 따로 다루지 않음
- collapsed tree: 모든 층의 노드를 한 집합으로 펼쳐 질문과 코사인을 매기고, 높은 순으로 최대 토큰까지 채운다. tree traversal: 층마다 top-k를 고르고, 다음 층에서는 고른 노드의 자식만 후보로 둔다 — [RAPTOR arXiv 2401.18059](https://arxiv.org/html/2401.18059)
- QASPER 20편에서 collapsed가 traversal보다 "일관되게 낫다"(그림 3, 수치는 그림에만 있음). 저자 설명: traversal은 d, k가 고정되면 층별 노드 비율이 질문과 상관없이 일정해져 요약/세부 비율을 질문에 맞출 수 없다 — [RAPTOR](https://arxiv.org/html/2401.18059)
- 층 사이 점수 전파, 다양성 항은 없다(코드도 같음, 2절). 요약 노드는 LLM이 만든다 — [RAPTOR](https://arxiv.org/html/2401.18059)
- QASPER F1: GPT-3 53.1, GPT-4 55.7, UnifiedQA 36.6. DPR보다 +1.8/+2.7/+4.5, BM25보다 +6.5/+5.5/+10.2 — [RAPTOR](https://arxiv.org/html/2401.18059)

**HIRO (arXiv 2406.09979)** — RAPTOR 트리 위의 질문 시점 규칙만 바꿈(점수 규칙은 LLM 없이 쓸 수 있음)
- 1단계: 뿌리 층 노드 중 S(Q,N_i) > S(Selection Threshold)인 것만 "earmarked"로 남긴다 — [HIRO](https://arxiv.org/html/2406.09979)
- 2단계 Branch Pruning: 원문 "ΔS = S(Q,N_j) − S(Q,N_i)", 자식 N_j는 "ΔS > Δ"일 때만 재귀로 더 내려가고, 그렇지 않으면 "the parent node is retained for context" — [HIRO](https://arxiv.org/html/2406.09979)
- NarrativeQA 평균 문맥 길이: traversal 2,762, HIRO 2,253, collapsed 1,864 토큰. ROUGE-L: collapsed 0.0965 → HIRO 0.1208. QuALITY: 정확도 0.186 → 0.182, F1 0.480 → 0.445로 HIRO가 오히려 낮음(QuALITY 정확도 절댓값이 비정상적으로 낮아 신뢰도 의문) — [HIRO](https://arxiv.org/html/2406.09979)

**HiChunk Auto-Merge (arXiv 2509.11552, 우리 기준선)**
- 질문 기준 정렬된 청크를 순회하며 node_ret에 넣고, 부모 p로 합치는 조건은 다음 셋이다. Cond1: node_ret에 있는 p의 자식이 2개 이상. Cond2: 그 자식들 길이 합 ≥ θ*, θ*(tk_cur,p) = len(p)/3 × (1 + tk_cur/T)(len(p)/3 → 2·len(p)/3으로 점점 커져 순위가 높을수록 합치기 쉬움). Cond3: 남은 예산 T − tk_cur ≥ len(p) — [HiChunk](https://arxiv.org/html/2509.11552)
- HiCBench T1(Qwen3-32B): FC200 → HC200+AM 근거 회수 74.06 → 81.03, Fact-Cov 63.20 → 68.12. GutenQA: 64.5 → 65.53(근거가 드문 데이터셋이라 차이 작음). 검색 문맥 최대 4,096 토큰 — [HiChunk](https://arxiv.org/html/2509.11552)
- 위계는 Qwen3-4B를 미세조정한 LLM이 만든다. Auto-Merge 규칙 자체는 LLM이 필요 없다 — [HiChunk](https://arxiv.org/html/2509.11552)

**TreeRAG (Tao et al., Findings ACL 2025)** — 흩어진 근거 문제를 직접 다룸
- 문제 정의(그림 4): 같은 부모 아래 나란한 정답 G1, G2, G3 가운데 G2만 질문과 가깝고 나머지는 벡터 공간에서 멀어서 top-k에 G2만 들어온다. "What are the symptoms of disease A?" 같은 목록·요약형 질문의 전형 — [TreeRAG ACL Findings 2025](https://aclanthology.org/2025.findings-acl.20.pdf)
- 알고리즘 1(Bidirectional Traversal): LLM 의도 판별 I = LLM(Q). I=0이면 F=R(일반 검색). 아니면 잡힌 각 R_i에 대해, R_i가 뿌리면 F ∪= T_leaves(R_i), 아니면 F ∪= T_leaves(T_root(R_i))(바로 위 부모의 잎 전부). 마지막에 다시 순위를 매긴다 — [TreeRAG](https://aclanthology.org/2025.findings-acl.20.pdf)
- 트리(제목 번호)는 GPT-4o 같은 LLM이 만든다 — [TreeRAG](https://aclanthology.org/2025.findings-acl.20.pdf)
- 어블레이션(Dragonball, Top-3 Recall, Naive → Tree-Chunking → TreeRAG): Finance 30.49 → 47.75 → 50.51, Medical 1.56 → 7.38 → 14.30, Law 6.98 → 7.64 → 26.22. 저자는 Precision@k·EIR@k도 떨어지지 않았다고 보고(Finance Precision 23.11 → 36.59 → 38.65) — [TreeRAG](https://aclanthology.org/2025.findings-acl.20.pdf)

**MacRAG (arXiv 2505.06569)** — 가장 작은 단위부터 검색해 위로 넓힘(LLM은 색인 시 요약에만 씀)
- slice 검색 → 부모 chunk로 매핑 → cross-encoder 재순위 r_{q,c_i} → 경계 후보까지 넓혀 top-(k2·α)를 뽑음(α=3~4 권장) → 문서 단위 순위 → 고른 chunk마다 h-hop 이웃 N_h(c_i)={c_{i−h}…c_{i+h}}를 붙여 같은 문서 안에서 합침 — [MacRAG](https://arxiv.org/html/2505.06569)
- 어블레이션: 전파·병합 + scaling-up이 다중 홉 문맥 커버리지를 높임. "adaptivity를 빼면 F1 5% 하락" — [MacRAG](https://arxiv.org/html/2505.06569)

**DOS-RAG (arXiv 2506.03989)**
- 선택은 Vanilla RAG와 같다(유사도 top, 예산 안). 차이는 고른 문단을 유사도순이 아니라 원문 순서로 다시 정렬한다는 것 하나뿐. ∞Bench·QuALITY·NarrativeQA에서 RAPTOR·ReadAgent와 같거나 더 낫다 — [DOS-RAG](https://arxiv.org/html/2506.03989)

**구조 활용 2단계 검색(장편 서사, arXiv 2611.29966)** — 장 → 문단
- 장 순위는 장 요약 임베딩 kNN과 BM25를 kNN 우선으로 중복 제거해 합친다. 고르는 장 수는 top_chapters = min(max(3, ⌊n/8⌋), 7)(n = 장 수). 문단 검색은 고른 장 안에서만 하고 top_chunks=8. 상위 절을 연속 구간으로 1,500토큰까지 넓힌다. 장 요약은 Claude가 만든다(색인 시 LLM) — [arXiv 2611.29966](https://arxiv.org/html/2611.29966v1)
- 자체 셋 113문항: 정밀도 26.4 → 29.7(p=0.014). 정확도·R@3는 유의하지 않음. QuALITY: 평면 70.4 → 계층 81.0(p=0.0019). NovelQA 1,526문항: 평면 56.8 vs 계층 55.7(동률, p=0.24). 측면별로는 counting +1.9, span −8.3, setting −8.6, character −3.4(다중 교정 없음) — [arXiv 2611.29966](https://arxiv.org/html/2611.29966v1)
- RAPTOR collapsed와 비교: MRR 0.603 vs 0.652(p=0.044). 다만 COVERAGE 관점에서는 RAPTOR가 정확도 94.7, R@3 89.4로 높고, 저자는 여러 장을 덮는 요약 노드 덕으로 설명 — [arXiv 2611.29966](https://arxiv.org/html/2611.29966v1)

**기타(검색 요약 또는 초록만)**
- RIT-RAG(arXiv 2610.11370): 노드 점수 = 그 노드에 속한 검색 청크 점수의 최댓값(Eq.1), 하위 트리는 가장 좋은 노드 점수로 순위를 매기고 조상을 붙인다 — [검색 결과 요약만, RIT-RAG](https://arxiv.org/pdf/2610.11370) [본문 미확인]
- HIRO 외 HiRAG·ArchRAG·SiReRAG·MemTree·LongRAG·PathRAG·TreeHop·DocsRay: 초록만 읽음. HiRAG·ArchRAG·SiReRAG·PathRAG는 LLM으로 엔티티·커뮤니티·요약을 만드는 그래프 RAG, MemTree는 대화 기억 트리, LongRAG는 긴 검색 단위, TreeHop은 임베딩 수준 질문 갱신(LLM 없음, 우리가 실패한 "상위 칸으로 질문 확장"과 같은 계열), DocsRay는 LLM 가상 목차 — [초록 묶음 arXiv API](http://export.arxiv.org/api/query?id_list=2503.10150,2502.09891,2412.06206,2410.14052,2406.15319,2502.14902,2504.20114,2507.23217)
- BookRAG(arXiv 2512.03413): Tree-Graph 색인, 질문 의도를 분류하는 에이전트형 검색 — [검색 결과 요약만](https://arxiv.org/pdf/2512.03413)

### Inferences
- 우리 진단(형제 근거가 질문과 닮지 않아 못 닿음)은 TreeRAG 그림 4와 같은 현상이다. TreeRAG의 처방은 점수를 바꾸는 것이 아니라 "한 형제가 잡히면 그 부모의 잎을 전부 넣는다"는 구조 확장이고, Law에서 Recall이 7.6 → 26.2로 가장 크게 올랐다. 우리 쪽에서는 LLM 의도 판별 대신 LLM 없는 신호로 문을 걸면 된다. 예: 부모 칸 점수가 높고 자식들 점수 분산이 작음(=목록형 부모), 또는 부모 크기가 예산 안에 들어감.
- 이미 실패한 Auto-Merge·다수결과의 차이: 그 방법들은 "자식이 2개 이상 잡혀야" 부모로 올라가므로, 흩어진 근거 가운데 하나만 잡히는 경우에는 작동하지 않는다. TreeRAG는 하나만 잡혀도 형제를 채운다.
- HIRO의 Δ 규칙("자식이 부모보다 Δ 이상 더 닮았을 때만 내려가고 아니면 부모 유지")은 요약 같은 부모를 더 선호하게 만드는 방향이라 우리 병목에는 반대 방향일 수 있다. 결과도 QuALITY에서 손해였다.
- DOS-RAG는 선택이 아니라 배열만 바꾸므로 검색 지표(ERec 등)에는 영향이 없다.

### Gaps
- LongRAG, HiRAG, ArchRAG, MemTree, SiReRAG, PathRAG, TreeHop, BookRAG, DocsRay, Late Chunking, CHORUS의 질문 시점 점수식과 수치는 본문을 읽지 못함 [미확인]. CHORUS는 이 조사에서 해당 논문을 찾지 못함.
- RAPTOR 그림 3의 정확한 수치는 그림에만 있어 옮기지 못함.

## 2. 공개 구현의 실제 규칙과 기본값 (GitHub 원본 코드)

### Takeaway
공개 구현은 모두 아주 단순하다. 잎 검색 후 비율로 부모 합치기(LlamaIndex·Haystack 0.5), 사이에 낀 노드 채우기(LlamaIndex), 앞뒤 창 넓히기(Haystack window 3), 펼친 트리 top-k(RAPTOR 원본). 점수 전파는 "합친 부모 점수 = 잡힌 자식 점수 평균"(LlamaIndex) 하나뿐이다. 다양성 항이나 구조 사전확률은 GraphRAG local search의 "매칭 수" 정렬 말고는 없다.

### Cited Findings
- **LlamaIndex AutoMergingRetriever**: simple_ratio_thresh 기본 0.5. ratio = 잡힌 자식 수 / 부모의 전체 자식 수가 > 0.5이면 부모로 교체하고, 부모 점수 = 잡힌 자식 점수 평균("can try averaging score across embeddings for now"). 이와 별도로 _fill_in_nodes가 있다: 잡힌 두 노드 사이에 노드가 딱 하나 비어 있으면(cur.next_node == 다음 노드.prev_node) 그 노드를 넣고 점수 = 양쪽 평균. 채우기 → 합치기를 변화가 없을 때까지 반복한 뒤 점수순 정렬 — [llama_index auto_merging_retriever.py](https://github.com/run-llama/llama_index/blob/main/llama-index-core/llama_index/core/retrievers/auto_merging_retriever.py)
- **LlamaIndex TreeSelectLeafEmbeddingRetriever**: 위에서 아래로, 층마다 질문-노드 임베딩 유사도로 child_branch_factor개(기본 1)를 골라 내려가는 탐욕 탐색 — [select_leaf_embedding_retriever.py](https://github.com/run-llama/llama_index/blob/main/llama-index-core/llama_index/core/indices/tree/select_leaf_embedding_retriever.py)
- **Haystack AutoMergingRetriever**: threshold 기본 0.5(0과 1 사이만 허용), score = len(child_docs)/len(parent.__children_ids)가 > threshold이면 부모 반환, 재귀로 층을 올라감. 같은 문서는 가장 높은 점수 하나만 남김 — [haystack auto_merging_retriever.py](https://github.com/deepset-ai/haystack/blob/main/haystack/components/retrievers/auto_merging_retriever.py)
- **Haystack SentenceWindowRetriever**: window_size 기본 3(앞뒤 3개 문서를 붙임) — [sentence_window_retriever.py](https://github.com/deepset-ai/haystack/blob/main/haystack/components/retrievers/sentence_window_retriever.py)
- **RAPTOR 원본 코드**: retrieve() 기본값 top_k=10, max_tokens=3500, collapse_tree=True(시그니처 기준, docstring에는 "Defaults to False"로 되어 있어 서로 맞지 않음). collapsed는 거리순 상위 top_k 안에서 max_tokens를 넘기 전까지 채움. traversal은 selection_mode "top_k"(기본, top_k=5) 또는 "threshold"(0.5)이고, 다음 층은 고른 노드의 자식 합집합 — [raptor tree_retriever.py](https://github.com/parthsarthi03/raptor/blob/master/raptor/tree_retriever.py)
- **Microsoft GraphRAG local search**: 기본 text_unit_prop 0.5, community_prop 0.15, top_k_entities 10, top_k_relationships 10, max_context_tokens 12,000. 커뮤니티는 (매칭된 엔티티 수, rank) 순으로, 텍스트 단위는 (엔티티 순위, −관계 수) 순으로 정렬. 즉 예산을 종류별 비율로 나눠 담고, 구조 통계(매칭 수·관계 수)를 정렬 키로 쓴다. 엔티티 그래프는 LLM으로 만든다 — [graphrag defaults.py](https://github.com/microsoft/graphrag/blob/main/packages/graphrag/graphrag/config/defaults.py), [mixed_context.py](https://github.com/microsoft/graphrag/blob/main/packages/graphrag/graphrag/query/structured_search/local_search/mixed_context.py)
- **RAGFlow**: 현재 main 브랜치의 RAPTOR 구현은 Go(internal/ingestion/component/knowledge_compiler/tree/raptor.go)로 옮겨져 있다. 질문 시점 규칙은 읽지 못함 — [ragflow repo tree](https://github.com/infiniflow/ragflow)

### Inferences
- LlamaIndex의 "사이 노드 채우기"는 이웃 확장 가운데 LLM이 전혀 필요 없는 가장 값싼 형태다. 다만 우리 병목처럼 근거가 멀리 흩어진 경우에는 닿지 않는다.
- GraphRAG처럼 "질문과 맞은 자손 수"로 부모를 정렬하는 방식은 이미 실패한 다수결 병합과 비슷하다. 차이는 병합(교체)이 아니라 정렬 키로만 쓴다는 점이다.

### Gaps
- LangChain ParentDocumentRetriever/MultiVectorRetriever, LlamaIndex RecursiveRetriever·HierarchicalNodeParser 기본 크기, LightRAG, txtai, Vespa 계층 패턴, RAGFlow 질문 시점 처리는 이번에 코드를 읽지 못함 [미확인]. (알려진 바로는 ParentDocumentRetriever는 작은 청크로 검색하고 부모 문서를 돌려줄 뿐 점수 결합은 없다 [미확인: 이번에 코드 미열람])

## 3. 절(section)에 걸쳐 선택을 분산시키는 방법과 효과

### Takeaway
"절당 최대 k개" 같은 명시적 할당량을 둔 트리 RAG는 찾지 못했다. 가까운 것은 ① 장을 먼저 고르고 그 안에서 문단을 고르는 2단계(장 수 = f(전체 장 수)), ② 경계 후보 넓히기(MacRAG α), ③ 형제 채우기(TreeRAG) 세 가지다. 2단계 제한은 정밀도는 올렸지만 정답률은 동률이었고, 몇몇 측면(span·setting)에서는 손해였다.

### Cited Findings
- 장 → 문단 2단계, top_chapters = min(max(3,⌊n/8⌋),7): 정밀도는 유의하게 상승(+3.3pp)했지만 NovelQA 전체는 동률. span −8.3pp, setting −8.6pp — [arXiv 2611.29966](https://arxiv.org/html/2611.29966v1)
- MacRAG: top-(k2·α)로 경계 후보까지 넓히고 h-hop 이웃을 붙이면 다중 홉 커버리지가 늘어남(adaptivity를 빼면 F1 −5%) — [MacRAG](https://arxiv.org/html/2505.06569)
- TreeRAG: 잡힌 노드의 부모 아래 잎 전부를 넣음 → Recall@3 Law 7.64 → 26.22 — [TreeRAG](https://aclanthology.org/2025.findings-acl.20.pdf)
- RAPTOR 저자: traversal은 층별 비율이 고정되어 질문에 맞지 않으므로, 펼쳐 놓고 한꺼번에 경쟁시키는 쪽이 낫다 — [RAPTOR](https://arxiv.org/html/2401.18059)

### Inferences
- 우리 문제에서 절 단위 분산이 도움이 되려면 "절을 먼저 고르는" 방식보다 "고른 칸의 형제를 채우는" 방식이 맞다. 절을 먼저 고르는 방식은 결국 질문과 닮은 절을 고르므로, 닮지 않은 근거 절은 여전히 빠진다(2611.29966의 span/setting 손해도 같은 방향으로 해석할 수 있음, 추정).
- MMR 같은 다양성 항을 트리 칸 선택에 쓴 논문은 이번 조사에서 확인하지 못했다.

### Gaps
- 트리 RAG에서 "절당 최대 k" 할당이나 MMR을 쓰고 효과를 측정한 논문은 찾지 못함.

## 4. 문서 구조 통계(절 크기·깊이·형제 수)를 점수 사전확률로 쓰는 방법

### Takeaway
구조 통계를 쓰는 곳은 몇 군데 있다. 다만 모두 "합칠지 말지"나 "몇 개를 고를지"를 정하는 데 쓰고, 칸 점수에 곱하는 사전확률로 쓴 사례는 찾지 못했다.

### Cited Findings
- 형제 수: LlamaIndex·Haystack은 잡힌 자식 수 / 전체 자식 수 > 0.5 — [LlamaIndex](https://github.com/run-llama/llama_index/blob/main/llama-index-core/llama_index/core/retrievers/auto_merging_retriever.py), [Haystack](https://github.com/deepset-ai/haystack/blob/main/haystack/components/retrievers/auto_merging_retriever.py)
- 절 길이: HiChunk Cond2는 잡힌 자식 길이 합 ≥ len(p)/3×(1+tk_cur/T), Cond3은 남은 예산 ≥ len(p) — [HiChunk](https://arxiv.org/html/2509.11552)
- 전체 절 수: 고를 장 수 = min(max(3,⌊n/8⌋),7) — [arXiv 2611.29966](https://arxiv.org/html/2611.29966v1)
- 그래프 차수: GraphRAG는 커뮤니티를 매칭 수·rank로, 텍스트 단위를 관계 수로 정렬 — [GraphRAG mixed_context.py](https://github.com/microsoft/graphrag/blob/main/packages/graphrag/graphrag/query/structured_search/local_search/mixed_context.py)
- 깊이: HIRO는 깊이별 사전확률 대신 부모-자식 점수 차 Δ를 문턱으로 씀 — [HIRO](https://arxiv.org/html/2406.09979)

### Inferences
- 우리 병목을 겨냥한, LLM 없이 옮겨 쓸 수 있는 후보(제안이며 측정 근거는 TreeRAG뿐):
  (a) TreeRAG식 형제 채우기에 LLM 없는 문을 다는 것. 예: 잡힌 잎의 부모가 작고(예산의 일부) 자식 점수 분산이 작을 때만 형제 전부를 넣기.
  (b) 형제 채우기 대신, 잡힌 칸의 형제에게 부모 점수를 일부 나눠 주는 방식(LlamaIndex의 평균 점수 부여를 반대 방향인 부모 → 형제로 적용).
  (c) RIT-RAG식 "노드 = 자손 최대 점수"는 이미 실패한 max-ancestor와 방향만 반대(아래 → 위)이므로 따로 시험해 볼 가치가 있음 [본문 미확인].
- 깊이 z-정규화가 실패한 것과 같은 맥락에서, 구조 통계를 점수에 곱하는 방식보다 선택 규칙(채우기·문턱)에 넣는 쪽이 문헌 관행과 맞는다.

### Gaps
- 절 크기·깊이·형제 수를 칸 점수의 사전확률(곱셈·덧셈 항)로 넣고 효과를 측정한 트리 RAG 논문은 찾지 못함.
