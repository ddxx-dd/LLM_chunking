# 트리 구조 검색(Tree RAG)·질의 시점 입도 선택·2024-2026 동향: "LLM 없이 만든 문서 계층 + 질의 시점 부모 올라가기"의 새로움 판단

조사일 2026-11-18. 표기 규칙: [확인] = 이번 조사에서 원문(PDF·초록·Anthology)을 직접 읽음. [미확인] = 이번 세션에서 원문을 열지 못하고 기존 지식·2차 출처에 의존한 내용(보고서에 쓰기 전 재확인 필요).

## 1. 가장 가까운 선행 연구: 트리를 무엇으로 만들고, 질의 시점에 입도를 어떻게 고르나

### Takeaway
가장 가까운 선행은 **HiChunk(Tencent, 2025-09, arXiv)** 이다. "다층 문서 계층 + 질의 시점에 토큰 예산 안에서 자식→부모로 병합(Auto-Merge)"이라는 우리 방향의 뼈대가 이미 있다. 다만 HiChunk의 계층은 **미세조정한 LLM(Qwen3-4B)** 이 만든다. 반대로 LLM 없이 트리를 만드는 연구(SproutRAG, Semantic Compression Trees, 대만 법령 계층 군집, StrucChunk)는 있지만, 이들은 질의 시점 선택을 빔 탐색·하향 탐색·k 자동 선택으로 하며 "잎에서 알맞은 크기의 부모로 올라가기"를 쓰지 않고 HiChunk와 비교하지도 않는다.

### Cited Findings
**A. 계층을 LLM으로 만드는 방식**
- HiChunk [확인]: "a multi-level document structuring framework based on fine-tuned LLMs, combined with the Auto-Merge retrieval algorithm"이다. 베이스 모델은 Qwen3-4B이고 Gov-report·Qasper·Wiki-727로 학습했다. 학습 길이는 최대 8192토큰, 추론 길이는 최대 16384토큰이다 — [arXiv 2509.11552](https://arxiv.org/abs/2509.11552)
- HiChunk Auto-Merge 규칙 [확인]: 질의 순위대로 정렬한 청크를 차례로 넣으면서, 아래 세 조건을 모두 만족할 때 부모 p로 병합한다. ①p의 자식 가운데 이미 뽑힌 것이 2개 이상. ②뽑힌 자식들의 길이 합 ≥ θ*. 여기서 θ*(tk_cur,p)=len(p)/3×(1+tk_cur/T)이고, 예산을 쓸수록 len(p)/3에서 2len(p)/3로 커진다. 그래서 "higher-ranking chunks are more likely to merge upward". ③남은 예산 T−tk_cur ≥ len(p) — [arXiv 2509.11552](https://arxiv.org/abs/2509.11552)
- HiChunk 한계 관찰 [확인]: "the Auto-Merge retrieval algorithm degrades the performance of RAG system in the L1 setting due to the overly coarse-grained semantics of L1 chunks"라고 적었다. 최대 층을 1에서 3으로 늘릴 때까지 근거 재현율이 오르고, 그 뒤로는 거의 변하지 않았다. 예산 실험은 2k~4k 토큰 범위다. 논문에 Limitations 절은 따로 없다 — [arXiv 2509.11552](https://arxiv.org/abs/2509.11552)
- HiChunk 시간 비용 [확인]: 문서당 초 단위로, Qasper(평균 4,166단어)에서 SC(임베딩 의미분할) 0.49s, LumberChunker(DeepSeek-r1) 5.50s, HiChunk 1.50s였다. Gov-report(13,153단어)에서는 SC 1.32s, LC 15.43s였다. 저자 평가는 "HC ... achieves the highest chunking quality ... while maintaining an acceptable time cost"이다 — [arXiv 2509.11552](https://arxiv.org/abs/2509.11552)
- HiChunk 발표처: 이번 조사에서는 학회 채택을 찾지 못했다(arXiv v3, "Date: Sep 15, 2025"). 코드는 github.com/TencentYoutuResearch/HiChunk에, 데이터는 HF의 Youtu-RAG/HiCBench에 있다 — [arXiv 2509.11552](https://arxiv.org/abs/2509.11552)
- RAPTOR (Sarthi et al., ICLR 2024) [미확인, 기존 지식]: 청크 임베딩을 UMAP+GMM으로 군집하고 LLM으로 요약하는 일을 재귀적으로 반복해 트리를 만든다. 질의 시점에는 "tree traversal"과 "collapsed tree"(모든 층의 노드를 한데 놓고 토큰 예산까지 top-k)를 비교했고, collapsed tree가 더 좋았다고 보고했다. 즉 입도 선택이 명시적 올라가기가 아니라 평탄 검색으로 이루어진다.
- LongRefiner (Jin et al., ACL 2025 long, pp. 3502–3520) [Anthology 서지 확인, 내용은 2차 출처]: 검색된 문서를 하나의 LM(다중 과제 학습)으로 절·소절·문단 트리 형식으로 바꾸고, 질의 분석(이중 수준)에 따라 적응적으로 정제한다. 7개 QA에서 "10x fewer computational costs and latency"를 보고했다 — [ACL Anthology 2025.acl-long.176](https://aclanthology.org/2025.acl-long.176)
- DISRetrieval / "Beyond Chunking: Discourse-Aware Hierarchical Retrieval for Long Document QA" (Chen et al., arXiv 2506.06313, v4 2026-01) [2차 출처]: RST 담화 파싱으로 문장 단위 트리를 만들고 **LLM으로 노드를 보강**한 뒤 구조 안내 검색을 한다. QASPER·QuALITY에서 평가했다. 발표처는 미확인이다 — [arXiv 2506.06313](https://arxiv.org/abs/2506.06313v4)
- MultiDocFusion (EMNLP 2025 main) [2차 출처]: 산업 문서를 LLM 파서(DSHP-LLM)로 계층 트리로 만들고 DFS로 묶어 계층 청크를 만든다 — [ACL Anthology 2025.emnlp-main.1062](https://aclanthology.org/2025.emnlp-main.1062/)

**B. 문서 구조(제목)로 트리를 만들고, 질의 시점 선택은 LLM이 하는 방식**
- RDR2, "Equipping Retrieval-Augmented LLMs with Document Structure Awareness" (Xu et al., Findings of EMNLP 2025, pp. 24608–24631) [확인]: 문서 구조 트리(DST)는 제목 계층으로 만든다. 질의 시점에는 "an LLM-based router to dynamically navigate document structure trees, jointly evaluating content relevance and hierarchical relationships"가 Retrieval SubTree를 펼치거나 접는다. 데이터셋은 ASQA·QAMPARI·ELI5 등 5개다. 평탄한 문서는 단일층 트리로 처리하며, ASQA에서 이런 문서는 6.5%였다 — [Findings EMNLP 2025](https://aclanthology.org/2025.findings-emnlp.1339.pdf)
- RDR2 Limitations 원문 [확인]: "(2) The framework requires offline construction of Document Structure Trees (DSTs) for the entire datastore (approximately 20 minutes for Wikipedia in our experiment, with parallelization across 8 CPU cores). (3) The iterative routing process incurs computational overhead" — [Findings EMNLP 2025](https://aclanthology.org/2025.findings-emnlp.1339.pdf)
- RIT-RAG (IBM, arXiv 2610.11370, 2026-10) [확인]: 오프라인에서 "builds a tree for each document from its table of contents or sitemap"한다. 각 청크에 노드 id, 제목, 조상 제목 메타데이터를 붙여 두고, 검색된 top-k′ 청크의 위치로 하위 숲(sub-forest)을 만든 뒤 **LLM 에이전트**가 탐색한다. EntQABench(284만 웹페이지)에서 최강 기준선보다 6.6–11.4점 높았다 — [arXiv 2610.11370](https://arxiv.org/abs/2610.11370)
- RIT-RAG Limitations 원문 [확인]: "RIT-RAG accumulates fetched nodes until it reaches its context budget and currently there is no support of evidence compaction or eviction ... the method depends on a usable document hierarchy. Structure induction can recover one from documents such as SEC filings, but weak headings or poor parsing can limit the quality of the map the agent sees." — [arXiv 2610.11370](https://arxiv.org/abs/2610.11370)

**C. LLM 없이 트리를 만드는 방식(우리와 가장 가까운 축)**
- SproutRAG (Abaskohi, Laradji, West, Carenini; arXiv 2606.18381, 2026-06, 학회 미표기) [초록 확인]: "learned inter-sentence attention"으로 문장 청크를 이진 청킹 트리로 묶는다. "without additional LLM calls or compressed summaries"라고 밝혔고, 질의 시점에는 계층 빔 탐색으로 여러 입도의 후보를 찾는다. 4개 벤치마크(과학·법률·오픈도메인)에서 최강 기준선보다 information efficiency가 평균 6.1% 높았다. 단, 주의(attention) 헤드 선택과 트리를 **end-to-end로 학습**하는 방식이다 — [arXiv 2606.18381](https://arxiv.org/abs/2606.18381)
- Semantic Compression Trees (Farooq, arXiv 2608.21610, 2026-08, 단독 저자, 학회 미표기) [초록 확인]: "no LLM calls to build the index"라고 밝혔다. 각 노드에는 부모 대비 잔차(residual)만 저장한다. QASPER(50편, 173문항)에서 문서가 주어지면 F1 0.274로 dense 0.277과 비슷했고(p=0.37) 문맥 토큰은 약 30% 적었다. 그러나 **루트에서 내려가는 탐색은 실패**했다. 문서 선택 정답률이 20.2%로 평탄 검색의 39.3%보다 낮았고, 저자 결론도 "top-down routing is not [worth keeping]"이다 — [arXiv 2608.21610](https://arxiv.org/abs/2608.21610)
- Tree-Based Text Retrieval via Hierarchical Clustering (Yu & Tsai, arXiv 2506.13607, 2025-06) [초록 확인]: 대만 법령에 계층 군집 트리를 적용해 "eliminates the need to predefine k"한다. LLM 사용 여부와 질의 시점 메커니즘은 초록에 없다. 평가는 전문가 채점 질의다 — [arXiv 2506.13607](https://arxiv.org/abs/2506.13607)
- StrucChunk (arXiv 2610.26313, 2026-10) [초록 확인]: 법률 문서를 조항 DAG로 다루고, 조항 경계를 지키며 BM25+BGE-M3를 RRF로 결합한다. LegalBench-RAG에서 Char-Recall@8이 48.18%로 최강 기준선 23.59%보다 높았고, "section-boundary alignment is the dominant factor across languages"라고 보고했다. 질의 시점 입도 선택은 초록에 언급이 없다 — [arXiv 2610.26313](https://arxiv.org/abs/2610.26313)
- FreeChunker (arXiv 2510.20356, v2 2026-02, 학회 미표기) [초록 확인]: 고정 청크 대신 "treats sentences as atomic units and shifts from static chunk segmentation to flexible retrieval supporting arbitrary sentence combinations"한다. 경계 탐지 비용을 없앤다는 주장이며 LongBench V2에서 평가했다. 트리는 쓰지 않는다 — [arXiv 2510.20356](https://arxiv.org/abs/2510.20356)
- LlamaIndex HierarchicalNodeParser + AutoMergingRetriever [미확인, 기존 지식]: 고정 크기 다층(예: 2048/512/128) 노드를 만들고, 검색된 잎 가운데 같은 부모에 속한 비율이 임계값(기본 0.5)을 넘으면 부모로 교체한다. LLM은 쓰지 않지만 **계층이 의미·구조가 아니라 고정 글자수**다. HiChunk의 Auto-Merge가 사실상 이것을 예산 적응형으로 확장한 것이다.

### Inferences
- "구조 단서+임베딩으로 LLM 없이 계층 만들기"와 "잎에서 부모로 예산 안에서 올라가기"는 **각각은 선행이 있다**. 전자는 RDR2·RIT-RAG의 제목 트리, StrucChunk, SCT, 계층 군집이고, 후자는 HiChunk Auto-Merge와 LlamaIndex AutoMerging이다. 새로움은 결합과 비교 설계에서 나온다. 곧 HiChunk의 LLM 계층을 LLM 없는 계층으로 바꾸고, HiChunk의 공식 틀(HiCBench T1/T2, Qasper, GovReport)에서 HiChunk와 정면 비교하는 것이다. 이 구성을 정확히 한 연구는 찾지 못했다.
- SCT의 음성 결과(하향 탐색 실패)는 우리 방향에 근거가 된다. 루트에서 내려가지 말고 **평탄 검색으로 잎을 먼저 찾은 뒤 올라가는** 상향식이 맞다는 근거다. RAPTOR의 collapsed tree 우세[미확인]도 같은 방향을 가리킨다.
- RIT-RAG와 RDR2는 LLM 에이전트·라우터에 기대고 있어서, "질의 시점에도 LLM 없음"을 우리의 비용 차별점으로 내세울 수 있다.

### Gaps
- HIRO(2024), MemTree, SiReRAG(ICLR 2025), TreeRAG, HiQA, PDFTriage, KohakuRAG, GraphRAG 계층 요약은 이번 세션에서 원문을 확인하지 못했다(호출 수 제한). SiReRAG는 검색에서도 나오지 않았다.
- HiChunk의 정식 학회 채택 여부는 확인하지 못했다.
- SproutRAG의 기준선 목록(RAPTOR·HiChunk 포함 여부)과 4개 벤치마크 이름은 초록에 없다. 본문 확인이 필요하다.
- 2026년 ACL/EMNLP 본 학회 채택 목록은 검색하지 않았다.

## 2. 질의 시점 입도 선택(query-time granularity)

### Takeaway
질의마다 입도를 고르는 연구는 **학습된 라우터**(MoG, COLING 2025)와 **LLM 라우터·에이전트**(RDR2, RIT-RAG, OkraLong)가 주류다. 학습 없이 관련도+예산 규칙으로 올라가는 방식은 HiChunk Auto-Merge와 LlamaIndex 정도뿐이다. "학습도 LLM도 없는 질의 시점 입도 선택"은 상대적으로 비어 있다.

### Cited Findings
- Mix-of-Granularity (Zhong et al., COLING 2025, pp. 5756–5774) [Anthology 서지 확인, 내용은 2차 출처]: MoE에서 착안해 질의별로 청킹 입도를 고르는 라우터를 soft label 손실로 학습한다. 참고 문서를 그래프로 전처리하는 MoGG로 확장했다 — [ACL Anthology 2025.coling-main.384](https://aclanthology.org/2025.coling-main.384/)
- FreeChunker는 MoG·MoC를 "routing to pick [a chunker] based on the query" 계열로 묶고, 문서당 단일 입도에 머문다고 비판한다(검색 요약을 통한 해석) — [arXiv 2510.20356v2](https://arxiv.org/html/2510.20356v2)
- OkraLong (Findings of EMNLP 2025) [검색 스니펫만]: 질의 분석으로 검색 입도를 적응적으로 정한다 — [Findings EMNLP 2025.890](https://aclanthology.org/2025.findings-emnlp.890.pdf)
- HiChunk Auto-Merge의 예산 실험 [확인]: 2k~4k 예산 모두에서 HC200+AM이 일관되게 가장 좋은 응답 품질을 냈다 — [arXiv 2509.11552](https://arxiv.org/abs/2509.11552)
- Dense X Retrieval(명제 단위, Chen et al. 2023/24, EMNLP 2024로 알려짐), Late Chunking(Günther et al., arXiv 2409.04701), small-to-big(LlamaIndex·LangChain ParentDocumentRetriever) [미확인, 기존 지식]: 검색 단위와 반환 단위를 분리하는 방식이다. 다만 반환 단위는 고정 부모이고, 질의마다 고르지는 않는다.

### Inferences
- 우리 방향의 질의 시점 부분은 HiChunk Auto-Merge와 같은 계열이다. 차별화하려면 "부모 크기와 관련도(코사인)를 함께 본다"는 규칙이 Auto-Merge의 "자식 개수·길이 비율"보다 나음을 같은 예산에서 보여야 한다(어블레이션: 같은 트리에 Auto-Merge 규칙 vs 우리 규칙).
- MoG처럼 학습 라우터가 필요 없다는 점은 재현성·비용 측면의 장점으로 내세울 수 있다.

### Gaps
- MoG의 자체 Limitations 원문은 확인하지 못했다(PDF 미열람).
- OkraLong·ACC-RAG(Findings EMNLP 2025.1307)의 구체적 메커니즘은 확인하지 못했다.

## 3. 트리 구축 비용·LLM 요약 의존·문서 구조 사용에 대한 한계/향후 연구 서술과 2024-2026 동향

### Takeaway
LLM·의미 청킹의 **비용 대비 효과에 대한 회의**가 2025-2026년에 뚜렷하다. 대표적으로 "Is Semantic Chunking Worth the Computational Cost?", 2026년 청킹 비용 평가, RAPTOR·TreeRAG·BookRAG의 LLM 의존 지적이 있다. "LLM 없음"·"학습 없음"을 전면에 내세운 트리 방법도 2026년 arXiv에 늘고 있다(SproutRAG, SCT). 그러므로 "비용 효율적이고 LLM 없는 구조"는 가치 있게 받아들여지는 방향이지만, **이미 붐비기 시작한** 방향이기도 하다.

### Cited Findings
- Qu, Tu, Bao(Vectara), "Is Semantic Chunking Worth the Computational Cost?" [본문 확인, 프로젝트 papers/ 사본]: "the computational costs associated with semantic chunking are not justified by consistent performance gains ... highlight the need for more efficient chunking strategies in RAG systems." 발표처는 Findings of NAACL 2025로 알려져 있으나 이번 세션에서는 Anthology로 확인하지 않았다 — [arXiv 2410.13070](https://arxiv.org/abs/2410.13070)
- HiChunk: LumberChunker(LLM 경계 예측)는 "chunking speed is considerably slower than other semantic-based methods, limiting its applicability within RAG systems"라고 썼다 [확인] — [arXiv 2509.11552](https://arxiv.org/abs/2509.11552)
- 2026년 분석 논문(arXiv 2607.24781)은 RAPTOR·TreeRAG·BookRAG 등이 색인 또는 질의 시점에 LLM 호출을 필요로 한다고 지적한다 [검색 요약만, 본문 미확인] — [arXiv 2607.24781](https://arxiv.org/pdf/2607.24781)
- Śmigielski 외, "Chunking Methods on RAG – Effectiveness Evaluation Against Computational Cost and Limitations" (arXiv 2606.00881, 2026-05) [초록 확인]: "Many of these approaches are tailored to specific use cases and data types, with limited evidence of their effectiveness across diverse scenarios"라는 진단 아래, 청킹이 "a range of impactful and often overlooked issues"를 낳는다고 보고한다 — [arXiv 2606.00881](https://arxiv.org/abs/2606.00881)
- SproutRAG는 기존 연구가 외부 LLM, 고정 문맥 확장, 손실이 있는 요약에 기댄다고 비판한다 [초록 확인] — [arXiv 2606.18381](https://arxiv.org/abs/2606.18381)
- RDR2는 DST 오프라인 구축 비용(위키백과 약 20분, CPU 8코어)과 반복 라우팅 비용을 한계로 적었다 [확인] — [Findings EMNLP 2025](https://aclanthology.org/2025.findings-emnlp.1339.pdf)
- RIT-RAG는 "weak headings or poor parsing can limit the quality of the map"이라고 하여, 제목 구조에 기대는 것의 약점을 스스로 밝혔다 [확인] — [arXiv 2610.11370](https://arxiv.org/abs/2610.11370)
- StrucChunk는 "section-boundary alignment is the dominant factor"라고 보고해 구조 경계의 가치를 뒷받침한다 [초록 확인] — [arXiv 2610.26313](https://arxiv.org/abs/2610.26313)

### Inferences
- 리뷰어가 받아들이기 쉬운 서사: (1) 의미/LLM 청킹의 비용 대비 효과가 의문시된다(Qu 외). (2) 구조 경계가 핵심 요인이다(StrucChunk, 우리 실험의 struct 기준선이 강한 것과 일치). (3) 그런데 제목이 약한 문서에서는 구조만으로 부족하다(RIT-RAG 한계). 이 틈을 임베딩으로 메운다. (4) LLM 없이, 학습 없이 HiChunk급 계층 이점을 얻는다.
- 위험: 2026년에 LLM 없는 트리 방법(SproutRAG, SCT)이 이미 나와 있어서, "LLM-free 트리" 자체는 새로움 주장으로 약하다. 새로움은 "구조 단서+임베딩 혼합 다층 분할", "상향 올라가기 규칙", "HiChunk와 동일 조건 비교"의 조합에 두어야 한다.

### Gaps
- HIRO·MemTree·SiReRAG·RAPTOR의 Limitations 원문 인용은 확보하지 못했다.
- NAACL Findings 2025 채택 여부를 Anthology에서 직접 확인하지 못했다.

## 4. 정확히 같은 연구가 있는가: LLM 없는 다층 분할 + 질의 시점 올라가기 + HiChunk 대비 평가

### Takeaway
이번 조사 범위(2024-2026, arXiv·ACL Anthology)에서는 **세 요소를 모두 갖춘 연구를 찾지 못했다**. 가장 가까운 것은 다음 셋이다. HiChunk(계층 LLM + 올라가기 + HiCBench), SproutRAG(LLM 없는 학습 트리 + 빔 탐색, HiChunk 비교 여부 미확인), SCT(LLM 없는 잔차 트리 + 하향 탐색 실패, QASPER 소규모).

### Cited Findings
- HiChunk는 비교 기준선으로 SC(의미 청킹)와 LC(LumberChunker)만 썼고, LLM 없는 계층 방법과의 비교는 없다 [확인] — [arXiv 2509.11552](https://arxiv.org/abs/2509.11552)
- SproutRAG는 "binary chunking tree"를 쓰며 학습이 필요하고, 초록에 HiChunk 언급이 없다 [초록 확인] — [arXiv 2606.18381](https://arxiv.org/abs/2606.18381)
- SCT는 QASPER 50편, 173문항으로 규모가 작고, 루트 하향 탐색이 평탄 검색보다 나빴다 [초록 확인] — [arXiv 2608.21610](https://arxiv.org/abs/2608.21610)

### Inferences — 새로움 틈새
1. **학습 없음·LLM 없음 계층 + HiChunk 정면 비교**: HiCBench T1/T2·Qasper·GovReport에서 같은 예산(2k~4k)과 같은 생성기로 비교한 LLM 없는 계층은 찾지 못했다.
2. **혼합 구조 단서**: 제목·번호·목차(구조)를 뼈대로 쓰고 큰 절 안을 임베딩 군집(Ward 등)으로 다층화하는 혼합이다. RIT-RAG와 RDR2는 제목 트리만 쓰고, SproutRAG와 SCT는 구조 단서를 쓰지 않는다.
3. **관련도+크기를 함께 보는 상향 규칙**: Auto-Merge의 개수·길이 비율 규칙과 다른 규칙이다. 같은 트리 위에서 규칙만 바꾸는 어블레이션이 가능하다.
4. **비용 정량화**: HiChunk Table 5 형식(s/doc)으로 GPU LLM 없이 CPU와 임베딩만 쓴 비용을 보고할 수 있다.

### Inferences — 위험
- 올라가기 부분은 HiChunk Auto-Merge·LlamaIndex AutoMerging의 변형으로 보일 수 있다. 규칙 차이의 효과를 어블레이션으로 분리하지 않으면 "점진적 개선"으로 평가받는다.
- 2026년 LLM 없는 트리 논문들(SproutRAG, SCT)을 인용·비교하지 않으면 새로움 주장이 공격받는다. 최소한 관련 연구에서 차이를 명시해야 한다.
- 제목이 약한 문서(RIT-RAG가 지적)에서 구조 뼈대가 무너지면 임베딩 군집에만 기대게 된다. 이 경우 의미 청킹이 고정 청킹보다 일관되게 낫지 않다는 Qu 외의 결론에 부딪힐 수 있다.
- HiChunk의 Auto-Merge는 L1만 쓸 때 성능을 떨어뜨렸다. 거친 부모로 올라가는 것은 해가 될 수 있으므로, 우리 규칙에도 상한(최대 θ 크기)이 필요하다는 근거가 된다.

### Gaps
- SproutRAG 본문(기준선·데이터셋)을 확인해야 한다. 가장 큰 새로움 위협 후보다.
- 2026년 ACL/EMNLP 채택 논문 가운데 "hierarchical chunking" 키워드를 체계적으로 훑지 못했다.
- HIRO(질의 시점 트리 DFS 가지치기, 2024)는 원문을 확인하지 못했다. "질의 시점 계층 선택" 선행으로 인용할 가치가 있다.
