# SproutRAG · HiSem-RAG 정독 + LLM 없는 계층 트리 이웃 연구 + 우리 방향과 겹치는 점

조사일 2026-11-18. 표기: [본문 확인] = 이번 세션에서 전문(HTML 또는 PDF 전체)을 읽음. [미확인] = 전문에서 확인하지 못함(추정·2차 출처 포함).
원문 인용은 영어 그대로 따옴표 안에 둔다.

---

## 1. SproutRAG [본문 확인]

- 서지: Abaskohi, Laradji, West, Carenini. "SproutRAG: Attention-Guided Tree Search with Progressive Embeddings for Long-Document RAG". arXiv 2606.18381v1 (cs.CL, 2026-06-16). 소속은 UBC와 ServiceNow Research. 원문 https://arxiv.org/html/2606.18381
- 발표처: arXiv abs 페이지에 학회 정보(comments/journal-ref)가 없다. **학회 채택은 [미확인]**이다. 본문에 Limitations 절이 있는 것으로 보아 ACL 계열 형식이다.
- 코드: "Code is available on GitHub"라고만 적혀 있다(링크 대상 [미확인]).

### 트리 구축(색인 시점)
- 입력: 문서를 "chunks of up to two sentences"로 자른다. 이 문장 청크가 잎이다.
- 신호: **학습된 문장 사이 attention**이다. SLLM(SentenceVAE 기반 1.3B "Sentence-level LLM", An et al. 2024)에 문서 전체를 넣고, 모든 층·헤드의 문장×문장 attention 행렬을 얻는다. 학습 가능한 스칼라 α_{l,h}를 softmax해 가중합 A를 만들고(식 1–2), 대칭화 M=(A+Aᵀ)/2를 쓴다(식 3).
- 병합: 상향식 **이진 트리**다. 매 단계 M이 가장 큰 활성 노드 쌍을 합친다. 부모 임베딩은 두 자식의 평균 e(p)=(e(u)+e(v))/2이고("progressive embedding"), 부모와 다른 노드의 관계는 M_pr = max(M_ur, M_vr)이다. 저자는 이것을 "single-linkage update"라고 부른다. **인접성 제약이 없다**. 문서 순서상 떨어진 문장끼리도 합쳐질 수 있다(Alg. 1에 연속성 조건 없음).
- 제목·서식·구조 단서는 쓰지 않는다. 임베딩 코사인 트리는 어블레이션(“Embedding-similarity tree”)에서 비교 대상으로만 등장한다.
- 학습: SLLM과 α를 함께 미세조정한다. L = L_ret + λ·L_attn(λ=0.1). L_ret는 질의–지문 대조 학습이다(지문은 문장 임베딩 평균, hard negative 사용). L_attn은 "the set of sentence pairs within a positive passage that jointly support the query"에 높은 상호 attention을 주도록 한다(식 11). 학습 데이터는 "30K query–passage examples sampled from CLaRa"이고, 3 epoch, AdamW, lr 2e-5(SLLM)/1e-3(α), 배치 32, τ=0.05이다.
- LLM 사용: 색인과 검색 모두에서 **생성형 LLM 호출이 없다**("requiring no external LLM calls at any stage"). 단, 1.3B SLLM 자체가 LLM 계열 인코더이고 학습이 필요하다. 재순위에는 Qwen3-Reranker-4B, 답 생성에는 Qwen3-8B를 쓴다.

### 질의 시점 검색
- 질의를 같은 SLLM으로 임베딩하고, 루트에서 시작해 **계층 빔 탐색**(빔 b=5)을 한다(식 7). 방문한 모든 노드 가운데 sim ≥ 학습된 임계 δ인 노드를 후보로 모으고(식 9), 재순위기로 top-k를 고른다. 후보에는 잎·내부 노드·서브트리가 섞인다.
- **잎에서 부모로 올라가는 방식이 아니라 루트에서 내려가는 하향식**이다. 토큰 예산 규칙도 없다. 평가에서는 "retrieved internal nodes are expanded into their underlying evidence units, with each contained unit counted toward the same top-k budget"으로 증거 단위 수를 맞췄다.

### 데이터셋·기준선·수치
- 검색 평가: SCI-DOCS, LegalBench-RAG, Dragonball, MS MARCO. 생성 평가: HotpotQA, WebQuestions, Dragonball. **Qasper·HiCBench·GovReport·LongBench 긴 문서 QA는 쓰지 않았다.** SCI-DOCS와 MS MARCO는 짧은 지문 위주다(부록 A.1도 "MS MARCO has shorter retrieval units"라고 적음).
- 기준선(검색): Dense X Retrieval, Meta-Chunking(PPL/MSP), MoC, **RAPTOR**, LightRAG, PropRAG, SAKI-RAG. 생성 쪽: GraphRAG, ReflectiveRAG, PageIndex, REFRAG. **HiChunk와 LumberChunker는 비교하지 않았고 인용도 없다.**
- 지표: Recall, Precision, IE = Recall×Precision을 @1/@3/@5에서 평균한다. 3회 평균이다.
- 표 1 IE(SproutRAG / 최강 기준선): Dragonball 39.05 / 30.99(MoC), SCI-DOCS 97.66 / 93.01(MoC), LegalBench-RAG 19.74 / 14.84(MoC), MS MARCO 55.53 / 48.70(SAKI-RAG). 향상 폭은 8.06·4.65·4.90·6.83점이고, 평균은 6.1**점**이다. 초록의 "6.1%"는 상대 %가 아니라 절대 점수 차의 평균으로 보인다(계산 결과 6.11).
- RAPTOR IE: Dragonball 13.49, SCI-DOCS 90.92, LegalBench 11.41, MS MARCO 41.12.
- 표 2 생성: HotpotQA F1 SproutRAG 76.47, PageIndex 79.36. WebQuestions 68.12 vs 70.81. **PageIndex(LLM 탐색)가 더 높다.** 비용은 Tok/Q 4,382 vs 24,620, 지연 193ms vs 2,847ms이다.
- 어블레이션(표 3, IE): 학습 안 함은 Dragonball 23.79 / LegalBench 12.53. "Embedding-similarity tree"는 32.32 / 16.06, "Uniform attention aggregation"은 30.15 / 15.51, "Leaf-only retrieval"은 31.83 / 16.80, "Greedy search"는 32.86 / 16.98이다. 전체(39.05 / 19.74)보다 모두 낮다. 곧 학습된 attention 트리 > 임베딩 트리이고, 내부 노드 검색이 도움이 된다는 것이 저자 주장이다.
- 비용: 학습과 실험 모두 "8 NVIDIA A100 80GB GPUs"에서 했다. 색인 시간은 보고하지 않았다 [미확인].
- 주의: 부록 B 본문에 "across all six benchmarks", "the gains from topic-guided retrieval"처럼 본 논문과 맞지 않는 문장이 있다(다른 원고에서 남은 문장으로 보임). 표 값의 ± 표준편차가 매우 작고 균일하다. 수치를 인용할 때는 신중해야 한다.

### 한계·향후 과제(원문)
- "First, the hierarchy is currently built as a binary tree, which may be restrictive when several sentences jointly form a coherent semantic unit and should be grouped together simultaneously. Multi-branch trees could better capture such many-to-many dependencies."
- "Second, SproutRAG requires an upfront training stage for the SLLM and attention aggregation weights. Although this is a one-time cost that transfers across datasets in our experiments, it is still more expensive than using an off-the-shelf retriever without adaptation."
- "Finally, tree construction is offline and fixed during retrieval. While this makes inference efficient and avoids rebuilding the index per query, it may be less flexible when queries require evidence reorganized by query-specific relevance."
- 향후 과제: "Future work can explore richer node composition functions beyond mean pooling, such as gated or attention-based composition, and dynamic tree adaptation or query-dependent traversal policies for complex multi-hop retrieval."

---

## 2. HiSem-RAG [본문 확인]

- 서지: Dongju Yang, Junming Wang (North China University of Technology). "HiSem-RAG: A Hierarchical Semantic-Driven Retrieval-Augmented Generation Method". *Applied Sciences* (MDPI) 2026, 16(2), 903. doi:10.3390/app16020903. 투고 2025-12-01, 수정 2026-01-01, **채택 2026-01-02**, 출판 2026-01-15. 동료심사 학술지이지만, 투고에서 채택까지 약 한 달이다.
- 원문 접근: mdpi.com은 자동 요청에 403을 준다. https://mdpi-res.com/d_attachment/applsci/applsci-16-00903/article_deploy/applsci-16-00903.pdf 로 PDF 전문(24쪽)을 받았다. arXiv·ACL Anthology에는 없다.
- 코드: https://github.com/CharmingDaiDai/HiSem-RAG

### 트리 구축(색인 시점)
- **"제목 트리 + 의미 군집"이 아니다.** 트리는 **Markdown 문서의 다단계 제목**을 파싱해서 만든다("we parse the multi-level title structure of documents to transform them into tree structures"). 임베딩 군집으로 트리를 만드는 단계는 없다. 저자는 "a hybrid approach that combines hierarchical modeling and semantic chunking"이라고 썼지만, 실제 분할은 Lmax(1,024토큰)를 넘는 노드를 "recursive character-splitting strategy, using sentence and paragraph boundaries"로 자식 노드로 나누는 것뿐이다.
- 다분기(multi-way) 트리다. 절·소절·문단 수가 그대로 분기 수가 된다.
- 노드 필드: id, parent_id, 제목 경로 T_path(루트→현재 제목 연결), index, 핵심어 K, 요약 S, 원문(비잎은 빈 값), children.
- **색인 시점에 LLM을 쓴다**(GLM-4-flash). (1) 노드마다 (K,S)=LLM(P, content). (2) 상향 집계 (K_agg,S_agg)=LLM(P_agg, 자식들의 (제목,K,S)). (3) 하향 정보는 LLM 없이 T_path를 붙인다. 이것을 "Bidirectional Semantic Enhancement"라고 부른다.
- 학습은 없다. 임베딩은 BGE-M3다.

### 질의 시점 검색
- **루트에서 내려가는 재귀 탐색**이다. 각 층에서 sim(q,n)=cos(Embed(q), Embed(T_path+K+S))를 계산한다. 층별 적응 임계값 θ_raw = β·s_max − (1−γ·CV)·(s_max−μ)를 넘는 노드만 다음 층으로 내려가고, 잎에 닿으면 결과에 넣는다(Alg. 2).
- 안전 장치: θ_min=0.3, 층당 k_max=7, 전체 최대 15개. β=0.9, γ=0.8.
- 생성에 넣는 문맥은 "multi-level title path + index + original content"이다. 요약은 검색 키로만 쓰고 생성에는 원문을 쓴다.
- 토큰 예산을 직접 쓰는 규칙은 없다. 개수 상한(k_max, 15)만 있다. 잎→부모 병합도 없다.

### 데이터셋·기준선·수치
- EleQA(전력 분야 공개 데이터, 32,610 조항, 19,560 QA, 단일선택·빈칸·판단형)와 자체 제작 LongQA(문서 27개, 평균 478,983자, QA 279쌍. 사람 설계 → LLM 보조 → 전문가 검토).
- 기준선: BM25, DPR, HyDE, Meta-Chunking, **RAPTOR**. **HiChunk·LumberChunker는 비교하지 않았다.** 생성 LLM은 GLM-4-flash, 임베딩은 BGE-M3로 통일했다.
- EleQA 전체 정확도: HiSem-RAG 82.00, RAPTOR 78.02, HyDE 76.96, Meta-Chunking 74.93, DPR 69.27, BM25 45.16. 초록의 "outperforming HyDE and RAPTOR by 5.04% and 3.98%"는 절대 %p 차이다.
- LongQA: ROUGE-L 0.599(RAPTOR 0.463, Meta-Chunking 0.508). BERT_F1 0.839, MRR@1/3/5 0.458/0.585/0.587(RAPTOR 0.372/0.480/0.509).
- 어블레이션: 의미 보강(제목 경로+요약)을 빼면 LongQA ROUGE-L 0.346, MRR@1 0.147로 가장 크게 떨어진다. 계층 색인을 빼면(고정 창) 0.459/0.333, 적응 임계를 빼면 0.501/0.383이다.
- 비용: EleQA 전체 토큰을 비교했다(그림 3, 단위 1만 토큰). HiSem-RAG 5,272, 층당 고정 3개 5,920, DPR(5) 4,691이다. 저자 주장은 고정 top-k 대비 약 11% 절감이다. 색인 시점 LLM 호출 비용·시간은 보고하지 않았다 [미확인]. 하드웨어는 A800 80GB 1장이다.
- 주의: β·γ 민감도는 "detailed sensitivity curves are omitted for brevity"라며 생략했다. 통계 검정은 없다.

### 한계·향후 과제(원문)
- 7.4절: "While HiSem-RAG excels with structured documents, it currently relies on explicit markers (e.g., headings). In scenarios with implicit or noisy structures, performance may degrade. However, as noted in future work, this can be mitigated via an “Implicit Structure Induction” pipeline. Semantic segmentation algorithms can identify logical boundaries in unstructured text, and LLMs can generate synthetic hierarchical titles, transforming implicit semantics into the explicit structure HiSem-RAG requires."
- 향후 과제: "(1) Unstructured Text Adaptation: Developing implicit structure recognition algorithms to apply HiSem-RAG to texts without explicit headings (e.g., chat logs or flat reports). (2) Multimodal Integration: Extending the hierarchical index to include images and tables, which are prevalent in technical manuals. (3) Lightweight Enhancement: Investigating the use of smaller, distilled models for the semantic enhancement step to further reduce the offline indexing cost."
- 7.2절 RAPTOR 대비 주장: "“following the author’s logic” is often more effective and computationally cheaper than “rediscovering logic via clustering” for professional manuals."

---

## 3. 가장 가까운 이웃 연구

신뢰도 표기: [동료심사] = 학회·학술지 게재 확인. [arXiv] = 동료심사 전 또는 확인 못 함.

### 3.1 SAKI-RAG (Tao, Xing, Li, Xu; EMNLP 2025 main, pp. 1195–1213) [동료심사][본문 확인]
SproutRAG의 직접 선행 연구이고, SproutRAG가 "closest baseline"이라고 부른다. 같은 1.3B SLLM(SentenceVAE)에 문서를 넣고 모든 층·헤드 attention을 **균등 평균**해(식 3) 문장마다 관련 문장 목록을 메타데이터로 저장한다. **트리는 만들지 않는다**(쌍 단위 확장). 질의 시점에는 BGE-M3 top-k → 관련 문장을 이어 붙여 확장 → **LLM(Qwen-max)이 "1/0" 관련성 판정** → bge-reranker-large 순서다. 따라서 LLM이 질의 시점에 들어간다. 데이터는 Dragonball(Finance), SQuAD, NFCorpus, SCI-DOCS를 문서 길이로 거른 것이고(평균 2.3k–11.4k), 청크는 두 문장 단위다. 기준선에는 RAPTOR·LightRAG·Meta-Chunking이 있고 HiChunk·LumberChunker는 없다. 한계(원문): "(1)When processing the attention contribution matrix, we didn’t distinguish the importance of each layer’s contributions and simply averaged them."와 "(2)Our Chunk-Relation Model ... is limited to chunks within the same document." 이 (1)을 SproutRAG가 학습된 가중합으로 해결했다.

### 3.2 NavTree — "Tree Navigation Without LLM Summaries: A Matched-Cost Study of Hierarchical Retrieval for Long-Document QA" (Jayraj, Goyal, Goyal; BITS Pilani; arXiv 2610.06902, 2026-09-30) [arXiv][본문 확인]
트리는 **의미 신호 없이 위치만으로 만든 결정적 균형 이진 세그먼트 트리**다. 약 100토큰 문장 인식 청크가 잎이고, 내부 노드는 후손의 대표 문장을 이어 붙인 텍스트와 그 임베딩이다. **색인 LLM 호출 0회**다. 질의 시점에는 FAISS top-K_ℓ(10) 잎을 닻으로 삼아 루트→닻 경로의 합집합(Steiner mask)만 남긴다. 루트에서 BM25+dense 혼합 점수로 frontier를 펼치고(α=0.35) **잎만 반환**한다(내부 노드는 라우팅 전용). 남는 예산은 평탄 top-k로 채운다. **토큰 예산 B를 명시적으로 쓴다**(256/512/1024/2000). 데이터셋은 QuALITY(2,086), **QASPER(150편, 519문항)**, NarrativeQA-summary, LongBench-SD, HotpotQA·2WikiMQA·MuSiQue·NarrativeQA 전권(LongBench 형식)이다. 기준선은 BM25, SBERT, DPR, Hybrid, RAPTOR-Extractive(추출 요약으로 비용 맞춤), 추상 요약 RAPTOR(gpt-4o-mini·gpt-4o)이고, **HiChunk·LumberChunker는 없다**. 결과: QuALITY@1024/2000에서 RAPTOR-Ext보다 +4.4/+5.4점(p<1e-7)이고, 최강 평탄 Hybrid와는 동률이다. QASPER@256/512에서는 SBERT-flat이 오히려 유의하게 이긴다. 2WikiMQA에서만 BM25를 유의하게 이겼다. 핵심 분석은 "token-packing effect"다. 요약 노드는 노드 하나만 보면 유용하지만(55.7% vs 50.4%), 여러 청크가 들어가는 예산에서는 같은 내용을 중복해 다른 서브트리의 잎을 밀어낸다. 한계(원문): "All datasets are English text; we have not tested non-English morphology or non-text modalities."와 "a decisive decomposition is left for future work." 본문에 "responsible NLP checklist"라는 언급이 있어 ARR 투고로 보이지만 채택 여부는 [미확인].

### 3.3 Semantic Compression Trees (Farooq; Sprouts.ai / NIT Srinagar; arXiv 2608.21610, 2026-08) [arXiv, 단독 저자][본문 일부 확인: 초록·4.1절·한계·향후 과제]
트리는 **문서 제목(H1–H6) 또는 PDF 글꼴 크기**에서 만든다("The tree is derived from the document’s own headings"). 각 노드에는 부모 대비 "semantic residual"만 저장한다. 압축기는 바꿔 끼울 수 있고, 추출식은 LLM 0회, LLM 압축기도 선택할 수 있다. 질의 시점에는 루트에서 고정 폭 빔으로 내려가며 유사도 하한에서 멈춘다. QASPER 50편 173문항에서, 문서가 주어지면 F1 0.274로 dense 0.277과 비슷하고(p=0.37) 문맥 토큰이 30% 적다. 그러나 **하향 탐색은 실패**한다. 트리 없이 같은 잔차를 평탄 검색해도 같고(p=0.27), 문서 선택 정확도는 20.2%로 평탄 검색 39.3%보다 낮다. 한계(원문): "QASPER papers are close to a best case: explicit, consistently nested sections. Even here, 28 of 50 papers have no subsections at all". 향후 과제(원문): "Hybrid retrieval: select passages flat, then descend within the selected document, keeping the residual representation and discarding top-down routing." HiChunk·RAPTOR·LumberChunker와의 직접 비교 여부는 [미확인](본문 전체 표는 확인하지 않음).

### 3.4 Tree-Based Text Retrieval via Hierarchical Clustering (Yu & Tsai, 국립정치대; arXiv 2506.13607, 2025-06) [arXiv][본문 확인]
청크(LangChain 200자, 중첩 40)를 multilingual-e5-large로 임베딩하고, **코사인 single-linkage 응집 군집**으로 코퍼스 전체에 이진 덴드로그램을 만든다. 내부 노드 벡터는 군집 평균이고, 인접성 제약은 없다. "entirely avoiding LLM involvement in the structure-building process"라고 밝혔다. 질의 시점에는 BFS로 전체 노드 가운데 질의와 코사인이 가장 가까운 노드 하나를 찾고, 그 서브트리의 모든 잎을 반환한다. 이렇게 k를 정하지 않아도 된다. 선택 사항으로 LLM(CoT) 질의 재작성과 서브트리 안 MIPS 재정렬이 있다. 평가는 대만 민법·토지법 질의를 변호사 2명이 채점한 것과 recall 가중 F(β=4)이다. 기준선은 평탄 내적 검색뿐이고 RAPTOR·HiChunk 비교는 없다. 한계는 법률 추론 깊이 부족 등 도메인 측면이다. 규모가 작고 동료심사 여부가 [미확인]이라 신뢰도는 낮다.

### 3.5 TreeSeg (Gklezakos, Misiak, Bishop; Augmend; arXiv 2407.12028, 2024-06) [arXiv][본문 확인]
RAG는 아니지만 **LLM·학습 없이 임베딩만으로 다층 트리를 만드는** 대표 방법이다. 발화 블록(현재+이전 W개)을 임베딩하고(ADA), **분할(divisive) 군집**으로 연속 구간을 두 덩어리로 재귀 분할해 **이진 분할 트리**를 만든다. 손실은 좌우 구간 평균까지의 제곱오차 합이고, 최소 구간 크기 M을 둔다. 문서 순서(연속성)를 지킨다. ICSI, AMI, TinyRec(자체 21개)에서 층별 Pk/WinDiff로 BertSeg·HyperSeg를 이겼다. 수치는 llm_free_segmentation.md에 정리돼 있다. 한계(원문): "Another limitation is the lack of comparison with M3Seg"와 "our restricted focus on ADA embeddings". 향후 과제(원문): "utilizing the structure of the generated partition in downstream tasks such as summarization ... or knowledge extraction."

### 3.6 TocBERT (Saleh, Baghdadi, Paquelet; b-com 연구소; arXiv 2406.19526, 2024-06, 6쪽) [arXiv, 게재처 미확인][본문 확인]
**서식 없는 평문에서 제목·소제목을 의미 표현으로 검출**하는 비생성형 인코더다. 이 점이 우리 "의미적 제목 검출"과 가장 직접 겹친다. 과제는 NER(I-title / I-Stitle / O, 2단계 계층)이다. Bio-ClinicalBERT를 MIMIC-III 퇴원 요약(약 6만 건)에서 미세조정했다. 학습 라벨은 **정규식 규칙(TocRegex 12개 패턴)으로 자동 생성한 뒤 사람이 큐레이션**한 약지도 라벨이다(384단어 창 144,000개, A100에서 20 epoch, 약 17시간). 평가는 사람 주석 250건이다. 계층 분할 F1은 TocBERT 0.728 vs TocRegex 0.606이고, 선형(제목 여부만) F1은 0.846 vs 0.845로 비슷하다. 저자 해석(원문): "TocBERT is completely based on the semantic representation of titles and their context. It doesn’t depend on the existence of visual aspects like newlines and colons." 추론 시간은 문서당 195ms(정규식 87ms)이다. RAG 평가는 없다. 향후 과제는 제목 임베딩으로 주제 온톨로지를 만드는 것이다.

### 3.7 DocHieNet / DHFormer (Xing 외, Zhejiang Univ.·Alibaba; EMNLP 2024 main, pp. 1129–1142) [동료심사][본문 확인: 방법·한계. 수치는 structure_recovery.md에 기존 확인분]
**비생성형 텍스트-레이아웃 인코더(LayoutLMv3/GeoLayoutLM 등) + 전역 레이아웃 요소 디코더 + 관계 예측 헤드**로 다중 페이지 문서의 계층(부모–자식 관계)을 예측한다. 청크 단위 sparse attention과 페이지·요소 내부 위치 임베딩으로 긴 문서를 처리한다. 데이터는 1,673문서(최대 50쪽), 학습 1,512 / 평가 161이다. 입력이 레이아웃(좌표)이라 평문 전용은 아니다. 다만 텍스트만 쓰는 XLM-RoBERTa 인코더로도 F1 69.13 / TEDS 50.61이 나왔다(멀티모달 최고 77.82 / 57.64). GPT-4-turbo(ICL)와 미세조정 Llama2보다 높았다. RAG 평가는 없다. 한계(원문): "while the dataset includes a vast array of document types and layouts, it may not encompass all possible variations seen in the wild."

(참고: Yu et al. 2023 EMNLP, Koshorek 2018, HRDoc 2023 같은 지도 분할·구조 복원은 2024 이전이라 이 목록에서 뺐다. llm_free_segmentation.md와 structure_recovery.md를 보면 된다.)

---

## 4. 비교 요약표

| 연구 | 트리 신호 | 분기 | 연속성 유지 | 색인 LLM | 질의 LLM | 질의 방식 | 예산 규칙 | Qasper/HiCBench | HiChunk·RAPTOR·Lumber 비교 |
|---|---|---|---|---|---|---|---|---|---|
| SproutRAG | 학습된 SLLM attention | 이진 | 아니오 | 없음(학습된 1.3B 인코더) | 없음(재순위기만) | 루트 빔 하향 + 임계 δ | 없음(증거 단위 k) | 아니오 | RAPTOR만 |
| HiSem-RAG | Markdown 제목 + 글자수 분할 | 다분기 | 예 | **있음**(요약·핵심어) | 생성만 | 루트 하향 + 층별 적응 임계 | 개수 상한 | 아니오 | RAPTOR만 |
| SAKI-RAG | SLLM attention 평균(쌍) | 트리 없음 | - | 없음 | **있음**(관련성 필터) | 평탄+확장+LLM 필터 | 없음 | 아니오 | RAPTOR |
| NavTree | 위치만(균형 세그먼트 트리) | 이진 | 예 | 없음 | 없음 | 닻 잎 → 루트에서 하향 frontier, 잎만 반환 | **토큰 예산 B** | QASPER(150편) | RAPTOR(추출·추상) |
| SCT | 제목·글꼴 | 다분기 | 예 | 선택(추출=0) | 없음 | 루트 빔 하향(실패 보고) | 하한 | QASPER(50편) | [미확인] |
| 대만 법령 | 임베딩 single-linkage | 이진 | 아니오(코퍼스 단위) | 없음 | 선택(질의 재작성) | 최근접 노드 하나 → 서브트리 전체 | 없음 | 아니오 | 없음 |
| TreeSeg | 임베딩 분할 군집 | 이진 | 예 | 없음 | - | (RAG 아님) | - | 아니오 | - |
| TocBERT | BERT NER 제목/소제목 | 2단계 | 예 | 없음 | - | (RAG 아님) | - | 아니오 | - |
| DocHieNet | 레이아웃+텍스트 인코더 | 다분기 | 예 | 없음 | - | (RAG 아님) | - | 아니오 | - |

---

## 5. 우리 방향과 겹치는 점

우리 방향: "LLM 없이, 주로 임베딩 의미 신호로 만든 다층 문서 트리. 제목 비슷한 신호는 서식 휴리스틱이 아니라 의미로 검출. 질의 시점에는 검색된 잎에서 토큰 예산 안에서 부모로 올라감. HiCBench/Qasper에서 HiChunk와 비교."

### 겹침(새로움 주장에서 빼거나 인용해야 할 부분)
1. **"LLM 없이 다층/계층 트리 구축" 자체**: SproutRAG(색인·질의 모두 LLM 호출 없음, 학습 필요), NavTree(색인 LLM 0회), SCT(추출 압축기면 LLM 0회), 대만 법령 군집, TreeSeg가 이미 있다. 단독으로는 새롭지 않다.
2. **"임베딩·의미 신호로 트리 만들기"**: 대만 법령(코사인 single-linkage), TreeSeg(임베딩 분할 군집, 연속성 유지 이진 트리)가 정확히 이 범주다. SproutRAG는 attention이 임베딩 트리보다 낫다는 어블레이션까지 냈다. 그래서 **"임베딩 트리 < 학습된 attention 트리"라는 반대 증거**(Dragonball IE 32.32 vs 39.05)가 이미 있다. 리뷰어가 물을 가능성이 높다.
3. **"제목 비슷한 신호를 서식 없이 의미로 검출"**: TocBERT(평문에서 BERT로 제목/소제목 2단계 검출, 규칙 라벨로 약지도)가 직접 선행이다. DocHieNet은 텍스트 전용 인코더로도 계층 관계가 상당 부분 복원됨을 보였다. HiSem-RAG는 이 방향을 **향후 과제로 명시**했다("Implicit Structure Induction ... Semantic segmentation algorithms can identify logical boundaries ..., and LLMs can generate synthetic hierarchical titles"). 곧 "제목 없는 텍스트로 구조 트리 RAG를 확장"하는 동기는 남이 이미 적어 둔 것이다(대신 우리가 그 공백을 메운다고 인용할 수 있음).
4. **"질의 시점 입도 선택 + 예산"**: NavTree는 토큰 예산 B 안에서 트리를 써서 잎을 고른다(단, 하향 frontier이고 잎만 반환). HiSem-RAG는 층별 적응 임계로 "부모 아래 관련 청크 묶음 전체"를 가져온다(그림 1의 "Adaptive Scope"). SproutRAG는 내부 노드(=부모 범위)를 직접 반환한다. HiChunk Auto-Merge(기존 노트)는 우리 방식과 같은 "잎→부모 병합 + 토큰 예산"이다. **가장 크게 겹치는 것은 HiChunk 자체**다.
5. **평가 데이터 Qasper**: NavTree(QASPER 150편)와 SCT(QASPER 50편)가 이미 LLM 없는 트리를 QASPER에서 평가했다. 우리 Qasper 결과는 이 두 편과 비교·인용해야 한다.

### 아직 겹치지 않는 부분(이번 조사 범위 기준)
- **HiChunk와 HiCBench에서 동일 조건으로 정면 비교한 LLM 없는 트리**는 찾지 못했다. SproutRAG·HiSem-RAG·NavTree·SCT·SAKI-RAG 모두 HiChunk를 비교하지 않았고, HiCBench를 쓰지도 않았다. LumberChunker도 아무도 비교하지 않았다.
- **잎에서 위로 올라가는(bottom-up climbing) 질의 시점 규칙**: SproutRAG, HiSem-RAG, NavTree, SCT, 대만 법령 모두 **루트에서 내려가는** 방식이다. SCT는 하향 탐색이 실패한다고 직접 보고했고, NavTree도 평탄 top-k 닻으로 탐색 공간을 제한해야 했다. "평탄 검색 잎 → 예산 안에서 부모로 올라가기"는 HiChunk Auto-Merge(LLM 트리)와 LlamaIndex AutoMerging(고정 크기 트리)만 있다. 이 둘과의 차이(의미 트리 + 관련도·크기 규칙)를 어블레이션으로 보여야 한다.
- **연속성을 지키는 다분기 의미 트리 + 의미적 제목 검출의 결합**: SproutRAG는 비연속·이진이고, 저자 스스로 다분기를 향후 과제로 적었다. TreeSeg는 이진이고 RAG 평가가 없다. TocBERT는 트리 RAG가 없다. HiSem-RAG는 명시적 제목에 의존한다.
- **학습도 생성형 LLM도 없는 구성**: SproutRAG는 학습(30K 쌍, A100×8)이 필요하다. 학습 없는(또는 소형 인코더만 쓰는) 쪽은 비용 우위를 주장할 수 있다.

### 리뷰어 공격 예상과 대비
- "SproutRAG가 임베딩 트리 < attention 트리를 보였다" → 같은 조건에서 임베딩 트리가 HiChunk(LLM) 대비 어디까지 오는지가 우리 질문이라는 점을 분명히 하고, SproutRAG를 관련연구에 넣는다(그 벤치마크는 짧은 지문 위주이고 HiChunk 비교가 없다는 점도 함께).
- "NavTree가 보였듯 트리는 평탄 Hybrid와 동률일 뿐" → 평탄 BM25+dense 혼합 기준선을 반드시 넣는다(NavTree 결과상 가장 강한 기준선).
- "제목 의미 검출은 TocBERT가 했다" → TocBERT는 의료 단일 도메인·지도 미세조정·RAG 미평가다. 차별점은 범용 문서, 학습 없음 또는 약지도, RAG 하류 평가다.

---

## 부록: 출처 링크
- SproutRAG: https://arxiv.org/abs/2606.18381 (HTML v1 전문)
- HiSem-RAG: https://doi.org/10.3390/app16020903 (PDF: mdpi-res.com 경로), 코드 https://github.com/CharmingDaiDai/HiSem-RAG
- SAKI-RAG: https://aclanthology.org/2025.emnlp-main.63/
- NavTree: https://arxiv.org/abs/2610.06902
- Semantic Compression Trees: https://arxiv.org/abs/2608.21610
- Tree-Based Text Retrieval via Hierarchical Clustering: https://arxiv.org/abs/2506.13607
- TreeSeg: https://arxiv.org/abs/2407.12028
- TocBERT: https://arxiv.org/abs/2406.19526
- DocHieNet: https://aclanthology.org/2024.emnlp-main.65/
