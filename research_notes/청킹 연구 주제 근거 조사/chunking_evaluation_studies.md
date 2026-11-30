# RAG 청킹 전략 실증·평가 연구 (2024–2026): 결론과 남은 문제

> 조사 방법: arXiv HTML 원문과 Chroma 기술 보고서 원문을 WebFetch로 읽고 인용을 뽑았다(2026-11-18).
> 주의: 인용문은 WebFetch 요약 모델이 원문에서 뽑아낸 것이다. 논문에 넣기 전에 원문과 한 번 더 대조할 것.
> "(요약)"이라고 표시한 항목은 원문 문장이 아니라 바꿔 쓴 설명이다. "미검증"이라고 표시한 항목은 검색 요약에서만 확인했다.

## 질문 1. 구조 인식 청킹은 언제 도움이 되고 언제 손해인가, 문서 종류에 따라 달라지는가

### 요점
"모든 경우에 가장 좋은 청커는 없다"는 결론이 연구들에 공통으로 나온다. 코퍼스 수준 검색에서는 단순한 구조 기반 분할(문단, 고정 크기)이 LLM·의미 기반 분할과 비슷하거나 더 낫다. 결과의 순위는 데이터셋·도메인·작업(코퍼스 검색인지 문서 안 검색인지)·임베딩 모델에 따라 바뀐다. 의미 분할이 이기는 경우는 주로 주제를 인위로 섞은(stitched) 합성 문서였다.

### 인용한 발견

**Qu, Tu, Bao — "Is Semantic Chunking Worth the Computational Cost?" (arXiv 2410.13070, Findings of NAACL 2025, pp. 2155–2177)**
- 게재처 확인: Findings of NAACL 2025, DOI 10.18653/v1/2025.findings-naacl.114 — [ACL Anthology](https://aclanthology.org/2025.findings-naacl.114)
- 초록: "the computational costs associated with semantic chunking are not justified by consistent performance gains" — [arXiv HTML](https://arxiv.org/html/2410.13070)
- 4.2절: 고정 크기 청커는 "excelling on non-stitched datasets"; 의미 청커가 앞선 것은 합성 문서였고, 저자들은 실제 문서에 대해 "the topics in a document may not be as diverse as in our artificially noisy, stitched data"라고 설명한다 — [arXiv HTML](https://arxiv.org/html/2410.13070)
- 4.3절(근거 검색): "the performance differences between the Fixed-size Chunker and the two semantic chunkers were minimal" — [arXiv HTML](https://arxiv.org/html/2410.13070)
- 4.4절(답 생성): 차이가 거의 없음(표 3) (요약) — [arXiv HTML](https://arxiv.org/html/2410.13070)
- ACL 요약: 의미 청킹의 장점은 "highly task-dependent and often insufficient to justify the added computational costs" — [ACL Anthology](https://aclanthology.org/2025.findings-naacl.114)
- 데이터: BEIR의 짧은 문서를 이어 붙인 합성 문서(Miracl, NQ, Scidocs, Scifact, BioASQ, NFCorpus; 부록 C "Each stitched document contains approximately 100 sentences"), 원래 긴 문서(HotpotQA, MSMARCO, ConditionalQA, Qasper), RAGBench(ExpertQA, DelucionQA, TechQA). 모두 일반 텍스트이고 PDF·docx 같은 형식 차이는 다루지 않는다 — [arXiv HTML](https://arxiv.org/html/2410.13070)

**Zhou, Wang, Koopman, Zuccon — "Beyond Chunk-Then-Embed: A Comprehensive Taxonomy and Evaluation of Document Chunking Strategies for Information Retrieval" (arXiv 2602.16974, 2026-02-19, 프리프린트)**
- 초록: "simple structure-based methods outperform LLM-guided alternatives for in-corpus retrieval" — [arXiv HTML](https://arxiv.org/html/2602.16974v1)
- 4.2절: 구조 기반 방법끼리는 "the differences are negligible". LumberChunker는 "shows high variance across datasets"이고, 구조 기반 방법과 "only matches, not exceeds"(Finding 3) — [arXiv HTML](https://arxiv.org/html/2602.16974v1)
- 4.3절: "Segmentation methods do not generalize across retrieval tasks." 요약은 "For in-document retrieval, use LumberChunker" — [arXiv HTML](https://arxiv.org/html/2602.16974v1)
- 초록/4.4절: 문맥화(late) 청킹은 "improves in-corpus effectiveness but degrades in-document retrieval". "Large relative gains do not guarantee high absolute effectiveness"(Finding 2) — [arXiv HTML](https://arxiv.org/html/2602.16974v1)
- 도메인 의존: LumberChunker는 TREC-COVID에서 가장 좋지만 ArguAna·FiQA에서는 순위가 낮다. 원인은 "argumentative or conversational text where topic boundaries are less defined"(Finding 3). FiQA에 대해서는 "semantic boundaries do not align well with this corpus of financial forum discussions"(4.4절) — [arXiv HTML](https://arxiv.org/html/2602.16974v1)
- 구조 분할의 장점: 문단 분할은 "respects the author's intended structure at no additional processing cost"(2.1.1절). 고정 크기는 "can arbitrarily split coherent sentences or concepts" — [arXiv HTML](https://arxiv.org/html/2602.16974v1)
- 비용: LumberChunker는 1.11 docs/s, 문단 분할은 1,854 docs/s(4.2절, SciDocs에서만 측정) — [arXiv HTML](https://arxiv.org/html/2602.16974v1)
- 데이터: 문서 안 검색은 GutenQA("100 classic literary works and 3,000 question-answer pairs"), 코퍼스 검색은 BEIR 6종(FiQA, ArguAna, SciDocs, TREC-COVID, SciFact, NFCorpus). BEIR 6종을 고른 이유는 "the corpus sizes are sufficiently compact to make evaluation of computationally intensive LLM-guided methods feasible"(3.3.2절) — [arXiv HTML](https://arxiv.org/html/2602.16974v1)

**Shaukat, Adnan, Kuhn — "A Systematic Investigation of Document Chunking Strategies and Embedding Sensitivity" (arXiv 2603.06976, 2026-03-07, University of Canberra)**
- 결과: "Paragraph Group Chunking (PGC) achieved the highest mean nDCG@5". PGC 0.459, DFC(동적 토큰 크기) 약 0.441, 고정 글자 수 청킹이 최하위(0.244) — [arXiv HTML](https://arxiv.org/html/2603.06976)
- 결론: "No single chunking strategy is universally optimal." 도메인별로 DFC는 Biology·Physics·Health에서, PGC는 Legal·Maths에서 1위 — [arXiv HTML](https://arxiv.org/html/2603.06976)
- 초록: "Larger embedding models yield higher absolute scores but remain sensitive to suboptimal segmentation" — [arXiv HTML](https://arxiv.org/html/2603.06976)
- 데이터: UltraDomain 6개 도메인(Biology, Maths, Physics, Health, Legal, Agriculture). 도메인을 고른 기준은 구조 다양성: "highly formal and hierarchical texts (e.g. legal and mathematical documents)"부터 개념이 촘촘한 기술 서술까지. 텍스트 코퍼스만 쓰고 PDF·HTML·표 형식은 다루지 않는다. 검색 요약에 따르면 전략 36개와 임베딩 모델 5개를 비교했다(미검증) — [arXiv HTML](https://arxiv.org/html/2603.06976)

**Bhat, Rudat, Spiekermann, Flores-Herr — "Rethinking Chunk Size for Long-Document Retrieval: A Multi-Dataset Analysis" (arXiv 2505.21700, 2025-05, Fraunhofer)**
- 초록: "smaller chunks (64-128 tokens) are optimal for datasets with concise, fact-based answers". 결론에서 큰 청크는 "necessary for datasets with long, dispersed answers" — [arXiv HTML](https://arxiv.org/html/2505.21700v2)
- 4.2절: "The impact of chunk size varies significantly across datasets due to differences in document structure, question complexity, answer locality and other factors." — [arXiv HTML](https://arxiv.org/html/2505.21700v2)
- 4.3절: "chunking effectiveness is model-dependent". Snowflake는 "performs better with smaller chunks, excelling at fine-grained, entity-based matching"이고, Stella는 큰 청크에서 이득 — [arXiv HTML](https://arxiv.org/html/2505.21700v2)
- NarrativeQA에서는 64토큰일 때 recall@1이 4.2%(검색 요약, 미검증) — [arXiv](https://arxiv.org/abs/2505.21700)
- 데이터: NarrativeQA, NQ, NewsQA, COVID-QA, TechQA, SQuAD. 뒤의 네 개는 이어 붙인 합성 문서. 분할은 LlamaIndex TokenTextSplitter, 크기는 64~1024 토큰 — [arXiv HTML](https://arxiv.org/html/2505.21700v2)

**Merola, Singh — "Reconstructing Context: Evaluating Advanced Chunking Strategies for RAG" (arXiv 2504.19754, 2025-04, Bologna; ECIR 2025 KEIR 워크숍 대상, 프리프린트)**
- "contextual retrieval preserves semantic coherence more effectively but requires greater computational resources"; "Late chunking offers a more computationally efficient solution" — [arXiv HTML](https://arxiv.org/html/2504.19754)
- late chunking은 "does not consistently outperform the Early approach across all models and datasets". NFCorpus에서 BGE-M3를 쓰면 early 방식이 더 좋았다 — [arXiv HTML](https://arxiv.org/html/2504.19754)
- 데이터: NFCorpus(의학, 일부만 사용), MS MARCO(짧은 패시지). 질의 1,000개와 문서 약 5,000개, RQ2는 질의 50개 — [arXiv HTML](https://arxiv.org/html/2504.19754)

**Smith, Troynikov — Chroma 기술 보고서 "Evaluating Chunking Strategies for Retrieval" (2024-07-03, 동료 심사 없음)**
- "the choice of chunking strategy can have a significant impact on retrieval performance". 휴리스틱 청커는 "often perform well in practice when parametrized appropriately" — [Chroma](https://www.trychroma.com/research/evaluating-chunking)
- "The ClusterSemanticChunker, with a max chunk size set to 400 tokens, achieves the second highest recall of 0.913". LLM 청커의 recall은 0.919 — [Chroma](https://www.trychroma.com/research/evaluating-chunking)
- 데이터: "five diverse corpora ... a mix of both clean and messy text sources"(연두교서, Wikitext, Chatlogs, Pubmed, ConvFinQA). 질의는 LLM이 합성 — [Chroma](https://www.trychroma.com/research/evaluating-chunking)
- 최적 전략은 임베딩 모델에 따라 다르다: all-MiniLM-L6-v2에서는 "for smaller context, overlapping chunks are necessary for high recall" — [Chroma](https://www.trychroma.com/research/evaluating-chunking)

**Śmigielski 외 — "Chunking Methods on Retrieval-Augmented Generation – Effectiveness Evaluation Against Computational Cost and Limitations" (arXiv 2606.00881, 2026-05-30, Wrocław; 검색 요약상 KES 2026, 미검증)**
- Recursive Semantic과 Fixed-size가 "offering the best trade-off between stability and retrieval effectiveness". 생성에서 Fixed-size는 "remains a solid baseline that is competitive with more complex approaches" — [arXiv HTML](https://arxiv.org/html/2606.00881)
- "more computationally expensive chunking methods do not yield meaningful effectiveness improvements". LumberChunker는 "is highly inconsistent" — [arXiv HTML](https://arxiv.org/html/2606.00881)
- "Results also vary strongly depending on document type and implementation constraints." — [arXiv HTML](https://arxiv.org/html/2606.00881)
- 데이터: GutenQA, LiteraryQA, NovelQA(소설), Qasper(절 구조가 있는 논문), TriviaQA, SQuAD, PoQuAD, NQ. 각 묶음을 "merged... into a single massive document"로 만든 스트레스 테스트. bge-m3 하나만 사용 — [arXiv HTML](https://arxiv.org/html/2606.00881)

**Jimeno Yepes 외 — "Financial Report Chunking for Effective RAG" (arXiv 2402.05131, 2024, Unstructured; 프리프린트) — 레이아웃 요소 기반 구조 청킹**
- 초록: 기존 방식은 "treats all texts as equal and neglects the information contained in the structure of documents". 제안법은 "yields the best chunk size without tuning" — [arXiv HTML](https://arxiv.org/html/2402.05131)
- 3.4절: "if a table element is found, a new chunk is started, preserving the entire table". 요소 주석은 비전 모델 Chipper에서 가져온다 — [arXiv HTML](https://arxiv.org/html/2402.05131)
- 5절: 고정 512토큰 청크는 "fail keep a coherent context in some cases"(원문 오타 그대로) — [arXiv HTML](https://arxiv.org/html/2402.05131)
- 데이터: SEC 재무 보고서 PDF(FinanceBench), 문서 80개·질문 141개 — [arXiv HTML](https://arxiv.org/html/2402.05131)

### 추론
- 구조 기반 분할이 유리한 조건: 작성자가 만든 문단·절 구조가 있고, 코퍼스 수준에서 검색하고, 비용을 따질 때(Zhou 외, Shaukat 외, Jimeno Yepes 외). 불리하거나 우위가 사라지는 조건: 주제 경계가 흐린 대화·논증 텍스트(Zhou 외 FiQA·ArguAna), 문서 안 검색(LumberChunker 우세).
- 의미 분할의 이득은 이어 붙인 합성 문서에서 부풀려진다(Qu 외). 그런데 Bhat 외와 Śmigielski 외도 합성·병합 문서를 쓴다. 따라서 "실제 문서 구조"에서 청커를 비교한 근거는 아직 부족하다.
- 검토한 연구는 모두 평문 텍스트이거나 이미 깨끗하게 정리된 코퍼스를 입력으로 쓴다(Jimeno Yepes 외만 PDF 레이아웃 요소를 쓰고, Chroma는 clean/messy만 구분). PDF·docx 같은 이질적인 형식과 파싱·구조 품질을 변인으로 둔 비교는 찾지 못했다.

### 공백
- 2024–2026년에 나온 RAG 청킹 전용 일반 서베이 논문은 검색으로 찾지 못했다. 가장 가까운 것은 Zhou 외(2602.16974)의 분류 체계+평가이고, 재무 도메인 PRISMA 체계적 문헌 고찰(16편)도 있다. 후자는 BINUS 페이지에서만 보았고 미검증이다 — [BINUS](https://research.binus.ac.id/airdc/?p=2987)
- Vectara와 NVIDIA의 청킹 벤치마크 블로그는 동료 심사도 arXiv도 아니어서 원문을 읽지 않았다. 다만 Vectara 블로그는 Qu 외 논문을 저자 측이 요약한 글이다.
- Gomez-Cabello 외(2025, Bioengineering 12(11):1194, 임상 의사결정 지원 청킹 비교)는 2606.00881에 인용된 것만 확인했다. 원문은 읽지 않았다.

## 질문 2. 청크 크기나 검색 토큰 예산을 통제했는가 (크기 혼동 변인에 대한 서술)

### 요점
방법 간 청크 크기나 검색 토큰 예산을 맞춘 연구는 없다. 대부분 top-k 청크 수만 고정한다. Zhou 외는 크기를 혼동 변인으로 명시하고 상관만 분석했다. Shaukat 외와 Śmigielski 외는 크기를 일부러 맞추지 않았다고 밝힌다. Bhat 외는 크기 자체가 결과를 크게 좌우한다는 것을 보여준다. 이것이 크기를 통제하지 않은 비교의 해석을 흔드는 근거가 된다.

### 인용한 발견
- Zhou 외 4.5절(RQ4)은 질문 자체를 "do effectiveness differences reflect segmentation quality, or merely chunk size?"로 세운다. 또 "treating an entire document as a single chunk guarantees retrieval for in-document settings"라고 쓴다. 청크 크기와 문서 안 검색 성능의 상관은 문단 r=0.57, 문장 r=0.52이고, 코퍼스 검색과는 r=0.08~0.18로 약하다. 크기는 통제하지 않고 상관으로만 분석했다. "the reasons for these method-specific patterns are unclear" — [arXiv HTML](https://arxiv.org/html/2602.16974v1)
- Qu 외: 고정 크기 청크는 문장 수로 정했다("based on a predefined or user-specified number of sentences per chunk", 2절). Breakpoint 청커는 "the number of chunks or chunk size is not tunable"(부록 B). 생성 입력은 "The top-5 retrieved chunks were used as input for the LLM"(3.3절). 부록 D는 "the number of retrieved chunks is fixed but the number of retrieved documents varies". 토큰 예산은 맞추지 않았다 — [arXiv HTML](https://arxiv.org/html/2410.13070)
- Shaukat 외: "Rather than normalising these effects away, we explicitly measure and analyse them." / "The average chunk length alone is therefore an incomplete predictor of performance." 한계 절에서 청킹이 인덱스 크기와 청크 수를 바꾸므로 의미 품질과 별개로 검색에 영향을 줄 수 있다고 인정한다(요약) — [arXiv HTML](https://arxiv.org/html/2603.06976)
- Śmigielski 외: "chunk sizes were not normalized across methods". 각 방법의 설계 가정을 존중하려고 일부러 맞추지 않았다. 생성 입력은 top-5이고 "with a restriction to 4,000 tokens" — [arXiv HTML](https://arxiv.org/html/2606.00881)
- Bhat 외: 고정 크기 청킹만 써서 크기 효과를 따로 떼어 보았다. 크기에 따라 성능이 크게 달라지고, 그 최적값이 데이터셋과 모델에 따라 다르다(4.2절, 4.3절 인용은 위). 청커 간 크기 통제는 다루지 않는다 — [arXiv HTML](https://arxiv.org/html/2505.21700v2)
- Chroma: 크기와 예산을 지표로 다룬다. 토큰 단위 IoU를 제안하고("We propose the token-wise Intersection over Union (IoU) metric"), Precision_Ω는 "an upper bound on token efficiency given perfect recall"이다. 크기 효과에 대해서는 "We speculate that recall could reach a maximum before relevant information is diluted within chunks"와 "chunks which are too small fail to capture necessary context"라고 쓴다. 결과는 "n=5 retrieved chunks" 기준이다. KamradtSemanticChunker는 "can lead to larger chunks in bigger corpora" — [Chroma](https://www.trychroma.com/research/evaluating-chunking)
- Merola·Singh: 고정 512글자 청크("equal-sized chunks with a predefined length of 512 characters")를 쓰고, 방법 간 토큰 예산은 통제하지 않는다 — [arXiv HTML](https://arxiv.org/html/2504.19754)
- Jimeno Yepes 외: 기준선은 128/256/512토큰이고, 요소 청크는 "smaller than 2,048 characters"이면 병합한다. 크기가 서로 다른 상태로 비교한다. 요소 청킹은 "achieves the highest retrieval scores with only half the number of chunks"(요약 표현) — [arXiv HTML](https://arxiv.org/html/2402.05131)

### 추론
- "같은 토큰 예산(청크 크기 분포나 검색 토큰 총량)을 맞춘 상태에서의 청커 비교"는 문헌의 분명한 빈칸이다. Zhou 외가 문제를 제기했지만 상관 분석에 그쳤고, 나머지는 크기를 정규화하지 않았다고 명시하거나 아예 언급하지 않는다. Bhat 외 결과를 보면 크기만 바꿔도 순위가 뒤집힐 수 있으므로, 크기를 통제하지 않은 우열 주장은 혼동될 수 있다.

### 공백
- 크기나 예산을 정확히 맞춘 실험 설계(예: 같은 평균 토큰 크기, 같은 검색 토큰 수)를 쓴 2024–2026년 청킹 비교 논문은 이번 조사에서 찾지 못했다(HiChunk 등 인접 연구는 이 조사 범위 밖).

## 질문 3. 연구들이 명시한 한계와 향후 과제 (이질적 형식·구조 품질, 비용-품질, LLM 없는 대안)

### 요점
명시된 향후 과제는 주로 평가 방법론이다. 실제 긴 문서, 사람 주석, 청크 단위 정답, 의미 기반 지표, 더 많은 임베딩 모델이 그것이다. 비용·강건성을 함께 보라는 요구는 Śmigielski 외에서 가장 강하다. 문서 유형을 다양하게 하라는 요구는 Śmigielski 외와 Jimeno Yepes 외에 있다. 하지만 이질적인 파일 형식(PDF/docx)이나 파싱·구조 품질에 대한 강건성을 평가하라는 명시적 요구는 어느 연구에도 없다.

### 인용한 발견
- Qu 외 한계 절: "the embeddings themselves remained context-free"; "Our synthetic documents had artificially high topic diversity due to random stitching"; "Further exploration of contextual embeddings is necessary before definitively concluding the limitations of semantic chunking." 초록은 "more efficient chunking strategies in RAG systems"를 요구한다. 실제 긴 문서, 청크 단위 관련성 라벨, 사람이 쓴 답이 필요하다고도 쓴다(요약). 비용을 제목에 걸었지만 시간이나 연산량은 측정하지 않았다(WebFetch 관찰, 확인 필요) — [arXiv HTML](https://arxiv.org/html/2410.13070)
- Bhat 외 5절: "Future work should incorporate semantic-aware evaluation metrics". 내재적 청크 응집도 지표와 더 포괄적인 데이터셋, 검색 특화 임베딩을 요구한다(요약). 한계로 고정 토큰 청킹에만 의존한 점과 청크 품질을 직접 재지 않은 점을 든다 — [arXiv HTML](https://arxiv.org/html/2505.21700v2)
- Zhou 외: 별도의 한계·향후 과제 절이 없다. 원래 LumberChunker 모델이 "deprecated and is no longer accessible via the API"여서 다른 모델로 바꿨다. 의미 분할은 "The original study did not specify the library version"이라 재현 차이가 생겼다. E5-large의 512토큰 한계가 "restrict[s] how much additional context can be leveraged" — [arXiv HTML](https://arxiv.org/html/2602.16974v1)
- Shaukat 외: LLM 판정이 "may still introduce bias or noise". 향후 과제는 "ensembles of judges, calibration procedures, or targeted human spot-checks"뿐이다 — [arXiv HTML](https://arxiv.org/html/2603.06976)
- Śmigielski 외: "Many methods fail in practice due to timeouts, memory issues, or poor scalability"(청킹 1회에 48시간 제한). 향후 과제로 "extending evaluations to multiple embedding models and reranking strategies", "across diverse datasets and document types" 단위의 체계적이고 공정한 평가, "A unified taxonomy that includes robustness, scalability, and computational cost is needed."를 든다. 결론은 "chunking performance cannot be assessed without considering robustness and efficiency, not only retrieval metrics." 차이가 "mainly driven by dataset selection and implementation effects"인지는 열린 문제로 남긴다 — [arXiv HTML](https://arxiv.org/html/2606.00881)
- Chroma: "our work does not take into account the time required to run these chunking methods"; "relatively small size, and limited diversity"; "LLMs tend to generate a specific style of question". 향후 과제는 "generating larger datasets from larger corpora", "blend human-annotated data with synthetic data" — [Chroma](https://www.trychroma.com/research/evaluating-chunking)
- Merola·Singh: "Due to GPU memory constraints, we employed a subset of the dataset". 생성 차이는 "were not notable enough to assess a significant difference". 향후 과제 절이 없다 — [arXiv HTML](https://arxiv.org/html/2504.19754)
- Jimeno Yepes 외 6절: "we would like to perform a similar evaluation in other domains, e.g. biomedical". 또 "which additional element types and/or relation between elements would support better chunking strategies"를 연구하겠다고 한다. 파싱·구조 검출 오류에 대한 민감도는 분석하지 않았다(WebFetch 관찰) — [arXiv HTML](https://arxiv.org/html/2402.05131)

### 추론
- 비용-품질: 여러 연구가 같은 방향을 가리킨다. Qu 외, Zhou 외(속도 1,854배 차이), Śmigielski 외는 LLM이나 의미 청킹의 추가 비용이 일관된 이득으로 돌아오지 않는다고 보고한다. 그래서 LLM 없이 싼 구조 기반 대안이 실무 기본값으로 지지받는다. 다만 "LLM 없는 대안을 연구하라"는 명시적 요구 문장은 없다. 이것은 결과에서 끌어낸 함의다.
- 형식 이질성과 구조 품질: Jimeno Yepes 외는 레이아웃 파서(Chipper)에 의존하지만 파싱 품질을 변인으로 두지 않았다. Chroma는 clean/messy 텍스트를 섞었지만 구조 품질별로 결과를 나누지 않았다. Śmigielski 외는 "document types"의 다양성만 요구한다. 그래서 "파일 형식별·구조 추출 품질별로 청커의 강건성을 평가하라"는 문제는 문헌에서 명시적으로 열려 있지도 다뤄지지도 않은 빈칸으로 쓸 수 있다. 이것은 연구 동기의 근거로 쓸 수 있는 추론이며, 인용할 수 있는 명시적 요구는 아니다.
- 재현성 문제(모델 폐기, 라이브러리 버전 미기재, API 비결정성; Zhou 외)는 LLM 기반 청커에 불리한 실무 근거로도 쓸 수 있다.

### 공백
- 이질적인 문서 형식과 구조 품질에 대한 강건성 평가를 명시적으로 요구한 2024–2026년 청킹 평가 문장은 찾지 못했다(이번 조사 범위의 8편 기준).
- NVIDIA나 Vectara의 비학술 벤치마크(블로그)는 원문을 확인하지 않았다.
