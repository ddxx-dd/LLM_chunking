# 실무 자료에서 찾은 LLM 없는 검색 요령 (질문과 닮지 않은 흩어진 근거 회수)

작성: 2026-11-28. 실제로 읽은 자료만 적었다. 측정 수치는 "[측정]", 저자 주장은 "[주장]", 직접 확인하지 못한 것은 "[미확인]"으로 표시했다.
읽은 1차 자료: Anthropic Contextual Retrieval 글, Chroma "Evaluating Chunking" 보고서, Jina late chunking 블로그, BGE-M3 논문(arXiv 2402.03216), Infiniflow(RAGFlow 제작사) 다중 검색 평가 블로그, dsRAG GitHub README, Allganize 검색기 최적화 블로그, "Reconstructing Context" 논문(arXiv 2504.19754, 실무 비교 성격).
조사 실패: Kaggle LLM Science Exam 1위 해법 글(ithome 403), dsRAG RSE 상세 문서(404), RAGFlow·Zhihu의 제목 이어붙이기 실험, AutoRAG 한국어 하이브리드 수치, AutoMerging/ParentDocument 관련 GitHub 이슈(검색에서 정량 이슈를 찾지 못함).

## 1. Anthropic Contextual Retrieval의 수치와 LLM 없는 근사(절 경로·제목·이웃 문장 붙이기)

### Takeaway
Anthropic 수치는 LLM이 쓴 문맥(청크당 50~100토큰)을 기준으로 한 것이다. 제목이나 머리말만 붙이는 LLM 없는 판은 Anthropic 글에서 측정되지 않았다. 따로 측정한 실무 사례는 dsRAG의 CCH(문서 제목과 절 제목 머리말)가 유일했고, LLM 판정 기반 KITE 점수에서 큰 향상을 보였다.

### Cited Findings
- [측정] 기준 top-20 검색 실패율(1−recall@20)은 5.7%였다. 문맥 임베딩만 쓰면 3.7%(−35%), 문맥 임베딩과 문맥 BM25를 함께 쓰면 2.9%(−49%), 여기에 재순위(Cohere, 150개에서 20개로)를 더하면 1.9%(−67%)였다. 청크는 보통 수백 토큰이었고, 생성 모델에 넘기는 청크 수는 5·10·20개 중 20개가 가장 좋았다. — [Anthropic](https://www.anthropic.com/news/contextual-retrieval)
- [주장, 수치 없음] 문서 일반 요약을 청크에 붙이는 방식은 "매우 제한적인 이득"에 그쳤고, 요약 기반 색인은 "낮은 성능"이었다. 제목·절 머리말 붙이기는 글에 언급이 없다. — [Anthropic](https://www.anthropic.com/news/contextual-retrieval)
- [측정, LLM 판정 0~10점, 질문 50개] dsRAG의 KITE 4개 데이터셋 평균: Top-k 4.72, CCH+Top-k 6.04, RSE만 6.73, CCH+RSE 8.42. 데이터셋별 CCH 효과는 들쭉날쭉했다. BVP Cloud는 2.6에서 6.3으로 크게 올랐지만 AI Papers는 4.5에서 4.7로 거의 그대로였다. CCH는 문서 제목, 문서 요약, 절 제목, 절 요약을 머리말로 붙이며, 제목과 요약은 LLM으로 만들 수 있지만 사용자가 제목을 직접 주거나 요약을 끌 수도 있다. LLM 없이 제목만 붙인 판의 수치는 따로 없다. — [dsRAG GitHub](https://github.com/D-Star-AI/dsRAG)
- [측정] NFCorpus 일부(Jina-V3, 고정 청크)에서 문맥화(LLM 생성)와 BM25 순위 융합(RFR)을 함께 쓰면 NDCG@10이 0.308이었다. 문맥화 없이 기존 방식은 0.291, 문맥화 없이 RFR만 쓰면 0.288이었다. 문맥화 없이 순위 융합만 붙이면 오히려 조금 떨어진 셈이다. — [Reconstructing Context, arXiv 2504.19754](https://arxiv.org/html/2504.19754)
- [주장] Allganize Alli는 청크마다 BM25 점수, 질문과 문서 제목의 코사인, 질문과 페이지의 코사인 세 신호를 정규화해 합산한다. 파일명이 무의미하면(예: ver1.pdf) 제목 가중치를 0으로 둔다. 가중치와 수치는 공개하지 않았다. — [Allganize](https://allganize.ai/en/blog/retriever-optimization-strategies-for-successful-rag)

### Inferences
- 우리 병목은 질문을 되풀이하는 요약·초록·결론이 예산을 먹는 문제다. "부모·조부모 코사인 평균"은 이미 일종의 절 머리말 효과를 내고 있다. 그래서 머리말 문자열을 잎에 붙여 다시 임베딩해도 근거 청크와 요약 청크가 함께 같은 절 머리말로 끌어올려질 가능성이 높다. 질문과 닮지 않은 근거만 골라 끌어올리는 효과는 기대하기 어렵다(추론).
- Allganize처럼 "제목 코사인"을 내용 코사인과 다른 채널로 두는 설계는 우리 경로 점수와 사실상 같은 구조다. 새로운 요령은 아니다.

### Gaps
- 제목이나 절 경로만 붙인 판(LLM 없음)과 Anthropic 문맥 임베딩을 같은 조건에서 비교한 실무 수치는 찾지 못했다.
- 이웃 문장 붙이기(문장 창)의 실무 정량 수치도 이번 조사에서는 찾지 못했다.

## 2. Late chunking, 긴 문맥 임베딩, 벡터DB 회사들의 청킹 평가

### Takeaway
Late chunking은 Jina 모델에서는 작게 오르거나(+0.6~6.5 nDCG 포인트) 같았다. 다른 실무 비교에서는 bge-m3에 적용했을 때 크게 무너졌다. Chroma 평가에서는 "작은 청크, 겹침 없음"이 정밀도와 IoU를 크게 올렸고 회수율은 거의 그대로였다.

### Cited Findings
- [측정, jina-v2-small nDCG@10, 단순→late] SciFact 64.20→66.10, TRECCOVID 63.36→64.70, FiQA 33.25→33.84, NFCorpus 23.46→29.98, Quora 87.19→87.19. TRECCOVID와 NFCorpus에서는 청킹 없이 문서 전체를 쓴 판(65.18, 30.40)이 late보다 높았다. 블로그는 "문서가 길수록 효과가 크다"고 주장하지만, 그림 설명과 대체 텍스트가 서로 어긋난다. — [Jina](https://jina.ai/news/late-chunking-in-long-context-embedding-models/)
- [측정] NFCorpus에서 BGE-M3에 late chunking을 적용하면 NDCG@5가 0.246에서 0.070으로 급락했다. MS MARCO(Stella-V5)에서도 0.630에서 0.503으로 떨어졌다. 저자들은 "Late chunking이 일관되게 낫지 않다"고 결론지었다. — [arXiv 2504.19754](https://arxiv.org/html/2504.19754)
- [측정, text-embedding-3-large, 5개 회수, 코퍼스 평균] RecursiveCharacter 800/400 겹침: 회수 85.4, IoU 1.5. 400/0: 회수 89.5, IoU 3.6. 200/0: 회수 88.1, IoU 6.9. ClusterSemantic 400: 회수 91.3, IoU 4.5. LLMSemantic: 회수 91.9. Kamradt 의미 분할 기본값은 83.6으로 가장 낮았다. 겹침을 줄이면 IoU가 오르고, OpenAI 기본값 800/400은 "모든 지표에서 최하위권"이었다. 표와 요약 수치가 조금 어긋나며(Cluster 400: 92.1 대 91.3), 코퍼스가 작고(약 32.8만 토큰) 질문을 LLM이 만들었다는 한계가 있다. — [Chroma](https://www.trychroma.com/research/evaluating-chunking)

### Inferences
- bge-m3에서 late chunking이 무너진 사례가 있으므로, 잎 임베딩에 문서 전체 문맥을 섞는 방향은 우리 설정(bge-m3)에서 위험하다(추론, 단일 출처).
- Chroma 결과는 예산이 같을 때 잎을 작고 겹치지 않게 유지하는 것이 낭비를 줄인다는 근거가 된다. 다만 질문과 닮지 않은 근거를 회수하는 문제를 직접 다룬 결과는 아니다.

### Gaps
- Pinecone, Weaviate, Qdrant, Vespa, Elastic, LanceDB, Cohere, Voyage 블로그의 계층 검색·부모-자식 검색 정량 수치는 호출 한도 때문에 읽지 못했다 [미확인].

## 3. bge-m3 하이브리드(dense+sparse+colbert)와 한·중 커뮤니티 결과

### Takeaway
긴 문서 검색(MLDR)에서는 bge-m3의 sparse(어휘 가중치) 채널이 dense보다 9.7포인트 높았다. 이 결과는 "질문과 의미적으로 닮지 않은 근거"를 어휘 겹침으로 잡는 경로가 긴 문서에서 특히 강하다는 가장 강한 정량 근거다.

### Cited Findings
- [측정, MLDR nDCG@10 평균, 13개 언어] BM25 53.6, Dense 52.5, Sparse 62.2, Multi-vec(ColBERT) 57.6, Dense+Sparse 64.8, All 65.0. 긴 데이터 없이 MCLS만 쓴 dense는 45.0, MCLS를 빼면 41.2였다. 짧은 문서인 MIRACL에서는 Dense 69.2, Sparse 53.9, All 71.5로 sparse가 약했다. — [BGE-M3 논문](https://arxiv.org/html/2402.03216)
- [주장, 수치는 이미지라 읽지 못함] Infiniflow(RAGFlow 제작사)는 MLDR 20만 문서에서 3중(BM25+dense+sparse) 검색이 가장 좋고, 2중이 그다음, 단일 검색이 가장 낮았다고 보고했다. 단일 검색 중에서는 BM25가 가장 좋았다(BGE-M3 논문과 다른 결론). dense 20%·sparse 80% 가중합이 RRF보다 "유의하게" 좋았지만, 3중에서는 차이가 미미했다. ColBERT 재순위를 더하면 모든 방식이 크게 올랐다. — [Infiniflow](https://infiniflow.org/blog/multi-way-retrieval-evaluations-on-infinity-database)
- [주장] Allganize는 OpenAI 임베딩만으로는 최선이 아니어서 BM25(ElasticSearch)를 섞었다. 질문은 한국어인데 문서가 영어이면 BM25 가중치를 낮춘다. — [Allganize](https://allganize.ai/en/blog/retriever-optimization-strategies-for-successful-rag)
- [주장, 약한 근거] 한국어 BM25는 공백 토큰화 대신 형태소 분석(kiwipiepy)을 권장한다. — [위키독스](https://wikidocs.net/231609)

### Inferences
- 사용자 지침상 검색기(BM25 등) 변경은 금지(트리만 개선)다. 다만 "트리 안" 해석으로 근사할 길은 있다. 잎이나 칸의 점수에 bge-m3 sparse 어휘 가중치 점수를 경로 점수의 한 항으로 넣는 방식이다. 이것이 검색기 변경으로 간주되는지는 사용자 판단이 필요하다(추론).
- MLDR에서 dense가 BM25보다 낮다(52.5 대 53.6)는 점은, 긴 문서에서 순수 dense 코사인이 요약 문단 쪽으로 쏠리는 우리 현상과 들어맞는다(추론).

### Gaps
- AutoRAG, Upstage, 네이버 블로그, QAnything, BCEmbedding, Zhihu의 정량 실험은 이번 조사에서 확보하지 못했다 [미확인].

## 4. Kaggle 등 대회 해법에서 재순위 없이 회수를 올린 요령

### Takeaway
확인 가능한 1차 수치를 얻지 못했다. 2차 요약에서 확인한 것은 "위키 문서를 문장 단위로 나눠 256토큰 문맥으로 Elasticsearch에서 검색" 정도뿐이다.

### Cited Findings
- [2차, 검색 요약만] LLM Science Exam 4위는 위키 텍스트를 문장 기반 256토큰 문맥 청크로 나눠 로컬 Elasticsearch에 저장했고, 1위는 Cirrussearch 위키 덤프를 썼다고 한다. 원문은 열람하지 못했다(403) [미확인]. — [ithome 4위 글](https://ithelp.ithome.com.tw/articles/10364065), [ithome 1위 글](https://ithelp.ithome.com.tw/articles/10363578)
- [2차] 공개 "Open Book" 기준선은 2023-07-01 위키 평문을 FAISS로 검색한다. — [CSDN](https://blog.csdn.net/qq_56591814/article/details/133604670)

### Inferences
- 대회 해법에서 반복되는 패턴(문장 단위의 작은 청크와 어휘 검색 병행)은 1·3절 결과와 방향이 같다. 다만 수치 근거가 없다.

### Gaps
- 1위 해법의 MAP@3 개선폭과 Eedi 등 다른 대회 해법은 확인하지 못했다 [미확인].

## 5. AutoMergingRetriever / ParentDocumentRetriever의 효과와 실패 양상, 그리고 우리 포장 단계에 가까운 요령(RSE)

### Takeaway
자동 병합과 부모 문서 검색을 정량 비교한 GitHub 이슈나 실무 글은 찾지 못했다. 대신 dsRAG의 Relevant Segment Extraction(RSE)이 질의 시점에 인접 청크를 "구간"으로 묶어 예산을 채우는 LLM 없는 후처리다. 단독으로 KITE를 4.72에서 6.73으로 올렸으며, 우리 best-first 포장의 대안 후보다.

### Cited Findings
- [문서] Haystack AutoMergingRetriever는 같은 부모의 잎이 임계값 이상 맞으면 부모를 반환한다. 임계값이 품질에 미치는 영향은 문서에 없다. LangChain ParentDocumentRetriever는 작은 청크로 찾고 부모 id로 큰 문서를 반환한다. — [Haystack](https://docs.haystack.deepset.ai/docs/automergingretriever), [LangChain](https://python.langchain.com/docs/how_to/parent_document_retriever)
- [측정, LLM 판정] RSE만 쓰면 KITE 평균이 4.72에서 6.73으로 올랐고, 저자는 RSE가 CCH보다 "조금 더 중요하다"고 했다. 파이프라인 순서는 벡터 검색, 재순위, RSE이며, KITE 실험에서는 Cohere 재순위를 썼으므로 재순위 없는 RSE 단독 수치는 아니다. — [dsRAG GitHub](https://github.com/D-Star-AI/dsRAG)
- [문서] RSE 손잡이: `irrelevant_chunk_penalty`(0~1), `max_length`(구간 최대 청크 수), `overall_max_length`(전체 청크 상한), `minimum_value`(구간 최소 가치), `decay_rate`, `chunk_length_adjustment`(길이로 관련도 보정, 기본 True), `top_k_for_document_selection`. 기본값은 확인하지 못했다. — [dsRAG GitHub](https://github.com/D-Star-AI/dsRAG), [PyPI dsrag 0.2.0](https://pypi.org/project/dsrag/0.2.0)
- [주장] "단순 사실 질문의 답은 한 청크에 있지만, 복잡한 질문의 답은 긴 구간에 걸친다." — [PyPI dsrag](https://pypi.org/project/dsrag/)
- [주장] 단순 FAQ 데이터에는 병합 방식이 복잡도만 늘린다. — [DEV 글(약한 근거)](https://dev.to/rushanksavant/auto-merging-rag-hierarchical-retrieval-4dp1)

### Inferences
- RSE는 청크 가치에서 벌점을 빼고, 연속 구간의 합이 최대가 되도록 고르는 방식(최대 부분합 문제)으로 보인다. 다만 이것은 매개변수 이름에서 추론한 것이고 소스 코드로 확인하지 않았다 [미확인]. 이 방식이 맞다면 우리 트리에서는 "칸 하나를 통째로 고르는 것"과 "잎 하나씩 고르는 것" 사이의 중간 단계가 된다. 질문과 닮지 않은 잎이라도 닮은 잎 사이에 끼어 있으면 벌점보다 주변 가치가 커서 함께 들어가므로, 사람 목록이나 프로토콜 같은 근거가 요약 문단 옆에 있을 때만 도움이 될 것이다(추론).
- 우리가 이미 실패한 자동 병합(다수결)은 부모 단위로 통째로 승격하는 방식이다. RSE는 연속 구간 단위라서 실패 양상이 다를 수 있다. 같은 조건에서 시험할 가치가 있다(추론).

### Gaps
- RSE 알고리즘 원문(dsRAG docs/concepts)은 404였고 소스 코드는 읽지 못했다 [미확인].
- 자동 병합과 부모 문서 검색의 실패 사례를 정량으로 보고한 GitHub 이슈는 찾지 못했다.
