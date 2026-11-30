# 현대 밀집 검색·RAG에서 "맞은 조각 주변을 얼마나 함께 돌려줄까": 문맥 확장·입도 선택·점수 평활 (2018–2026), INEX 계승 여부

조사일 2026-11-23. 표기: [본문 확인] = 이번 조사에서 원문 본문(PDF 텍스트)을 직접 읽음, [초록 확인] = arXiv/Anthology 초록 페이지만 읽음, [검색 요약] = 검색 결과 요약만 봄(수치 인용 금지), [미확인] = 이번에 원문을 못 봄.
중복 방지: HiChunk Auto-Merge 규칙·NavTree·SproutRAG·HiSem-RAG·SAKI-RAG·RIT-RAG·RDR2·Mix-of-Granularity는 이미 `LLM 없는 문서 계층 트리 구축/tree_rag_trends.md`, `sprout_hisem_related.md`에 정리되어 있으므로 여기서는 다시 적지 않는다.

우리 상황 요약(판단 기준): 맞는 잎은 1~2위로 찾는다. 그런데 근거 문장의 약 80%는 질의와 비슷하지 않고 같은 절 안에 있다. 근거를 모두 덮는 가장 작은 노드는 정답 절의 약 2.5배이고, 예산의 약 50%가 근거 없는 노드에 쓰인다. 질의와 비슷한 잎만 고르기, 노드 임베딩 게이트, 구조만 쓰는 게이트, 배낭 탐욕은 모두 실패했다.

---

## 1. "맞은 조각 주변 문맥 창"을 다룬 최근 논문과 확장 크기 규칙, 고정 청크 대비 효과

### Takeaway
학회 논문 중 확장 규칙을 직접 정량 비교한 것은 SCAR(CIKM '26)가 거의 유일했다. SCAR는 이웃 조각을 질의 유사도와 경계 연속성으로 걸러 고정 ±k 창보다 조각 수를 22.9% 줄였지만, 재현율은 3.9점 잃었다. 저자들 스스로 "의미가 얇은 이어짐"(질의와 비슷하지 않은 이웃)은 놓친다고 적었다. 이것이 정확히 우리 문제다. sentence-window(작은 것→큰 것) 방식은 평가 결과가 엇갈리고, 확장 크기를 정하는 원리는 대부분 "고정 k" 또는 "부모 전체"이다.

### Cited Findings
- **SCAR: Semantic Continuity-Aware Retrieval for Efficient Context Expansion in RAG** (Langlois, Horizon Flow; CIKM '26, arXiv 2606.16661v2, 2026-08) [본문 확인(HTML)] — [arXiv 2606.16661](https://arxiv.org/html/2606.16661)
  - 문제 정의: 고정 길이 청킹이 근거를 인접 청크 사이에서 쪼갠다("boundary fragmentation"). 저자는 정적 창과 부모 검색이 "introduce significant token overhead"라고 본다.
  - 규칙(학습 없음, 검색 시점 LLM 없음. 저자 표현 "a training-free, retrieval-time policy"):
    - 경계 벌점 b = 1 − cos(e_c, e_n). c는 검색된 청크, n은 이웃이다.
    - 확장 점수 S = cos(e_q, e_n) − λ·b, λ = 0.1.
    - 채택 조건 S > γ·cos(e_q, e_c), γ = 0.80. 문턱은 각 시드 청크 자신의 관련도에 비례한다.
    - 반경 r은 1 또는 2.
  - 데이터: 법·기술 문서 4종(TCP RFC 9293 273청크, GDPR 797, Microsoft 10-K 654, 합병계약서 461). 600자 재귀 분할(겹침 60자)에 절 계층 메타데이터를 앞에 붙였다. 질의 320개 중 경계에서 쪼개진 질의가 160개다. 정답 근거는 LLM 보조로 만든 뒤 전문가가 검증했다(κ 0.71/0.79/0.57).
  - 경계 분할 질의 결과(재현율 / 평균 청크 수):

    | 방법 | 재현율 | 평균 청크 수 |
    |---|---|---|
    | Top-5 | 0.830 | 5.0 |
    | SCAR ±1 | 0.928 | 7.84 |
    | 고정 창 ±1 | 0.967 | 10.16 |
    | SCAR ±2 | 0.949 | 9.2 |
    | 고정 창 ±2 | 0.985 | 14.4 |
    | 재순위기 top-8 | 0.854 | 8.0 |
    | Parent | 0.968 | 50.2 |

  - 통계: 청크 감소의 평균 차이는 −2.32(95% CI [−2.57, −2.09], d = −1.49)이고, 재현율 차이는 −0.039(d = −0.33)이다. λ = 0으로 두면(벌점 제거) 청크 양이 최대 7.2% 늘어난다.
  - 생성 평가(10-K, 80문항, RAGAS식 LLM 판정): 충실도는 4.99로 같다. 문맥 토큰은 934 대 1,281로 27.1% 줄었다. 문맥 정밀도는 0.17~0.23에 그쳤다.
  - **한계(원문)**: SCAR는 top-k에 못 든 근거도, 인접하지 않은 근거도 "cannot recover"한다. 또 의미가 얇은 이어짐(semantically thin continuations)은 이웃의 직접 관련도가 낮아 건너뛸 수 있는데, 정적 창이라면 그런 근거를 회수했을 것이라고 저자가 직접 적었다.
  - INEX·구조적 검색·RAPTOR·LongRAG와의 비교는 없다(본문 확인 범위).
- **The Chronicles of RAG** (Finardi 외, 브라질 포르투갈어; arXiv 2401.07883, PREPRINT) [본문 확인(PDF)] — [arXiv 2401.07883](https://arxiv.org/pdf/2401.07883)
  - 부록 B는 LlamaIndex sentence window를 "small-to-large approach"로 설명한다. 문장 하나를 코사인으로 찾은 뒤 양쪽으로 창을 붙이는 방식이다.
  - 결과는 "the results on our dataset were inferior to the naive strategy"이다. 표 9에서 gpt-4 평균 점수는 5.77(−23.5%)이다.
  - 검색 요약에 따르면, 같은 인물을 언급하는 문장이 많아 맞는 문장을 고르기 어려웠던 것이 원인으로 제시된다 [검색 요약, 본문 위치 미확인].
- **ARAGOG** (Eibich 외, Predli; arXiv 2404.01037): sentence-window 검색의 검색 정밀도가 가장 높았다는 검색 요약만 있다 [검색 요약, 수치 미확인]. 위 Chronicles와 결과가 상충하며, 데이터·지표가 다르다 — [arXiv 2404.01037](https://arxiv.org/pdf/2404.01037)
- **Late Chunking** (Günther, Mohr, Williams, Wang, Xiao; Jina AI; arXiv 2409.04701 v3 2025-07, 학회 표기 없음) [초록 확인]
  - 긴 문맥 임베딩 모델로 전체 토큰을 먼저 인코딩한 뒤 청크별로 평균 풀링한다. 초록에 "works without additional training"이라고 되어 있고, 미세조정은 선택 사항이다 — [arXiv 2409.04701](https://arxiv.org/abs/2409.04701)
  - 이 방법은 "주변을 더 돌려주기"가 아니라 "작은 조각의 표현에 주변 문맥을 녹이기"이다.
- **Dense X Retrieval** (EMNLP 2024 main) [검색 요약]: 명제(proposition) 같은 더 잘게 쪼갠 단위가 고정 계산 예산에서 하류 QA를 개선했다고 한다. 코퍼스는 위키백과뿐이다 — [ACL Anthology 2024.emnlp-main.845](https://aclanthology.org/2024.emnlp-main.845.pdf)
- 실무 문서(동료심사 아님) [검색 요약]: Elastic Search Labs 블로그는 히트 청크의 앞뒤(n−1, n+1)를 함께 가져오고 장(chapter) 경계에서 멈추는 처리를 설명한다 — [Elastic 블로그](https://www.elastic.co/search-labs/blog/advanced-chunking-fetch-surrounding-chunks)
- QESChunker(arXiv 2610.36557)는 Sentence-Window와 Parent-Document를 기준선으로 쓴다고 검색 요약에 나오지만, 수치는 확인하지 못했다 [검색 요약] — [arXiv 2610.36557](https://arxiv.org/pdf/2610.36557)

### Inferences
- 확장 규칙은 크게 세 부류다. ① 고정 반경 ±k(sentence window, 이웃 n±1), ② 부모 전체(parent document, auto-merge), ③ 유사도로 거르는 적응 확장(SCAR). ③은 질의 유사도를 쓰기 때문에, 우리가 실패한 "질의와 비슷한 잎만 고르기"와 같은 약점을 갖는다. SCAR 저자가 적은 한계가 바로 그 약점이다.
- SCAR 표에서 Parent는 재현율 0.968을 얻는 데 청크 50.2개가 들었고, 고정 ±2는 14.4개로 0.985였다. 그들의 데이터에서는 "구조 부모 전체"가 "위치 근접 창"보다 효율이 훨씬 나빴다. 이는 우리의 "덮는 최소 노드가 정답 절의 2.5배" 관찰과 같은 방향이다. 단, 그들의 parent 정의(크기)는 이번에 확인하지 못했다.
- 우리 문제(질의와 비슷하지 않은데 같은 절)에는 "질의 유사도 대신 시드와의 연속성·위치 근접만으로 확장하고, 질의 유사도는 시드 선택에만 쓰는" 규칙이 더 맞을 가능성이 있다. SCAR의 λ항(경계 연속성)만 남기고 질의항을 빼는 변형에 해당한다. 이는 추론이며 검증되지 않았다.

### Gaps
- RAPTOR collapsed tree, LongRAG, SiReRAG의 확장 규칙과 수치는 이번 조사에서 원문을 확인하지 못했다 [미확인].
- LlamaIndex의 AutoMergingRetriever·SentenceWindow, LangChain ParentDocumentRetriever의 기본값(창 크기 3 등)은 공식 문서를 직접 열어 보지 못했다 [미확인].
- ARAGOG의 sentence-window 수치는 미확인이다.

---

## 2. 신경망 검색에서 문서·이웃 증거로 조각 점수를 평활/전파하는 방법, 무엇이 단순하고 학습 없이 되나

### Takeaway
가장 단순하고 원리 있는 학습 없는 틀은 Bendersky & Kurland의 "보간된 최대 조각 점수"이다. 문서 점수와 최고 조각 점수를 문서 동질성 h(d)로 섞으며, h는 조각끼리의 평균 코사인처럼 학습 없이 계산된다. 신경망 계열(Dai & Callan MaxP/FirstP, PARADE)은 집계에 학습이 필요하다. PARADE 초록은 "한 조각으로 정보 요구를 집어낼 수 있는 컬렉션"에서는 단순 집계가 더 나을 수 있다고 인정한다. 그래프 확산(PPR) 계열은 2025–2026년 arXiv에 다수 있으나 대부분 학회 미확인이다.

### Cited Findings
- **Bendersky & Kurland, "Utilizing Passage-Based Language Models for Document Retrieval"** (UMass·Technion; 게재처는 ECIR 2008로 알려져 있으나 PDF 본문에서는 확인 못 함 [게재처 미확인]) [본문 확인(PDF)] — [UMass PDF](https://maroo.cs.umass.edu/pub/web/getpdf.php?id=802)
  - Interpolated Max-Scoring Passage: score(d) = h(d)·p_d(q) + (1 − h(d))·max_{g∈d} p_g(q).
    - h = 1이면 문서 단위 검색, h = 0이면 최고 조각 단위 검색이다.
    - 저자들은 이 식을 "a generalized form of approaches that interpolate the" 문서·조각 점수라고 설명한다.
  - 학습 없는 동질성 측정치(값이 클수록 동질적):
    - h[length](d) = 1 − (log|d| − min log|d_i|) / (max log|d_i| − min log|d_i|).
    - h[ent](d) = 1 + Σ p(w)log p(w) / log|d|.
    - **h[interPsg](d) = 2/(m(m−1))·Σ_{i<j} cos(g_i, g_j)**: 조각끼리의 평균 쌍별 코사인. tf.idf 벡터를 쓰고, m = 1이면 1이다.
    - **h[docPsg](d) = (1/m)·Σ cos(d, g_i)**: 문서 전체와 각 조각의 평균 코사인.
  - 각주: KL 발산으로 모델링하면 코사인보다 "substantially-inferior" 성능이었다.
  - 조각 언어모델도 같은 h로 주변 문서 정보를 섞는다(λ_doc(d) = (1 − λ_C)·h(d)).
  - 초록: 동질성 측정치가 "effective means for integrating document-query and passage-query similarity information"이다.
- **Dai & Callan, "Deeper Text Understanding for IR with Contextual Neural Language Modeling"** (SIGIR 2019, DOI 10.1145/3331184.3331303) [초록 확인] — [arXiv 1905.09217](https://arxiv.org/abs/1905.09217)
  - BERT로 문서를 조각 단위로 점수 매긴다.
  - FirstP/MaxP/SumP라는 명칭과 정의는 초록에 없어 이번에 확인하지 못했다 [미확인].
  - 미세조정된 BERT를 전제로 하므로 학습이 필요하다.
- **PARADE** (Li, Yates, MacAvaney, He, Sun; arXiv 2008.09093, 2021-06 개정; 게재처는 초록 페이지에 표기 없음) [초록 확인] — [arXiv 2008.09093](https://arxiv.org/abs/2008.09093)
  - 최대 조각 점수 같은 이전 집계보다 학습형 조각 표현 집계가 낫다고 주장한다.
  - 단, "less complex aggregation techniques may work better"인 경우로, 정보 요구를 한 조각으로 집어낼 수 있는 컬렉션(TREC DL, TREC Genomics)을 든다.
- Callan(1994)이 최고 조각 점수로 문서를 순위 매기면 최대 20% 더 효과적이었다고 보고했다는 2차 인용이 있다 [검색 요약, 원문 미확인] — [arXiv 1906.02083](https://arxiv.org/pdf/1906.02083)
- **DAPR: A Benchmark on Document-Aware Passage Retrieval** (Wang, Reimers, Gurevych; ACL 2024 main) [초록 확인] — [arXiv 2305.13915](https://arxiv.org/abs/2305.13915)
  - 최신 조각 검색기 오류 분석에서 "the major errors (53.5%) are due to missing document context"였다.
  - BM25+조각 검색기 하이브리드는 전체적으로 가장 강하지만, 문서 문맥 이해가 필요한 어려운 질의에서는 "completely fails"했다.
  - 문맥화 조각 표현(문서 제목 앞붙이기 등)은 어려운 질의를 개선했지만, 전반적으로는 "rather poorly"였다.
- **그래프 확산/전파 계열**(모두 학습 없음 여부·수치는 이번에 미확인, 초록 또는 검색 요약 수준):
  - EviProp (Zhang 외, arXiv 2606.08979, 2026-06, 학회 표기 없음) [초록 확인]: 문서마다 청크–페이지 그래프를 만들고 "hierarchical, sequential, and similarity links"를 둔다. 밀집 페이지 사전점수와 희소 청크 시드를 결합한 뒤 Personalized PageRank로 관련도를 확산한다.
    - 동기: 페이지를 "scored in isolation based on query-page similarity"하면 국소 신호를 가진 근거 페이지가 낮게 매겨진다는 것이다.
    - 데이터는 MMLongBench-Doc, LongDocURL이다. 초록에는 "consistent gains"만 있고 수치는 없다. 재시작 α도 초록에 없다 — [arXiv 2606.08979](https://arxiv.org/abs/2606.08979)
  - DocNavRAG (arXiv 2608.01565): 청크·절·문서 3수준 구조 그래프를 쓰지만, 에이전트(LLM) 제어기로 탐색한다 [검색 요약] — [arXiv 2608.01565](https://arxiv.org/html/2608.01565v1)
  - GRADA (EMNLP 2025): 검색된 문서들의 유사도 그래프에서 반복 점수 전파로 재순위한다. 목적은 적대적 문서 제거이다 [검색 요약] — [ACL Anthology 2025.emnlp-main.1132](https://aclanthology.org/2025.emnlp-main.1132.pdf)
  - Diffusion-Aided RAG (CLiC-it 2025): 그래프 확산이 간선 전파와 초기 검색 점수로의 텔레포트를 균형 잡는다 [검색 요약] — [ACL Anthology 2025.clicit-1.36](https://aclanthology.org/2025.clicit-1.36.pdf)
  - GraphER (arXiv 2603.24925): "Graph Cohesive Smoothing"을 쓴다 [검색 요약] — [arXiv 2603.24925](https://arxiv.org/pdf/2603.24925)

### Inferences
- Bendersky–Kurland 식은 우리 경로 점수(잎 0.4 + 부모 0.3 + 조부모 0.3)를 "노드마다 h로 가중치를 바꾸는" 형태로 일반화할 수 있다. 고정 가중치 대신 h(노드)를 쓰는 것이다. 동질적인 절(h[interPsg]가 높음)에서는 부모 점수에 더 기대고 통째로 올라가며, 이질적인 절에서는 잎 점수와 최고 잎에 기대고 올라가지 않는다.
- 이는 "부모 내 잎 평균 유사도 ≥ anchor − 0.05" 문턱(질의 의존)을 **질의와 무관한 절 응집도**로 바꾸는 원리 있는 대안이다. 질의와 비슷하지 않은 근거가 같은 절에 있다는 우리 진단과 맞는다. 다만 "구조만 쓰는 게이트"가 이미 실패했으므로, h를 단독 게이트가 아니라 보간 가중치로 쓰는 점이 차이다. 미검증 추론이다.
- PPR 확산(EviProp류)은 시드를 맞은 잎으로 두고 순차 간선(인접 잎)과 계층 간선(부모)으로 퍼뜨리는 방식이다. 질의와 비슷하지 않은 이웃도 위치·구조로 점수를 얻는다. 학습이 필요 없고 매개변수는 α 하나다. 다만 이번에 정량 근거는 확보하지 못했다.

### Gaps
- MaxP/FirstP/SumP의 정확한 정의와 수치는 본문을 확인하지 못했다.
- Kurland 계열의 군집 기반 평활(cluster-based smoothing)을 신경망 조각 검색에 다시 적용한 2018년 이후 학회 논문은 이번 조사에서 찾지 못했다.
- EviProp, GraphER의 학습 여부와 수치는 미확인이다.

---

## 3. "관련 있지만 질의와 비슷하지 않은" 내용(보충 근거)에 대한 증거와 이를 잡는 방법

### Takeaway
현상 자체는 여러 논문이 독립적으로 보고한다. DAPR에서는 오류의 53.5%가 문서 문맥 부족에서 왔다. SCAR는 "의미가 얇은 이어짐"을 놓친다고 적었다. EviProp은 독립 점수화가 국소 근거를 과소평가한다고 지적했다. 이를 잡는 방법은 (a) 위치 근접 창(질의 무관), (b) 구조/순차 그래프 확산, (c) 문서 문맥을 표현에 넣기(late chunking, 제목 앞붙이기)의 셋이다. 이 중 정답 근거 대비 토큰 효율까지 잰 학회 논문은 SCAR뿐이었다.

### Cited Findings
- DAPR: 오류의 53.5%가 문서 문맥 부족이고, 하이브리드는 문서 문맥이 필요한 어려운 질의에서 "completely fails"했다 — [arXiv 2305.13915](https://arxiv.org/abs/2305.13915)
- SCAR 한계: 직접 관련도가 낮은 이웃(semantically thin continuations)을 건너뛰어, 정적 창이라면 회수했을 근거를 잃는다 — [arXiv 2606.16661](https://arxiv.org/html/2606.16661)
- SCAR 수치는 같은 현상의 크기를 보여 준다. 질의 유사도 거르기를 넣자 재현율이 고정 ±1 0.967에서 0.928로, ±2 0.985에서 0.949로 떨어졌다 — [arXiv 2606.16661](https://arxiv.org/html/2606.16661)
- EviProp: 독립적인 질의–페이지 유사도 점수는 신호가 미세 청크에 국소화된 근거 페이지를 "under-rank"한다 — [arXiv 2606.08979](https://arxiv.org/abs/2606.08979)
- "The Bottleneck Is Retrieval, Not Reading" (arXiv 2610.26951) [검색 요약]: 유사도 검색은 관련 청크 하나를 찾는 데는 훨씬 믿을 만하지만, 다중 사실 질문에 필요한 모든 청크를 찾는 데는 그렇지 못하다(현실적 top-k에서 retrieval ceiling) — [arXiv 2610.26951](https://arxiv.org/html/2610.26951v1)
- Bendersky–Kurland: 조각 정보의 유용성은 문서마다 다르고, 동질적인 문서일수록 문서 전체 정보에 기대는 것이 낫다는 것이 그들 모델의 전제이다 — [UMass PDF](https://maroo.cs.umass.edu/pub/web/getpdf.php?id=802)

### Inferences
- 우리 진단(근거의 80%가 질의와 비슷하지 않음)은 DAPR·SCAR·EviProp이 각자 관찰한 현상과 같은 계열이다. "질의 유사도로 확장 여부를 정하는" 규칙은 이 근거를 구조적으로 놓친다. 우리의 실패 사례(유사 잎만 고르기)와 SCAR의 한계가 서로를 뒷받침한다.
- 근접·위치 사전확률(adjacency/position prior) 자체를 학습 없이 정식화해 정답 근거로 평가한 현대 RAG 논문은 이번 조사에서 찾지 못했다.

### Gaps
- 보충 근거(supporting details)의 비율을 정답 근거 주석으로 정량화한 논문(우리 80% 수치와 직접 비교 가능한 것)은 찾지 못했다.
- 증거 응집(evidence coherence) 또는 위치 사전확률 기반 확장을 정답 근거 대비로 평가한 연구도 미발견이다.

---

## 4. 우리 설정으로 옮길 수 있는 단순·원리 있는 아이디어, INEX 인용 여부

### Takeaway
옮길 만한 것은 세 가지다. ① Bendersky–Kurland의 동질성 가중 보간(노드 응집도 h로 부모/잎 점수 가중치를 정하기), ② 시드 잎에서 출발하는 PPR식 구조·순차 확산(질의 무관 전파), ③ SCAR식 시드 상대 문턱(γ·시드 점수)을 질의항 없이 연속성 항으로만 쓰는 근접 확장. 확인한 현대 RAG 논문(SCAR, DAPR, Late Chunking, EviProp, Chronicles) 가운데 INEX를 인용한 것은 이번 확인 범위에서 하나도 없었다. 다만 입도 선택 문제 자체는 INEX가 이미 명시했다.

### Cited Findings
- INEX의 핵심 문제는 관련 정보를 찾는 것뿐 아니라 "determine the appropriate level of element granularity"였다. INEX 보고서는 자식 요소가 관련 있고 무관한 내용을 덜 담으면 부모보다 나은 답이라고 정의한다 [검색 요약] — [ERCIM News 63](https://www.ercim.eu/publication/Ercim_News/enw63/lalmas.html); [ACM SIGIR Forum INEX report](https://dl.acm.org/doi/pdf/10.1145/1273221.1273225)
- 검색 요약에 따르면, RAG 입도 연구가 INEX 요소 단위 평가를 명시적으로 끌어온 사례는 검색 결과에서 보이지 않았다 [검색 요약] — 위 검색에서 RAG 서베이 [arXiv 2312.10997](https://arxiv.org/html/2312.10997v5), Mix-of-Granularity [arXiv 2406.00456](https://arxiv.org/pdf/2406.00456), Dense X [EMNLP 2024](https://aclanthology.org/2024.emnlp-main.845.pdf)
- SCAR 본문(확인 범위)에는 INEX·구조적 검색 인용이 없다. 저자는 보완책으로 "structure-aware chunk construction"을 제안한다 — [arXiv 2606.16661](https://arxiv.org/html/2606.16661)
- Bendersky–Kurland(2008경) 참고문헌에는 ECIR 2001 문헌 등 고전 조각 검색이 있다. 이 계열이 INEX와 같은 시대의 "조각 vs 문서" 문제를 언어모델 틀로 다룬 직계라고 볼 수 있다. INEX 직접 인용 여부는 이번에 grep으로 확인하지 않았다 [미확인] — [UMass PDF](https://maroo.cs.umass.edu/pub/web/getpdf.php?id=802)

### Inferences (모두 미검증 제안)
1. **동질성 가중 경로 점수**: 노드 v의 점수 = h(v)·cos(q, v) + (1 − h(v))·max_{잎∈v} cos(q, 잎). h(v)는 v 안 잎들의 평균 쌍별 코사인(h[interPsg])이다. 올라가기 판정을 "부모 점수(이 식) ≥ 자식 점수"로 바꾼다. 응집된 절은 질의와 비슷하지 않은 잎이 많아도 통째로 올라가고, 이질적인 큰 노드(정답 절의 2.5배짜리)는 h가 낮아 멈춘다. 근거 없는 노드에 예산이 새는 문제를 직접 겨냥한다.
2. **시드 PPR 확산**: 1~2위 잎을 시드로 하고, 간선은 인접 잎(순차)과 부모–자식(계층)만 둔다. 질의 유사도는 시드 선택에만 쓰고, 확산 점수 순으로 예산을 채운다. 매개변수는 α 하나다. 질의와 비슷하지 않은 같은 절 잎이 근접·구조로 점수를 얻는다.
3. **연속성 근접 확장(SCAR 변형)**: 시드 잎 좌우로 cos(시드, 이웃)이나 인접 잎 간 연속성이 문턱 이상인 동안 확장하고, 절 경계에서 멈춘다. SCAR 결과상 질의항을 넣으면 재현율을 3.9점 잃었으므로, 질의항을 빼는 것이 우리 진단에 맞는다.
4. 평가는 SCAR처럼 "정답 근거 재현율 대 사용 청크/토큰 수" 곡선으로 고정 ±k 창·부모 전체와 같은 조건에서 비교한다. 이것이 해당 분야에서 확인된 유일한 직접 비교 관행이다.

### Gaps
- INEX의 요소 선택 규칙(겹침 제거, 집중 전략 등)을 현대 밀집 검색에 다시 적용한 2018–2026 학회 논문은 이번 조사에서 찾지 못했다. 다른 연구자 노트로 보완이 필요하다.
- RAPTOR·LongRAG·SiReRAG 등의 INEX 인용 여부는 미확인이다.
