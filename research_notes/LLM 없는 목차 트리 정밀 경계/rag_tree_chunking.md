# RAG 계층·트리 청킹(2023-2026)은 LLM 없이 경계와 계층을 어떻게 정하나, 경계는 얼마나 정확한가

조사일 2026-11-23. 기존 노트(`research_notes/LLM 없는 문서 계층 트리 구축/`의 sprout_hisem_related.md, tree_rag_trends.md, hichunk_and_llm_chunkers.md, llm_free_segmentation.md, verification.md, embedding_modifications.md)에 있는 내용은 되풀이하지 않고 위치만 적었다. 이 노트는 **새로 확인한 사실**과 **경계 위치를 정하는 방식**에 집중한다.
표기: [본문 확인] = 이번 세션에 원문(HTML)에서 확인. [2차 출처] = 블로그·서베이·검색 요약으로만 확인. [미확인] = 원문으로 확인하지 못함.

---

## 1. LLM 없이 계층을 만드는 2023-2026 청커는 경계와 수준을 정확히 어떻게 정하나

### Takeaway
LLM 없는 RAG 청커의 경계 규칙은 네 종류다. (a) 인접 문장 거리 임계(Kamradt형), (b) 구간 안 응집도로 순차 판정(Max-Min), (c) 순서를 지키는 분할·응집 군집(TreeSeg의 2분할 SSE, 순차 HAC), (d) 순서를 무시하는 군집(RAPTOR GMM, single-linkage, 위치 항을 섞은 군집)이다. **다분기 계층의 "자식 수"를 데이터에서 스스로 정하는 방법은 거의 없다.** TreeSeg는 평가에서 정답 개수 K를 받는다. 나머지는 고정 임계·크기 상한·BIC로 정한다. 제목·서식을 쓰는 트리(KohakuRAG, SCT, HiSem-RAG)는 우리 제약 밖이다.

### Cited Findings
**TreeSeg (Gklezakos 외, arXiv 2407.12028, 2024) — 경계 배치 세부 [본문 확인]** (개요는 sprout_hisem_related.md 3.5에 있음)
- 입력 단위: 발화 u_t마다 블록 [u_{t−W},…,u_t]를 임베딩한다(e_t = f(블록)). 저자는 W가 "the sole hyperparameter of TreeSeg"라고 했지만, 사용한 값은 본문에 없다. — [arXiv 2407.12028](https://arxiv.org/html/2407.12028v1)
- 분할 목적: 후보 i에서 L(i)=Σ_{t<i}‖e_t−μ_L‖² + Σ_{t≥i}‖e_t−μ_R‖², 곧 좌우 평균에 대한 제곱오차 합(1차원 2-means/Ward형)이다. 후보는 M<i≤T−M으로 제한하고, 누적합으로 한 번 훑어 최적 i를 찾는다. — [arXiv 2407.12028](https://arxiv.org/html/2407.12028v1)
- **트리 전개 순서**: 잎마다 최적 분할을 한 번 계산해 min-heap에 넣는다. **모든 잎 가운데 분할 점수가 가장 좋은 잎을 먼저 쪼개고**, 이를 반복한다(전역 best-first, 이진). 정지 조건은 "we reach the desired number of segments K" 또는 "all leaf segments are of size <2M"이다. — [arXiv 2407.12028](https://arxiv.org/html/2407.12028v1)
- **평가에서 K는 정답에서 준다**: 깊이 τ마다 정답 분할 P_{≤τ}를 만들고, "K=|P_{≤τ}|"로 모델을 질의한다. 3.2절에도 각 해상도에서 "with the ground-truth number of segments K"라고 적혀 있다. — [arXiv 2407.12028](https://arxiv.org/html/2407.12028v1)
- 데이터 처리: "We enforce a minimum size of five utterances per segment". 더 작은 정답 구간은 다음 구간에 합쳤다. — [arXiv 2407.12028](https://arxiv.org/html/2407.12028v1)

**Max–Min semantic chunking (Kiss, Nagy, Szilágyi; *Discover Computing*, Springer 2025, doi:10.1007/s10791-025-09638-7) [2차 출처: Milvus 해설 + 서지·초록 검색 요약. Springer 원문은 자동 접근 차단]**
- 규칙: 문장을 순서대로 보며, 새 문장과 현재 청크 C의 **최대** 코사인 유사도가 **C 내부 쌍별 최소** 유사도 이상이면 C에 넣는다("If the new sentence's max similarity to chunk C is greater than or equal to the minimum similarity inside C"). 아니면 새 청크를 시작한다. 순서를 지킨다("no reordering, no global clustering"). — [Milvus 블로그](https://milvus.io/blog/embedding-first-chunking-second-smarter-rag-retrieval-with-max-min-semantic-chunking.md)
- 문장이 하나뿐인 청크는 "a fixed similarity threshold"로 첫 비교를 한다. 하이퍼파라미터는 최대 청크 크기, 첫 두 문장의 최소 유사도, 새 문장 추가 임계 세 가지다. "larger chunks require stricter similarity thresholds"라고 적혀 있다. 구체적인 값과 식은 [미확인]이다. — [Milvus 블로그](https://milvus.io/blog/embedding-first-chunking-second-smarter-rag-retrieval-with-max-min-semantic-chunking.md)
- 서베이의 요약: "sequentially adds sentences to a chunk only if their maximum similarity exceeds an adaptive threshold." — [Śmigielski 외, arXiv 2606.00881](https://arxiv.org/html/2606.00881v1)
- 계층은 만들지 않는다(평평한 청크).

**"Is Semantic Chunking Worth the Computational Cost?" (Qu, Tu, Bao; Findings of NAACL 2025, arXiv 2410.13070) — 경계 세부 [본문 확인]** (결론 문장은 tree_rag_trends.md에 있음)
- 경계 기반: "A breakpoint is inserted if the semantic distance between two consecutive sentences exceeds a thredshold"(원문 오타 그대로). 판정은 "using only two sentences each time"이다. 임계 종류는 백분위 {10…90}, 표준편차 {1…3}, IQR {0.5…1.5}, 기울기 백분위, 절대 거리 {0.1…0.5}, 절대 기울기 {0.01…0.2}이다(부록 B). — [arXiv 2410.13070](https://arxiv.org/html/2410.13070); [ACL Anthology](https://aclanthology.org/2025.findings-naacl.114.pdf)
- 군집 기반: d = λ·d_pos + (1−λ)·d_cos, d_pos=|a−b|/n, d_cos = 1−max(cos,0)이고 λ∈{0,0.25,0.5,0.75,1}이다. single-linkage 응집(거리 0.5에서 정지, 크기 상한)과 DBSCAN을 쓴다. 저자는 이것이 "allow[s] for non-sequential sentence groupings"라고 밝혔다. — [arXiv 2410.13070](https://arxiv.org/html/2410.13070)
- 계층은 없다. 서베이는 Qu 외 2025를 "Sequential Hierarchical Agglomerative Chunking"으로 분류하고 "merges adjacent sentences based on semantic similarity while enforcing a strict structural constraint"라고 썼다. 그러나 원문 군집기는 **비연속 묶음을 허용**한다고 적혀 있어 서베이 서술과 어긋난다(서베이가 자체 구현한 변형일 수 있음 [미확인]). — [arXiv 2606.00881](https://arxiv.org/html/2606.00881v1)

**Nguyen 외 (arXiv 2507.09935, 2025) — 2단계 [본문 확인]** (기존 노트에 개요 있음)
- 경계: BiLSTM(Koshorek형)이 문장마다 "a '1' (indicating the end of a section) or a '0'"를 낸다. 경계 확률 임계값은 본문에 없다. 군집: 유사도가 τ = μ + k·σ를 넘으면 간선을 잇고, 같은 clique에 속한 **인접** 세그먼트를 합친다. 남은 한 문장짜리 군집은 가장 가까운 군집에 붙이는데, **인접하지 않아도 된다**. k는 512/1024/2048토큰용으로 1.2/0.7/0.4다. **두 단계 고정**이다. — [arXiv 2507.09935](https://arxiv.org/html/2507.09935)

**KohakuRAG (Yeh 외, arXiv 2603.07612, 2026-03) [본문 확인]**
- 계층은 규칙 파서로 만든다. 글꼴 크기가 중앙값의 1.2배 이상인 블록을 제목 후보로 보고, '1.2' 같은 번호 패턴으로 확인한다. 줄 간격이 줄 높이의 1.5배 이상이면 문단 경계로 본다. 임베딩은 상향으로 길이 가중 평균한다. **서식 휴리스틱이므로 우리 제약 밖**이다. — [arXiv 2603.07612](https://arxiv.org/html/2603.07612)

**청킹 서베이 (Śmigielski 외, arXiv 2606.00881, 2026-05) [본문 확인]**
- LLM 없는 경계 방법 목록: Kamradt semantic("monitoring similarity drops between consecutive sentences"), Sequential HAC, Max-Min, S2 Chunking(공간 근접 + 의미 유사 그래프에 spectral clustering, 레이아웃 필요), TextTiling, EDTS(정보 엔트로피로 어휘 균질성 측정, 원문 [미확인]), Mix-of-Granularity(여러 입도로 미리 분할), GraphSeg. — [arXiv 2606.00881](https://arxiv.org/html/2606.00881v1)

**제외 확인**: "Semantic Chunking and the Entropy of Natural Language"(Zhong 외, arXiv 2602.13194)는 이름과 달리 "use large language models to recursively segment" 방식이라 LLM 의존이다. 자식 수 결정 방식은 초록에 없다 [미확인]. — [arXiv 2602.13194](https://arxiv.org/abs/2602.13194)

### Inferences
- TreeSeg의 목적은 **우리 Ward 실험과 같은 SSE 계열**이다. 두 방법의 실질적 차이는 (1) 블록(창) 임베딩과 (2) **전역 best-first 전개**(노드마다 자식 수를 따로 정하지 않고, 모든 잎 가운데 가장 이득이 큰 분할부터 하나씩 함) 두 가지다. (1)은 우리가 이미 시도해 실패했다. (2)는 아직 시도하지 않았다.
- 2024-2026 RAG 청커 가운데 **"다분기 + 자식 수 자동 결정 + 순서 유지 + LLM 없음"**을 모두 갖춘 방법은 찾지 못했다. 우리 구조 엔트로피 DP + 엘보는 이 빈칸에 있다. 동시에 자식 수 결정(정답률 36%)이 아무도 풀지 않은 어려운 부분이라는 뜻이기도 하다.

### Gaps
- Max–Min 원문(Springer)의 식·임계값·AMI 계산 방식은 자동 접근이 막혀 확인하지 못했다.
- EDTS(Wang 2025)는 원문을 찾지 못했다.
- MERCED RAG(Research Square 프리프린트, HDBSCAN/응집 군집 4단계)는 검색 요약에만 나왔고 본문은 읽지 않았다 [미확인].

---

## 2. 정답 절 구조 대비 경계 정확도를 보고한 연구가 있나, 정밀도를 높인 기법은

### Takeaway
**RAG 청커 논문은 대부분 정답 경계 대비 정확도를 재지 않는다.** 하류 검색·생성 지표만 낸다. 예외는 TreeSeg(회의록 층별 Pk/WinDiff, 단 정답 K 제공), Max–Min(AMI 0.85/0.90, 정답 정의 [미확인]), HiChunk의 SC 기준선(HiCBench F1_L1 0.0487, 기존 노트)이다. 경계 정밀도를 직접 높인 "기법"으로 검증된 것은 블록 임베딩(TreeSeg)과 위치 거리 혼합(Qu, 하류 이득 없음)뿐이다.

### Cited Findings
- TreeSeg 층별 Pk(낮을수록 좋음): ICSI L1 0.28 / L2 0.325 / L3 0.326 / L4 0.392, AMI L1 0.35 / L2 0.356 / L3 0.38, TinyRec L1 0.336 / L2 0.399. BertSeg는 ICSI L1 0.343, AMI L1 0.441이고, RandomSeg는 0.44–0.49다. 전체 평균 Pk는 TreeSeg 0.31/0.355/0.367 vs BertSeg 0.388/0.443/0.473이다. **깊은 층일수록 나빠진다**(ICSI L1 0.28 → L4 0.392). — [arXiv 2407.12028](https://arxiv.org/html/2407.12028v1)
- 위 수치는 **정답 K를 준 조건**에서 나왔다("with the ground-truth number of segments K"). — [arXiv 2407.12028](https://arxiv.org/html/2407.12028v1)
- Max–Min: 평균 AMI 0.85와 0.90, LLM들에 걸친 평균 RAG 정확도 0.56을 보고했다. Llama Semantic Splitter는 두 지표 모두 더 낮았다고 한다. 데이터셋과 "정답 경계"가 무엇인지(합성 이어붙이기 여부)는 [미확인]이다. — [검색 요약: 서지 레코드](https://www.bohrium.com/paper-details/max-min-semantic-chunking-of-documents-for-rag-application/1140429572592893953-137363); [Crossref](https://api.crossref.org/works/10.1007%2FS10791-025-09638-7)
- Qu 외: 정답 경계 정확도를 **재지 않았다**("due to the lack of ground-truth at the chunk level"). 이어붙인 문서(짧은 문서 여러 개를 합쳐 약 100문장)로만 평가했고, 경계 점검은 HotpotQA 5개 문서를 정성적으로 본 것이 전부다(부록 E.4). — [arXiv 2410.13070](https://arxiv.org/html/2410.13070)
- Nguyen 외: 분할 지표는 WIKI-50 Pk 35뿐이다(원 논문은 20). RAG 데이터(QASPER 등)에서는 정답 절과 비교하지 않았다. — [arXiv 2507.09935](https://arxiv.org/html/2507.09935)
- KohakuRAG·서베이(2606.00881): 경계 정확도를 보고하지 않았다. 서베이의 하류 Accuracy@5 평균은 Recursive Semantic 89.36, Fixed 87.71, GraphSeg 86.85, Max-min 85.75, LumberChunker 85.44, TextTiling 84.96, Sequential HAC 80.09, DenseX 69.10이다. — [arXiv 2603.07612](https://arxiv.org/html/2603.07612); [arXiv 2606.00881](https://arxiv.org/html/2606.00881v1)
- HiChunk의 SC(임베딩 의미분할) 경계 F1은 기존 노트 hichunk_and_llm_chunkers.md(Table 2)에 있다. HiCBench F1_L1 0.0487, F1_Lall 0.1507이다.

### Inferences
- 우리 진단치(정확한 경계 일치 19%, 줄 단위 AUC 0.60–0.65)는 **실제 문서에서 정답 절 경계와 직접 비교한 드문 수치**다. 비교할 공개 기준은 HiChunk SC의 HiCBench F1 정도뿐이다. 보고 방식은 HiChunk F1_L1/L2/Lall에 맞추는 것이 공정하다.
- TreeSeg의 깊은 층 악화(L1→L4)와 Qu의 "real documents with less topic diversity" 결과는 **절 안쪽이나 하위 수준 경계의 의미 신호가 약하다**는 우리 진단과 같은 방향이다(문헌상 일관된 현상).

### Gaps
- 구조 엔트로피·DP 계열 RAG 청커가 정답 절 대비 "정확 일치율"이나 "절 중간 절단률"을 보고한 사례는 찾지 못했다. Pk/WinDiff/AMI는 근접 오차를 봐주기 때문에 우리 19%와 바로 비교할 수 없다.

---

## 3. 저자들이 직접 적은 경계 정밀도 관련 한계(원문)

### Takeaway
경계 정밀도를 정면으로 다룬 한계 서술은 드물다. 그나마 있는 것은 "의미 유사도만으로는 부족하다", "문맥 없는 임베딩", "주제 다양성이 낮은 실제 문서에서는 이점이 없다", "임계값 선택 문제" 정도다.

### Cited Findings
- Qu 외: "semantic similarity alone is not a reliable measure for effective chunking."(부록 E.4); "the embeddings themselves remained context-free."(5절); "Our synthetic documents had artificially high topic diversity due to random stitching."; semantic chunkers "may not have an edge over fixed-size chunker" on real documents with less topic diversity(4.2절); "the benefits of semantic grouping were often redundant when core evidence was already captured by sentence positions."(4.3절) — [arXiv 2410.13070](https://arxiv.org/html/2410.13070)
- Max–Min(해설 기준): "it can still miss long-range relationships in longer or more complex documents"; 저자 원문 표현인지는 [미확인]. — [Milvus 블로그](https://milvus.io/blog/embedding-first-chunking-second-smarter-rag-retrieval-with-max-min-semantic-chunking.md)
- Nguyen 외: "current models struggle with the complexity of longer texts like books or research articles."; "Future work may explore multi-level segmentation to streamline hierarchical representation in RAG." — [arXiv 2507.09935](https://arxiv.org/html/2507.09935)
- TreeSeg: 경계 오류 분석이 없다. 한계로 든 것은 데이터 다양성, M3Seg 미비교, "our restricted focus on ADA embeddings"다. "Evaluation metrics on ICSI and AMI vary with the resolution of the segmentation and the data extraction process." — [arXiv 2407.12028](https://arxiv.org/html/2407.12028v1)
- 서베이: semantic chunking의 "threshold selection challenges"; "Ineffective segmentation leads to a mismatch in the embedding space."; 문단 단위 정규화 TextTiling은 "frequently resulted in no effective segmentation at all."; 결론 "chunking should be treated as a core research problem in RAG systems rather than a simple preprocessing step." — [arXiv 2606.00881](https://arxiv.org/html/2606.00881v1)
- KohakuRAG: "Our rule-based document parsing relies on heuristics for section detection and may fail on irregular layouts." — [arXiv 2603.07612](https://arxiv.org/html/2603.07612)

### Inferences
- "줄 단위 의미 신호가 약하다"는 우리 진단은 문헌의 공통 한계와 같다. Tech Report 한계 절에 Qu 외 인용으로 뒷받침할 수 있다.

### Gaps
- HiChunk 이외의 2025-2026 트리 RAG 논문 가운데 "자식 수 결정 실패"를 한계로 명시한 원문은 찾지 못했다.

---

## 4. 구조 엔트로피 트리에 바로 결합할 수 있는 단순하고 새로운 아이디어

### Takeaway
제약(LLM·학습·서식·무거운 벌점 식 없음, 같은 임베딩) 안에서 근거가 있는 후보는 세 가지다. 가장 유력한 것은 **TreeSeg식 전역 best-first 전개**다. 노드마다 엘보로 자식 수를 정하는 대신, 트리 전체에서 구조 엔트로피 감소가 가장 큰 분할을 하나씩 수행한다. 이것은 자식 수 정답률 36% 문제를 직접 겨냥한다. 이미 실패한 기법(경계 보정, 창 임베딩, 거리 감쇠, 합의)과 겹치지 않는다.

### Cited Findings (근거)
- TreeSeg: 잎마다 최적 분할을 min-heap에 넣고 전역 최선 잎부터 분할한다. 정지는 K 또는 최소 크기다. — [arXiv 2407.12028](https://arxiv.org/html/2407.12028v1)
- Max–Min: 내부 최소 유사도(청크 "지름")를 적응 임계로 쓰고, 새 단위의 최대 유사도와 비교한다. 임계를 전역 백분위가 아니라 **해당 구간 자신의 응집도**에서 얻는다. — [Milvus 블로그](https://milvus.io/blog/embedding-first-chunking-second-smarter-rag-retrieval-with-max-min-semantic-chunking.md)
- Qu 외: 위치 거리 λ·|a−b|/n 혼합. Nguyen 외: 상대 임계 μ+kσ. — [arXiv 2410.13070](https://arxiv.org/html/2410.13070); [arXiv 2507.09935](https://arxiv.org/html/2507.09935)

### Inferences (아이디어, 모두 미검증 제안)
1. **전역 best-first 이진 분할 → 사후 다분기화** (TreeSeg 차용): 각 구간의 "최적 2분할의 구조 엔트로피 감소량"을 힙에 넣고, 트리 전체에서 가장 큰 것부터 쪼갠다. 다분기는 분할 순서(감소량 크기)로 깊이를 매겨 만든다. 예를 들어 감소량이 부모 분할과 비슷하면 형제로 펴고, 크게 작으면 하위 수준으로 둔다. 노드별 엘보가 사라지고, "어느 절을 먼저 자를지"를 문서 전체에서 비교한다. 정지는 예산(잎 크기 θ 400 같은 기존 크기 규칙)으로 한다. 무거운 벌점 식이 필요 없다.
   - 위험: TreeSeg의 좋은 수치는 **정답 K를 준 조건**이었다. 정지 규칙 없이 이득이 남는지는 우리가 재야 한다. 이진 SSE는 우리 Ward 실험과 목적이 같으므로, 차이는 "전역 순서"에서만 나와야 한다.
2. **Max–Min식 자기 응집 기준으로 자식 수 판정**: 엘보 대신, 후보 분할에서 각 자식 구간의 내부 최소 kNN 유사도(또는 구조 엔트로피상 내부 응집)와 이웃 자식과의 최대 유사도를 비교한다. "이웃과의 최대 유사도 ≥ 내부 최소"이면 그 경계를 지운다(병합). 구간별 상대 기준이라 전역 임계가 없다. 단, 경계 보정 변형이 이미 실패했으므로, **경계 위치가 아니라 경계 존재 여부(자식 수)에만** 쓰는 것이 차별점이다.
3. **위치 항(Qu 외의 λ·d_pos)**: kNN 그래프에 순서 거리를 섞는 것은 거리 감쇠 그래프 실패와 사실상 같다. Qu 외도 하류 이득이 없었다. **비추천**.
- 공통 주의: 문헌상 "정확한 줄 일치"를 높인 비지도·무학습 기법의 근거는 찾지 못했다. 위 1·2는 자식 수와 수준 배정(36% 문제)을 겨냥한다. 정확 일치율 19%를 직접 올린다는 증거는 없다.

### Gaps
- 전역 best-first 전개를 구조 엔트로피(그래프 기반 목적)에 적용한 선행 연구가 있는지는 찾지 못했다. 이 조사 범위에서는 SSE(TreeSeg)와 single-linkage(Yu & Tsai, 기존 노트)뿐이다.
- Max–Min의 정확한 임계 조정식(크기에 따라 엄격해지는 방식)은 원문을 확인하지 못해, 그대로 재현할 수 없다.
