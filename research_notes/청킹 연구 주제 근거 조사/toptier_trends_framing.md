# 2024–2026 최상위 학회 RAG 청킹·문서 구조 인식 검색 연구 지형과 틀(framing) 판단

조사일: 2026-11-18. 학회 표기는 ACL Anthology, CVF, ICLR proceedings에서 확인한 것만 "확인"으로 적었다. 그 밖은 "미확인"으로 표시했다. 인용은 40단어 이하다.

## Q1. A(형식·파서 강건), B(효율), C(예산 인식 적응 입도)와 닮은 틀로 채택된 논문, 그리고 각 논문의 기여와 평가

### Takeaway
채택된 청킹 논문은 대부분 "새 방법 + 품질 향상" 틀이고, 효율은 보조 주장으로 붙는다(B형 보조). 질문마다 입도를 고르는 C형은 COLING 2025(MoG)와 ICLR 2026(SmartChunk)에서 채택 사례가 있어 가장 확실히 받아들여지는 틀이다. 청킹 논문 중에 "형식·파서가 달라도 성능이 유지된다"를 주 기여로 내세운 A형 채택 사례는 찾지 못했다. A형은 OCR·파서 잡음을 다루는 벤치마크·분석 논문(ICCV 2025 OHRBench 등)으로만 존재한다.

### Cited Findings
**구조·계층 청킹(이 프로젝트와 가장 가까운 비교 대상)**
- HiChunk(Lu 외)는 ACL 2026 long(2026.acl-long.1372, pp. 29738–29753)로 채택되었다(확인). 기여는 두 가지다. ① 벤치마크 HiCBench: OHRBench 문서를 바탕으로 다단계 청킹 경계를 사람이 표시하고, 근거가 촘촘한 QA를 합성했다. ② 미세조정한 LLM(Qwen3-4B)으로 계층 구조를 만들고 Auto-Merge 검색을 붙였다 — [ACL Anthology](https://aclanthology.org/2026.acl-long.1372/), [arXiv](https://arxiv.org/html/2509.11552v3)
  - 데이터: Qasper(416문서/1,372QA), LongBench RAG 8개 하위셋(1,550QA), GutenQA(100/3,000), OHRBench T0(214), HiCBench(130문서, T1 659·T2 541) — [arXiv](https://arxiv.org/html/2509.11552v3)
  - 지표: 청킹 정확도(단계별 경계 F1), 근거 재현율(ERec), 생성 F1·ROUGE·Fact-Cov(LLM으로 계산, 5회 평균). 기준선은 FC200, Semantic(bge-large), LumberChunker(DeepSeek-R1)이다. 검색 예산은 기본 4,096토큰이고, 2k–4k를 따로 훑었다. 최대 계층 수(L1–L4) 어블레이션이 있고, 유의성 검정은 없다 — [arXiv](https://arxiv.org/html/2509.11552v3)
  - 문서당 청킹 시간(초)을 표로 보고한다. 예: GutenQA는 SC 16.50 / LC 132.49 / HC 60.19, Qasper는 0.49 / 5.50 / 1.50. 저자도 자기 방법을 두고 "its chunking speed is considerably slower than other semantic-based methods"라고 썼다 — [arXiv](https://arxiv.org/html/2509.11552v3)
  - GutenQA와 OHRBench에서는 방법 간 차이가 작았다. 저자는 이를 근거가 드문 탓으로 설명한다("existing benchmarks generally suffer from evidence sparsity"). 4,000단어 미만과 50쪽 초과 문서는 걸러냈다. 파싱·OCR 오류는 직접 다루지 않는다 — [arXiv](https://arxiv.org/html/2509.11552v3)
- LumberChunker(Duarte 외)는 Findings of EMNLP 2024(pp. 6473–6486)다(확인). LLM이 내용이 바뀌는 지점을 찾는 방식이다. GutenQA(책 100권, 3,000 QA)를 새로 만들었고, 가장 강한 기준선보다 DCG@20이 7.37% 높다고 보고한다 — [ACL Anthology](https://aclanthology.org/2024.findings-emnlp.377)
- MoC(Zhao 외)는 ACL 2025 long(pp. 5172–5189)이다(확인). 청킹 품질 지표 Boundary Clarity와 Chunk Stickiness를 제안했다. 라우터가 입력마다 청커를 고르고, meta-chunker는 정규식을 생성한다. LLM 청킹의 정밀도와 계산 비용 사이 균형을 내세운다 — [ACL Anthology](https://aclanthology.org/2025.acl-long.258), [arXiv](https://arxiv.org/abs/2503.09600v1)
- PIC, "Document Segmentation Matters for RAG"(Wang 외)는 Findings of ACL 2025(pp. 8063–8075)다(확인). 문서 요약을 가짜 지시문으로 삼아 문장–요약 유사도로 문장을 묶는다. 추가 학습이 없고 LLM 호출은 요약 1회뿐이다. 문제 제기는 "Existing semantic-based approaches either require costly LLM calls or fail to adaptively group contextually related sentences"다. 코퍼스는 Wikipedia 2024-12 덤프이고, 지표는 Hits@k와 EM이다. Limitations에 요약 생성 비용과 "evaluation is limited to general-domain tasks"를 적었다 — [ACL Anthology PDF](https://aclanthology.org/2025.findings-acl.422.pdf)
- cAST(Findings of EMNLP 2025, 확인)는 코드의 AST(구문 트리)로 구조 청킹을 한다. 구조 트리를 쓰는 청킹 알고리즘이 Findings에 채택된 사례다 — [ACL Anthology](https://aclanthology.org/2025.findings-emnlp.430/)
- Dense X Retrieval(EMNLP 2024 main, pp. 15159–15177, 확인)은 검색 단위(passage/sentence/proposition)를 비교한다. 명제 단위가 Recall@20을 비지도 검색기에서 +10.1, 지도 검색기에서 +2.7 높인다 — [ACL Anthology](https://aclanthology.org/2024.emnlp-main.845)
- Hash-RAG(Findings of ACL 2025, 확인)는 명제 단위 청킹으로 검색을 개선하고 검색 시간을 90% 줄였다고 주장한다(검색 스니펫 기준, 본문 미확인) — [ACL Anthology PDF](https://aclanthology.org/2025.findings-acl.1376.pdf)

**B형(비용 대비 효과)**
- "Is Semantic Chunking Worth the Computational Cost?"(Qu 외)는 Findings of NAACL 2025다(확인). 새 방법 없이 의미 분할의 비용 대비 효과를 문서 검색, 근거 검색, 답 생성 세 과제로 따진 분석 논문이다 — [ACL Anthology](https://aclanthology.org/2025.findings-naacl.114/)
- ACL 2025 MoC와 Findings ACL 2025 PIC 모두 "LLM 청킹은 비싸다"를 동기로 삼는다. 효율은 단독 기여가 아니라 품질 향상에 붙는 보조 주장이다 — [MoC](https://arxiv.org/abs/2503.09600v1), [PIC](https://aclanthology.org/2025.findings-acl.422.pdf)
- 2026-05 arXiv "Chunking Methods on RAG — Effectiveness Evaluation Against Computational Cost and Limitations"(Wrocław 공대)는 학회 미확인이다. "the first to systematically evaluate the effectiveness of a wide range of chunking methods"라고 주장한다 — [arXiv](https://arxiv.org/abs/2606.00881)

**C형(예산·질문에 맞춘 입도 선택)**
- Mix-of-Granularity(Zhong 외)는 COLING 2025 main(pp. 5756–5774)이다(확인). MoE식 라우터가 질문마다 최적 입도를 고르고, soft label 손실로 학습한다. MoGG는 문서를 그래프로 바꿔 멀리 떨어진 청크도 가져온다. 문제 제기는 "a fixed chunking size does not work well in all cases"다 — [ACL Anthology](https://aclanthology.org/2025.coling-main.384), [arXiv](https://arxiv.org/abs/2406.00456v2)
- SmartChunk Retrieval(Zhang 외, U. Michigan·Adobe)은 ICLR 2026이다(확인, proceedings PDF 머리말). planner가 질문마다 최소·최대 청크 추상화 수준을 예측하고, 경량 압축 모듈이 반복 요약 없이 상위 수준 임베딩을 만든다. RL↔SFT 학습법 STITCH를 쓴다. 데이터는 NarrativeQA, QASPER, QuALITY, NQ에 도메인 밖 NewsQA를 더했다. 지표는 Recall@5, QA F1/ROUGE, 금전 비용($), 지연(s)이다. 기준선은 고정 크기(문장/512), Late chunking, RAPTOR, MAL RAG, GraphRAG다. 구성요소 어블레이션이 있다. 표 2에서 SmartChunk는 F1 0.564·$0.078로, RAPTOR(0.526·$0.398)와 MAL(0.561·$0.301)보다 싸다 — [ICLR 2026 PDF](https://proceedings.iclr.cc/paper_files/paper/2026/file/5c1ff00b27ba052039bb41531236baac-Paper-Conference.pdf)
  - SmartChunk는 Bhat 외(2025, arXiv 2505.21700 "Rethinking Chunk Size For Long-Document Retrieval")를 근거로 들며, "no single granularity works well across heterogeneous queries and document structures"라고 쓴다 — [ICLR 2026 PDF](https://proceedings.iclr.cc/paper_files/paper/2026/file/5c1ff00b27ba052039bb41531236baac-Paper-Conference.pdf)
- HiChunk의 Auto-Merge도 토큰 예산 안에서 자식 청크를 부모 노드로 올려 합치는 방식이다. 예산(2k–4k) 실험이 들어 있어 C형 요소를 품는다 — [arXiv](https://arxiv.org/html/2509.11552v3)

**A형(형식·구조 품질에 대한 강건성)**
- 청킹 방법이 같은 문서를 여러 파서·형식으로 넣어도 성능을 유지한다는 것을 주 기여로 삼은 최상위 학회 채택 논문은 찾지 못했다. 가장 가까운 것은 OHRBench(ICCV 2025)와 아래 Q2의 분석 논문들이다 — [CVF](https://openaccess.thecvf.com/content/ICCV2025/html/Zhang_OCR_Hinders_RAG_Evaluating_the_Cascading_Impact_of_OCR_on_ICCV_2025_paper.html)
- 파서와 청킹을 함께 평가한 연구는 소프트웨어공학 학회(ICSE-SEIP '26, 금융 QA)나 arXiv에 있다. 표가 많은 쪽에서는 파서 선택이 청킹 성능에 영향을 준다고 보고한다. NLP·IR 최상위 학회 채택은 아니다 — [arXiv 2604.12047](https://arxiv.org/pdf/2604.12047), [ACM DL](https://dl.acm.org/doi/10.1145/3786583.3786911); 인도 규제 문서의 파서×청킹 상호작용은 [arXiv 2609.31660](https://arxiv.org/pdf/2609.31660)(학회 미확인)

### Inferences
- 확인된 채택 사례의 기여 유형은 다음과 같다. 새 청킹 알고리즘(LumberChunker, MoC, PIC, cAST, HiChunk), 새 벤치마크(GutenQA, HiCBench, OHRBench), 비용 대비 분석(Qu 외), 질문 적응 입도(MoG, SmartChunk). 채택 논문의 표준 형태는 "새 방법 + 새/공식 벤치마크"다. HiChunk와 LumberChunker는 둘 다 벤치마크를 함께 내놓았다.
- B 단독(HiChunk와 비슷한 성능을 훨씬 싸게)은 약하다. HiChunk 자체가 비용표를 내고 있고, 효율만으로 채택된 청킹 논문은 찾지 못했다. Qu 외는 "비싼 방법이 값어치를 하는가"라는 부정적 분석으로 Findings에 들어갔다. 그러니 B는 "LLM-free 알고리즘이 공식 벤치마크(HiCBench, Qasper, LongBench)에서 HiChunk와 비슷하거나 낫고, 비용은 몇 분의 1"처럼 품질 결과와 묶어야 설득력이 있다.
- C는 MoG와 SmartChunk 때문에 새로움을 주장하기 어렵다. 반대로 말하면 받아들여지는 틀이 검증되어 있다는 뜻이다. 차별점은 "학습 없는 LLM-free 계층에서, 토큰 예산 아래 수준 선택"이 될 것이다. SmartChunk 같은 학습형 planner와 RAPTOR 같은 요약 트리와의 비교가 요구될 가능성이 높다.
- A는 빈자리가 크다. 다만 청킹 분야에서 채택된 선례가 없으므로, 리뷰어에게 "왜 중요한가"를 데이터로 보여줘야 한다. OHRBench의 Formatting Noise 개념과 수치가 가장 좋은 동기 근거다.

### Gaps
- SIGIR 2025, CIKM 2025, NeurIPS 2025 본회의에서 청킹 자체를 주제로 한 논문은 찾지 못했다(검색 1회 기준, ACM DL 목차 전수 확인은 하지 않음).
- RAPTOR(ICLR 2024로 알려짐, arXiv 2401.18059), Late Chunking(arXiv 2409.04701), Meta-Chunking(arXiv 2410.12788)의 채택 학회는 이번에 학회 페이지로 확인하지 못했다. Meta-Chunking은 arXiv에서 학회 정보가 나오지 않았다.
- MoC의 정확한 데이터셋·지표 목록은 본문을 확인하지 못했다.

## Q2. 입력 형식·잡음(OCR·파싱) 강건성 논문이 최상위 학회에 채택되는가

### Takeaway
채택된다. 단 대부분 "벤치마크·분석" 틀이고, 학회는 CV(ICCV/CVPR), NLP Findings, IR(SIGIR)이다. 잡음 유형을 나누고 정도에 따른 성능 하락 곡선을 보이는 것이 공통된 증거 양식이다.

### Cited Findings
- OHRBench, "OCR Hinders RAG"(Zhang 외)는 ICCV 2025(pp. 17443–17453)다(확인). 잡음을 Semantic Noise(인식 오류)와 Formatting Noise(문서 요소 표현의 불균일)로 나눈다. 가장 좋은 OCR도 정답 구조 데이터보다 RAG 종합 점수가 최소 14%(F1 약 5점) 낮다고 보고하고, 잡음 정도와 RAG 성능의 추세 관계를 보인다. HiCBench의 원천 문서가 바로 이 벤치마크다 — [CVF](https://openaccess.thecvf.com/content/ICCV2025/html/Zhang_OCR_Hinders_RAG_Evaluating_the_Cascading_Impact_of_OCR_on_ICCV_2025_paper.html), [arXiv](https://arxiv.org/abs/2412.02592v4), [GitHub](https://github.com/opendatalab/OHR-Bench)
- GARAG, "Typos that Broke the RAG's Back"(Cho 외)는 Findings of EMNLP 2024(pp. 2826–2844)다(확인). 문서에 오타 잡음(inner-shuffle, truncation, 키보드 오류, 자연 오타)을 넣는 공격으로 RAG가 적은 오타에도 크게 무너짐을 보였다 — [ACL Anthology](https://aclanthology.org/2024.findings-emnlp.161)
- "The Power of Noise"(Cuconasu 외)는 SIGIR 2024(pp. 719–729)다(확인, 소속기관 페이지). 검색된 문서의 잡음이나 관련 없는 정도가 생성에 미치는 영향을 분석했다. 무작위 문서를 넣으면 정확도가 최대 약 35% 오른다는 역설적 결과다(출처마다 30% 또는 35%) — [arXiv](https://arxiv.org/abs/2401.14887), [Sapienza](https://www.diag.uniroma1.it/node/28437)
- RoDLA(Chen 외)는 CVPR 2024(pp. 15556–15566)다(확인). 문서 레이아웃 분석 모델의 강건성 벤치마크로, 문서 이미지 약 45만 장(PubLayNet-P, DocLayNet-P, M6Doc-P)을 쓴다. 섭동 강도 지표 mPE와 강건성 저하 지표 mRD를 제안했다. 섭동 유형 수는 CVPR판 12종×3단계, arXiv v1 36종으로 서로 다르다 — [mlanthology](https://mlanthology.org/cvpr/2024/chen2024cvpr-rodla), [arXiv](https://arxiv.org/abs/2403.14442)
- 2026 arXiv "How Do Document Parsers Break? Auditing Structural Vulnerability in Document Intelligence"는 학회 미확인이다. 파서의 구조적 취약성 감사를 주제로 삼는다 — [arXiv](https://arxiv.org/pdf/2605.19309)

### Inferences
- 강건성 틀은 받아들여지지만, 채택 사례는 "벤치마크 + 잡음 분류 + 정도별 하락 곡선"이 핵심이다. 청킹 방법 논문으로 A를 쓰려면 다음이 필요해 보인다. ① 같은 문서를 여러 파서·형식(PDF 파서 여러 개, DOCX, OCR markdown, 구조 없는 평문)으로 바꾼 통제된 조건, ② 구조 품질을 단계별로 떨어뜨린 섭동(제목 제거, 계층 평탄화, 줄바꿈 잡음 등), ③ 하락폭 지표(RoDLA의 mRD 같은 것).
- OHRBench가 HiCBench의 원천이라는 점은 쓸모가 있다. 같은 PDF를 다른 파서로 돌린 판본을 만들어 HiCBench 질문으로 평가하면, 공식 벤치마크를 쓰면서 A형 실험이 된다(추론, 직접 수행한 선례는 확인하지 못함).

### Gaps
- 청킹 또는 검색을 "형식 간 일반화(DOCX vs PDF vs OCR)" 축으로 비교한 최상위 학회 채택 논문은 찾지 못했다.

## Q3. 채택된 청킹 논문의 표준 평가 요소

### Takeaway
공식 벤치마크(Qasper, LongBench, GutenQA, NarrativeQA, HiCBench) + 검색 지표 + 생성 지표 + 강한 기준선(고정·의미·LumberChunker·RAPTOR 등) + 구성요소 어블레이션이 사실상 필수다. 비용·시간표는 최근 논문(HiChunk, SmartChunk)에서 표준이 되어 간다. 유의성 검정과 청크 크기 통제는 채택 논문에서도 자주 빠져 있다. 넣으면 차별점이 된다.

### Cited Findings
- HiChunk(ACL 2026): Qasper·LongBench RAG·GutenQA·OHRBench·HiCBench, 경계 F1·ERec·F1·ROUGE·Fact-Cov(LLM 기반), 토큰 예산 4,096 고정과 2k–4k 훑기, 계층 수 어블레이션, 문서당 시간표. 유의성 검정은 없다 — [arXiv](https://arxiv.org/html/2509.11552v3)
- SmartChunk(ICLR 2026): 공식 QA 5종(NarrativeQA, QASPER, QuALITY, NQ, NewsQA), Recall@5·F1·ROUGE·금전 비용·지연, 강한 트리·그래프 기준선(RAPTOR, MAL, GraphRAG), 구성요소와 학습법 어블레이션, 도메인 밖 평가 — [ICLR 2026 PDF](https://proceedings.iclr.cc/paper_files/paper/2026/file/5c1ff00b27ba052039bb41531236baac-Paper-Conference.pdf)
- LumberChunker(Findings EMNLP 2024): 새 벤치마크 GutenQA, DCG@20·Recall, RAG 파이프라인 비교 — [ACL Anthology](https://aclanthology.org/2024.findings-emnlp.377)
- PIC(Findings ACL 2025): Wikipedia 코퍼스, Hits@k·EM, 기준선은 규칙 기반(문장/문단/고정 100단어)과 의미 기반, 두 LLM — [ACL Anthology PDF](https://aclanthology.org/2025.findings-acl.422.pdf)
- MoC(ACL 2025): 청킹 품질을 직접 재는 새 지표(Boundary Clarity, Chunk Stickiness) — [arXiv](https://arxiv.org/abs/2503.09600v1)
- 대규모 비교 연구(arXiv 2603.06976, 학회 미확인): 36개 전략 × 5개 임베딩. LLM 판정(Mixtral-8x22B, 3점 척도)으로 nDCG@5·Hit@5·MRR@5를 재고, RAM·청킹 시간·색인 크기·지연도 잰다. "structurally coherent approaches such as Paragraph Group Chunking demonstrate more stable behaviour" — [arXiv](https://arxiv.org/html/2603.06976)

**추가 요청 1: LongBench와 실제 PDF/DOCX 코퍼스 사용 현황**
- LongBench: HiChunk가 LongBench RAG 8개 하위셋(1,550QA)을 생성 F1로 보고한다 — [arXiv](https://arxiv.org/html/2509.11552v3). SmartChunk는 LongBench가 아니라 원본 NarrativeQA·QASPER·QuALITY를 쓴다 — [ICLR 2026 PDF](https://proceedings.iclr.cc/paper_files/paper/2026/file/5c1ff00b27ba052039bb41531236baac-Paper-Conference.pdf). Meta-Chunking 저장소는 LongBench를 지원한다고 하지만 논문 내 사용과 학회는 미확인이다 — [arXiv](https://arxiv.org/abs/2410.12788)
- PDF: 채택 논문 중 실제 PDF를 쓰는 것은 OHRBench(ICCV 2025, 비구조 PDF 350개, 6–7개 도메인. 판본마다 도메인 수가 다름)와 그 파생인 HiCBench(ACL 2026, OHRBench 문서에서 4,000단어 이상·50쪽 이하만 사용)다 — [arXiv OHRBench](https://arxiv.org/html/2412.02592v1), [HiChunk](https://arxiv.org/html/2509.11552v3). HiChunk는 PDF를 어떻게 텍스트로 바꿨는지(파서 영향)를 분석하지 않는다.
- DOCX: 확인된 최상위 학회 채택 청킹 논문 중 DOCX 코퍼스로 평가한 사례는 찾지 못했다.

**추가 요청 2: 새 분할·트리 알고리즘이 주 기여인 채택 논문과 그 증거**
- 있다. LumberChunker(LLM 경계 탐지, Findings EMNLP 2024), PIC(요약 유사도 기반 문장 묶기, 학습·LLM 반복 호출 없음, Findings ACL 2025), MoC(ACL 2025), cAST(AST 트리, Findings EMNLP 2025), HiChunk(LLM 계층 구조 + Auto-Merge, ACL 2026) — 위 각 출처
- 이 중 LLM 없이 임베딩 유사도만 쓰는 알고리즘으로 채택된 것은 PIC다. 다만 요약 생성에 LLM을 1회 쓴다. 증거는 대규모 코퍼스(Wikipedia 600만 문서)와 여러 QA, Hits@k와 EM이다 — [ACL Anthology PDF](https://aclanthology.org/2025.findings-acl.422.pdf)
- 군집 기반 트리 구성(RAPTOR, 임베딩 군집 + LLM 요약 트리)은 ICLR 2024로 알려져 있으나 이번에 학회 페이지로 확인하지 못했다. SmartChunk가 RAPTOR를 기준선으로 쓴다 — [ICLR 2026 PDF](https://proceedings.iclr.cc/paper_files/paper/2026/file/5c1ff00b27ba052039bb41531236baac-Paper-Conference.pdf)

### Inferences
- Ward(분산 기반) 계층 군집으로 트리를 만드는 LLM-free 알고리즘을 주 기여로 삼는 틀은 채택 선례(PIC, cAST, HiChunk)와 같은 유형이다. 요구되는 증거는 대체로 다음과 같다. ① HiCBench T1/T2·Qasper·LongBench 같은 공식 벤치마크, ② HiChunk·LumberChunker·Semantic·고정 크기 기준선을 같은 토큰 예산에서 비교, ③ 경계 F1(HiCBench 정답 경계가 있으므로 계층 복원 품질을 직접 잴 수 있음), ④ 생성 지표, ⑤ 시간·비용표, ⑥ 구성요소 어블레이션.
- 유의성 검정(부트스트랩)과 청크 크기 통제는 HiChunk와 SmartChunk에도 없다. 넣으면 "정직한 비교" 측면에서 차별점이 된다.

### Gaps
- 리뷰 의견(OpenReview 공개 리뷰)에서 청킹 논문에 무엇을 요구했는지는 확인하지 못했다. SmartChunk의 OpenReview 리뷰를 보면 알 수 있을 것이다.

## Q4. 형식 강건·구조 잡음 강건 청킹을 명시적으로 요구한 공동체 목소리(CFP·서베이·입장문·벤치마크)

### Takeaway
"형식·구조 잡음에 강건한 청킹"을 문자 그대로 요구하는 워크숍 CFP나 서베이 문구는 찾지 못했다. 가장 가까운 근거는 다음 세 가지다. OHRBench의 Formatting Noise 문제 제기, HiChunk의 "기존 벤치마크가 청킹을 제대로 평가하지 못한다"는 지적, SmartChunk가 인용한 "문서 구조가 이질적이면 단일 입도가 통하지 않는다"는 지적이다.

### Cited Findings
- OHRBench: 잡음 유형을 "Semantic Noise, resulting from prediction errors, and Formatting Noise, arising from non-uniform document element representation"으로 정의하고, 어떤 OCR도 고품질 RAG 지식베이스를 만들기에 충분하지 않다고 결론짓는다 — [arXiv](https://arxiv.org/abs/2412.02592v4)
- HiChunk: "existing benchmarks generally suffer from evidence sparsity", 그래서 "without effectively evaluating chunking methods" — [arXiv](https://arxiv.org/html/2509.11552v3)
- SmartChunk: "no single granularity works well across heterogeneous queries and document structures" — [ICLR 2026 PDF](https://proceedings.iclr.cc/paper_files/paper/2026/file/5c1ff00b27ba052039bb41531236baac-Paper-Conference.pdf)
- PIC Limitations: "our current evaluation is limited to general-domain tasks" — [ACL Anthology PDF](https://aclanthology.org/2025.findings-acl.422.pdf)
- Wrocław 대규모 비교(arXiv 2026, 미채택·미확인): 청킹이 "introduces a range of impactful and often overlooked issues" — [arXiv](https://arxiv.org/abs/2606.00881)

### Inferences
- A형은 "명시적 요구에 답한다"보다 "OHRBench가 보인 형식 잡음 문제를 청킹 단계에서 처음으로 통제 실험한다"로 동기를 세우는 편이 현실적이다.

### Gaps
- 2025–2026 워크숍(KnowledgeNLP, ICDAR 계열 Document Intelligence 등)의 CFP 원문을 확보하지 못했다. 검색으로는 관련 CFP 문구가 나오지 않았고, 학회명을 지정해 다시 찾아야 한다.
- 청킹 전용 서베이(2025–2026)의 "향후 과제" 문구는 2차 출처(블로그)로만 확인되어 인용하지 않았다.
