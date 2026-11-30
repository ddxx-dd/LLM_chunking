# LLM 없는(비생성형) 텍스트 분할 방법 — 특히 계층(다단계) 분할로 문서 트리를 싸게 만들기

> 조사일 2026-11-18. 표기: 출처 URL이 붙은 항목은 해당 페이지에서 직접 확인. **[미검증]**은 기억에 의존했거나 원문 표를 못 본 항목. 지표 Pk·WindowDiff(WD)는 낮을수록 좋음, F1(경계)은 높을수록 좋음.

## 1. 지도학습 분할(Koshorek 2018 → Yu 2023): 대표 성능과 비용

### Takeaway
Wikipedia 목차(제목)를 정답으로 쓰는 지도 분할은 Wiki-727K Pk가 22.13(BiLSTM, 2018) → 15.95(CATS, 2020) → 15.0(LongT5) → 13.89(Longformer+TSSP+CSSL, EMNLP 2023)로 내려왔다. 모두 **평평한(최상위) 경계만 예측**하고, BERT/Longformer급 인코더로 돌아가므로 LLM 생성보다 훨씬 싸다. 하지만 도메인이 바뀌면(Wiki-50, Elements) Pk 25~45로 크게 나빠진다.

### Cited Findings
- Koshorek et al. 2018 (NAACL, "Text Segmentation as a Supervised Learning Task"): Wiki-727K는 Wikipedia 목차로 만든다. "their hierarchical segmentation, as it appears in their table of contents". 727,746문서, 80/10/10 분할. 데이터에는 전체 계층이 남아 있지만("Our dataset provides the entire segmentation information, and an application may choose the appropriate level of granularity"), 모델은 "We train our system to only predict the top-level segmentation (other granularities are possible)" — [ar5iv 1803.09337](https://ar5iv.labs.arxiv.org/html/1803.09337)
- Koshorek 2018 Pk(문장 단위): Wiki-727K 22.13, Wiki-50 18.24(사람 14.97, 무작위 52.65), Cities 19.68, Elements 41.63, Choi 26.26. GraphSeg는 Wiki-50 63.56, Cities 39.95, Elements 49.12. 모델은 2층 BiLSTM(문장 임베딩 + 경계 예측) — [ar5iv 1803.09337](https://ar5iv.labs.arxiv.org/html/1803.09337)
- Glavaš & Somasundaran 2020 (AAAI, CATS): 계층적으로 연결된 Transformer 두 개 + 일관성 보조 목적. "couples the sentence-level segmentation objective with the coherence objective", 교차 언어 임베딩으로 "it can successfully segment texts in languages unseen in training" — [arXiv 2001.00891](https://arxiv.org/abs/2001.00891). Wiki-727K Pk 15.95 (Yu 2023 표에서 재인용) — [arXiv 2310.11772](https://arxiv.org/html/2310.11772v3)
- Lukasik et al. 2020 (EMNLP, "Text Segmentation by Cross Segment Attention"): Transformer 기반 세 모델(Cross-segment BERT, BERT+BiLSTM, Hierarchical BERT), 세 데이터셋에서 SOTA, "smaller models with far fewer parameters"도 성능 유지(초록 요약) — [ACL Anthology 2020.emnlp-main.380](https://aclanthology.org/2020.emnlp-main.380/). Wiki-727K F1: Cross-segment BERT 66.0, Hier. BERT 66.5 (Yu 2023 표 재인용) — [arXiv 2310.11772](https://arxiv.org/html/2310.11772v3). **[미검증]** 원 논문의 Wiki-727K Pk 값(기억상 Cross-segment BERT ≈ 15~16대)은 원문 표를 못 봄.
- Lo et al. 2021 (Findings of EMNLP, Transformer²): 사전학습 Transformer로 문장 임베딩 → 위층 Transformer가 경계 + 문장별 주제 라벨 동시 예측, WikiSection 사용 — [ACL Anthology 2021.findings-emnlp.283](https://aclanthology.org/2021.findings-emnlp.283). WikiSection Pk: en_city 9.1, en_disease 18.8 (Yu 2023 재인용) — [arXiv 2310.11772](https://arxiv.org/html/2310.11772v3)
- Yu et al. 2023 (EMNLP, "Improving Long Document Topic Segmentation Models With Enhanced Coherence Modeling"): Longformer + TSSP(주제·문장 수준에서 섞은 문서의 원래 인접 관계 예측) + CSSL(같은 주제 문장끼리 더 가깝게 하는 대조학습). Wiki-727K: F1 73.74→77.16, Pk 15.0→13.89 (Longformer-Base 단독 Pk 14.40, WD 15.50; 최종 Pk 13.89, WD 14.99) — [arXiv 2310.11772](https://arxiv.org/html/2310.11772v3)
- 같은 표의 다른 기준선(Wiki-727K): Seq-BERT-Base Pk 17.35 / F1 70.39, Seq-ELECTRA-Base Pk 15.83 / F1 73.74, LongT5-Base(Inan et al.) Pk 15.0~15.4 — [arXiv 2310.11772](https://arxiv.org/html/2310.11772v3)
- WikiSection(en_city / en_disease Pk): SECTOR 14.4 / 26.8, S-LSTM 9.1 / 20.0, Tipster 8.3 / 14.2, Longformer+TSSP+CSSL 7.38 / 15.44, 사전학습 Longformer+TSSP+CSSL 6.48 / 13.66 — [arXiv 2310.11772](https://arxiv.org/html/2310.11772v3)
- 도메인 이동(WikiSection 학습 → 외부 평가, Pk): WIKI-50에서 BayesSeg 49.2, GraphSeg 63.6, SECTOR 28.6, CATS 29.3, Longformer 28.76, 제안 25.70. Elements에서 BayesSeg 35.6, GraphSeg 49.1, 제안 31.06 — [arXiv 2310.11772](https://arxiv.org/html/2310.11772v3)
- 비용: V100 1장, 배치 1에서 BERT-Base(512) 초당 19.5K 토큰, Longformer-Base(2048) 초당 15.9K 토큰. 보조 목적은 추론 비용 0, TSSP 증강 때문에 학습 시간은 약 2배 — [arXiv 2310.11772](https://arxiv.org/html/2310.11772v3)

### Inferences
- 초당 1.5만 토큰 이상이면 수천 문서 코퍼스도 GPU 1장에서 수 분~수십 분 수준 → LLM 생성형 분할(문서마다 수천 토큰 생성)보다 수십~수백 배 싸다고 볼 수 있음(직접 비교 수치는 없음).
- Wiki-727K Pk 개선 폭(22→14)이 대부분 "더 긴 문맥 + 사전학습 인코더"에서 왔고, 도메인 밖 성능은 여전히 Pk 25~30대 → 우리 docx/논문 PDF 같은 비위키 문서에 그대로 쓰면 기대보다 약할 가능성.

### Gaps
- Lukasik 2020 원문 표(Pk, Choi, RST-DT, 파라미터 수)를 직접 확인하지 못함.
- "문장 임베딩 + 작은 분류기(로지스틱/MLP)" 형태의 단순 지도 분할의 최신 수치를 다룬 대표 논문은 이번 조사에서 찾지 못함(Koshorek의 BiLSTM이 사실상 그 계열).

## 2. 계층(다단계) 분할 — 경계와 깊이를 함께 내는 방법

### Takeaway
진짜로 **중첩된 트리**를 출력하는 LLM-free 방법은 적다: Eisenstein 2009(베이지안, 다중 규모 어휘 응집), TreeSeg 2024(임베딩 + 분할형 군집, 이진 트리, 비지도), TocBERT 2024(제목·소제목 탐지) 정도. 주류 신경 분할기(Koshorek, CATS, Lukasik, Yu)는 모두 평평한 경계만 낸다. 최근 다단계 목차 생성은 LLM(LoRA, HiChunk 류)으로 넘어가는 추세다.

### Cited Findings
- Eisenstein 2009 (NAACL, "Hierarchical Text Segmentation from Multi-Scale Lexical Cohesion", pp. 353–361) — [ACL Anthology N09-1040](https://aclanthology.org/N09-1040/). **[미검증: 초록·수치는 PDF 텍스트를 추출하지 못해 기억에 의존]** 어휘 응집을 다중 규모 현상으로 보고, 각 단어를 "pyramid of latent topic models"에서 뽑는 베이지안 모델로 계층 분할을 유도; 전역 최적 계층 분할 동적계획 + collapsed variational inference를 번갈아 수행; 의학 교과서(장·절 구조)에서 평가, 휴리스틱 계층 기준선보다 우수하다고 보고.
- TreeSeg (Gklezakos, Misiak, Bishop; arXiv 2407.12028, 2024-06): 발화 블록 임베딩(text-embedding-ada-002, 앞 W개 발화 포함) → 각 리프에서 1차원 군집 손실(구간 평균까지 제곱오차)을 최소화하는 분할점을 찾아 재귀적으로 둘로 나눔 → 이진 트리. 최소 구간 M, 원하는 개수 K에 도달하면 멈춤. 누적합 + min-heap으로 빠르게 계산. "W is the sole hyperparameter of TreeSeg". 저자는 TextTiling의 첫 분할형 군집 변형이라고 주장 — [arXiv 2407.12028](https://arxiv.org/html/2407.12028v1)
- TreeSeg 결과(Pk/WD 전체): ICSI 0.310/0.353, AMI 0.355/0.396, TinyRec 0.367/0.382; BertSeg는 0.388/0.432, 0.443/0.480, 0.473/0.486; HyperSeg 0.453~0.485. 수준별 Pk(ICSI): L1 0.28, L2 0.325, L3 0.326, L4 0.392 — 깊어질수록 나빠짐. 평가 방식: "For each level of resolution we query each model with the ground-truth number of segments K" (정답 개수 K를 줌) — [arXiv 2407.12028](https://arxiv.org/html/2407.12028v1)
- TocBERT (arXiv 2406.19526, 2024): 서식 없는 의료 문서(MIMIC-III 퇴원 요약)에서 의미 벡터로 제목·소제목을 탐지하는 계층 분할; 선형/계층 분할을 구분해 정의 — [arXiv 2406.19526](https://arxiv.org/pdf/2406.19526) (수치 미확인)
- 법률 약관(ToS) 구조 분할 (Aumiller et al., arXiv 2012.03619): 계층 절 구조 데이터셋을 만들지만 모델은 최상위 절만 다루고 하위 절은 대체로 무시 — [arXiv 2012.03619](https://arxiv.org/pdf/2012.03619) (검색 요약 기준)
- 중국어 문단 단위 주제 분할 + 개요(outline) 생성 코퍼스·벤치마크 (arXiv 2305.14790, 2023) — [arXiv 2305.14790](https://arxiv.org/pdf/2305.14790) (계층 세부는 미확인)
- 레이아웃 기반 목차 트리: Detect-Order-Construct (arXiv 2401.11874)는 제목 간 부모-자식·형제 관계를 의존 구문 분석처럼 예측하고 트리 삽입 알고리즘으로 목차 트리를 만듦; Bentabet et al. (arXiv 1911.08836)은 탐지된 제목마다 계층 수준을 예측하는 신경 파이프라인 — [arXiv 2401.11874](https://arxiv.org/pdf/2401.11874), [arXiv 1911.08836](https://arxiv.org/pdf/1911.08836) (검색 요약 기준, 둘 다 시각/서식 신호를 쓰는 비생성형)
- LLM 쪽 대비: Freisinger et al. (Interspeech 2025, arXiv 2601.02128)은 발화 대본의 다단계 목차(주제·하위 주제 경계)를 zero-shot 프롬프트와 LoRA 미세조정 LLM으로 생성, 모든 수준을 한 지표로 묶도록 평가 지표를 변형, "established topic segmentation baselines" 대비 유의한 개선 보고(기준선 이름·수치는 초록에 없음) — [arXiv 2601.02128](https://arxiv.org/abs/2601.02128)
- Koshorek 데이터는 계층을 모두 보존하므로 절-소절 수준 예측용 정답으로 바로 쓸 수 있으나 원 논문은 최상위만 학습 — [ar5iv 1803.09337](https://ar5iv.labs.arxiv.org/html/1803.09337)

### Inferences
- TreeSeg식 "임베딩 + 분할형 이진 분할(누적합으로 O(n) 비용 계산)"은 우리 프로젝트의 구조 뼈대 + 큰 절 안 Ward(응집형) 방식과 같은 계열의 반대 방향(하향식) 변형이다. 둘 다 트리를 공짜로 얻지만, 이진 트리 깊이 ≠ 실제 제목 수준이므로 "수준(level)"을 정하려면 별도 절단 규칙(높이 임계값·K)이 필요.
- 다단계 평가에서 정답 K를 주는 관행(TreeSeg)은 실제 사용 조건보다 유리한 설정이다. 실제 RAG에선 K를 모른다.
- 다중 규모 "persistence"(여러 임계값에 걸쳐 살아남는 경계를 상위 수준으로 보는 생각)를 텍스트 분할에 명시적으로 적용한 논문은 이번 조사에서 찾지 못함. 응집형 군집의 덴드로그램 높이나 KCPD 벌점 β를 키워가며 남는 경계를 상위 수준으로 보는 방식이 자연스러운 후보(추론).

### Gaps
- Eisenstein 2009의 정확한 수치(데이터셋·WD 값)를 원문에서 확인하지 못함.
- 2020~2025 사이 "Wikipedia 절/소절 수준을 함께 예측"하는 비생성형 신경 모델의 대표 논문을 찾지 못함(검색 도구도 "dedicated 2023–2024 paper"를 못 찾았다고 보고). 존재하지 않는다고 단정할 수는 없음.
- Freisinger 2025의 비LLM 기준선 수치, 다단계 지표 정의 미확인.

## 3. 비지도 방법(TextTiling, C99, BayesSeg, GraphSeg, KCPD, 임베딩 기반)

### Takeaway
고전 비지도(TextTiling·C99·BayesSeg·GraphSeg)는 위키 계열에서 Pk 45~65로 약하다. 문장 임베딩 + 변화점 탐지(Embed-KCPD, 2026-01)는 학습 없이 Wiki-50 Pk 38~47, Wiki-300 33 수준까지 내려 비지도 중 최고권이지만 지도 모델(Wiki-50 Pk 16~18)과는 여전히 큰 차이가 있고, 평평한 분할만 다룬다.

### Cited Findings
- Embed-KCPD (Jia & Diaz-Rodriguez, arXiv 2601.18788, 2026-01-26; 선행판 arXiv 2510.03437 "Consistent Kernel Change-Point Detection under m-Dependence for Text Segmentation"): 고정 인코더 문장 임베딩 + 벌점화 커널 변화점 목적(RBF/코사인), 벌점 β_T = C·√(T log T), C는 비지도 elbow로 선택, 학습 없음. "can be optimized exactly with dynamic programming and efficiently with pruning (PELT)", PELT는 "under mild conditions has computational cost linear in the document length" — [arXiv 2601.18788](https://arxiv.org/html/2601.18788v1)
- Embed-KCPD Pk/WD(대표값; 페이지 추출이 깨져 있어 원 PDF와 대조 필요): Wiki-300 32.4~34.2, Wiki-50 38.0~47.2, Elements 32.1~44.9, arXiv(초록 이어붙임) 7.9~14.7. 기준선: TextTiling Wiki-300 60.3 / Wiki-50 47.6 / Elements 49.6; 임베딩 TextTiling(MPNet) 38.1 / 38.9 / 60.8; GraphSeg 50.7 / 50.2 / 52.9; Coherence 50.2 / 53.5 / 42.4. 지도 참고치: CATS Wiki-50 16.5, TextSeg Wiki-50 18.2 — [arXiv 2601.18788](https://arxiv.org/html/2601.18788v1)
- Embed-KCPD 저자 주장: "Embed-KCPD variants outperform all baselines across most datasets and evaluation metrics", "even when TextTiling is augmented with sentence embeddings, Embed-KCPD typically achieves superior performance"; 단, Choi에서는 "Coherence achieves the best scores on the 3–11 and 9–11 groups". LLM 기준선 없음, 계층 분할 다루지 않음 — [arXiv 2601.18788](https://arxiv.org/html/2601.18788v1)
- 주의: 임베딩 TextTiling은 Wiki-50(38.9)에서 일부 Embed-KCPD 변형(최대 47.2)보다 좋음 → "항상 우세"는 아님 — [arXiv 2601.18788](https://arxiv.org/html/2601.18788v1)
- 고전 비지도의 도메인 밖 Pk(Yu 2023 표 재인용): BayesSeg WIKI-50 49.2 / Elements 35.6, GraphSeg 63.6 / 49.1 — [arXiv 2310.11772](https://arxiv.org/html/2310.11772v3)
- TreeSeg(비지도, 학습 없음, 임베딩 + 분할형 군집)는 회의 대본에서 BertSeg(비지도 BERT 유사도 기반)보다 Pk 0.06~0.11 낮음 — [arXiv 2407.12028](https://arxiv.org/html/2407.12028v1)
- **[미검증, 고전 정보]** TextTiling(Hearst 1997, CL), C99(Choi 2000, NAACL; 순위 행렬 + 분할형 군집 — C99 역시 하향식 분할이라 이론상 트리를 남김), BayesSeg(Eisenstein & Barzilay 2008, EMNLP), GraphSeg(Glavaš et al. 2016, *SEM; 문장 유사도 그래프의 최대 클리크).

### Inferences
- 비지도 계열의 "트리 부산물": C99·TreeSeg(분할형), 응집형 군집(Ward), KCPD에서 벌점 β를 바꿔가며 얻는 중첩 경계 집합 — 모두 추가 학습 없이 다수준 경계를 만들 수 있다. 다만 KCPD의 β 경로가 중첩(상위 경계 ⊂ 하위 경계)을 보장하지는 않으므로 트리로 쓰려면 강제 정렬이 필요(추론).
- 위키 기준 비지도 최선(Pk ~33~40)과 지도(14~18) 사이 격차가 크므로, 제목이 있는 코퍼스라면 제목에서 약지도 학습을 하는 쪽이 비용 대비 효과가 클 가능성.

### Gaps
- C99·BayesSeg를 Embed-KCPD와 같은 조건에서 비교한 표는 이번에 확인 못 함.
- 임베딩 다중 규모 TextTiling 변형(여러 창 크기)에 대한 2020년 이후 정량 비교 논문을 찾지 못함.

## 4. 제목에서 자기/약지도 학습(제목을 지우고 경계·수준 예측)

### Takeaway
Wiki-727K(Koshorek 2018), WikiSection/SECTOR(Arnold 2019)가 사실상 "제목 구조를 정답으로 삼는 약지도"의 원형이다. 하지만 **수준(level)까지 예측하도록 학습한 비생성형 모델은 거의 없다** — 데이터는 계층을 보존하지만 학습은 최상위 경계만. 이 부분이 비어 있는 틈이다.

### Cited Findings
- Wiki-727K는 목차에서 자동 생성된 라벨이며 전체 계층을 보존, 모델은 최상위만 학습 — [ar5iv 1803.09337](https://ar5iv.labs.arxiv.org/html/1803.09337)
- SECTOR (Arnold et al., arXiv 1902.04793; TACL 2019): 문서를 절로 나누고 각 절에 주제 라벨을 붙임(WikiSection 데이터셋; 절 제목을 주제 라벨로 정규화) — [arXiv 1902.04793](https://arxiv.org/pdf/1902.04793v1). WikiSection Pk en_city 14.4, en_disease 26.8 (SEC>T+bloom) — [arXiv 2310.11772](https://arxiv.org/html/2310.11772v3)
- Transformer²도 경계 + 주제 라벨을 함께 예측(제목 유래 라벨) — [ACL Anthology 2021.findings-emnlp.283](https://aclanthology.org/2021.findings-emnlp.283)
- Yu 2023의 TSSP는 문서를 주제·문장 수준에서 섞고 원래 관계를 복원하게 하는 자기지도 보조 과제 — 계층(주제/문장) 두 수준을 학습 신호로 쓰지만 출력은 평평한 경계 — [arXiv 2310.11772](https://arxiv.org/html/2310.11772v3)
- 실무 재사용 예: Nguyen et al. 2025 (arXiv 2507.09935)는 Koshorek 모델을 Wiki727k 10만 문서로 재학습(WIKI-50 Pk 35, 원 논문 20 대비 악화; "we used a smaller dataset and fewer training epochs")해 RAG 청킹에 사용 — [arXiv 2507.09935](https://arxiv.org/html/2507.09935)

### Inferences
- "제목 지우기 → 경계 + 수준(절/소절) 동시 예측"을 우리 코퍼스(docx·PDF의 Docling 제목)로 학습하는 것은 선행연구 데이터 구조상 자연스럽지만 직접 수행한 논문은 이번 조사에서 확인되지 않음 → 기여 지점 후보.
- 제목 기반 정답은 저자 편집 관행(절 길이 편차, 서론 등)을 그대로 학습하므로, RAG에 맞는 "크기"와 반드시 일치하지는 않음.

### Gaps
- "Text segmentation as weak supervision from document structure"라는 제목의 특정 논문은 찾지 못함(존재 여부 미확인).
- 수준 예측(heading level) 정확도를 보고한 비생성형 텍스트 전용 모델의 수치 없음(레이아웃 기반 목차 생성 논문만 존재).

## 5. 분할 지표가 좋아지면 RAG 검색이 좋아지는가

### Takeaway
Pk/WD와 검색 지표(recall@k, MRR)의 상관을 직접 측정한 연구는 찾지 못했다. 간접 증거는 엇갈린다: 지도 분할 + 군집 청킹은 고정 크기보다 QA 1~3점 개선(단일 실행), 반면 의미 청킹 전반은 "비용 대비 일관된 이득 없음".

### Cited Findings
- Nguyen et al. 2025 (arXiv 2507.09935, 2025-07): Koshorek 분할 + 클리크 기반 군집, bge-m3 + GPT-4o-mini. 고정 크기 대비 QASPER F1 21.95 vs 20.33(512), 24.67 vs 22.07(1024); QuALITY 63.77 vs 60.23(512); NarrativeQA(1024) ROUGE-L 26.54 vs 23.86. 분할기 자체는 WIKI-50 Pk 35로 원 논문(20)보다 나빴는데도 이득이 남; 단일 실행, 분산·유의성 없음; 계층은 2단계(분할 → 군집)이지 다단계 트리 아님; "current segmentation models struggle with multi-level data and long documents"를 이유로 하향식 대신 상향식 채택 — [arXiv 2507.09935](https://arxiv.org/html/2507.09935)
- Qu, Tu, Bao 2024 ("Is Semantic Chunking Worth the Computational Cost?", arXiv 2410.13070; **[미검증]** NAACL 2025 Findings 게재로 기억): 문서 검색·근거 검색·답 생성 세 과제에서 "the computational costs associated with semantic chunking are not justified by consistent performance gains" — [arXiv 2410.13070](https://arxiv.org/abs/2410.13070)
- 검색 결과 요약: Pk와 RAG 검색 지표 상관을 직접 측정한 연구는 발견되지 않음; 관련 2026 논문(arXiv 2603.06976 청킹 전략·임베딩 민감도)은 검색 지표 간 상관만 보고 — [arXiv 2603.06976](https://arxiv.org/html/2603.06976)
- Embed-KCPD·TreeSeg·Yu 2023 모두 분할 지표만 보고하고 다운스트림 검색/RAG 평가 없음 — [arXiv 2601.18788](https://arxiv.org/html/2601.18788v1), [arXiv 2407.12028](https://arxiv.org/html/2407.12028v1), [arXiv 2310.11772](https://arxiv.org/html/2310.11772v3)

### Inferences
- Nguyen 2025에서 분할 품질이 원본보다 크게 나빠도(Pk 35) 검색이 좋아졌다는 점은 "Pk 개선 ≠ 검색 개선"을 시사(분할 품질보다 크기 통제·군집 표현이 이득의 원천일 수 있음). 우리 실험 1 결과(lumber≈recursive, F1 차이는 크기 분포 효과)와 같은 방향.
- 따라서 트리 구축 방법은 Pk/WD만이 아니라 **크기를 맞춘 상태의 검색 지표**로 평가해야 공정함.

### Gaps
- 분할 지표(Pk, WD, 경계 F1, 다수준 지표)와 검색 지표의 상관을 여러 분할기에서 체계적으로 잰 연구 없음 — 직접 기여 가능한 빈칸.
- LLM 기반 계층 분할(HiChunk, LumberChunker, Freisinger 2025 LoRA)과 비생성형 계층 분할(TreeSeg, Eisenstein 2009, 지도 분할 + 군집)을 같은 조건(같은 크기, 같은 검색기)에서 비교한 결과를 찾지 못함.

## 부록: 요약 비교표(검증된 수치만)

| 방법 | 연도·출처 | 학습 | 출력 | 대표 수치 |
|---|---|---|---|---|
| TextSeg BiLSTM (Koshorek) | NAACL 2018 | 지도(위키 목차) | 평평(최상위) | Wiki-727K Pk 22.13, Wiki-50 18.24 |
| CATS (Glavaš & Somasundaran) | AAAI 2020 | 지도 + 일관성 | 평평 | Wiki-727K Pk 15.95 |
| Cross-seg / Hier. BERT (Lukasik) | EMNLP 2020 | 지도 | 평평 | Wiki-727K F1 66.0 / 66.5 |
| Transformer² (Lo) | Findings EMNLP 2021 | 지도 + 주제 라벨 | 평평 + 라벨 | WikiSection Pk 9.1 / 18.8 |
| Longformer+TSSP+CSSL (Yu) | EMNLP 2023 | 지도 + 자기지도 보조 | 평평 | Wiki-727K Pk 13.89, F1 77.16 |
| Embed-KCPD | arXiv 2026-01 | 없음 | 평평 | Wiki-300 Pk ~33, Wiki-50 38~47 |
| TreeSeg | arXiv 2024-06 | 없음 | **이진 트리** | ICSI Pk 0.310, AMI 0.355 (정답 K 제공) |
| Eisenstein hierarchical | NAACL 2009 | 없음(베이지안) | **계층** | 수치 미검증 |
| Koshorek 분할 + 군집 청킹 | arXiv 2025-07 | 지도 | 2단계 | QASPER F1 +1.6~2.6 vs 고정 크기 |
