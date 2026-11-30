# 서식 휴리스틱·생성형 LLM 없이 평문에서 제목(절 시작)과 그 계층 수준을 찾는 방법

작성 2026-11-18. 같은 폴더의 `structure_recovery.md`(레이아웃·서식 기반 제목 복원, 원격 지도 라벨), `llm_free_segmentation.md`(TreeSeg·Eisenstein 2009·TocBERT·Koshorek 등 분할 일반), `tree_rag_trends.md`(트리 RAG 동향)와 겹치는 내용은 짧게만 적었다.
표기: [미확인] = 원문에서 직접 확인하지 못함(검색 요약·기억에 의존). 직접 읽은 곳은 출처 옆에 "(본문 확인)"으로 적음.

---

## 1. 의미·임베딩 신호: "제목/주제문은 뒤따르는 본문을 대표한다"

### Takeaway
"제목(또는 주제문)이 뒤 본문과 의미적으로 비슷하다"는 신호를 **제목 검출 자체**에 직접 쓴 동료심사 논문은 찾지 못했다. 가장 가까운 것은 (a) 절 내용에서 제목을 **생성/분류**하는 연구(SECTOR의 headings 과제, Outline Generation, Field 2020), (b) 요약의 **방향성 중심성**(PacSum, HipoRank: 절 경계 근처 문장이 중요)이다. 즉 "본문 → 제목" 방향은 많이 했고, "제목 후보 → 본문 대표성 점수 → 경계·수준"으로 뒤집어 쓴 것은 비어 있다.

### Cited Findings
- **SECTOR** (Arnold et al., TACL 2019, vol.7 pp.169–184) — [arXiv 1902.04793](https://ar5iv.labs.arxiv.org/html/1902.04793) (본문 확인)
  - 방법: 문장별 LSTM이 잠재 "주제 임베딩"을 학습. 두 과제: (a) 정규화된 주제 라벨 분류(softmax), (b) **headings 과제 = 원래 절 제목의 단어 가방(multi-hot)을 sigmoid로 예측**. 경계는 주제 임베딩을 PCA(16차원)·가우시안 평활(σ=2.5) 후 연속 벡터 코사인 거리(정·역방향 기하평균, "bemd")의 국소 최대에서 시작.
  - 학습 필요: 예(WikiSection, 영어·독일어, 질병·도시, 38k 문서·242k 절; 제목이 곧 원격 지도 라벨).
  - 결과: en_city 주제 30개 분할+분류 F1 71.6(기존 CNN+기준 분할 대비 +29.5). headings 과제 en_city Pk 17.9 / MAP 71.1, en_disease Pk 30.7 / MAP 57.3. 교차 데이터셋 Wiki-50 Pk 28.6(fullwiki 학습), Cities 33.4, Elements 42.8.
  - 계층: 명시적 모델링 없음. 하위 절을 그대로 평평하게 평가.
  - 한계(원문): "lacks performance on cross-dataset evaluation"; "both models fail to segment the complication section near the end, because it consists of an enumeration."
- **Outline Generation (OG), HiStGen** (Zhang, Guo, Fan, Lan, Cheng; SIGIR 2019 pp.745–754) — [arXiv 1905.10039](https://ar5iv.labs.arxiv.org/html/1905.10039) (본문 확인)
  - 방법: 문단 열 → 절 경계(마르코프 문단 의존) + 절마다 제목 생성(section-aware attention, 제목 간 마르코프 의존 + 중복 방지 review). 세 일관성: 문단-문단, 절-제목, 제목-제목.
  - 데이터: WIKIOG 약 1.75M 위키 문서(유명인·도시·음악), 문서당 평균 절 ~4.8.
  - 결과(mixture): EM_sec 37.58, 제목 Rouge-1 recall 58.01, EM_outline 16.74(최고 단계별 기준선 13.12).
  - 생성형 seq2seq이지만 소형(LLM 아님). 학습 필요.
  - 한계(원문): "We only make use of the first-level headings as our ground-truth, and leave the deeper-level headings ... generation for the future study." / "In the future work, we would like to extend our model to produce hierarchical outlines for documents."
- **위키 절 제목 생성 + 절 임베딩** (Field, Rothe, Baumgartner, Yu, Ittycheriah; WNGT@ACL 2020) — [arXiv 2005.11216](https://arxiv.org/abs/2005.11216)
  - 트랜스포머 인코더 + 여러 디코더. attention 디코더는 점수가 높지만 대부분 본문 단어 복사(추출형). attention 없는 디코더가 의미를 더 잘 담고 **절 임베딩**으로 쓸 수 있음 → 군집. 위키 제목은 "History" 같은 추상형과 본문 단어가 그대로 들어가는 추출형이 섞여 있음. 수치는 초록에 없음 [미확인].
- **PacSum** (Zheng & Lapata, ACL 2019 pp.6236–6247) — [ACL P19-1628](https://aclanthology.org/P19-1628/)
  - BERT 문장 표현 + **방향 그래프 중심성**: 앞 문장과의 유사도와 뒤 문장과의 유사도에 다른 가중치. 뉴스 3종에서 강한 기준선을 크게 앞섬. 검색 요약 기준으로 최적 λ1(앞쪽 유사도 가중)이 음수 = "앞 내용과 비슷하면 중심성이 오히려 떨어짐" [미확인: 표 수치 직접 확인 못함].
  - 학습 불필요(가중치 몇 개만 검증셋 조정).
- **HipoRank** (Dong, Mircea, Cheung; EACL 2021) — [arXiv 2005.00513](https://arxiv.org/pdf/2005.00513)
  - 문장-절 2단 계층 그래프 + 비대칭 경계 함수: 절 시작/끝에 가까운 문장으로 가는 간선에 가중. PubMed·arXiv에서 비지도 기준선 대비 크게 우세(수치 [미확인]). **절 구조가 이미 주어져야** 함.
- **분할+요약 동시 학습** (Cho, Song, Wang, Liu, Yu; EMNLP 2022 pp.106–118) — [ACL 2022.emnlp-main.8](https://aclanthology.org/2022.emnlp-main.8): 문장 표현을 추출 요약과 절 분할로 함께 학습, 공개 벤치마크 SOTA·장르 간 전이 개선 보고. 수치 [미확인].
- 고전(연도 범위 밖, 참고): Branavan et al. ACL 2007 "Generating a Table-of-Contents"는 계층 분할을 입력으로 받고 제목만 트리 전체 일관되게 생성. Erbs et al. RANLP 2013(R13-1033)은 목차 생성 = 분할 + 제목 생성 + 계층 식별로 나누고 "계층 식별은 자동으로 충분, 제목 생성은 사용자 상호작용 필요"라고 보고 [미확인: 검색 요약 기준].

### Inferences
- [추론] "제목 = 본문 요약 같은 문장"이라는 가정은 SECTOR headings 과제와 Field 2020의 "추출형 제목이 많다"는 관찰로 간접 지지된다. 따라서 후보 줄 s의 **전방 대표성** rep(s) = cos(e(s), mean(e(본문 뒤 k문장))) − cos(e(s), mean(e(앞 k문장)))는 PacSum의 방향 중심성을 "절 시작 탐지"로 옮긴 것으로 볼 수 있다. 이 형태를 제목 검출 점수로 쓴 논문은 이번 조사에서 없었다.
- [추론] 단, 짧은 제목("Results", "서론")은 임베딩이 범용적이어서 대표성 점수가 약할 수 있다. Field 2020의 "추상형 제목" 부분이 이 위험에 해당.

### Gaps
- "주제문(topic sentence) 탐지"를 임베딩 중심성으로 직접 평가한 NLP 학회 논문 미발견(심리학 연구만 검색됨).

---

## 2. 제목을 지운 구조화 코퍼스로 학습하는 작은 인코더(자기·원격 지도)

### Takeaway
"위키 제목·HTML 태그를 지우고 경계(+수준)를 맞히게 학습"은 Koshorek 2018 이후 표준이다. **수준까지** 예측하는 비생성형 신경 모델은 Nair et al. 2023(Findings EACL, 신경 CRF, 위키 700K 계층 코퍼스)이 가장 가깝다. 제목 줄 자체를 분류하는 쪽은 TocBERT(의료), Gopinath 2018(웹)처럼 도메인 한정이다. 교차 도메인 전이는 반복적으로 약점으로 보고된다.

### Cited Findings
- **Nair, Garimella, Srinivasan, Modani, Chhaya, Karanam, Shekhar — "A Neural CRF-based Hierarchical Approach for Linear Text Segmentation"** (Findings EACL 2023) — [ACL 2023.findings-eacl.65](https://aclanthology.org/2023.findings-eacl.65/)
  - 경계를 바로 예측하지 않고 **계층 분할 트리**를 추론. 위키 HTML 태그로 절·소절과 그 수준을 정답으로 만든 700K+ 문서 코퍼스. 노드-자식 의존을 모델링하는 신경 CRF + 데이터 증강. 풍부 자원·교차 도메인·few-shot에서 기존 대비 동등 이상 보고. 출력 형식·수치 [미확인](PDF 텍스트 추출 실패).
- **Koshorek et al. 2018 (NAACL)**: 위키 목차로 Wiki-727K 구축, 계층은 데이터에 있으나 최상위만 학습 — `llm_free_segmentation.md` 1·2절 참고.
- **CATS** (Glavaš & Somasundaran, AAAI 2020, 34(05) 7797–7804) — [arXiv 2001.00891](https://ar5iv.labs.arxiv.org/html/2001.00891)
  - 2단 트랜스포머 + **보조 일관성 과제**(원문 조각 vs 문장 섞은 조각 구분 = 자기지도 신호). Wiki-50 Pk 16.5, Elements 18.4(집계 사이트 수치 [미확인]). 교차 언어 단어 임베딩으로 **zero-shot 언어 전이** 보고. 평평한 경계만.
- **Segment any Text (SaT)** (Frohmann, Sterner, Vulić, Minixhofer, Schedl; EMNLP 2024 pp.11908–11941) — [ACL 2024.emnlp-main.665](https://aclanthology.org/2024.emnlp-main.665): 구두점 의존을 줄이는 사전학습으로 85개 언어 문장 분할. 전신 WtP(ACL 2023)는 **줄바꿈 문자 예측**으로 자기지도 학습한다고 알려짐 [미확인: 이번 검색에서 목적함수 확인 못함]. 문장·문단 수준이지 절 수준은 아님.
- **TocBERT** (Saleh, Baghdadi, Paquelet; arXiv 2406.19526, 2024) — [arXiv](https://arxiv.org/abs/2406.19526): 제목/소제목을 토큰 분류(NER식)로 탐지, MIMIC-III 퇴원 요약 250건 정답. 계층(제목+소제목) F1 0.728 vs 규칙 TocRegex 0.606, 선형 F1 0.846 vs 0.845(사실상 동률). 평균 195ms/문서. 백본 Bio-ClinicalBERT [미확인: 2차 리뷰 기준].
- **Gopinath, Wilson, Sadeh** (EMNLP 2018, D18-1099) — [ACL D18-1099](https://aclanthology.org/D18-1099/): HTML 표기와 무관하게 절 제목 vs 본문 분리. 통사·의미·담화·마크업 특징. **도메인 독립(라벨 불필요) 판: 세 웹 도메인에서 정밀도 ~0.82 / 재현율 ~0.98**, 도메인 의존 판: 0.99 / 0.75. 원문: "the same visual organization can be implemented in a myriad of different ways in the underlying HTML." 마크업 특징이 섞여 있어 순수 평문용은 아님.
- 레이아웃·서식 기반 목차 생성(FinTOC 공유 과제 2019–2022, Bentabet et al. ICDAR 2019 [arXiv 1911.08836](https://arxiv.org/pdf/1911.08836)): 제목 탐지 → 수준 예측 2단계, 수준 예측은 철자·레이아웃 특징 RF/BiLSTM-CRF. 서식 신호 의존이라 이번 범위 밖 — `structure_recovery.md` 참고.

### Inferences
- [추론] 우리 docx 코퍼스(Heading 스타일)·Qasper(절 제목)·GovReport식 데이터로 "제목 줄 삭제 후 경계+수준 맞히기"는 Nair 2023의 위키 방식과 같은 틀이므로 **방법 자체는 새롭지 않다**. 새로울 수 있는 부분은 (i) 제목 줄을 **지우지 않고 남겨 둔 채** 그 줄이 제목인지·몇 수준인지 맞히는 설정(실제 평문 추출 결과는 제목 줄이 남아 있음), (ii) 한국어·영어 교차 전이 평가.

### Gaps
- 제목을 마스킹하고 "제목 수준"을 자기지도로 학습한 논문은 이번에도 미발견(`structure_recovery.md` 3절과 같은 결론).
- Nair 2023의 수준별 정확도 수치 미확인.

---

## 3. 다중 규모·중첩 변화점, 계층 베이지안, 온라인 계층 분할

### Takeaway
경계의 **수준을 데이터에서 추론**하는 비지도 방법은 Eisenstein 2009(다중 규모 어휘 응집, 베이지안)와 TreeSeg 2024(임베딩 분할형 이진 트리)가 사실상 전부다. 온라인(BOCPD) 쪽은 단일 수준 변화점이며, "중첩된 온라인 텍스트 분할"은 찾지 못했다.

### Cited Findings
- **Eisenstein 2009** (NAACL, pp.353–361, 단독 저자) — [ACL N09-1040](https://aclanthology.org/N09-1040/): 단어를 "잠재 주제 모델 피라미드"에서 뽑는 베이지안 모델, 동적계획 + 변분추론으로 계층 분할. 의학 교과서(장·절)에서 평가. 수치 [미확인].
- **TreeSeg** (arXiv 2407.12028, 2024): 임베딩 + 하향식 이진 분할, 수준이 깊어질수록 Pk 악화(ICSI L1 0.28 → L4 0.392), 정답 개수 K를 줌 — 상세는 `llm_free_segmentation.md` 2절.
- **BOCPD** (Adams & MacKay 2007, [arXiv 0710.3742](https://arxiv.org/abs/0710.3742)): 런 길이 분포를 메시지 전달로 온라인 정확 추론. 텍스트 적용 예: 온라인 LDA 출력 위 BOCPD로 뉴스·소셜 스트림 주제 변화(COLING 2018, C18-1212) [미확인], StreamETM(arXiv 2504.07711, 2025) — 모두 문서 단위 스트림이고 **단일 수준**.
- CHASM(arXiv 2605.07852, 2026)은 "text 온라인 방법은 대개 문서 단위였고 토큰 수준 온라인 탐지는 거의 미개척"이라고 서술, LLM 사용 [미확인: 검색 요약 기준].
- 계층 변화점(일반 통계): Multinomial Sampling for Hierarchical Change-Point Detection(arXiv 2007.12420) 등 존재하나 텍스트 적용 미확인.

### Inferences
- [추론] 다중 규모 "지속성(persistence)" — 평활 폭(σ)이나 벌점(β)을 키워 가며 **오래 살아남는 경계를 상위 수준**으로 보는 규칙 — 은 SECTOR의 가우시안 평활 + 국소 최대 절차를 여러 σ로 돌리면 바로 얻을 수 있다. 이를 명시적 수준 추정으로 텍스트에 쓴 논문은 이번에도 미발견(이전 조사와 동일).
- [추론] BOCPD의 런 길이 사후분포를 두 시간 척도(짧은/긴 hazard)로 돌리면 온라인 2단 계층이 나오지만, 선행 텍스트 연구는 없다 → 새로움은 있으나 우리 과제(오프라인 문서)에는 필요성이 약함.

---

## 4. 담화 구조(RST·문서 수준 담화 트리)를 계층으로 쓰기

### Takeaway
RST 파서는 LLM 없이 트리를 주지만, (i) 학습 데이터가 작고(RST-DT 385문서), (ii) 문단을 넘는 큰 구간에서 약하며, (iii) 최신 RAG 응용(DISRetrieval, ACL 2026)도 **문단 위 계층은 LLM 요약에 기대고** 있다. 따라서 "절 수준 제목 신호"로 쓰기엔 약하다.

### Cited Findings
- **DISRetrieval / "Beyond Chunking: Discourse-Aware Hierarchical Retrieval for Long Document QA"** (ACL 2026 long, 2026.acl-long.829; [arXiv 2506.06313](https://arxiv.org/html/2506.06313v4)) (본문 확인)
  - 트리: RST-DT로 학습한 전이 기반 RST 파서(gte-multilingual-base 백본) → EDU를 문장 단위로 합침. **문단마다 따로 트리**, 문단 위는 각 문단 트리의 **LLM 요약**을 다시 파싱해 문서 트리로 연결. 내부 노드는 Llama-3.1-8B-Instruct 요약(τ 이상일 때).
  - 결과(400단어, OpenAI 임베딩): QASPER F1-Match(UnifiedQA-3B) 40.74 vs RAPTOR 39.53 vs 평평한 청크 39.03; QuALITY(GPT-4.1-mini) 73.54 / 70.71 / 71.05. 구축 50K 단어 103초 vs RAPTOR 338초.
  - LLM 전혀 없는 변형 수치 ablation 없음(요약 LLM 종류 비교만).
  - 한계(원문): "our discourse parser's performance inherently bounds the overall system effectiveness"; 고정 임계값 대신 "more sophisticated dynamic thresholding based on content complexity and hierarchical position" 필요.
- **Li & Huang 2023** — [arXiv 2309.04141](https://arxiv.org/abs/2309.04141): 기존 RST 파서는 "without the knowledge of document-level content structures" 구조를 만들어 "relatively low performance when predicting the discourse relations for large text spans" → 뉴스 담화 프로파일링 가지(C2RNet)로 보완.
- **Xiao, Huber, Carenini** (NAACL 2021 pp.4139–4152) — [arXiv 2104.07058](https://arxiv.org/abs/2104.07058): 사전학습 요약기의 self-attention 행렬에서 CKY/Eisner/CLE로 RST식 트리 추출(무감독), 담화 정보가 단일 head에 모임. RST-DT 수치 [미확인].
- **MEGA-DT** (Huber & Carenini, EMNLP 2020 pp.7442–7457) — [ACL 2020.emnlp-main.603](https://aclanthology.org/2020.emnlp-main.603): 감성 라벨 원격 지도로 Yelp 대규모 RST 트리 생성. 도메인 내는 RST-DT 학습 파서에 못 미치나 도메인 간 과제 다수에서 유의한 개선.
- RSTformer(Pu, Wang, Demberg)는 RST를 Longformer attention에 주입해 장문 요약 [미확인 세부].

### Inferences
- [추론] RST는 문장·문단 내부 관계(핵-위성)에 강하고 **절 경계/제목 수준과는 축이 다르다**. "핵(nucleus) 경로 깊이"를 수준 신호로 쓸 수는 있으나, 대규모 구간 성능이 약하다는 Li & Huang의 지적상 절 수준 계층의 근거로 삼기엔 위험.

---

## 5. 제안: LLM 없는 다층 RAG 청커용 "원리적 제목 신호" (모두 [추론])

| 후보 신호 | 근거가 되는 선행 연구 | 학습 | 이미 된 것 | 새로울 수 있는 것 |
|---|---|---|---|---|
| A. 전방 대표성 rep(s) = sim(s, 뒤 창) − sim(s, 앞 창) | PacSum 방향 중심성, SECTOR headings, Field 2020 | 불필요(임베딩 모델만) | 요약용 중심성, 본문→제목 생성 | 이 점수를 **제목/절 시작 탐지**와 **수준**(대표하는 뒤 구간 길이)으로 쓰는 것 |
| B. 대표 범위 길이 = s와 유사도가 유지되는 뒤 구간 길이 → 길수록 상위 수준 | 다중 규모 응집(Eisenstein 2009) | 불필요 | 계층 분할(경계만) | 제목 줄 하나가 "덮는 범위"로 수준을 정의 |
| C. 다중 σ 지속성: SECTOR식 평활+국소 최대를 여러 척도로, 살아남는 척도 = 수준 | SECTOR bemd, TreeSeg, Eisenstein | 불필요 | 단일 척도 경계, 이진 트리 | 지속성으로 수준 결정(텍스트 선행 미발견) |
| D. 원격 지도 소형 분류기: docx Heading 스타일·Qasper 절 제목을 라벨로, **제목 줄을 남긴 채** 제목 여부+수준 예측 | Nair 2023, Koshorek 2018, TocBERT | 필요(소형 인코더) | 위키 계층 분할, 의료 제목 탐지 | 한·영 혼합, 도메인 전이 평가, 비생성형 HiChunk 대안 |
| E. RST 핵 경로 | DISRetrieval, Xiao 2021 | RST 파서 | 문단 내 트리 + LLM 연결 | 절 수준에서는 근거 약함 → 비추천 |

- [추론] 가장 "휴리스틱이 아니다"라고 주장하기 쉬운 조합은 A+B(학습 없는 정의식 점수) 또는 D(데이터에서 학습). A·B는 기존 Ward/구조-코사인 청커와 같은 임베딩을 재사용하므로 비용이 거의 없다.
- [추론] 평가 방법: docx/Qasper에서 실제 제목 줄을 정답으로 두고 A·B·C의 제목 탐지 P/R/F1과 수준 정확도를 재고, 형식 규칙(번호·짧은 줄) 기준선과 비교. 짧은 일반 제목("Introduction")에서 A가 실패하는지 별도 보고.
- [추론] 새로움 위험: SECTOR(2019)가 이미 "주제 임베딩 변화 = 경계, 제목 단어 예측 = 의미 라벨"을 했다. 우리 주장은 "학습 없이, 제목 줄의 **전방 대표성**과 그 범위로 수준까지"로 좁혀야 차별화된다.

## 전체 Gaps
- Eisenstein 2009, Nair 2023, PacSum λ 값, HipoRank·Cho 2022 수치는 원문 미확인(PDF 텍스트 추출 도구를 가상환경 밖에서 쓰지 않았음).
- "제목 후보의 뒤 본문 대표성"을 직접 제목 탐지에 쓴 학술 논문은 미발견(특허 US10885282는 tf-idf 의미 특징을 섞은 제목 탐지, 학술 근거 아님).
