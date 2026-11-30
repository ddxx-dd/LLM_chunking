# 임베딩을 가볍게 고쳐서 문서 안 경계 신호 키우기 (bge-m3, 생성형 LLM 없음)

작성: 2026-11-18. 출발점: 문서 안 문단은 모두 같은 주제를 다룬다. 그래서 bge-m3 dense 코사인 차이가 작고 한쪽으로 쏠려(이방성) 있다. 내용만 보는 트리는 성능이 더 오르지 않는다.
표기: 원문(초록·HTML 본문)에서 확인한 것은 출처 링크를 달았다. 기억에 기댄 것은 [미확인]이다. 우리 상황에 적용한 판단은 [추론]으로 표시했다.

---

## 0. 한 줄 결론

- "문서 안 정규화(centering, whitening)를 분할에 쓴 논문"은 이번 조사에서 **찾지 못했다**(빈 영역이다). 근거는 모두 간접 근거다. 일반 임베딩 품질(STS·분류)을 다룬 연구와, 분할에서 인코더 선택이 갖는 영향을 다룬 연구가 그것이다.
- 근거가 가장 단단하고 비용이 0에 가까운 것은 **문서 평균 빼기 + 상위 1~2개 주성분 제거(ABTT식) 후 다시 정규화**다. 완전 whitening은 위험하다는 보고가 있다.
- bge-m3 **sparse(어휘 가중치)** 는 같은 forward에서 공짜로 나온다. 긴 문서 검색에서 dense보다 크게 강하다(MLDR 62.2 vs 52.5). TextTiling식 어휘 응집 신호로 dense와 섞어 볼 만하다.
- Late chunking은 검색 이득이 작다(+1.5~1.9 nDCG). 경계 탐지에는 오히려 문맥이 섞여 경계가 무뎌질 위험이 있다. **부모 노드 표현용**으로만 시험할 것.
- 지시문(instruction) 임베딩은 bge-m3가 지시문 학습 모델이 아니라서 기대가 낮다.

---

## 1. 이방성 교정 계열

### 1.1 BERT-whitening (Su et al. 2021, arXiv 2103.15316)
- 무엇을 바꾸나: μ = 평균, Σ = 공분산 = UΛUᵀ, W = U·√Λ⁻¹, x̃ = (x − μ)W. W의 앞 k열만 남기면 PCA 차원 축소와 같다. 저자들은 k ≈ 원 차원의 1/3이 대체로 좋다고 보고했다. — [arXiv HTML](https://arxiv.org/html/2103.15316v1)
- 비용: 학습 없음. 고유분해 한 번(1024×1024)이면 된다.
- 수치(BERT-base first-last-avg, Spearman×100): STS-B 59.04 → whitening(NLI) 68.19, whitening(target) 71.34. flow(target)는 70.72.
- 약점: SICK-R에서는 whitening 변형 대부분이 기준선(63.75) 이하였다(60.6~64.9). BERT-large target whitening은 7개 데이터셋 모두에서 flow보다 낮았다. SBERT 계열에서도 일부 데이터셋은 flow보다 낮았다(STS-B 80.50 vs 81.03). 즉 **이미 대조학습된 문장 인코더에는 이득이 들쭉날쭉하다.**
- 우리 상황 위험 [추론]: 문서 하나의 문단 수 N(수십~수백)이 1024 차원보다 작다. 그래서 문서 안 공분산은 계수(rank)가 부족하고, 작은 고유값의 역수가 잡음을 폭증시킨다. 하려면 k < N으로 PCA를 자르거나 shrinkage(예: Ledoit-Wolf, Σ + εI)가 필수다.

### 1.2 All-but-the-top, ABTT (Mu & Viswanath, ICLR 2018, arXiv 1702.01417)
- 무엇을 바꾸나: 평균 μ를 빼고, PCA 상위 D개 방향을 투영해서 제거한다. 권장값은 D ≈ d/100이다(300차원이면 D≈3, bge-m3 1024차원이면 D≈10에 해당). 실험에서는 word2vec D=3, GloVe D=2를 썼다. — [ar5iv](https://ar5iv.labs.arxiv.org/html/1702.01417)
- 관찰: 공통 평균 벡터의 노름이 평균 단어 벡터 노름의 1/6~1/2이다. 상위 주성분은 단어 빈도 정보를 상당히 담는다. 즉 "내용과 무관한 공통 성분"이다.
- 근거: 단어 유사도·범주화·유추, 문장 STS·분류에서 일관되게 개선됐다고 보고했다(초록).
- 비용: 학습 없음, 사실상 0.

### 1.3 텍스트 임베딩의 평균 편향 교정 (Ren, Sun, Liang 2025, arXiv 2511.11041)
- 내용: 문장 임베딩을 "문장 고유 성분 + 거의 같은 공통 평균 μ"로 본다. R1(μ 빼기)과 R2(μ 방향을 투영 제거)를 비교했다. — [arXiv](https://arxiv.org/abs/2511.11041)
- 수치: MMTEB 38개 모델에서 R2가 분류 과제를 일관되게 올렸다(29/38 모델 t>2, 손해 없음). R2와 ABTT(깊이 1)의 차이는 0.18pp 이내였다. **완전 PCA whitening은 시험한 모든 모델에서 성능을 떨어뜨렸다.**
- 한계: 군집·분할 결과는 없다. μ를 어떤 문장 집합에서 추정했는지는 초록에 없다 [미확인].
- 시사점 [추론]: 최신 대조학습 인코더(bge-m3 포함)에는 "가볍게(평균 또는 1~2방향)"가 안전하고, 완전 whitening은 해롭다는 쪽으로 근거가 모인다.

### 1.4 이방성이 코사인과 순위 지표 중 어느 쪽이 나은지 가른다 (Parupudi 2026, arXiv 2606.29571)
- 19개 인코더, 7개 데이터셋. "최대 분산 단일 차원의 분산 비율"이 클수록 코사인 대신 순위·L1형 지표가 유리했다(순위 상관 0.86). 지배 방향을 투영 제거하면 코사인 성능이 회복되고, 다른 지표의 이점은 거의 사라졌다. 단, 원래 이방적이던 인코더에서만 그랬다. — [arXiv](https://arxiv.org/abs/2606.29571)
- 시사점 [추론]: 먼저 **문서별 상위 주성분 분산 비율**을 재 보면, ABTT가 효과 있을지 미리 알 수 있다(값이 작으면 효과도 작다).

### 1.5 BERT-flow (Li et al. 2020) [미확인: 원문 미독]
- 정규화 흐름으로 등방 가우시안에 사상한다. **학습(비지도)이 필요하고** whitening이 대체로 비슷하거나 낫다는 보고(1.1의 표)가 있어서 제외한다.

### 1.6 문서 안 정규화를 분할·군집에 쓴 연구
- 직접 사례는 찾지 못했다(검색어: centering/whitening/anisotropy + Pk/WindowDiff/segmentation). 남은 빈 영역이다.
- 간접 사례: Embed-KCPD(Jia & Diaz-Rodriguez 2026, arXiv 2601.18788)는 학습 없는 커널 변화점 탐지다. 임베딩을 "정규화한 벡터"로 쓴다고만 적었고, centering은 언급이 없다. Wiki-300에서 Pk 32~34(GraphSeg 50.7, TextTiling 60.3). **인코더 사이 차이는 "modest"했고, 커널(코사인 vs RBF) 선택이 더 중요**했다. — [arXiv HTML](https://arxiv.org/html/2601.18788)
- Ghinassi 외 2023(PeerJ CS, 문장 인코더 13종 비교)도 간접 사례다. STS 최고 인코더(Para-xlm)는 분할에서 중간 순위였다. **분할용으로 미세조정한 TopSeg가 DeepTiling(임베딩 TextTiling) 3개 데이터셋 모두 1위**였다(Boundary Similarity 12.22/31.98/69.55, 원 TextTiling 2.95/16.30/21.82). 같은 절 안 문장이 이웃 절 문장보다 가까운 정도(ARP)는 Wikisection에서 분할 성능과 잘 맞았다. 이방성·정규화 분석은 없다. — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC10702997/)
  - 시사점 [추론]: "STS에서 좋은 임베딩 ≠ 분할에서 좋은 임베딩"이다. 분할에 맞춘 표현 변환이 의미 있다는 간접 근거다. 다만 TopSeg는 학습이 필요하다.
- Solbiati 외 2021(arXiv 2106.12978, 회의록): RoBERTa max-pooling 블록 임베딩으로 TextTiling을 했다. AMI Pk 0.331(TextTiling 0.391), ICSI 0.337(0.382). RoBERTa와 SBERT는 비슷했다. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2106.12978)

---

## 2. 문맥형·late-interaction 임베딩

### 2.1 Late Chunking (Günther et al. 2024, arXiv 2409.04701)
- 무엇을 바꾸나: 긴 문서 전체를 한 번 인코딩하고, 토큰 임베딩을 청크 경계별로 mean pooling한다. 경계는 여전히 다른 청커가 정해야 한다. 문맥 길이를 넘으면 "long late chunking"(겹침 ω를 둔 큰 묶음별 처리)을 쓴다. — [arXiv HTML](https://arxiv.org/html/2409.04701v3)
- 수치(BeIR 4종, 3모델 평균 nDCG@10): 고정 256토큰 52.2→54.0, 5문장 52.4→54.3, 의미 경계 52.4→53.8. **의미 경계일 때 이득이 가장 작다.** 작은 청크에서 이득이 크고, 큰 청크인 읽기 과제 일부에서는 naive가 낫다. Needle·Passkey(주변 문맥이 무관)에서는 이득이 없다.
- 학습: 필요 없다(선택적 미세조정은 별도로 제안).
- 관련 실험(우리 기존 노트): HiChunk(ACL 2026) 부록에서는 late chunking을 붙여도 "HC200+AM이 항상 최고"로, 청커 순위가 바뀌지 않았다(hichunk_and_llm_chunkers.md 87행).
- 위험 [추론]:
  1. **경계 무뎌짐**: 모든 문단 벡터에 같은 문서 문맥이 섞이면 이웃 문단 코사인이 더 비슷해진다. 논문 표 4의 한 예시에서도 late 청크와 질의의 유사도는 0.80~0.85로 좁고, naive는 0.52~0.85로 넓었다(논문 주장이 아니라 표에서 읽은 관찰이다). 경계 탐지에는 역효과일 수 있다.
  2. **bge-m3 풀링 불일치**: bge-m3 dense는 CLS 풀링으로 학습됐다 [미확인: 모델 카드 기준 기억]. 토큰 상태를 mean pooling하면 학습 분포와 어긋난다. Late chunking 원논문의 실험 모델(jina v2/v3, nomic)은 mean pooling 모델이다.
  3. 비용: 8192토큰 한 번 forward면 문단별 forward보다 오히려 싸다. 단, 더 긴 문서는 묶음별 처리가 필요하고, 메모리는 길이의 제곱으로 는다(OOM 주의).

### 2.2 Contextual Document Embeddings, CDE (Morris & Rush, ICLR 2025, arXiv 2410.02525)
- 무엇을 바꾸나: 학습 단계에서 이웃 문서 배치(contextual batching)를 쓰고, 이웃 문서 정보를 표현에 넣는 2단계 구조를 쓴다. **학습이 필요한 방법**이다. — [arXiv](https://arxiv.org/abs/2410.02525)
- 공개 모델 cde-small-v2는 학습 없이 새 코퍼스에 쓸 수 있다. 코퍼스 표본 512개로 1단계 "데이터셋 임베딩"을 만들고, 2단계에서 그것을 조건으로 인코딩한다. 기반은 ModernBERT이고 실질 약 140M 파라미터, MTEB 65.58이다. 지원 언어는 카드에 명시되지 않았다(ModernBERT 기반이라 영어 위주로 추정 [미확인]). — [HF 모델 카드](https://huggingface.co/jxm/cde-small-v2)
- 아이디어 측면 [추론]: "문서 안 문단 집합을 문맥으로 삼아 공통 성분을 빼고 차이를 키운다"는 점이 1.x의 문서별 centering과 같은 직관이다. 우리 데이터에는 한국어 docx가 있으므로 모델을 그대로 쓰기 어렵다. 직관만 가져와서 centering으로 대신하는 것이 현실적이다.

### 2.3 bge-m3의 다른 출력 (Chen et al. 2024, M3-Embedding, arXiv 2402.03216)
- sparse: 토큰별 가중치 w = ReLU(W_lexᵀ H[i])이고, 같은 토큰은 최대값만 남긴다. 점수는 공통 토큰의 w_q·w_p 합이다. multi-vector: 투영·정규화한 토큰 벡터로 ColBERT MaxSim을 쓴다. — [arXiv HTML](https://arxiv.org/html/2402.03216)
- 수치(nDCG@10):
  - MIRACL: dense 69.2 / sparse 53.9 / multi-vec 70.5 / dense+sparse 70.4 / all 71.5
  - **MLDR(긴 문서)**: dense 52.5 / **sparse 62.2** / multi-vec 57.6 / dense+sparse 64.8 / all 65.0. 가중치는 MLDR에서 w1=0.2, w2=0.8(sparse 비중이 크다). NarrativeQA에서도 sparse 57.5 > dense 48.7.
- 비용: `encode(..., return_sparse=True, return_colbert_vecs=True)`로 같은 forward에서 나온다. sparse는 "추가 비용 없이 BM25 같은 토큰 가중치"다. 두 lexical 가중치 사이 점수는 `compute_lexical_matching_score`로 구한다. — [HF bge-m3](https://huggingface.co/BAAI/bge-m3)
- 분할에 learned sparse(SPLADE 류)를 쓴 연구는 찾지 못했다(빈 영역). 고전 어휘 응집(TextTiling, Hearst 1997; Eisenstein 2009 계층 어휘 응집 [미확인 수치])과 키워드 응집(Maraj 외, CoNLL 2024, "Words That Stick": 문장 임베딩으로 대표 키워드를 뽑고 누적 키워드로 구간 표현을 만든다. 학습 없이 비지도 SOTA보다 Pk/WD가 낫다고 보고, 수치는 PDF를 추출하지 못해 [미확인]) — [ACL Anthology](https://aclanthology.org/2024.conll-1.1/)는 "어휘 신호가 임베딩을 보완한다"는 간접 근거다.
- 시사점 [추론]: 문서 안에서는 dense가 주제를 뭉개도, **절마다 바뀌는 고유 용어(개체명·기술 용어)** 는 sparse에 남는다. 긴 문서 검색에서 sparse가 dense를 10점 앞선 것도 같은 방향의 신호다.

---

## 3. 지시문(instruction) 임베딩

- INSTRUCTOR(Su et al. 2022, arXiv 2212.09741): "Represent the ... for clustering:"처럼 용도 지시문을 붙이는 방식이다. 70개 과제에서 평균 +3.4%, 지시문 표현이 달라져도 강건하다고 보고했다. 군집 세부 수치는 확인하지 못했다 [미확인]. 영어 모델이다. — [프로젝트 페이지](https://instructor-embedding.github.io)
- bge-m3: "질의에 지시문을 붙일 필요가 없다"(FAQ). 즉 **지시문으로 학습되지 않았다.** 지시문을 붙여도 주제 강조 효과는 기대하기 어렵다 [추론].
- 대안: multilingual-e5-large-instruct(약 560M, 다국어, 지시문 지원) [미확인: 이번에 원문 확인 안 함]. "같은 문서 안 주제 구분"에 지시문이 도움이 된다는 직접 근거는 없다.

---

## 4. 주제-문체 분리, 문서 자체로 가벼운 적응

- 문체·장르 방향을 투영 제거한 분할 연구는 찾지 못했다.
- ABTT의 "상위 성분 = 빈도 같은 비내용 정보" 관찰(1.2)과 문서별 평균 제거(1.3)가 사실상 이 역할을 한다 [추론].
- 문서 자체로 하는 테스트 시점 대조 적응(예: 그 문서 문단으로 SimCSE식 몇 스텝) 근거는 없다 [미확인]. 위험도 크다. 문서 하나의 문단 수십 개로 1024차원 인코더를 움직이면 과적합되고, 재현성·속도도 손해다. 학습이 필요한 TopSeg가 분할에 좋았다는 점(1.6)은 "분할용 표현 변환"의 가치를 보여 준다. 하지만 이것은 데이터셋 단위 학습이지 문서 단위 적응이 아니다.
- 학습 없이 할 수 있는 가장 가까운 대안 [추론]: 문서 안에서 "인접 문단 쌍 vs 먼 문단 쌍"으로 선형 투영 하나를 닫힌 해로 구한다(LDA/일반화 고유값 문제). 단, 먼 문단이 같은 절일 수도 있어서 잡음이 크다. 우선순위는 낮다.

---

## 5. 우리 트리 빌더에 시험할 수정안 (모두 [추론], 기대 이득/비용 순)

참고 [추론, 중요]: **Ward/유클리드 거리는 평행이동에 불변**이다. 그래서 평균을 빼기만 하면 Ward 결과는 그대로다. 효과는 (a) 평균을 뺀 뒤 **다시 L2 정규화**하거나, (b) 주성분을 제거하거나, (c) whitening할 때만 생긴다. 코사인 기반 단계(인접 유사도, 올라가기 점수)는 평균 빼기만으로도 바뀐다.

1. **문서별 평균 빼기 + 상위 D개 주성분 제거 + 재정규화 (doc-ABTT)**: 비용 0, 위험 낮음
   - x' = normalize((x − μ_doc) − Σ_{i≤D} (u_iᵀ(x − μ_doc)) u_i). D ∈ {0, 1, 2}, D는 N보다 훨씬 작게.
   - 근거: ABTT, Ren 외(가벼운 교정은 무손해, 완전 whitening은 손해), Parupudi(지배 방향 제거로 코사인 회복).
   - 진단: 문서별 PC1 분산 비율과, 절 안 대 이웃 절 응집도(ARP식, struct 경계를 은색 정답으로 사용)를 수정 전후로 비교. 검색 실험 전에 몇 분이면 끝난다.
   - 위험: 문단이 적은 문서(N < 10)에서는 μ와 PC 추정이 불안정하다(N 하한을 두거나 코퍼스 평균과 섞어 축소). 긴 절 하나가 평균을 끌어당긴다.

2. **dense + bge-m3 sparse 어휘 응집 결합**: 비용 낮음(같은 forward), 기대 이득 중~상
   - 인접 창(앞 k문단 vs 뒤 k문단) 사이 lexical 점수를 쓴다. 길이 편향을 없애도록 sparse 벡터를 L2 정규화한 코사인을 쓰는 것이 좋다. 이것을 문서 안에서 z-점수로 바꿔 dense z-점수와 가중합한다. λ는 데이터셋별로 정하는 기존 규칙을 그대로 쓴다.
   - 근거: MLDR·NarrativeQA에서 sparse가 dense보다 우세, 고전·키워드 응집 분할. 직접 분할 근거는 없다.
   - 위험: 문서 전체에 흔한 용어(문서 주제어)가 모든 창에서 겹친다. 문서 안 문서빈도(df)로 IDF식 하향을 하면 보완된다(1번의 sparse판). 한국어 토큰화(XLM-R sentencepiece)로 조사가 조각나면 잡음이 생긴다.

3. **문서별 축소 PCA-whitening (k ≤ min(N−1, 64), shrinkage)**: 비용 낮음, 위험 중
   - 1번이 효과를 보이면 그 다음 단계로 시험한다. Ren 외에서 완전 whitening이 모든 모델에 손해였으므로, 꼭 1번과 비교하는 어블레이션으로만 둔다.

4. **부모 노드 표현에만 late-chunked 벡터 사용**: 비용 중, 경계 탐지에는 쓰지 않음
   - 경계·트리는 기존 방식으로 만든다. 부모 노드(절)를 검색·올라가기 점수로 표현할 때만 late chunking 벡터와 기존 평균·CLS 벡터를 비교한다.
   - 근거: late chunking +1.5~1.9 nDCG(의미 경계에서 가장 작음), HiChunk 부록에서 순위 변화 없음. 위험: CLS 풀링 모델에 mean pooling(분포 불일치), 8192토큰 넘는 문서의 메모리. 기대 이득은 작다.

5. **지시문 임베딩 교체(다국어 instruct 소형 인코더)**: 비용 중(재인코딩), 기대 이득 낮음·불확실
   - bge-m3에서는 의미가 적다. 모델을 바꾸면 "동일 조건 비교"도 흐려진다. 마지막 순위로 둔다.

제외: BERT-flow(학습 필요), CDE 그대로 쓰기(영어 위주로 추정, 한국어 docx 부적합), 문서별 테스트 시점 대조 미세조정(근거 없음, 과적합·재현성 위험).

---

## 출처
- Su et al. 2021, Whitening Sentence Representations — https://arxiv.org/html/2103.15316v1
- Mu & Viswanath 2018, All-but-the-Top — https://ar5iv.labs.arxiv.org/html/1702.01417
- Ren, Sun, Liang 2025, Correcting Mean Bias in Text Embeddings — https://arxiv.org/abs/2511.11041
- Parupudi 2026, Anisotropy Decides Cosine vs. Rank Metrics — https://arxiv.org/abs/2606.29571
- Günther et al. 2024, Late Chunking — https://arxiv.org/html/2409.04701v3
- Morris & Rush 2025, Contextual Document Embeddings — https://arxiv.org/abs/2410.02525 ; https://huggingface.co/jxm/cde-small-v2
- Chen et al. 2024, M3-Embedding — https://arxiv.org/html/2402.03216 ; https://huggingface.co/BAAI/bge-m3
- Jia & Diaz-Rodriguez 2026, Embed-KCPD — https://arxiv.org/html/2601.18788
- Ghinassi et al. 2023, Comparing neural sentence encoders for topic segmentation — https://pmc.ncbi.nlm.nih.gov/articles/PMC10702997/
- Solbiati et al. 2021, Unsupervised Topic Segmentation of Meetings with BERT Embeddings — https://ar5iv.labs.arxiv.org/html/2106.12978
- Maraj et al. 2024, Words That Stick (CoNLL) — https://aclanthology.org/2024.conll-1.1/
- Su et al. 2022, INSTRUCTOR — https://instructor-embedding.github.io
