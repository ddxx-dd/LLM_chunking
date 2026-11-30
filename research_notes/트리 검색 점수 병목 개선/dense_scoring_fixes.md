# 학습 없이 dense 임베딩 관련도 점수를 고치는 방법 (한 긴 문서 안의 칸 순위)

조사 범위: 허브(hubness) 보정, 비등방성(anisotropy) 보정, 길이 편향, 학습 없는 벡터 PRF, bge-m3 공식 하이브리드, LLM 없는 질문 쪽 기법.
표기: 직접 읽은 자료에만 출처를 달았다. 검색 요약만 보고 본문은 확인하지 못한 항목은 [미확인]으로 표시했다.
조사 날짜: 2026-11-28. 도구 호출 15회 안에서 진행해서 원 논문 표를 끝까지 못 본 곳이 있고, 그런 곳은 Gaps에 적었다.

## 1. 허브 / 일반적인 칸 보정 (CSLS, mutual proximity, local scaling, 중심성 벌점)

### Takeaway
허브 보정은 문장 임베딩 k-NN에서 효과가 확인됐다(허브 기울기 약 70~84% 감소, 오류율 약 7~9% 감소). 하지만 현대 dense 검색 벤치마크에서 CSLS나 MP로 순위를 고친 직접 실험은 찾지 못했다. 이 기법은 기준 허브 정도가 클 때(k-skewness > 약 3)만 확실히 듣는다. 우리 상황에서는 "문서 안 칸들 사이 평균 유사도"를 벌점으로 쓰는 CSLS형 규칙 하나로 줄일 수 있다.

### Cited Findings
- CSLS 식(실무 블로그 기준): CSLS(q,d) = 2·cos(q,d) − r_Q(q) − r_D(d). r_D(d)는 d와 가장 가까운 k개 질문(또는 점)과의 평균 cos이다. 같은 블로그는 r_Q(q)가 한 질문 안에서 상수라서 그 질문의 순위를 바꾸지 못한다고 지적한다. 동료 심사를 거친 결과는 아니다 — [dev.to: Hubness in vector search](https://dev.to/ji_ai/hubness-in-vector-search-why-one-chunk-tops-every-rag-query-137e) (검색 요약 기준 [미확인: 본문 미열람]; Conneau 외 원 논문도 직접 읽지 않음)
- 교차 모달 검색에서는 CSLS류 보정이 전체 테스트 질문 집합에 접근하지 못하면 성능이 크게 떨어진다고 보고됐다. 즉 질문 은행(query bank)에 기대는 방식이다 — [Balance Act, arXiv 2310.11612](https://arxiv.org/pdf/2310.11612) [미확인: 검색 요약만 읽음]
- MS MARCO 10만 패시지에서 CLS 풀링을 쓰면 극단적인 허브가 생긴다는 보고가 있다(코퍼스의 97.45%가 한 번도 검색되지 않음) — [HypRAG, arXiv 2602.07739](https://arxiv.org/pdf/2602.07739) [미확인: 검색 요약만 읽음]
- Nielsen & Hansen (2023), "Hubness Reduction Improves Sentence-BERT Semantic Spaces" — [arXiv 2311.18364](https://arxiv.org/html/2311.18364v1)
  - 방법 1, f-norm: 차원마다 값의 순위를 유지한 채 표준정규 표본으로 바꾸고 L2 정규화한다. 학습이 없는 후처리다.
  - 방법 2, Mutual Proximity(MP): 거리를 "x가 y의 최근접 이웃이면서 y도 x의 최근접 이웃일 확률"로 바꾼다. 정규분포 근사를 쓰고 점 약 30개 표본으로 추정한다.
  - 방법 3, Local scaling: LS(d_xy) = 1 − exp(−d²_xy / (σ_x σ_y)). σ_x는 x에서 m번째(m=5) 이웃까지의 거리다.
  - 허브 지표는 k-occurrence 분포의 왜도(k=10)와 Robin Hood 점수다.
  - 결과(사전학습 모델 4개, 20 Newsgroups, f-norm+MP): 왜도 7.58→1.89, 11.45→1.88, 11.53→1.98, 6.61→2.05. k-NN 오류율 0.318→0.289, 0.324→0.300, 0.295→0.272, 0.322→0.296 (McNemar p < 2.1e-9).
  - AG News와 Yahoo Answers는 원래 허브가 적어서(왜도 약 1.8~2.1) 이득이 거의 없었다(예: 0.082→0.082, 0.251→0.250).
  - 실패 사례: MP만 쓰면 20NG 왜도가 오히려 커졌다(7.58→13.06, 11.45→16.24). 빈 문서나 공백 문서가 거대 허브로 남았기 때문이다. f-norm만 쓰면 Yahoo에서 4개 중 3개 모델의 오류가 늘었다(0.251→0.256 등). Local scaling은 도움이 되는 경우가 적어서 탈락했다.
  - 기준 왜도가 약 3을 넘는 모델 96개 중 91개가 0.5%p 넘게 개선됐다. 개선이 없었던 65개 AG News 사례는 모두 왜도가 2.58 이하였다.
- Schnitzer 외 (JMLR 2012): local scaling과 global scaling(MP) 모두 허브를 크게 줄이고 k-NN 정확도를 높였다. 텍스트와 이미지 검색에서도 비슷한 효과가 관찰됐다고 언급한다 — [JMLR 13](https://jmlr2020.csail.mit.edu/papers/volume13/schnitzer12a/schnitzer12a.pdf) [미확인: 검색 요약만 읽음]
- RAG나 패시지 순위에 CSLS를 직접 적용한 벤치마크 수치는 찾지 못했다(검색 결과에서도 "직접 근거 없음"으로 확인).

### Inferences
- 우리 설정에 맞추면, 문서 하나 안의 칸 집합 C에서 r_D(d) = (d와 가장 비슷한 k개 다른 칸과의 평균 cos)이고, 점수는 cos(q,d) − λ·r_D(d)다. 질문 쪽 항은 순위와 무관하므로 빼도 된다. 요약, 초록, 결론처럼 문서 여러 곳과 두루 비슷한 칸이 바로 r_D가 큰 칸이다.
- 우리가 이미 "외부 기법"으로 분류한 허브 보정은 사실 이 CSLS 문서 쪽 항과 같은 계열이다. 아래 4절의 "음의 Rocchio"와 수학적으로 같은 꼴로 쓸 수 있으므로 dense 점수 안의 규칙 하나로 설명할 수 있다.
- Nielsen & Hansen 결과에 따르면 효과는 허브 정도에 크게 좌우된다. 먼저 문서마다 칸의 k-occurrence 왜도를 재서(질문 대신 칸끼리의 k-NN) 허브가 실제로 큰지 확인하는 것이 싸고 정직한 첫 단계다.
- MP는 빈 칸이나 아주 짧은 칸이 허브가 되는 실패 사례가 있다. 우리 트리에도 짧은 잎(표 조각, 제목 줄)이 있다면 같은 위험이 있다.

### Gaps
- CSLS의 k 값과 dense 패시지 검색에서의 수치 이득은 1차 자료로 확인하지 못했다.
- "질문과 무관한 중심성 벌점(query-agnostic centrality penalty)"이라는 이름의 RAG 논문은 찾지 못했다.

## 2. 비등방성 보정 (whitening, 평균 빼기, All-but-the-top)

### Takeaway
학습 없는 whitening(코퍼스 평균과 공분산으로 만드는 닫힌 꼴 선형 변환)이 dense 검색 모델(ColBERT, RepBERT)에서 nDCG@10을 분포 안에서 +6.8%, 분포 밖(Robust04)에서 +19.9% 올렸다. 다만 평균 빼기만 따로 떼어 본 실험은 없고, bge-m3처럼 대조학습이 강한 최신 모델에 대한 수치도 없다.

### Cited Findings
- Jung 외 (2022), "Isotropic Representation Can Improve Dense Retrieval" — [arXiv 2209.00218](https://ar5iv.labs.arxiv.org/html/2209.00218)
  - whitening은 완전히 비지도인 후처리다. 이미 미세조정된 DR 모델에 그대로 적용하고, 평균과 공분산은 소스 학습 데이터의 표현으로 한 번 계산한다. 비교 대상인 NICE와 Glow는 학습이 필요한 flow 방식이다.
  - ColBERT, MS MARCO(분포 안): nDCG@10 0.590→0.630, MRR@10 0.866→0.901.
  - ColBERT, Robust04(분포 밖): 0.343→0.412 (+19.9%). ClueWeb09b에서는 0.296→0.310 (+4.6%, 유의하지 않음).
  - RepBERT, MS MARCO: 토큰 단위 0.330→0.388, 시퀀스 단위 0.406. Robust04: 0.216→0.280 / 0.300.
  - 표에 나온 whitening 결과 중 음수는 없었다. 가장 작은 이득은 +0.8%로 유의하지 않았다.
  - 평균 빼기와 공분산 탈상관을 나눈 실험, 질문 통계와 문서 통계를 나눈 실험은 없다.
- Su 외 (2021), "Whitening Sentence Representations": BERT 문장 벡터에 whitening을 적용해 등방성을 높이고, 차원을 줄여 저장과 검색 속도도 개선했다 — [arXiv 2103.15316](https://arxiv.org/abs/2103.15316) [미확인: 검색 요약만 읽음, 수치 미확인]
- All-but-the-top(상위 주성분 제거) 방법과 검색에 적용한 사례는 이번 조사에서 직접 읽지 못했다 [미확인].

### Inferences
- 문서 하나에 적용하면, 문서 안 모든 칸의 평균 μ_doc을 빼고 다시 정규화한 cos(q − μ_doc, c − μ_doc)이 가장 단순한 규칙이다. 칸이 수백 개라서 1024차원 공분산 whitening을 문서마다 하기에는 표본이 부족하다(공분산의 계수가 낮음). 따라서 평균 빼기나 상위 1~3개 주성분 제거 정도가 현실적이다. (추론)
- 평균 빼기를 문서 쪽에만 하고 다시 정규화하지 않으면 q·(c − μ) = q·c − q·μ이다. q·μ는 질문마다 상수라서 순위가 그대로다. 순위가 바뀌는 것은 ‖c − μ‖로 다시 정규화할 때와 질문도 같이 중심화할 때뿐이다. 우리가 시도했다가 실패한 "레벨별 z-정규화"와는 다른 연산이니 따로 시험할 가치가 있다. (추론)
- whitening의 이득은 분포 밖, 즉 모델이 낯선 도메인(Robust04)에서 컸다. HiCBench의 전문 PDF(프로토콜, 숫자)도 bge-m3 입장에서는 분포 밖에 가까울 수 있다. (추론, 검증 안 됨)

### Gaps
- bge-m3, E5, GTE에 whitening이나 평균 빼기를 적용한 검색 수치는 찾지 못했다.
- 비등방성 보정이 구체적인 칸과 일반적인 칸 중 어느 쪽 순위를 바꾸는지 분석한 자료도 찾지 못했다.

## 3. 긴 텍스트일수록 cos이 높아지는 길이 편향

### Takeaway
"길이 붕괴(Length Collapse)"는 여러 연구에서 확인된 현상이다. 텍스트가 길수록 임베딩이 공간 중심으로 모이고 서로의 cos이 커진다. BGE와 E5에서도 관찰됐다. 학습 없는 해법(TempScale)의 이득은 작다(BEIR 평균 +1.31% 상대, BGE의 LongEmbed는 +3.41% 상대). 실무에서는 길이 구간별로 점수 분포를 보정하는 방법이 언급되지만 일반화는 보장되지 않는다.

### Cited Findings
- Zhou 외, "Length-Induced Embedding Collapse" — [arXiv 2410.24200](https://arxiv.org/html/2410.24200v2)
  - 길이 n이 늘수록 서로 다른 텍스트 임베딩의 cos이 커지고, 긴 텍스트는 중심 근처로 모여 분산이 줄어든다. 저자들은 self-attention이 저역 통과 필터처럼 작동하고 그 강도가 길이에 따라 커지기 때문이라고 설명한다.
  - 대상 모델은 ANCE, GTR, GIST, BGE, E5다(GTE는 언급 없음).
  - BGE의 IMDB 분류 정확도는 [0,100) 토큰 구간 75.6%에서 [400,500) 구간 59.0%로 떨어졌다.
  - TempScale: attention 로짓을 τ∈(0,1]로 나눈다(softmax(QKᵀ/(τ√d))). 학습은 없지만 모델 내부 forward를 수정해야 한다. τ는 {0.1, 0.5, …, 1.0} 중에서 과제 하나로 골랐다.
  - 이득(상대 %): BEIR 평균 +1.31 (BGE +0.84, E5 +1.69). LongEmbed 평균 +1.10 (BGE +3.41, E5 +1.56).
- Jina AI 실측: jina-embeddings-v3, CISI 데이터셋. 무관한 쌍의 평균 cos이 문장-문장 0.254, 문장-문서 0.276, 문서-문서 0.343, 문서 10개를 이은 묶음끼리 0.658로 커졌다. 그래서 고정 임계값은 쓸 수 없다고 결론낸다. 비대칭(질문/패시지) 인코딩으로도 문장-문서 간격은 0.089에서 0.076으로 거의 그대로였다. 길이 보정은 "도움이 될 수 있으나 데이터셋 간 전이가 안 될 수 있다"고만 말한다 — [Jina AI: On the size bias of text embeddings](https://jina.ai/news/on-the-size-bias-of-text-embeddings-and-its-impact-in-search)
- "Length is a Curse and a Blessing for Document-level Semantics": 텍스트 인코더에 긴 쪽을 선호하는 경향이 있다. 텍스트를 반복해 늘리는 "elongation attack"으로 짧은 질문 쌍의 cos이 약 0.06에서 0.42로 뛰었다 — [arXiv 2310.16193](https://arxiv.org/pdf/2310.16193) [미확인: 검색 요약만 읽음]. Jina 글은 단순 반복으로는 편향이 생기지 않았다고 해서 두 자료가 일부 엇갈린다.
- 임베딩 모델은 문서 앞부분에 더 큰 가중을 준다(위치 편향) — [arXiv 2412.15241](https://arxiv.org/abs/2412.15241) [미확인: 검색 요약만 읽음]

### Inferences
- 우리가 겪은 "max 조상 점수의 길이 편향"이 바로 이 현상과 맞는다. 학습 없이 규칙 하나로 보정한다면, 문서 안에서 같은 레벨이나 같은 길이 구간의 칸들의 질문 cos 분포로 표준화하는 방식이 있다. 이것은 이미 실패한 레벨별 z-정규화와 비슷하다. 다른 길로는 칸과 문서 중심 μ_doc 사이의 cos(길이가 길수록 커짐)을 공변량으로 삼아, 질문 cos을 이 값에 회귀시킨 잔차를 쓰는 방법이 있다. 이 방법은 1절의 허브 벌점과 같은 방향이다. (추론)
- 긴 칸은 중심으로 모이므로 "부모·조부모 평균" 경로 점수에서 조상 항은 질문과 무관하게 문서 일반 주제 쪽으로 끌린다. 구체적인 잎의 신호를 희석할 수 있다. (추론)

### Gaps
- bge-m3 자체(8192 토큰)의 길이별 cos 곡선 수치는 찾지 못했다. 우리 데이터로 직접 재야 한다.

## 4. 학습 없는 벡터 PRF (끌려감을 피하는 Rocchio 변형)

### Takeaway
학습 없는 벡터 Rocchio(q' = α·q + β·상위 k개 평균, 음의 항 없음)는 dense 검색기 7종에서 MAP와 R@1000을 꾸준히 올렸다. 하지만 상위 순위 지표(RR, nDCG@1)는 자주 떨어졌고, 주제 이탈 사례도 보고됐다. 우리의 실패(top 1개를 같은 비중으로 더함 → −5~−8)와 맞는 결과다. 음의 피드백(일반적인 칸 빼기)을 dense에서 학습 없이 실험한 1차 수치는 찾지 못했다.

### Cited Findings
- Li, Mourad, Zhuang, Koopman, Zuccon (TOIS), "Pseudo Relevance Feedback with Deep Language Models and Dense Retrievers: Successes and Pitfalls" — [arXiv 2108.11044](https://ar5iv.labs.arxiv.org/html/2108.11044)
  - Average: q' = mean(q, p_1..p_k). Rocchio: q' = α·q + β·mean(p_1..p_k). 음의 항은 없다.
  - 탐색 범위는 α, β 0.1~1.0, k ∈ {1, 3, 5, 10}이다. 표 4의 고정값은 α=0.4, β=0.6이다.
  - ANCE, DL2019: MAP .3611→.4151, nDCG@10 .6452→.6629, R@1000 .6610→.6962 (Average, k=10).
  - ANCE, DL2020: MAP .4076→.4341, nDCG@10 .6458→.6598 (k=3).
  - TCT-ColBERT V2 HN+, DL2019: MAP .4626→.5161, R@1000 .7603→.8147. 그런데 nDCG@10은 Rocchio에서 .7204→.7111로 떨어졌다.
  - DistilBERT Balanced: MAP .4761→.5249, nDCG@10 .7210→.7231.
  - 손해 사례: RR과 nDCG@1이 자주 떨어졌다(TCT-ColBERT V1 Average RR .9512→.8999. RepBERT DL2020 RR .8109→.7951).
  - 이탈 사례: 질문 1110678에서 상위 피드백이 카드게임 Uno 쪽 패시지여서 Uno 패시지만 더 끌려왔다.
  - 깊이 k에 대한 서술은 엇갈린다. 초록은 "얕은 피드백이 낫다", 5.1.2절은 "깊이가 클수록 깊은 지표가 좋아진다"고 쓴다.
- Pyserini 재현 문서의 예시 설정은 prf depth 5, Rocchio α=0.4, β=0.6이다(ANCE, ADORE 등) — [Pyserini experiments-vector-prf](https://www.github.com/castorini/pyserini/blob/master/docs/experiments-vector-prf.md) [미확인: 검색 요약만 읽음]
- ANCE-PRF(학습형)와 ColBERT-PRF는 범위 밖이다. 2112.06400은 ANCE-PRF 재현 연구로, Rocchio 벡터 방법이 아니다.

### Inferences
- 우리 상황(근거가 5~7곳에 흩어진 질문, 상위 칸이 요약 계열)은 이 논문의 "상위 피드백이 한 방향으로 쏠린 경우"와 같다. 양의 PRF는 이미 위에 있는 요약 쪽으로 질문을 더 끌어당길 위험이 크다.
- 음의 Rocchio에 문서 중심을 쓰는 식은 q' = q − γ·μ_doc이다(μ_doc은 문서 안 모든 칸 임베딩의 평균). 점수는 q'·c = q·c − γ·(μ_doc·c)가 되고, μ_doc·c는 칸 c의 "문서 내 중심성"이다. 즉 질문 벡터 하나만 바꿔서 1절의 허브/중심성 벌점과 같은 효과를 낸다. 규칙 하나이고, 해석할 수 있고, dense 점수 안에 머문다. (추론, 문헌 수치 없음)
- 양의 PRF를 굳이 쓴다면 문헌의 결론대로 작은 β와 깊은 k를 써서 재현율 쪽 이득만 노리는 것이 안전하다. 우리 예산 채우기(상위부터 담기)는 순위 상단의 손해에 민감하므로 신중해야 한다. (추론)

### Gaps
- 학습 없는 dense 음의 피드백(일반적인 패시지를 빼는 방식)의 1차 수치는 찾지 못했다.
- MS MARCO dev 수치는 논문 본문에 없고 저자 GitHub에 있다고만 한다(미열람).

## 5. bge-m3 공식 하이브리드 (dense + sparse + multi-vector)

### Takeaway
bge-m3 논문에서 긴 문서(MLDR)는 sparse 단독(62.2)이 dense 단독(52.5)보다 훨씬 강했고, Dense+Sparse가 64.8, 셋 다 쓰면 65.0이었다. 긴 문서용 가중치는 sparse 쪽에 크게 기운다(0.2:0.8). 같은 모델의 출력 헤드이므로 "bge-m3를 유지한다"는 조건을 그대로 지키는 BM25 대안이다.

### Cited Findings
- Chen 외, "BGE M3-Embedding" — [arXiv 2402.03216](https://arxiv.org/html/2402.03216)
  - s_dense = ⟨e_p, e_q⟩. e는 정규화한 [CLS] 은닉 상태다.
  - s_lex = Σ_{t∈q∩p} w_qt·w_pt, w_t = ReLU(W_lexᵀ H[i]). 같은 토큰이 반복되면 최대 가중치만 남긴다.
  - s_mul = (1/N) Σ_i max_j E_q[i]·E_p[j] (ColBERT식 late interaction, 질문 토큰 수 N으로 평균).
  - s_rank = w1·s_dense + w2·s_lex + w3·s_mul.
  - 사용한 가중치: MIRACL Dense+Sparse (1, 0.3, 0), MIRACL All (1, 0.3, 1), MLDR Dense+Sparse (0.2, 0.8, 0), MLDR All (0.15, 0.5, 0.35).
  - MLDR test nDCG@10 평균: Dense 52.5, Sparse 62.2, Multi-vec 57.6, Dense+Sparse 64.8, All 65.0.
  - MIRACL dev nDCG@10 평균: Dense 69.2, Sparse 53.9, Multi-vec 70.5, Dense+Sparse 70.4, All 71.5.
  - MCLS: 256토큰마다 [CLS]를 끼우고 그 은닉 상태들의 평균을 문서 임베딩으로 쓴다. 학습이 없다. 긴 문서 학습 없이 만든 모델에서 MLDR 41.2→45.0이었다(ablation).
- HF 모델 카드: FlagEmbedding의 `encode(return_sparse=True, return_colbert_vecs=True)`, `compute_lexical_matching_score`, `colbert_score`, `compute_score(weights_for_different_modes=[w0,w1,w2])`가 있다. 예시 가중치는 [0.4, 0.2, 0.4]이고, "권장값"이라는 표시는 없다. dense는 sentence-transformers나 transformers로 만들 수 있다. 하이브리드는 Vespa와 Milvus가 지원한다. FlagEmbedding 없이 sparse나 colbert를 뽑는 방법은 카드에 없다 — [HF BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3)

### Inferences
- FlagEmbedding 없이 쓰려면 transformers로 마지막 은닉 상태 H를 얻은 뒤, 모델 저장소의 sparse 헤드(선형 1024→1)와 colbert 헤드(선형 1024→1024) 가중치를 직접 불러서 위 식대로 계산하면 된다. 저장소 파일 이름(sparse_linear.pt, colbert_linear.pt)은 카드에서 확인하지 못했다 [미확인]. 사용 중인 venv311에 FlagEmbedding을 설치하는 것이 가장 간단할 수 있다(서버 전역 환경은 건드리지 않는다).
- 우리 진단(놓친 근거 = 프로토콜, 이름, 숫자, 목록 같은 세부 문장)은 바로 lexical 신호가 강한 칸이다. MLDR에서 sparse가 dense보다 9.7점 높았다는 사실은 BM25 하이브리드에서 본 +1~+4가 bge-m3 sparse로도 재현될 가능성을 시사한다. 칸 길이가 다양하므로 s_lex의 길이 의존성(합이라서 긴 칸이 유리)은 따로 확인해야 한다. (추론)
- s_mul의 질문 토큰 평균 max는 "질문의 각 낱말이 칸 어딘가에 맞는가"를 보는 점수다. 여러 측면이 섞인 질문에서 세부 문장을 살리는 데 dense 단일 벡터보다 유리할 수 있다(MIRACL에서 70.5 대 69.2). 사용자의 "검색기 변경 금지" 규칙과 충돌할 수 있으니 범위 판단이 필요하다. (추론)

### Gaps
- bge-m3 하이브리드를 긴 문서 하나 안의 칸 순위(문서 내 검색)에 적용한 수치는 찾지 못했다. MLDR은 문서 단위 검색이다.

## 6. LLM 없는 질문 쪽 기법 (낱말 가중, 키워드, 하위 질문 분할, 다중 벡터 질문)

### Takeaway
LLM 없이 질문을 하위 질문으로 나누고 dense 점수를 합치는 방식을 직접 평가한 1차 논문은 찾지 못했다. 관련 문헌(대부분 LLM 분해)은 합치기를 "점수 계산 후 합치기(late fusion), 합산이나 RRF"로 할 것을 권하고, 평균은 강한 일치를 희석한다고 보고한다.

### Cited Findings
- Korikov 외 (2024): LLM으로 여러 측면의 질문을 분해한 뒤, 점수 계산 전 합치기(EF)와 점수 계산 후 합치기(LF)를 비교했다. 저자들은 LF를 선호하지만, 측면 분포가 불균형하면 LF 리뷰 점수 합치기가 실패한다고도 적었다 — [arXiv 2408.00878](https://ar5iv.labs.arxiv.org/html/2408.00878) [미확인: 검색 요약만 읽음]
- ReDI (Zhong 외, 2025): LLM 하위 질문의 결과를 파라미터 없는 합산으로 합쳤다 — [arXiv 2509.06544](https://arxiv.org/pdf/2509.06544) [미확인: 검색 요약만 읽음]
- MARQUIS (2026, 비디오 RAG): Mean·Sum 유사도 합치기가 다른 방법보다 일관되게 못했다. 평균이 강한 일치를 약한 일치로 희석하기 때문으로 보인다. RRF식 합치기가 더 균형 잡힌 순위를 냈다 — [arXiv 2605.17640](https://arxiv.org/pdf/2605.17640) [미확인: 검색 요약만 읽음]
- Multi-Aspect Dense Retrieval (Kong 외, KDD 2022): 측면마다 임베딩을 두고 가벼운 네트워크로 합친다. 학습형이라 범위 밖이다 — [Google Research](https://research.google/pubs/multi-aspect-dense-retrieval/) [미확인: 검색 요약만 읽음]
- bge-m3의 s_mul(질문 토큰 단위 max의 평균)은 학습 없이 바로 쓸 수 있는 "다중 벡터 질문"의 한 형태다 — [arXiv 2402.03216](https://arxiv.org/html/2402.03216)

### Inferences
- LLM 없이 할 수 있는 단순 규칙 두 가지가 있다.
  - (a) 질문을 접속사, 쉼표, 의문사 기준으로 나눈다(또는 명사구 묶음별로 나눈다). 하위 질문마다 칸 순위를 따로 매긴 뒤 RRF나 max로 합치고, 평균은 쓰지 않는다.
  - (b) 질문의 고유명사, 숫자, 희귀 낱말만 따로 임베딩해 "세부 질문 벡터"로 쓴다. 이 벡터의 점수를 원 점수와 late fusion한다.
  - 두 규칙 모두 흩어진 근거 5~7곳의 서로 다른 측면을 각각 위로 올리는 효과를 노린다. 문헌 수치는 없으니 우리가 직접 실험해야 한다. (추론)
- 하위 질문 점수를 합칠 때 평균을 쓰면 MARQUIS 관찰처럼 다시 "모든 측면에 두루 비슷한" 요약 칸이 유리해진다. 따라서 max나 RRF가 우리 문제 방향에 맞다. (추론)

### Gaps
- LLM 없는 구문 기반 질문 분해와 dense 검색을 결합한 정량 평가 논문은 이번 조사에서 찾지 못했다.
- 학습 없는 질문 낱말 가중(IDF 가중 토큰 임베딩 등)을 dense와 결합한 1차 수치도 찾지 못했다.
