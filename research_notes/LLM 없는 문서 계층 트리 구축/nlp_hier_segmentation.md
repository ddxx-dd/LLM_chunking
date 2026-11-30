# 비지도 계층 텍스트 분할·담화/주제 계층 — 원리 기반(유사도·분산·그래프 절단·주제 모델) 방법 정리

작성 2026-11-18. 목적: 제목 없는(content-only) 임베딩 트리가 HiCBench ERec@4k ~77.6에서 멈춘 상황(제목 사용 81.6, HiChunk LLM 무제목 80.5)에서, 서식 휴리스틱이 아닌 원리 기반 아이디어를 찾는다.
같은 폴더의 `llm_free_segmentation.md`(TreeSeg·Embed-KCPD·지도 분할 수치)와 겹치는 부분은 짧게 참조만 한다.

원문 확인 방식: ACL Anthology PDF를 내려받아 본문 텍스트를 직접 읽음(HAPS, APS, Eisenstein 2009, BayesSeg, MinCutSeg, Utiyama & Isahara, C99, Du 2013, GraphSeg, Hearst 1994, Yaari 1997). arXiv 논문은 초록/HTML 페이지 기준. 원문을 읽지 못한 항목은 **[미확인]**.
지표 표기: Pk·WindowDiff(WD)는 낮을수록 좋음(벌점). 원 논문이 0~1로 쓴 값은 그대로 옮김.

---

## 1. 방법별 정리

### 1.1 HAPS — Kazantseva & Szpakowicz 2014 (COLING, C14-1005) ★핵심
- **알고리즘**: Hierarchical Affinity Propagation(Givoni et al. 2011)을 분할용으로 바꾼 factor graph + Max-Sum 메시지 전달. 입력은 단위(문장/문단) 간 유사도 행렬, 레벨 수 L, 레벨별 preference. 목적함수는 "net similarity – the sum of similarities between all segment centres and their children for all levels of the tree" (k-means를 계층으로 한 것과 비슷하다고 저자 설명).
- **계층 생성**: 모든 레벨에서 문서 전체를 분할하되 "centres at each level l, l > 1, must be a subset of the centres from the previous level l − 1". E factor가 "segments are centred around the segment centres in solid blocks (rather than unordered clusters)"를 보장 → 연속성(contiguity) 제약. 모든 레벨을 **동시에(전역)** 최적화. 각 구간마다 **segment centre(대표 단위)**를 출력.
- **파라미터**: 레벨별 preference p_l(세분도 조절), dampening. 개수 K 불필요. 권장값: 가장 세밀한 레벨은 "approximately equal to the median similarity value", 중간 레벨은 "near-zero", 최상위는 "negative preference value". "HAPS is fairly resistant to changes in preferences". 3단 트리로 실험.
- **평가**: Moonstone(소설 9장, 장당 3~6명 계층 주석, 문단 단위), Wikipedia 66편(Carroll 2010, 문장 단위). 표현은 tf.idf BoW + Malioutov식 스무딩 + 코사인. 기준선은 MinCutSeg·BayesSeg를 반복 실행(정답 K를 줌)한 3단 트리.
- **수치(WD, 레벨 3=최상위)**: 
  - HAPS: Moonstone 0.337 / 0.422 / 0.556, Wikipedia 0.421 / 0.447 / 0.617; evalHDS Moonstone 0.353, Wiki 0.450.
  - BayesSeg-iter(K 앎): Moonstone 0.353 / 0.406 / 0.504, Wiki 0.391 / 0.344 / 0.354; evalHDS 0.367 / 0.370.
  - BayesSeg-iter(K 모름): Moonstone 0.600 / 0.447 / 0.545, Wiki 0.637 / 0.877 / 0.952; evalHDS 0.453 / 0.437.
  - MinCutSeg-iter(K 앎): 상단 0.375(Moonstone), 0.440(Wiki), evalHDS 0.377 / 0.444. **[미확인: PDF 표 추출이 깨져 나머지 칸 배치 불확실]**
  - 요약: Moonstone에서 HAPS ≈ 정답 K를 받은 기준선, Wikipedia에선 K를 받은 BayesSeg가 더 좋음. K를 안 주면 HAPS가 크게 앞섬.
- **사람 주석 분석(중요)**: 평균 깊이 3.00(σ 0.65), "annotators prefer shallow but broad structures". 레벨별 주석자 간 WD: 최상위 0.35 → 최하위 0.50. S 지표 기준 불일치의 **47.56%가 "같은 위치, 다른 레벨"**, 46.14%가 누락, 6.31%만 위치 어긋남.
- **한계(원문)**: "Both metrics are less then ideal"; 하위 레벨 열세에 대해 "HAPS was fine-tuned so as to maximize the value of windowDiff at the top level, effectively disregarding lower levels"; 비교 가능한 계층 분할기가 없어 반복 평면 분할기와만 비교. 메시지 행렬 O(N²)(창 M으로 희소화 시 O(MN), APS 2011 기준).
- 원문: https://aclanthology.org/C14-1005/

### 1.2 APS — Kazantseva & Szpakowicz 2011 (EMNLP, D11-1026)
- HAPS의 평면판. Affinity Propagation을 연속 구간 제약으로 변형, 구간 + centre 출력. 희소 유사도(창 M, "at least twice the maximum segment length or thrice the average segment length"), 메시지 2MN, dampening λ∈[0.5,1). "APS does not require (nor allow) specifying the number of segments beforehand."
- WD: AI 0.404(BayesSeg 0.443, MinCut 0.437), Clinical 0.371(0.353, 0.382), Fiction 0.350(0.377, 0.381).
- 단, Du et al. 2013 재현에서는 APS가 Choi·ICSI 등에서 크게 나쁨(예: ICSI Pk 54.6) → 튜닝 민감성 시사.
- 원문: https://aclanthology.org/D11-1026/

### 1.3 Eisenstein 2009 — 다중 규모 어휘 응집 계층 분할 (NAACL, N09-1040)
- **핵심 가설(multi-scale lexical cohesion)**: 어떤 단어는 상위 주제에 걸쳐 천천히 변하고, 어떤 단어는 하위 소주제마다 빠르게 변한다. 예(Buenos Aires 교통 절): 버스/지하철 소절 고유 단어 vs 교통 절 전체에 퍼진 단어.
- **모델**: 각 단어는 위치 t 위에 놓인 "pyramid of latent topic models" 중 하나(레벨 z_t)에서 생성. 언어모델은 Dirichlet compound multinomial로 해석적으로 적분. 사전 p(y): 레벨별 기대 구간 길이 d_ℓ로 전이확률 r_ℓ = d_{ℓ−1}/d_ℓ; 상위 경계는 하위 경계여야 함(중첩 제약).
- **추론**: 동적계획 A(ℓ)[u,v] = max_t B(ℓ)[t,v] + A(ℓ−1)[t,v] + A(ℓ)[u,t] 로 **전역 최적 계층 분할**(O(LT³)), 그리고 collapsed variational inference로 z 주변확률 갱신을 번갈아 수행(Viterbi-EM). 경계는 문장 경계만 허용. "roughly five minutes for a document with 1000 sentences".
- 저자 주장: 탐욕(greedy, 상위 먼저 고정 후 재귀)은 "will not be optimal if the best top-level segmentation leads to unsatisfactory results at the lower levels, or if the lower levels could help to disambiguate high-level segmentation".
- **평가**: 의학 교과서(17,083문장, 12부·150장·520절), 장/절 두 레벨. Pk/WD:
  - HIERBAYES: 장 .248/.255, 절 .312/.351, 평균 .280/.303 (WD 평균 최고)
  - GREEDY-BAYES: 장 .260/.372, 절 .275/.340, 평균 .268/.356 (Pk 평균은 이게 약간 더 좋음)
  - GREEDY-LCSEG 평균 .304/.371, GREEDY-TEXTSEG .362/.454, UNIFORM .496/.521
  - "the greedy segmenters each perform well at one of the two levels and poorly at the other level. The joint hierarchical inference … achieve balanced performance". GREEDY-BAYES는 두 레벨에서 거의 같은 개수(19.0, 19.5)를 냄 → 레벨 분리가 안 됨.
- **한계(원문)**: 기대 길이 d는 오라클 사용("We simply use the oracle segment durations"); α가 세분도에 더 큰 영향 "Further investigation is needed on how best to control segmentation granularity"; 교과서가 비정형 텍스트의 대리라는 전제는 "an important direction for future research"; 문단 수준은 "lexical counts … will be sparse, so lexical cohesion alone is unlikely to be sufficient".
- 원문: https://aclanthology.org/N09-1040/

### 1.4 BayesSeg — Eisenstein & Barzilay 2008 (EMNLP, D08-1035)
- 각 구간 = 하나의 다항 언어모델, DCM으로 적분 → 구간 길이·어휘 응집의 우도. 정확한 DP(평면). cue phrase를 경계 방출로 추가 가능(MH 샘플링). 엔트로피 기반 분석과 U&I 방법이 특수 경우로 유도됨을 보임.
- Pk/WD(K 주어짐): Textbook BAYESSEG .339/.353 vs U&I .370/.376, MCS .368/.382, LCSEG .370/.385. Meetings .264/.319(cue 추가 .258/.312).
- 한계: cue phrase는 교과서에서 도움 안 됨("only very common words are selected for the textbook dataset"); 저자 스스로 계층 확장을 향후 과제로 언급.
- 원문: https://aclanthology.org/D08-1035/

### 1.5 Malioutov & Barzilay 2006 — 최소 절단(normalized cut) 분할 (ACL, P06-1004)
- **알고리즘**: 문장을 노드, exp(cosine)을 간선 가중치로 하는 그래프. k-way normalized cut Σ cut(A_k, V−A_k)/vol(A_k)를 최소화. 일반 그래프에서는 NP-complete이지만 **선형(연속) 제약 덕분에 DP로 정확해**. 이웃 문장 단어 수를 거리 감쇠 e^{−α(j−i)}로 더해 스무딩, 거리 컷오프로 먼 간선 제거.
- **핵심 결과(장거리 간선의 효과, 표 4)**: Physics(수동 전사) Pk 컷오프 10 → 0.394, 100 → 0.295, 없음 0.330. AI 강의 10 → 0.480, 200 → 0.393. → "taking into account non-local lexical dependencies helps across different domains" (단, 너무 멀면 다시 약간 나빠짐).
- 표 5: Physics 수동 Pk MinCut 0.298 vs U&I 0.310 vs C99 0.372; ASR 0.322 vs 0.352 vs 0.361. 단 Choi 합성 데이터에선 MinCut 0.212로 C99 0.110·U&I 0.105보다 나쁨.
- 사람 일치도: 주석자 간 Pk 0.24~0.42, 주석자별 구간 수 6.6~18.4 → "multiple levels of granularity are acceptable".
- 한계: K(구간 수)를 입력으로 받아야 함(HAPS 논문도 "MCSeg cannot be run without knowing the number of segments"); 개발셋 튜닝 필요(BayesSeg 논문 언급).
- 원문: https://aclanthology.org/P06-1004/

### 1.6 Utiyama & Isahara 2001 (ACL, P01-1064)
- 문서 자체에서 확률 추정하는 최대확률 분할. 구간별 Laplace 평활 단어 확률 × 길이 기술(description length) 사전(구간 길이 정보를 보내는 비트 수, 구간 수가 많을수록 벌점) → 최소비용 경로로 해, K 자동 결정. **[수식 세부는 PDF 인코딩이 깨져 기억 보조, 부분 미확인]**
- Choi 데이터 Pk: K 자동 10%(C99 13%), K 주어짐 9%(C99 11%), 차이 유의.
- 관찰: 최소비용 경로는 1~2문장짜리 작은 구간을 자주 만들고, 재귀 분할이 K가 클 때 더 나았다고 각주에 기록.
- 원문: https://aclanthology.org/P01-1064/

### 1.7 C99 — Choi 2000 (NAACL, A00-2004)
- **알고리즘**: 문장 코사인 행렬 → 국소 **순위(rank) 변환**(11×11 마스크; 각 칸 = 마스크 안에서 자기보다 낮은 값의 비율). 이유: "For short text segments, the absolute value of sim(x, y) is unreliable". 이후 **분할형(divisive) 군집**: 내부 밀도 D = Σs_k / Σa_k(구간 내부 rank 합/면적)를 최대화하는 경계를 하나씩 추가.
- **K 자동 결정**: 단계별 밀도 이득 δD(n)을 {1,2,4,8,4,2,1}로 평활 후, μ + c·√v (c=1.2) 문턱으로 급감 지점에서 멈춤.
- **계층 성질**: 분할을 하나씩 추가하므로 단계 순서가 곧 중첩 계층(이진 트리)이 된다(논문은 평면 결과만 평가 — 계층 해석은 추론).
- 결과(Choi 데이터 오류율): C99 13%/18%/10%/10% (3-11/3-5/6-8/9-11), K 주어짐 12/12/9/9%. 마스크 3×3 이상은 큰 차이 없음 → "the use of extrema for clustering has a greater impact on accuracy than linearising the similarity scores".
- 한계: Choi 합성 데이터(무작위 문서 이어 붙임)는 전이가 날카로워 현실보다 쉬움(Malioutov 2006, Du 2013 모두 지적).
- 원문: https://aclanthology.org/A00-2004/

### 1.8 TextTiling — Hearst 1994 (ACL, P94-1002)
- 토큰 블록 간 유사도 곡선 → 평균 평활(창 3) → **depth score**(좌우 봉우리까지의 상대 높이 합) → 문턱 μ − σ/2 이상이면 경계, 문단 경계에 맞춤, 최소 간격 3블록. 국소 방법.
- 13편 기사, 7명 판단과 비교(정밀도/재현율). 이후 연구들에서 기준선(예: Embed-KCPD 표에서 Wiki-50 Pk 47.6, 임베딩판 38.9 — `llm_free_segmentation.md` 참조).
- 한계(HAPS 논문 평): 국소 방법은 "can be thrown off by small digressions in the text".
- 원문: https://aclanthology.org/P94-1002/

### 1.9 Yaari 1997 — 문단 단위 계층 응집형 군집 (arXiv cmp-lg/9709015, RANLP)
- **알고리즘**: 인접한 두 구간만 비교하는 응집형 군집(선형 순서 보존, O(N)) → 덴드로그램 = 담화 계층. 근접도는 tf × (문서 내 상대빈도) × IDF 가중 코사인.
- **경계 규칙**: notch(양쪽 구간 크기 > n, n=1), cliff(한쪽이 작아도 깊이 차 > m, m=depth(T)/5) → 도입/요약 문단 같은 "build-up / fall-off" 효과 포착.
- 평가: Stargazers 한 편, 정밀도 87 / 재현율 78(TextTiling 69/56). 저자: "a methodical evaluation of additional texts is required".
- 한계(Eisenstein 2009 평): "Such heuristic approaches are typically brittle, as they include a number of parameters that must be hand-tuned."
- 우리 프로젝트의 큰 절 안 Ward와 같은 계열(인접 병합 제약 응집형).

### 1.10 Du, Buntine & Johnson 2013 — 구조적 주제 모델 분할 TSM (NAACL, N13-1019)
- 문서 주제분포 → 구간 주제분포를 Poisson-Dirichlet 과정으로 생성(2단 주제 구조), 점별 경계 샘플링 + split/merge MCMC. 50 주제.
- Choi Pk(%) 3-11: TSM 0.6, PLDA 1.8, BayesSeg 10.9, C99 12.3, MinCut 26.7, APS 38.4. 실제 데이터 Pk: ICSI 25.8(BayesSeg 26.7), Election 31.3(34.1), Fiction 32.5(BayesSeg 27.8이 더 좋음), Clinical 30.6(34.0).
- 주의: 최종 분할은 경계 주변확률을 **정답 개수로 문턱**(K 사용). Choi에서의 LDA 계열 압승은 GraphSeg 논문이 "information leakage between different portions of the synthetic Choi dataset" 때문이라고 지적.
- 한계(원문): 소설처럼 주제 변화가 미묘한 경우 개선 여지; 완전 비모수화는 향후 과제.

### 1.11 Misra et al. 2009/2011 — LDA 기반 분할 [원문 미독, 부분 미확인]
- LDA 주제 분포로 구간 우도 계산 + DP. GraphSeg 표 재인용: Choi Pk 23.0/15.8/14.4/16.1 수준, 도메인 적응 주제 모델 시 2.2~4.1(누수 의심). HAPS 논문은 평면 분할기로 분류.

### 1.12 GraphSeg — Glavaš, Nanni & Ponzetto 2016 (*SEM, S16-2016)
- 단어 임베딩 기반 문장 관련도 그래프(문턱 이상만 간선) → **최대 클리크** → 클리크에 연속 문장이 있으면 병합 → 최소 크기 n 미만 구간은 더 관련된 이웃과 병합(평균 문장 관련도).
- Choi Pk 5.6~7.2 (도메인 적응 LDA 계열 0.6~4.1보다 나쁨), Manifesto(실제 정치 강령) Pk 28.09 / WD 34.04 vs TopicTiling 33.39/38.31.
- 이후 위키 계열에서는 약함(Pk 50~64, `llm_free_segmentation.md` 참조).

### 1.13 Song et al. 2011 (ECIR) — 반복 이분할 + 평탄화 [원문 미독, HAPS 논문 서술 기준]
- "iteratively splits a document in two at a place where cohesion links are the weakest. A second pass transforms a deep binary tree into a shallow and broad structure." → 이진 트리 → 얕고 넓은 트리 변환이라는 2단계 아이디어.

### 1.14 어휘 사슬(Lexical chains) — Morris & Hirst 1991, Galley et al. 2003 LCSeg [원문 미독]
- 반복 단어 사슬의 시작/끝 밀도로 응집 점수 계산(LCSeg). Eisenstein 2009 표에서 GREEDY-LCSEG 평균 Pk/WD .304/.371. Morris & Hirst는 사슬로 Grosz-Sidner 의도 구조를 잡으려 했으나 "only implemented manually"(Yaari 서술).

### 1.15 신경·임베딩 시대 비지도 계층 (요약, 상세는 `llm_free_segmentation.md`)
- **TreeSeg 2024** (arXiv 2407.12028): 임베딩 + 하향 이분할(구간 평균 제곱오차 최소 분할점), 이진 트리. 수준이 깊어질수록 Pk 악화(ICSI L1 0.28 → L4 0.392), 정답 K를 주고 평가.
- **Embed-KCPD 2026** (arXiv 2601.18788): 문장 임베딩 커널 변화점 + 벌점 β = C√(T log T), PELT. 평면만. Wiki-50 Pk 38~47.
- **BP-Seg 2025** (arXiv 2505.16965): 문장 임베딩 + 그래프 모델 belief propagation, **비연속** 분할 허용, 계층 아님 [세부 미확인].
- 2020~2026 사이 "임베딩 기반 비지도 + 다수준 + 위키 절/소절 정량평가" 논문은 이번에도 TreeSeg 외에 찾지 못함.

### 1.16 IR 쪽: 다중 입도·문맥 임베딩
- **Late Chunking** (Günther et al., arXiv 2409.04701): 문서 전체를 긴 문맥 인코더로 한 번에 인코딩 후 구간별 토큰 평균. 학습 불필요. BEIR 4종 평균 nDCG@10: 고정 256토큰 52.2 → 54.0, 문장 52.4 → 54.3, 의미 경계 52.4 → 53.8. 작은 청크에서 이득이 크고, 큰 청크·일부 독해 과제에서는 naive가 더 나음. 한계(원문): Needle/Passkey에서 "late chunking is not useful, as the additional context from the document is totally irrelevant". **경계 탐지 자체에 late-chunk 임베딩을 쓴 연구는 찾지 못함**(의미 분할 경계는 일반 문장 임베딩으로 만듦). Jina 후속 글: late chunking과 함께면 고정 길이 경계도 고급 경계 탐지와 비슷 [블로그, 수치 미확인].
- **Beyond Chunk-Then-Embed** (Zhou et al., arXiv 2602.16974, 2026-02): 문맥화 청킹은 코퍼스 검색은 올리나 **문서 내(in-document) 검색은 떨어뜨림**; 문서 내 검색은 LumberChunker 최고, 코퍼스 검색은 단순 구조 기반이 LLM 기반보다 좋음; "optimal chunking strategies are task-dependent".
- **LongRAG** (Jiang, Ma & Chen, arXiv 2406.15319): 위키를 "4K-token units by grouping related documents" → 검색 단위 수 축소, 학습 없이 NQ EM 62.7, HotpotQA 64.3. 그룹핑 방식(하이퍼링크 등)은 초록에서 확인 못 함 [미확인].
- **Mix-of-Granularity** (Zhong et al., COLING 2025, arXiv 2406.00456): 질의별로 입도를 고르는 라우터(**학습 필요**, soft label 손실), MoG-Graph는 문서를 그래프로 → 멀리 떨어진 조각 검색. 수치 미확인.

---

## 2. 횡단 관찰 (원문 근거)
1. **전역(joint) > 탐욕(greedy) 계층**: Eisenstein 2009(WD 평균 .303 vs .356), HAPS 2014(K 미제공 조건에서 큰 차이) 모두 레벨을 동시에 최적화하는 쪽이 레벨 간 균형이 좋다고 보고. 탐욕 반복은 "compound the error"(HAPS).
2. **장거리 유사도는 도움**: MinCut 컷오프 실험(Physics Pk 0.394 → 0.295). 국소 비교(TextTiling류)는 짧은 탈선에 흔들림.
3. **절대 유사도보다 순위/상대값**: C99 rank 변환, TextTiling depth score, Hearst의 μ−σ/2, C99의 μ+c√v 정지 규칙 — 모두 문서 내부 분포로 정규화.
4. **세분도는 "개수"가 아니라 연속 손잡이로**: HAPS preference(중앙값/0/음수), Eisenstein 기대 길이 d_ℓ, KCPD β, U&I 기술 길이. K를 주지 않으면 BayesSeg-iter가 무너짐(Wiki 하위 WD 0.952).
5. **사람도 레벨 판단이 가장 흔들림**: Moonstone 불일치의 47.56%가 레벨 차이, 하위로 갈수록 WD 0.35 → 0.50. 사람 트리는 얕고 넓음(깊이 ~3).
6. **대표 단위(centre)**: HAPS의 레벨별 centre는 ROUGE에서 CohSum 요약과 구분 안 됨(Moonstone R-1 0.341 vs 0.294) → 노드 대표 키로 쓸 수 있음.

---

## 3. 추론 (우리 임베딩 다수준 트리에 대한 적용 — 모두 **추론**, 미검증)
- **I1. 탐욕 재귀 → 레벨 공동 최적화**: 현재 "struct 뼈대 + 큰 절 안 Ward"(제목 있을 때) / content-only 트리는 사실상 Yaari식 응집 or 하향 재귀로 레벨을 하나씩 정한다. Eisenstein의 A(ℓ)[u,v] 재귀는 구간 비용만 바꾸면 임베딩에 그대로 적용 가능(단위가 문단이면 T가 수백이라 O(LT³)도 감당 가능, 최대 길이 제약으로 더 줄어듦).
- **I2. 다중 규모 응집의 임베딩판**: Eisenstein의 "상위 절 공통 단어 vs 소절 고유 단어"를 임베딩으로 옮기면, 하위 레벨 비용은 **부모 구간 평균을 뺀 잔차 임베딩**의 분산으로 계산 → 절 전체에 깔린 공통 주제가 하위 경계 판단을 흐리는 문제(긴 근거·같은 절 내 순위 흔들림)를 줄일 수 있음.
- **I3. bge-m3 코사인의 좁은 분포 문제**: 문단 코사인이 좁은 범위에 몰리면 문턱 기반 규칙이 문서마다 흔들린다. C99 rank 변환 또는 문서 내 z-점수화, 정지 규칙 μ + c√v가 원리적 대안.
- **I4. 장거리 항**: Ward/인접 병합은 인접 구간만 본다. Normalized cut(vol 정규화)은 "구간 밖 전체와의 유사도"를 넣어 되돌아오는 주제(예: 결론이 서론을 참조)를 처리. 단 너무 먼 간선은 해가 됨 → 컷오프(문단 수 기준) 튜닝 1개.
- **I5. Late chunking은 경계 탐지 신호로 미개척**: 문맥화 임베딩은 같은 절 안 문단끼리 더 비슷해지도록 "평활"하는 효과가 기대되나(Malioutov 이웃 스무딩의 신경판), 절 경계를 넘는 정보도 섞어 경계를 흐릴 수도 있음. 문서 내 검색에서는 오히려 손해(2602.16974) → **경계 탐지용 신호로만 쓰고 검색 임베딩은 분리**하는 설계가 안전. 직접 검증 필요.
- **I6. 레벨 오차 관용**: 사람끼리도 레벨 불일치가 절반이므로, ERec(예산 내 근거 회수)은 정확한 레벨보다 "올라갈 때 근거를 같이 품는 부모"가 중요. 목적함수에 레벨 정확도보다 **부모 구간의 응집도 + 토큰 예산 정렬**을 넣는 편이 지표와 맞음.
- **I7. 세분도 손잡이 = 토큰 예산**: d_ℓ(Eisenstein)이나 preference(HAPS)를 ERec 예산(예: 4k)에 맞춰 레벨별 기대 토큰 수로 정하면, 트리 레벨이 검색 예산과 직접 정렬된다(현재 θ 400 리프와 같은 방식의 상위 확장).

---

## 4. 후보 설계 3가지 (추론)

### 설계 A — 레벨 공동 동적계획 "HierKCPD" (Eisenstein 재귀 + 커널 분산 비용) ★1순위
- 단위: clean_text 문단(또는 θ 400 리프). 임베딩: bge-m3.
- 구간 비용 B(ℓ)[u,v] = (구간 내 임베딩 커널 분산, KCPD 비용) + β_ℓ; 레벨 ℓ≥2에서는 I2의 부모 잔차 임베딩으로 계산하는 변형을 어블레이션.
- 재귀 A(ℓ)[u,v] = max/min_t B(ℓ)[t,v] + A(ℓ−1)[t,v] + A(ℓ)[u,t] (Eisenstein 2009 식 그대로), 중첩 제약 자동.
- β_ℓ: 레벨별 기대 토큰(예: 400 / ~1.5k / ~4k)에 맞추는 이분 탐색 또는 Eisenstein식 길이 사전 log r_ℓ + (길이/d_{ℓ−1})·log(1−r_ℓ).
- 비용: 누적합으로 B는 O(1), 최대 구간 길이 M 제한 시 O(L·T·M²). 문단 수백이면 CPU로 충분.
- 기대 효과: 탐욕 재귀(현재)의 레벨 간 불균형 해소, K 불필요. 어블레이션: (joint vs greedy) × (원 임베딩 vs 잔차) × (코사인 vs rank 변환).

### 설계 B — 장거리 normalized-cut + rank 정규화 하향 분할, C99 정지 규칙
- 그래프: 문단 노드, 간선 = exp(z-정규화 코사인) 또는 C99 rank 값, 거리 컷오프 c(문단 수) 하나.
- 각 노드에서 연속 제약 2-way(또는 k-way) Ncut을 DP로 정확히 풀어 하향 분할(MinCut 2006 DP), 분할 이득 δ의 μ + c√v 문턱으로 정지(C99). 마지막에 Song 2011처럼 깊은 이진 트리를 얕고 넓게 평탄화(이득이 작은 내부 노드 제거).
- 선택 신호: late-chunked bge-m3 문단 임베딩(8k 창, 긴 문서는 macro chunk + overlap)을 **경계 판단에만** 사용, 검색 임베딩은 기존 그대로(I5).
- 기대 효과: Ward의 국소 병합이 놓치는 "되돌아오는 주제"·장거리 응집 반영, 문서별 유사도 분포 차이에 강건.

### 설계 C — HAPS식 레벨별 exemplar 트리 (Hierarchical AP + 연속 제약)
- 입력: 문단 유사도 행렬(bge-m3, 창 M 희소화), 레벨 3개, preference = (중앙값, 0 근처, 음수)를 토큰 예산에 맞춰 보정.
- 출력: 중첩 연속 구간 + 각 구간의 centre 문단. 상위 레벨 centre ⊂ 하위 centre.
- 검색 활용: 올라가기(climb) 시 부모 노드의 키를 "구간 평균 임베딩" 대신 **centre 문단 임베딩(또는 둘의 혼합)**으로 → 긴 부모 구간 평균이 흐려지는 문제 완화. HAPS 원 구현은 Java 공개라 했으나 현재 접근 가능 여부 [미확인] → numpy로 메시지 전달 재구현 필요(O(L·M·N)).
- 위험: APS는 재현 연구(Du 2013)에서 크게 나빴던 사례가 있음 → preference·dampening 민감도 확인 필수.

### 공통 평가 제안
- 같은 조건(동일 리프, 동일 bge-m3, 동일 토큰 예산)에서 현재 content-only 트리 vs A/B/C, HiCBench ERec@4k + 우리 근거 F1/MRR. 논문 관행대로 분할 지표(Pk/WD, 레벨별)도 함께 보고하되, 사람 레벨 불일치(HAPS 47.56%)를 고려해 레벨별 WD보다 ERec를 주 지표로.

---

## 5. 공백 / 미확인
- Carroll 2010 evalHDS 원문 미독(다운로드 ID 오류). Song 2011, LCSeg, Misra LDA 원문 미독.
- HAPS 표 2의 MinCutSeg 행 일부 칸 배치가 PDF 추출에서 깨짐.
- Utiyama & Isahara 수식은 인코딩 깨짐으로 일부 기억 보조.
- late-chunk(문맥화) 임베딩을 경계 탐지에 쓴 논문은 찾지 못함(존재하지 않는다고 단정하지 않음).
- LongRAG의 그룹핑 방법, MoG 수치 미확인.
- 2020~2026 비지도 신경 계층 분할(TreeSeg 외) 추가 탐색 필요.

## 출처
- HAPS: https://aclanthology.org/C14-1005/ · APS: https://aclanthology.org/D11-1026/
- Eisenstein 2009: https://aclanthology.org/N09-1040/ · BayesSeg: https://aclanthology.org/D08-1035/
- MinCutSeg: https://aclanthology.org/P06-1004/ · Utiyama & Isahara: https://aclanthology.org/P01-1064/
- C99: https://aclanthology.org/A00-2004/ · TextTiling 1994: https://aclanthology.org/P94-1002/
- Yaari 1997: https://arxiv.org/abs/cmp-lg/9709015 · Du et al. 2013: https://aclanthology.org/N13-1019/
- GraphSeg: https://aclanthology.org/S16-2016/ · TreeSeg: https://arxiv.org/abs/2407.12028
- Embed-KCPD: https://arxiv.org/abs/2601.18788 · BP-Seg: https://arxiv.org/abs/2505.16965
- Late Chunking: https://arxiv.org/abs/2409.04701 · Beyond Chunk-Then-Embed: https://arxiv.org/abs/2602.16974
- LongRAG: https://arxiv.org/abs/2406.15319 · Mix-of-Granularity: https://arxiv.org/abs/2406.00456
