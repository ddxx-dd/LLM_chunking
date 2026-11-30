# 원문 검증 노트 (2026-11-18)

원문 PDF를 직접 받아 PyMuPDF(venv311)로 텍스트를 뽑아 확인했다. 원문을 못 본 항목은 **[미확인]**으로 표시했다.
원본 파일은 저장소 밖 `/tmp/verify_dl/`에 두었다(재부팅하면 지워질 수 있음).

| 문헌 | 확인한 원문 |
|---|---|
| Learnable OSG (ACM MM 2020) | arXiv 2205.08249 PDF 전문 |
| ICMR 2018 정규화 비용 논문 | **원문 PDF 없음**(ACM에 막힘). Semantic Scholar 초록 + 재구현 코드(ivi-ru/video-scene-detection)만 봄 |
| ISM 2016 / MMSP 2017 | **원문 없음**. Learnable OSG 본문의 설명만 봄 |
| HCSE | arXiv 2108.06036 PDF 전문 |
| Li & Pan 2016 IEEE TIT | **원문 없음**. 같은 저자 그룹이 쓴 deDoc·HCSE 논문에 다시 적힌 정의로 확인 |
| deDoc | Nat. Commun. 9:3265 (2018) PDF 전문 |
| Arlot·Celisse·Harchaoui | arXiv 1202.3878 (v. 2019-03-15) PDF 전문 |
| Eisenstein 2009 | ACL Anthology N09-1040 PDF 전문 |

---

## 1. Optimal Sequential Grouping (OSG)

### 1.0 서지 정정 (중요)
요청에 적힌 제목·학회 짝이 원문의 참고문헌과 다르다. Learnable OSG 논문의 참고문헌 [26]–[28]이 기준이다.
- [26] Rotman, Porat, Ashour. **"Robust and efficient video scene detection using optimal sequential grouping"**, IEEE **ISM 2016**, pp. 275–280. → 덧셈 비용과 log-elbow를 처음 제안.
- [27] Rotman, Porat, Ashour. **"Robust video scene detection using multimodal fusion of optimally grouped features"**, IEEE **MMSP 2017**, pp. 1–6. → 여러 모달 결합.
- [28] Rotman, Porat, Ashour, Barzelay. **"Optimally Grouped Deep Features Using Normalized Cost for Video Scene Detection"**, **ICMR 2018**, pp. 187–195. DOI **10.1145/3206025.3206055**. → 정규화 비용과 계층 합의 트리.
- "Optimal Sequential Grouping for Robust Video Scene Detection Using Multiple Modalities"라는 제목은 IBM 연구 페이지에만 보이며, 학회 정보가 서로 어긋난다(AAAI 2019?). **[미확인]**
- Learnable OSG: Rotman, Yaroker, Amrani, Barzelay, Ben-Ari, ACM MM 2020, DOI 10.1145/3394171.3413612, arXiv 2205.08249.

### 1.1 덧셈 비용 H_add (Learnable OSG 식 1–3, 원문 확인)
- 표기: N개의 특징 벡터를 K ≤ N개의 그룹으로 나눈다. t̄ = (t_1,…,t_K)이고, t_i는 그룹 i의 마지막 인덱스다.
- 비용: **H(t̄) = Σ_{i=1}^{K} Σ Σ_{j1,j2 = t_{i−1}+1}^{t_i} D(x_{j1}, x_{j2})** (식 1)
  - 원문: "This cost function sums all of the intra-group distances over all of the groups in the division."
- 동적계획: **C(n,k) = min_i { ΣΣ_{j1,j2=n}^{i} D(x_{j1},x_{j2}) + C(i+1, k−1) }** (식 2)
- 초기값: C(n,1) = ΣΣ_{j1,j2=n}^{N} D (식 3). 최종값은 C(1,K) = H(t*)이다.
- 거리: Learnable OSG 실험에서는 "The cosine distance normalized between 0 and 1 was used as D"를 썼다.
- 복잡도: 원문은 "complexity of the OSG stage is unchanged compared to the original publication [26]"라고만 쓴다. 숫자로 적힌 값은 없다. 위 점화식을 그대로 구현하면 O(K·N²)이다(블록 합은 누적합 표로 O(1)). **이 값은 내가 유도한 것이며 원문에는 없다.**

### 1.2 정규화 비용 H_nrm (ICMR 2018)
- Learnable OSG의 설명: "a new normalized cost function with analytically superior mathematical properties". 정규화 비용을 쓰지 않은 이유는 "the normalization adds an additional computation complexity to the dynamic programming solution"이다.
- ICMR 2018 초록(S2 원문 인용): "novel dynamic programming formulation for efficiently optimizing the proposed cost function despite an inherent dependency between subproblems".
- **정확한 식은 원문으로 확인하지 못했다 [미확인].** 재구현 코드(ivi-ru, `h_nrm.py`)에서 읽은 식은 다음과 같다.
  **H_nrm(t̄) = Σ_i ( ΣΣ_{블록 i} D ) / Σ_i (t_i − t_{i−1})²**
  - 즉 블록 안 거리 합 전체를 블록 넓이(크기²) 합 전체로 나눈다. 블록마다 따로 나누는 것이 아니다.
  - 그래서 DP 상태에 "지금까지 쌓인 넓이 p"가 더해진다(C[(n,k,p)]). 원문이 말한 "부분 문제 사이의 의존성"이 바로 이것이다.
  - README 설명("normalizing the sum of the distances within each of the groups by the size of the group")은 코드와 조금 다르다. **코드 기준으로 적었다 [원문 미확인].**

### 1.3 K 고르기: log-elbow (Learnable OSG 부록 B 식 12, 원문 확인)
- 방법: 거리행렬의 특이값을 구하고 로그를 취한다. 첫 점과 끝 점을 잇는 대각선에서 가장 멀리 떨어진 점을 고른다.
  - I_i = [i, s_i]ᵀ, H = [N−1, s_N − s_1]ᵀ, Ĥ = H/‖H‖
  - **log-elbow = argmax_i ‖I_i − (I_iᵀĤ)Ĥ‖**
- 근거(원문): "If the matrix were ideal (zeros on the block diagonal and ones outside), the rank of the matrix would be exactly the number of blocks". 이상적인 경우 행렬의 계수(rank)가 블록 수와 같다는 저랭크 근사 논리다.
- 재구현 코드는 특이값 앞 절반만 쓴다(`singular_values[:len//2]`). 원문에는 이 내용이 없다.

### 1.4 여러 모달 결합 (MMSP 2017, Learnable OSG 식 4–5로 확인)
- 모달마다 G_x(i)를 구한다. 이는 식 2의 min 안에 들어가는 값이다.
- 각 G를 표준화한다: Ĝ = (G − mean)/std.
- 분할점은 **argmin_i min(Ĝ_x(i), Ĝ_y(i))**로 고른다. 즉 "a more pronounced division point" 쪽 모달을 따른다.

### 1.5 계층·합의 트리 (ICMR 2018)
- 초록 원문(S2): "While our method can adaptively estimate the number of scenes from the video content, we also present **a new non-greedy procedure for creating a hierarchical consensus-based division tree spanning multiple levels of granularity**."
- **절차의 세부 내용(어떤 K들을 쓰는지, 어떻게 합의하는지, 경계가 포개지도록 보장하는지)은 원문을 보지 못해 [미확인]이다.**
- 우리 제안("여러 단계의 연속 트리 + 데이터로 정하는 단계 수")과 가장 가까운 선행연구 후보이므로, ICMR 원문을 꼭 확보해야 한다.

---

## 2. 구조 엔트로피 (Structural Entropy)

### 2.1 정의 (Li & Pan 2016 IEEE TIT 62(6):3290–3339, DOI 10.1109/TIT.2016.2555904)
TIT 원문은 보지 못했다. 아래는 같은 저자 그룹 논문에 다시 적힌 정의다.
- deDoc 식 1–2: 루트가 아닌 노드 α마다 **H^T(G;α) = −(g_α / 2m) · log₂(V_α / V_{α⁻})**
  - g_α: α 안과 밖을 잇는 간선 수(가중치 합)
  - V_α: 부피(degree 합)
  - α⁻: 부모 노드
  - m: 간선 가중치 합
- 트리 전체: **H^T(G) = Σ_{α∈T, α≠λ} H^T(G;α)**
- 높이 k 이하인 트리들 중 최소값을 k차원 구조 엔트로피로 정의한다: **H^k(G) = min_{T: height ≤ k} H^T(G)** (식 3)
- k=1이면 degree 분포의 Shannon 엔트로피가 된다: H¹(G) = −Σ (d_i/2w) log₂(d_i/2w)
- deDoc 원문: "In Li and Pan's original theory, only the notion of k-dimensional structural information (entropy) was defined." 높이 제한 없는 H(G) = min_T H^T(G)는 deDoc 논문에서 새로 정의했다.
- HCSE 원문의 해석(같은 식): 정상분포 random walk의 평균 부호 길이. α 밖으로 나가는 한 걸음의 확률이 g_α/vol(V)이다.

### 2.2 HCSE (Pan, Zheng, Fan, arXiv 2108.06036, 2021)
- 원제는 "An Information-theoretic Perspective of Hierarchical Clustering"이다. 게재 학회는 **[미확인]**.
- **stretch**: u-triangle(노드 u와 그 자식들)에서 자식 클러스터를 각각 점 하나로 줄인 그래프를 만든다. 그 위에서 구조 엔트로피가 가장 많이 줄어드는 형제 쌍부터 합쳐 이진 트리를 만든다(HAC 방식, Algorithm 1).
- **compress**: 이진 트리의 높이가 2가 될 때까지 반복한다. 깊이가 2보다 깊은 경로 위의 간선 중에서, 줄였을 때 엔트로피 증가 Δ(e)가 가장 작은 간선을 줄인다(Algorithm 2).
- **가장 성긴 층(sparsest level)**: 노드 u의 희소도는 Spar(u) = ΔH(u)/H(u)이다. 여기서 H(u) = −Σ_{v: v⁻=u} (g_u/vol(V)) log(vol(v)/vol(u))로 원문 표기 그대로다. 층 평균 Spar_j가 가장 큰 층 j를 stretch+compress로 한 층 더 나눈다. 이렇게 k-level 트리로 키운다(Algorithm 3). Spar = 0이 되면 멈춘다.
- **높이 고르기(Algorithm 4)**: δ_t(H)는 t번째 나누기에서 줄어든 엔트로피, Δ_tH = δ_t − δ_{t−1}이다. "Δ_tH ≥ Δ_{t−1}H 이고 Δ_tH ≥ Δ_{t+1}H"를 만족하는 **가장 작은 t**를 높이로 정한다. 원문 표현은 "choose k automatically without any hyper-parameter"이다.
- **연속성 제약은 없다.** 일반 그래프 클러스터링이다.
- 복잡도 서술은 grep으로 찾지 못했다 **[미확인]**.

### 2.3 deDoc (Li, Yin, …, Nat. Commun. 9:3265, **2018**, DOI 10.1038/s41467-018-05691-7)
요청의 "2019"는 잘못이다. 2018년이 맞다.
- **연산자**: 형제 노드를 하나로 합치는 merging(식 5)과, 형제 둘 위에 새 부모를 끼우는 combining(식 6)이 있다. 둘 다 엔트로피 감소 Δ>0이 가장 큰 쌍부터 **탐욕적으로** 적용하고, 더 할 연산이 없을 때까지 반복한다.
- **연속성**: 강제하지 않는다. 원문: "the M(α) is not necessarily a set of continuous loci". 연속 버전 deDoc(k)′는 구간 [i..j]와 [k..l]을 합칠 때 [i..l]로 채우는 방식으로 정의되어 있다. 그러나 "slower"라서 실제로는 쓰지 않았다.
  - 대신 Hi-C 데이터에서는 인접 bin끼리 접촉이 강해 거의 연속으로 나온다. 연속이 아닌 도메인은 1.7%(M), 2.7%(E)였다.
  - 원문: "removed all the non-contiguous domains"
- **단계 수**: deDoc(E)는 높이 2 트리다. deDoc(M)은 deDoc(2)를 각 도메인에 한 번 더 적용한 것이다("equivalent to attain a depth of 3"). 원문: "partitioning at the depths of 2 or 3 is likely to be about the average size of canonical TADs"라는 **경험적 고정값**이다. 높이를 데이터로 정하는 문제는 "an important open question"이라고 적혀 있다.
  - 대안으로 binsize를 바꿔 위계를 본다. binsize는 정규화된 1D/2D SE가 최소인 값으로 고른다.
- **복잡도**(원문): k=2일 때 O(n²)이다. 희소 그래프에서는 k=2일 때 O(n log² n), k=3일 때 O(n² log² n)이다. 그래서 deDoc(3)은 쓰지 않았다.

---

## 3. Arlot, Celisse, Harchaoui — KCP (JMLR 2019; arXiv 1202.3878)
JMLR 권호 20(162)는 기억으로 적었다 **[미확인]**.
- **위험**: R̂_n(τ) = (1/n) Σ_ℓ Σ_{i∈세그먼트ℓ} ‖X_i − X̄_ℓ‖²_H (RKHS에서의 커널 최소제곱)
- **Algorithm 1 (KCP)**:
  - Step 1: D = 1..D_max 각각에 대해 동적계획으로 τ̂(D) = argmin_{τ∈T_n^D} R̂_n(τ)를 구한다.
  - Step 2: **D̂ = argmin_D { R̂_n(τ̂(D)) + (1/n)( c₁ log C(n−1, D−1) + c₂ D ) }**
  - 단순화한 형태 (D/n)(c₁ log(n/D) + c₂)도 가능하다(4.5절). Lebarbier(2005)의 penalty를 일반화한 것이다.
- **slope heuristic (6.2절, 원문)**: D ∈ [0.6·D_max, D_max] 구간에서 R̂_n(τ̂(D))를 (1/n)log C(n−1, D−1)와 D/n에 선형회귀한다. 계수 ŝ₁, ŝ₂를 얻은 뒤 **c_i = −α ŝ_i, α = 2**로 둔다. 근거: "pen_optimal ≈ α pen_minimal, α … equal to 2 in several settings".
- **D_max**: "D_max ≈ n/√(log n) is large enough". 실험에서는 D_max = 100을 썼다.
- **복잡도**: 단순 구현은 O(C_k n² + D_max n⁴)이다. 누적합 표를 쓰면 O((C_k + D_max) n²) 시간, O(D_max n) 공간이다. 구현은 ruptures 패키지에 있다.
- **단일 단계** 분할이며 계층 구조는 없다.

---

## 4. Eisenstein 2009 NAACL "Hierarchical Text Segmentation from Multi-Scale Lexical Cohesion" (원문 확인)
- **공동 DP (원문 식)**: A^(ℓ)[u,v] = max_{u≤t<v} B^(ℓ)[t,v] + A^(ℓ−1)[t,v] + A^(ℓ)[u,t], 경계 조건 A^(ℓ)[u,u] = 0.
  - B^(ℓ)[u,v] = log p_dcm(Σ_t x_t γ_tℓ) + log r_ℓ + ((v−u−1)/d_{ℓ−1}) log(1−r_ℓ)
  - 즉 DCM 주변우도에 단계별 길이 사전확률을 더한다. r_ℓ = d_{ℓ−1}/d_ℓ이다.
- **위계 일관성**: 원문 "each y_t^(ℓ) can be a segmentation point only if t is also a segmentation point at the lower level ℓ−1".
- **복잡도**: O(LT³). 원문: "moving to hierarchical segmentation introduces a factor of TL". 실제로는 경계를 문장 경계로만 제한했고, 문장 1000개 문서에 약 5분이 걸렸다.
- **단계 수 L과 기대 길이 d_ℓ은 주어진다**: L = 3(part/chapter/section)으로 고정했고, d_ℓ은 "We simply use the oracle segment durations"로 정답 길이를 넣었다. 즉 **데이터로 정하지 않는다.**
- **탐욕(위에서부터 차례로) 방식과의 비교 (Table 1, Pk/WD, 낮을수록 좋음)**:

| 방법 | chapter Pk/WD | section Pk/WD | 평균 Pk/WD |
|---|---|---|---|
| HIERBAYES(공동 DP) | .248/.255 | .312/.351 | .280/.303 |
| GREEDY-BAYES | .260/.372 | .275/.340 | **.268**/.356 |
| GREEDY-LCSEG | .256/.286 | .351/.455 | .304/.371 |
| GREEDY-TEXTSEG | .251/.277 | .473/.630 | .362/.454 |

  - 공동 DP는 WD에서 1위다. 평균 Pk는 GREEDY-BAYES가 약간 낫다.
  - 원문: "greedy segmenters each perform well at one of the two levels and poorly at the other".
- 자료: 의학 교과서 1권(12 part, 150 chapter, 520 section)으로 규모가 작다.
- 원문 각주: "we are aware of no prior work on dynamic programming for hierarchical segmentation".

---

## 5. 새로움 확인 (2015–2026, 텍스트·문서·RAG)

비교 기준은 우리 제안이다: **LLM 없음·학습 없음, 문단 임베딩으로 여러 단계의 연속 문서 트리를 만들고, 단계 수와 자식 수를 데이터로 정하며, RAG에서 잎→부모로 토큰 예산 안에서 올라간다.**

### (a) 구조 엔트로피 / 인코딩 트리 × 텍스트
- **MoC** (Zhao et al., arXiv 2503.09600, 2025; ACL 2025 게재는 **[미확인]**): "Chunk Stickiness" CS(G) = −Σ (d_i/2m) log₂(d_i/2m)이다. 이는 **1차원 구조 엔트로피(degree 엔트로피)를 평가 지표로 쓴 것**이며 청커가 아니다. 간선은 perplexity 기반이라 LM이 필요하다. 트리 없음.
- **MRGSEM-Sum** (arXiv 2507.23400, 2025): 다중 문서 요약에서 문장 그래프에 2차원 구조 엔트로피 최소화를 적용해 문장을 클러스터링한다(검색 요약 기준). **연속성 없음**, 분할 아님, 2단계뿐이다. 원문은 **[미확인]**.
- **"Semantic Chunking and the Entropy of Natural Language"** (Zhong et al., arXiv 2602.13194): 연속 구간 의미 트리를 만들지만 **LLM이 재귀적으로 분할**한다. 여기서 "structural entropy"는 무작위 트리 앙상블의 엔트로피로, Li–Pan과는 다른 개념이다. RAG에 쓰지 않는다.
- 결론: **Li–Pan 인코딩 트리로 텍스트를 분할하거나 RAG 청킹에 쓴 사례는 찾지 못했다.**

### (b) OSG / DP 순차 그룹핑 × 문장 임베딩
- **ClusterSemanticChunker** (Chroma 기술 보고서 "Evaluating Chunking Strategies for Retrieval", Smith & Troynikov 2024. 코드 `brandonstarxel/chunking_evaluation`을 원문으로 확인):
  - 50토큰 조각을 임베딩해 내적 행렬을 만든다.
  - 위 삼각의 평균을 빼고 대각을 0으로 둔다.
  - 블록 합 보상을 최대화하는 1차원 DP를 돌린다. 블록 크기 ≤ max_chunk/min_chunk.
  - **OSG의 H_add와 사실상 같은 구조를 RAG 청킹에 쓴 단일 단계 선행연구**다. 평균을 빼는 처리 덕분에 K를 따로 고르지 않는다. 트리 없음, 올라가기 없음.
- **Alemi & Ginsparg 2015** (arXiv 1503.05543): 단어 임베딩 기반 비용 + DP 분할(단일 단계). 검색 요약 기준 **[원문 미확인]**.
- "optimal sequential grouping"이라는 이름으로 텍스트에 적용한 사례는 **찾지 못했다.**

### (c) 여러 단계 공동 DP × 문장 임베딩 (Eisenstein 2009의 임베딩 버전)
- **찾지 못했다.** 가장 가까운 것은 아래 둘이다.
- **TreeSeg** (Gklezakos, Misiak, Bishop, arXiv 2407.12028, 2024. 학회 미상):
  - 발화 임베딩(ada-002, 앞 W개 발화와 묶음)을 쓴다.
  - 잎마다 최선의 이분점(좌우 평균 제곱오차 합 최소)을 구하고, 가장 좋은 잎부터 나누는 **탐욕적 하향 이진 트리**다.
  - K를 주거나 크기가 2M보다 작으면 멈춘다. 최소 크기는 5발화다.
  - 공동 DP 아님, 단계 수 자동 아님, RAG 아님.
- **Nguyen et al. 2025** (arXiv 2507.09935): 지도학습 BiLSTM(Koshorek, Wiki-727K)으로 분할하고, 임계값 τ = μ + kσ의 clique로 인접 세그먼트를 묶는 2단계 구조다. RAG에 쓴다. 학습이 필요하고 2단계로 고정이며, k는 크기별로 손으로 정한다.

### (d) 커널 변화점 × 문서
- **Embed-KCPD** (Jia & Diaz-Rodriguez, arXiv 2601.18788, 2026-01): 문장 임베딩에 벌점 KCPD(PELT)를 적용한다. 벌점 β = C√(T log T)이고, C는 elbow로 전역 하나를 정한다(RBF 0.06, cosine 0.088). **단일 단계**이며 RAG 실험은 없다.
- 같은 저자의 arXiv 2510.03437(2025-10): m-의존 하 KCPD의 일관성 이론 + 텍스트 실험. 단일 단계다.
- **계층형 KCP로 문서를 분할한 사례는 찾지 못했다.**

### (e) TAD 탐지 알고리즘을 텍스트에 옮긴 사례
- **찾지 못했다.** 검색 결과는 모두 Hi-C 분야였다.

### (f) bge-m3 sparse(어휘 가중치)로 분할
- **찾지 못했다.** bge-m3로 분할하는 사례는 모두 dense 유사도였다.

### 참고: LLM 없는 계층 + 부모로 올라가기 (RAG)
- **LlamaIndex HierarchicalNodeParser + AutoMergingRetriever** (코드 확인):
  - 고정 크기 [2048, 512, 128]로 트리를 만든다.
  - 검색된 자식 비율이 0.5를 넘으면 부모로 교체한다(`simple_ratio_thresh=0.5`).
  - 잎→부모 올라가기의 공학적 선례지만, 트리가 **의미 기반이 아니고 고정 크기**다.
- **HiChunk** (arXiv 2509.11552): 미세조정한 LLM으로 계층 청크를 만들고 Auto-Merge로 검색한다. LLM을 쓴다. 게재처 **[미확인]**.
- **TreeRAG** (Findings ACL 2025, 원문 확인): Tree-Chunking에 "employs a LLM"이라고 되어 있다. LLM을 쓴다.
- **SproutRAG** (arXiv 2606.18381): 추론할 때는 LLM이 없지만 **학습 단계가 필요**하다(검색 요약 기준).
- **RAPTOR**: LLM 요약을 쓰고 GMM으로 비연속 클러스터를 만든다.

### 종합 판단
아래 조합을 모두 갖춘 선행연구는 이번 검색 범위(웹 검색, arXiv/ACL 중심, Google Scholar 직접 검색은 못 함)에서 **찾지 못했다.**
- LLM·학습 없음
- 연속 구간 여러 단계 트리
- 단계 수·자식 수를 데이터로 결정
- RAG에서 잎→부모 토큰 예산 올라가기

가장 가까운 선행연구는 다음과 같다.
1. **ICMR 2018 OSG의 "계층 합의 분할 트리"**: 영상 분야라 도메인은 다르지만 구조가 가장 비슷하다. 원문 세부 내용은 미확인이며 **반드시 확보해야** 한다.
2. **ClusterSemanticChunker**: 단일 단계 OSG형 DP를 RAG에 쓴 사례다.
3. **TreeSeg**: 임베딩 기반 탐욕 이진 트리다.
4. **Eisenstein 2009**: 공동 DP이지만 L과 d를 미리 준다.
5. **AutoMergingRetriever**: 고정 크기 트리에서 부모로 올라간다.

새로움을 주장할 때는 "구성 요소 각각은 새롭지 않다. 결합(연속성 제약 계층 + 데이터 주도 단계·자식 수 + 예산 올라가기)과 텍스트 RAG로 옮긴 것이 기여다"라고 쓰는 편이 정직하다.
