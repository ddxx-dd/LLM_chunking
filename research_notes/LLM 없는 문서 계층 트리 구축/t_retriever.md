# T-Retriever (arXiv 2601.04945) 정독 노트

- 확인 범위: arXiv v1 PDF 전문(9쪽, 본문+참고문헌)과 공식 GitHub(T-Retriever/T-Retriever)의 `src/general/hierarchical_partition.py`, `src/general/utils.py`를 직접 읽음 (2026-11-19).
- 사본: `/tmp/tretriever_dl/tr.pdf`, `tr.txt`, `gh/`
- 본문에서 "Proof in Appendix"라고 하지만 arXiv v1에는 부록이 없음 → 명제 1·2의 증명은 [미확인].

## 1. 서지
- 제목: "T-Retriever: Tree-based Hierarchical Retrieval Augmented Generation for Textual Graphs"
- 저자: Chunyu Wei*, Huaiyu Qin*, Siyuan He, Yunhai Wang, Yueguo Chen† (Renmin University of China)
- arXiv:2601.04945v1 [cs.AI], 2026-01-08
- 학회: PDF에 "Copyright © 2026, Association for the Advancement of Artificial Intelligence" 표기가 있음 → AAAI-26 형식. 채택 여부는 arXiv 메타데이터(comment/journal_ref)에 없어 [미확인]
- 코드: https://github.com/T-Retriever/T-Retriever

## 2. 입력 데이터
- **문서가 아니라 텍스트 속성 그래프(textual attributed graph)**: G=(V,E,{x_v},{x_e}). 노드와 간선 모두에 텍스트가 붙어 있음.
- 간선은 **데이터셋에 원래 있는 간선**임: SceneGraphs(장면 그래프 관계), WebQSP(Freebase KG 부분그래프, RoG-webqsp), BookGraphs(Amazon 책 함께 본/산 관계, 그림 4 "connected when browsed or purchased together").
- **의미 유사도 간선은 만들지 않음.** 의미 정보는 간선이 아니라 엔트로피 항(KDE)으로만 들어감. 코드에서도 인접행렬은 edges csv의 0/1 값만 씀(가중치 없음).
- 순서·연속성 개념이 없음(그래프 노드에 순서가 없음).

## 3. S²-Entropy 정의 (본문 식)
- 구조 엔트로피(Li & Pan 2016), 식 (1):
  H^T(G;α) = −(g_α / Vol(G)) · log2( Vol(V_α) / Vol(V_{α−}) ),  H^T(G)=Σ_{α≠ρ} H^T(G;α)
  g_α = α 안과 밖을 잇는 간선 수(식 2)
- 의미 밀도 엔트로피, 식 (3)(4): 가우스 KDE
  p(z) = (1/n_α) Σ_{v∈V_α} K_h(z − z_v),  K_h(u) = (2πh²)^{−d/2} exp(−‖u‖²/(2h²))
  H_sem(V_α) = −(1/n_α) Σ_{v∈V_α} log p(z_v)   ("lower values indicate higher semantic coherence")
- 결합, 식 (5): **H_S²(G;α) = H^T(G;α) + λ·H_sem(V_α)**, λ≥0. 전체: Σ_{α≠ρ} H_S²(G;α)
- λ: "performance is most robust when λ is in the [1.0, 1.5] range" (WebQSP 최고 λ=1.0). h: 데이터셋별 교차검증 격자 탐색.
- **코드는 본문과 다름**: `delta = alpha*structure_delta + (1-alpha)*semantic_delta` (볼록 결합, 기본 alpha=0.5, bandwidth=0.5), 의미 항은 크기 비율 가중 KDE 엔트로피(scipy gaussian_kde), 구조 증가량이 동적 임계값(0.01·(1+log|P|))을 넘으면 병합 금지(inf).

## 4. 트리 구축
- 목표, 식 (6): T* = argmin_{height(T)≤L} H^T_S²(G) — **높이 L은 고정 상한(사용자 지정)**, 층별 압축 비율은 없음("guided solely by the desired tree height L").
- 본문 서술: Shannon-Fano에서 영감 받은 **위에서 아래로 재귀 이분할**.
  - Partition(정의 1, 식 7): min_{V_α1,V_α2} H_S²(α1)+H_S²(α2), V_α1⊔V_α2=V_α (이진 분할). **이분할 문제를 어떻게 푸는지(탐색·근사 방법)는 본문에 없음** [미확인].
  - 높이 초과 시 Prune(정의 2): 엔트로피 증가가 가장 작은 내부 노드를 제거해 자식을 부모에 붙임(식 9) → 결과는 다분기(multi-way) 트리.
  - Regulate(정의 3): 높이 차 >1이면 중간 노드 삽입(엔트로피 불변, 명제 1).
- **공개 코드는 아래에서 위로 탐욕 병합**: SEP/HCSE 계열 `merge`(인접 쌍 중 엔트로피 감소 최대 쌍을 힙으로 병합) + `compressNode`(높이 k 초과 시 압축) + `leaf_up`/`root_down`(높이 늘리기). 병합 후보는 **그래프 간선으로 이어진 쌍만**(`adj_table`). 기본 TREE_DEPTH=5. 즉 본문의 "top-down partition"과 코드가 불일치.
- 코드 관찰: `hierarchical_partition.py`는 `PartitionTree(..., beta=beta)`로 부르지만 생성자 인자는 `alpha`, `bandwidth`라 그대로 실행하면 TypeError가 날 것으로 보임(실행은 안 해 봄).
- 연속성/순서 제약: 없음. 정확해(DP) 아님: 본문도 "Since this optimization is generally intractable, we develop an efficient approximation algorithm".

## 5. LLM 사용
- 색인 시: **사용함**. 잎이 아닌 트리 노드마다 LLM 요약(식 10): S_α = LLM(X_v(α), X_e(α)). 요약을 임베딩해 ANN 색인 I={(α,z_α,l_α)}.
- 질의 시: 모든 트리 노드를 층 구분 없이 평평하게 top-k(식 12, "treats all encoding tree nodes uniformly regardless of their hierarchical position"), k=6이 대체로 최적. 고른 노드의 부분그래프 합집합 G_q → GNN 인코더+MLP 투영(G-Retriever 방식, 식 14–15) + 텍스트화 → LLM 생성(식 16). 위→아래나 아래→위 탐색, 토큰 예산 없음.
- 모델: Sentence-BERT 임베딩, Llama-2-7b-chat 생성. 결론에 "without requiring any parameter updates"라고 하지만 GNN/MLP(φ,θ) 학습 여부는 본문에 불분명 [미확인].

## 6. 실험
- 데이터: SceneGraphs(평균 19노드), WebQSP(1,371), BookGraphs(76,875). 지표: 정확도(Acc).
- 비교: Zero-shot, Zero-CoT, CoT-BAG, KAPING, G-Retriever(PT/LoRA), GRAG(PT/LoRA), RAPTOR(노드 속성에 텍스트 군집 적용으로 변형), ArchRAG(그래프에 커뮤니티 탐지로 변형). **GraphRAG(Edge et al.)·HiChunk와는 직접 비교 없음.**
- 결과(표 1): T-Retriever 0.8507 / 0.7715 / 0.7579, 최강 기준선 대비 ↑2.36% / ↑2.42% / ↑6.63%(ArchRAG 0.8212/0.7533/0.7108).
- 어블레이션(표 2, WebQSP): Semantic-Only Acc 0.6319, Structural-Only 0.7154, S² 0.7715.
- 비용(표 3·4, A100 1장): 컨텍스트 토큰 G-Retriever 대비 −62.56~−84.16%. 색인 시간 WebQSP ~14.8분, BookGraphs ~7.3시간(S² 분할 4.2시간, 요약+색인 3.1시간).

## 7. 한계·향후 과제
- **본문에 한계(Limitations)나 향후 과제 절이 없음.** 결론은 "experiments across diverse benchmarks confirm that T-Retriever sets a new state-of-the-art."로 끝남. 간접 언급: "for larger graphs, excessive retrieval may introduce noise and increase LLM processing complexity"; "For smaller graphs like SceneGraphs, the limited tree depth causes T-Retriever to more closely approximate other hierarchical methods".

## 8. 우리 계획과 비교
우리: 문단 순서열 문서, 한 그래프에 (i) 임베딩 kNN 간선 (ii) 제목 경계에서 약해지는 인접 간선 (iii) 공유 제목 깊이로 강해지는 같은 절 간선, 순서 제약(연속 구간) 구조 엔트로피 분할을 DP로 정확히 풀고 재귀로 모든 층 생성, LLM 없음, 질의 시 잎 검색 후 토큰 예산 안에서 부모로 올라가기, HiCBench/Qasper에서 HiChunk와 비교.

겹치는 점
- 구조 엔트로피(Li & Pan) 최소화로 계층 트리(encoding tree)를 만들어 RAG 색인으로 씀.
- 구조 신호와 의미(임베딩) 신호를 한 목적에 결합.
- 층별 압축 비율 대신 목적함수가 분할을 정함.
- 위에서 아래 재귀 분할이라는 서술(본문 기준).

다른 점
- 입력: 원래 간선이 있는 텍스트 그래프(KG·장면·공동구매) vs 순서 있는 문서 문단.
- 의미 결합 방식: 별도 KDE 엔트로피 항(+λ) vs 의미를 **간선 가중치(kNN)로 그래프 안에** 넣고 구조 엔트로피 하나만 씀.
- 문서 구조(제목 경계·제목 깊이)를 간선에 반영하는 설계 없음.
- 순서/연속 제약 없음, 근사(이분할 방법 미기술, 코드는 탐욕 병합) vs 연속 구간 DP 정확해.
- 높이 L 고정 상한+가지치기 vs 재귀로 층 생성 [우리 쪽 종료 기준은 우리 설계에 따름].
- 색인 시 LLM 요약 필수, 질의 시 GNN+LLM vs LLM 없음.
- 검색: 전체 트리 노드 평평한 top-k vs 잎 검색 후 예산 안에서 부모로 올라가기.
- 평가: 그래프 QA 정확도 vs 문서 청킹 벤치마크(HiCBench/Qasper) 대 HiChunk.

신규성 판단
- "구조 엔트로피로 RAG용 계층 트리를 만들고 의미를 결합한다"는 아이디어 자체는 T-Retriever(및 SEP, ArchRAG 등)에 이미 있음 → 이 수준의 주장은 **유지되지 않음**. 관련 연구로 반드시 인용하고 차이를 밝혀야 함.
- **유지되는 부분**: (a) 문서 문단 순서열에 대한 연속 구간 제약 구조 엔트로피 분할의 DP 정확해, (b) 제목 경계·깊이를 간선 가중치로 넣은 단일 그래프 구성, (c) LLM 없는 문서 트리, (d) 잎→부모 예산 올라가기 검색, (e) 문서 청킹 벤치마크에서 HiChunk와 비교. T-Retriever 전문에서 이 중 어느 것도 확인되지 않음.
- 서술 권고: "구조 엔트로피 기반 트리 RAG 최초"가 아니라 "문서(순서 있는 문단)용, 순서 제약·정확해·LLM 없는 구조 엔트로피 계층 분할"로 범위를 좁혀 주장.
