# INEX 시대 XML 요소 점수 매기기: 부모-자식 점수 전파와 요소 크기(길이) 사전확률

> 범위: INEX 2002–2009 무렵 XML 요소 검색(element retrieval)에서 문서 트리의 요소에 점수를 주는 방법. 특히 부모·자식 사이 근거 전파와 길이 사전확률을 본다. 목적은 우리 RAG(잎 ~80토큰, 의미 병합 트리, bge-m3 코사인, 학습·LLM 없음)가 "잎을 낼지 조상 노드를 낼지"를 정하는 데 쓸 근거를 찾는 것이다.
> 원문을 직접 읽은 것(PDF 본문 추출): Kamps·de Rijke·Sigurbjörnsson 2005(IR 저널), Sigurbjörnsson 박사논문 2006, Ogilvie 박사논문 2010, INEX 2006 사전 논문집(Geva GPX, Mass, Larson, TReX), Norozi & Arvola DIR 2013, Robertson·Lu·MacFarlane 2006.
> 원문을 읽지 못하고 검색 요약이나 2차 인용으로만 본 것은 [미확인] 또는 "(2차 인용)"으로 표시했다.
> 이전 노트 `LLM 없는 문서 계층 트리 구축/tree_rag_trends.md`에는 INEX 내용이 없어 겹치지 않는다.

## 질문 1. 요소 사이에 근거를 전파하는 INEX 시대 점수 모델: 정확한 식, 무엇이 가장 좋았고 얼마나 좋았나

### 핵심 정리
INEX에서 효과가 있었던 방법은 거의 모두 **"요소 자체 점수 + 둘러싼 큰 단위(문서·조상) 점수의 선형 혼합"**이다. 학습으로 정한 가중치를 보면 요소 자신의 몫이 오히려 작다(λe 0.05–0.24, 나머지는 문서 모델과 컬렉션 모델). 아래에서 위로 올리는 전파(GPX)는 "관련된 자식이 하나면 부모를 깎고, 여럿이면 부모를 올린다"는 감쇠 규칙이 핵심이다. 혼합에 들어가는 문맥 중에서는 **바로 위 부모보다 문서 전체(root)가 더 좋았다**(Arvola 2005, Ogilvie & Callan의 λp).

### 근거
**(a) Sigurbjörnsson·Kamps·de Rijke: 요소 + 문서(article) + 컬렉션 혼합 모델 (암스테르담대)**
- 식 (6.1): `P(ti|e) = λe·Pmle(ti|e) + λd·Pmle(ti|d) + (1−λe−λd)·Pmle(ti)`. d는 e를 담은 문서이고 여기에 길이 사전확률을 곱한다. 순위 매기기용으로 바꾼 식 (6.2)는 `Σ log(1 + λd·tf(ti,d)·Σdf / ((1−λe−λd)·df(ti)·|d|) + λe·tf(ti,e)·Σdf / ((1−λe−λd)·df(ti)·|e|))`이다. — [Sigurbjörnsson PhD 2006, 6장](https://irlab.science.uva.nl/wp-content/papercite-data/pdf/sigurbjornsson-phd-thesis-2006.pdf)
- 최적 설정(Table 6.1)과 성능. 비교 대상은 "요소+컬렉션 모델 중 길이 사전확률까지 최적화한 것"이다.
  - 전체 요소 색인: strict는 λe=.05, λd=.10, β=1.0에서 MAP .1125, 개선 **+13%***. gen은 λe=.05, λd=.40, β=0.5에서 MAP .1112, 개선 **+15%*****.
  - 길이 컷오프 20 색인: strict는 λe=.05, λd=.05, β=1.0에서 .1177, **+16%*****. gen은 λe=.05, λd=.20, β=0.5에서 .1196, **+15%*****.
  - 출처: [Sigurbjörnsson 2006, Table 6.1](https://irlab.science.uva.nl/wp-content/papercite-data/pdf/sigurbjornsson-phd-thesis-2006.pdf)
- 혼합 모델을 쓰면 **최적 길이 사전확률 β가 낮아진다**(0.5–1.0). 반대로 결과에는 문서 전체(article)와 본문(body)이 더 많이 쌓인다. 절·문단만 내도록 제한한 색인(sp)에서도 혼합 모델은 유의하게 좋아졌다. — [같은 논문 6.2–6.4절](https://irlab.science.uva.nl/wp-content/papercite-data/pdf/sigurbjornsson-phd-thesis-2006.pdf)

**(b) Ogilvie & Callan 계층 언어모델 (CMU, INEX 2004–2005)**
- 3단계 평활(Ogilvie 박사논문의 식 3.26):
  1. 기본 모델: `θe = (1−λC)·MLE(e) + λC·θC`
  2. 위로 올리기: `θ'e = λc(e)·θe + Σ_{c∈children(e)} λ'c(c)·θ'c`
  3. 아래로 내리기: 부모가 없으면 `θ''e = θ'e`, 있으면 `θ''e = (1−λp)·θ'e + λp·θ''_{p(e)}`
  - 실제 실험에서는 λc를 길이 비례로 두어, θ'e가 "자손 포함 전체 텍스트로 만든 모델"과 같아지게 했다.
  - 출처: [Ogilvie PhD 2010, 3장 p.40](https://www.lti.cs.cmu.edu/people/alumni/alumni-thesis/ogilvie-paul-thesis.pdf)
- 결과: "λp > 0(부모 문맥 섞기)이 순위 효과를 유의하게 높이지 못했다." 깊은 요소일수록 문서 모델의 가중치가 급격히 줄어드는 약점이 있었다고 저자 스스로 쓴다. — [Ogilvie PhD 2010, p.40](https://www.lti.cs.cmu.edu/people/alumni/alumni-thesis/ogilvie-paul-thesis.pdf)
- 그래서 박사논문의 최종 모델은 단순한 형태로 바뀌었다(식 4.5–4.7).
  - `θe = λe·MLE(e) + λd·MLE(doc(e)) + λC·MLE(C)`
  - 길이 사전확률은 `P(R=1|e) = c·|e|^β`
  - 출처: [Ogilvie PhD 2010, 4.2절](https://www.lti.cs.cmu.edu/people/alumni/alumni-thesis/ogilvie-paul-thesis.pdf)
- 격자 탐색으로 찾은 최적값(Table 4.5)
  - 질의 집합: i2004k, i2005k, i2003s, i2004s
  - Element: 0.12 / 0.24 / 0.48 / 0.48
  - Document: 0.24 / 0.40 / 0.40 / 0.32
  - Collection: 0.64 / 0.36 / 0.12 / 0.20
  - **길이 β: 0.96 / 1.20 / 0.96 / 0.84**
  - 이 모델은 i2004k에서 모든 공식 제출보다 MAP가 높았다(세 개를 뺀 나머지보다 유의). i2005k에서도 모든 공식 제출보다 높았다.
  - 출처: [Ogilvie PhD 2010, Table 4.5, 4.2.3절](https://www.lti.cs.cmu.edu/people/alumni/alumni-thesis/ogilvie-paul-thesis.pdf)
- 같은 글은 IBM Haifa의 강한 제출 하나도 소개한다. 요소의 tf-idf 코사인과 문서의 코사인을 선형 보간했고 MAP는 0.212였다. 이 방식의 평가는 "우리와 비슷한 특징 집합"이었다. — [Ogilvie PhD 2010, p.67](https://www.lti.cs.cmu.edu/people/alumni/alumni-thesis/ogilvie-paul-thesis.pdf)

**(c) Mass & Mandelbrod 구성요소 순위(component ranking) + 문서 피벗(document pivot) (IBM Haifa)**
- 절차:
  1. 요소 유형별로 따로 색인을 만든다(article, abs, bdy, sec, ss1, ss2, p+ip1).
  2. 각 색인의 점수를 score(Q,Q)로 [0,1]로 정규화한다.
  3. **각 점수를 그 요소를 담은 문서(article)의 점수로 다시 조정한다(document pivot scaling).**
  4. 모든 결과를 합친다.
  - 출처: [Mass, "A scalable XML component ranking algorithm", INEX 2006 사전 논문집 p.110–](https://www.math.unipd.it/~sperduti/INEX2006pre-proceedings.pdf)
- Larson(Berkeley)이 이 피벗을 옮겨 쓴 식: `P(R|Q,Cnew) = X·P(R|Q,Ccomp) + (1−X)·P(R|Q,Cart)`. 그는 "INEX04에서는 피벗 0.54가 가장 효과적이었다"고 썼고, 2006년에는 0.5를 썼다. — [Larson, INEX 2006 사전 논문집 p.201](https://www.math.unipd.it/~sperduti/INEX2006pre-proceedings.pdf)
- Mass & Mandelbrod 2004 원문(LNCS 3493)에 나온 DocPivot 최적값과 성능 수치는 [미확인]이다. 원문을 열지 못했다.

**(d) GPX (Geva, QUT): 아래에서 위로 올리는 점수 전파와 감쇠**
- 잎 점수(식 1): `L = K^(n−1) · Σ_{i=1..n} ti/fi`
  - n은 잎에 들어 있는 서로 다른 질의어 수, ti는 잎 안 빈도, fi는 컬렉션 빈도, K=5.
  - "K가 3–25 사이면 결과 차이가 거의 없다."
- 가지(부모) 점수(식 2): `R = D(n) · Σ_{i=1..n} Li`
  - n은 관련 자식 수. 관련 자식이 1개면 D=N1, 아니면 D=N2이고, 0 ≤ N1 < N2 < 1이다.
  - 원문: "관련 문단이 하나뿐인 절은 그 문단보다 덜 관련되게 판정되지만, 관련 문단이 여럿인 절은 어느 문단보다도 높게 매겨질 수 있다."
- 집중(Focused) 과제용 선택 규칙: "어떤 자손이나 조상보다도 점수가 높은 요소만 남긴다." Best in Context 과제는 문서마다 최고 점수 요소 하나를 남겼다.
- 위 세 항목의 출처: [Geva, "GPX at INEX 2006", INEX 2006 사전 논문집 p.67–69](https://www.math.unipd.it/~sperduti/INEX2006pre-proceedings.pdf)
- 2008년 논문 내용(검색 요약으로만 확인, 원문 미확인): 예전 GPX는 감쇠 계수를 "보통 약 0.7"로 두었다. 이후 전파를 없애고 노드마다 점수를 직접 계산하도록 단순화했더니 "약간 개선"되었다고 한다. — [Geva, LNCS 2008, 10.1007/978-3-540-85902-4_34](https://link.springer.com/chapter/10.1007/978-3-540-73888-6_14) [미확인: 검색 요약만]

**(e) 맥락화(contextualization) (Arvola·Junkkari·Kekäläinen, 탐페레대)**
- 일반식: `CR(x,f,Cx,g) = (1−f)·BS(x) + f · Σ_{y∈Cx} BS(y)·g(y) / Σ_{y∈Cx} g(y)`
  - BS는 기본 점수, f는 맥락 힘(contextualization force), Cx는 질의어를 포함한 맥락 요소들, g는 맥락 요소 각각의 영향 가중치다.
  - 2013년 글에 따르면 Wikipedia 2009에서 최적 f는 {.25, …, 2.50} 범위였고 68겹 교차검증으로 정했다.
  - 출처: [Norozi & Arvola, DIR 2013](https://ceur-ws.org/Vol-986/paper_22.pdf)
- CIKM 2005 원래 실험은 parent / root / tower(부모부터 뿌리까지 모든 조상) 맥락화를 비교했다. 결과: "모든 맥락화가 기준선보다 유의하게 좋았고, root 맥락이 전체적으로 가장 좋았다." 출처는 Sigurbjörnsson 2006이 Arvola et al. 2005를 요약한 부분이다(2차 인용, CIKM 원문 수치는 [미확인]). — [Sigurbjörnsson 2006, p.105](https://irlab.science.uva.nl/wp-content/papercite-data/pdf/sigurbjornsson-phd-thesis-2006.pdf)
- IP&M 2011 "Contextualization models for XML retrieval"의 결론은 검색 요약으로만 보았다: "수직(조상) 맥락화가 수평(형제) 맥락화보다 효과적이고, 이득은 컬렉션에 따라 다르다." — [검색 요약](https://www.bohrium.com/paper-details/contextualization-models-for-xml-retrieval/811650543184248832-2438) [미확인]
- 최악의 경우 분석: 맥락을 다른 비관련 문서에서 무작위로 가져와도 기준선보다 나빠지지 않았다(유의차 없음, 약간 위). — [Norozi & Arvola 2013](https://ceur-ws.org/Vol-986/paper_22.pdf)

**(f) 상속(inheritance): 조상 제목을 필드로 넣기 (Robertson·Lu·MacFarlane 2006)**
- 절과 문단은 "자기 제목"과 "문서 제목 + 모든 조상 절 제목"을 별도 필드로 상속받고 BM25F로 점수를 매긴다.
- 격자 탐색 결과 자기 제목 가중치는 매우 높고, 부모 제목 가중치는 그보다 훨씬 낮지만 본문(1)보다는 높았다. strict 측정에서는 부모 제목 필드가 유의한 기여를 했다.
- 저자 스스로 "시험 집합에서 튜닝해 시사적일 뿐"이라고 밝혔다.
- 출처: [Robertson et al. 2006, Table 1, 4.4–4.5절](https://www.staff.city.ac.uk/~sbrp622/papers/RobertsonLuMacfarlane.pdf)

**(g) TopX / TReX**
- 요소 단위 BM25를 쓴다(k1=10.5, b=0.75, 요소 길이 정규화). 조상 전파 모델은 아니다. — [TReX, INEX 2006 사전 논문집 p.20–21](https://www.math.unipd.it/~sperduti/INEX2006pre-proceedings.pdf)

### 추론 (우리 시스템에 대한 함의)
- 우리 path score(0.4·잎 + 0.3·부모 + 0.3·조부모)는 Sigurbjörnsson·Ogilvie 혼합과 같은 계열이다. 다만 INEX가 학습으로 얻은 가중치는 요소 몫이 0.05–0.48로 더 작고, 문맥 단위로는 **바로 위 부모보다 문서(뿌리) 쪽**이 효과적이었다(Arvola root 최선, Ogilvie λp 효과 없음). 이것은 "잎을 고르는 순위" 쪽 이야기다. 우리는 이미 첫 근거 잎이 1–2위라서 이 부분의 개선 여지는 작다.
- 우리 문제는 "얼마나 크게 낼지"이고, 여기에 가장 직접 대응하는 것은 **GPX의 합 + 감쇠 규칙**이다. 지금 우리 올라가기 조건은 "부모 안 잎 유사도의 토큰 가중 **평균** ≥ 고른 잎 유사도 − 0.05"다. 근거의 약 80%가 질의와 비슷하지 않은 표·목록이므로, 평균은 그런 형제 때문에 쉽게 묽어져 올라가기가 거의 일어나지 않는다(근거 노드 도달 ~5%). 이 진단과 맞는다.
- GPX 방식(부모 = D(k)·Σ 관련 자식 점수, 관련 자식이 2개 이상이면 더 큰 D)은 **비슷하지 않은 형제가 벌점을 주지 않는다**. "질의와 비슷한 잎이 둘 이상 들어 있는 가장 작은 노드"로 올라가는 성질이 있다.
- 다만 GPX도 "비슷한 잎이 하나뿐인 절"은 올리지 않는다. 질의와 비슷한 문장이 하나이고 나머지가 표인 우리 사례에는 GPX만으로 부족할 수 있다.
- GPX의 집중 선택 규칙(어떤 조상·자손보다도 점수가 높은 요소만 남김)은 예산 안에서 겹치지 않는 단위를 고르는 단순한 규칙으로 바로 옮길 수 있다.

### 빈틈
- Mass & Mandelbrod 2004의 DocPivot 최적값과 개선 폭, Arvola CIKM 2005의 정확한 수치, Ogilvie & Callan 2004의 자식/부모 평활 실험 수치는 원문 PDF를 확보하지 못해 미확인이다.
- Geva의 "감쇠 0.7"과 "전파 제거 후 약간 개선"은 검색 요약으로만 확인했다.
- INEX 2006 GPX 글에도 N1·N2의 구체적 값은 적혀 있지 않다.

## 질문 2. 길이·크기 사전확률: Kamps 등의 결과, 효과가 있던 사전확률, 관련 요소의 크기 분포, "작은 요소는 드물게 관련된다"는 근거

### 핵심 정리
INEX IEEE 컬렉션에서 요소는 압도적으로 작다(중앙값 2단어). 그런데 관련 요소의 중앙값은 220–226단어이고, 길수록 관련 사전확률이 높다. 길이에 비례하는 보통 사전확률(β=1)로는 부족했다. **β=2–3("극단적 길이 사전확률")이 기준선 대비 MAP +60~+105%**를 냈다. 다만 문맥 혼합을 함께 쓰면 필요한 β는 0.5–1.2로 내려간다. 짧은 요소를 색인에서 빼는 컷오프(20–50단어)는 효과가 더 작고(+10~35%), 길이 사전확률을 대체하지 못한다.

### 근거
- **모델**: `P(e) = (Σt tf(t,e))^β / Σ_e'(...)^β`. 점수는 `s(e,q) = β·log(Σt tf(t,e)) + Σi log(1 + λ·tf(ti,e)·Σdf / ((1−λ)·df(ti)·Σt tf(t,e)))`. β=0은 사전확률 없음, β=1은 보통, β=2는 제곱, β=3은 세제곱이다. — [Kamps, de Rijke, Sigurbjörnsson, "The Importance of Length Normalization for XML Retrieval", Information Retrieval 8:631–654, 2005, 식 (3)(4)](https://staff.fnwi.uva.nl/m.derijke/wp-content/papercite-data/pdf/kamps-importance-2005.pdf)
- **분포**: "평균 XML 요소 길이 29, 중앙값은 2뿐"이다. 관련 요소(strict)는 "평균 1,469(1,100), 중앙값 220(226)"이다(2002, 괄호는 2003). 원문: "가장 짧은 요소(대략 10단어 미만)를 빼면 관련 요소는 길이 구간 전반에 고르게 분포한다." 구간별 관련 확률은 긴 요소 쪽으로 크게 치우친다(Figure 1c). TREC 문서도 길수록 관련 확률이 높은 같은 모양이다. 차이는 XML 요소 분포 자체가 극단적으로 작은 쪽에 몰려 있다는 점이다. — [Kamps et al. 2005, 3.2절, Fig. 1–2](https://staff.fnwi.uva.nl/m.derijke/wp-content/papercite-data/pdf/kamps-importance-2005.pdf)
- **태그별 관련 사전확률**(Table 3, 2002): article 0.0255, bdy 0.0074, sec 0.0042, ss1 0.0019, p 0.0005. 원문: "가장 긴 article이 가장 높고, 그다음 bdy, 그다음 sec." — [Kamps et al. 2005, Table 3](https://staff.fnwi.uva.nl/m.derijke/wp-content/papercite-data/pdf/kamps-importance-2005.pdf)
- **효과**: 기준선은 λ=0.2, β=1이다.
  - 평활만 최적화하면 2002에서 +46%***(λ=0.9), 2003에서 +10%(λ=0.6). 평활 계수가 간접적인 길이 편향으로 작용한 것이다.
  - **극단적 길이 사전확률**: β=3이면 2002 +105%***, 2003 +60%*. β=2이면 2002 +67%***, 2003 +75%***.
  - β>3이면 성능이 떨어진다.
  - 극단적 사전확률을 쓰면 최적 λ가 다시 평범한 값으로 돌아온다.
  - 출처: [Kamps et al. 2005, Table 5–6, 4.4절](https://staff.fnwi.uva.nl/m.derijke/wp-content/papercite-data/pdf/kamps-importance-2005.pdf)
- **컷오프**:
  - 색인 최소 길이 N을 두면 2002 +35%**, 2003 +10%이다. N=20–50 사이에서는 차이가 거의 없고, 50을 넘으면 관련 요소가 빠져 떨어진다.
  - 원문: "컷오프는 아주 짧은 요소를 없애 주지만, 남은 긴 요소들 사이를 가르려면 여전히 명시적 길이 편향이 필요하다."
  - 극단적 사전확률과 컷오프 40을 함께 쓰면 "약간 더" 좋아진다.
  - 출처: [Kamps et al. 2005, Table 7–8, 결론](https://staff.fnwi.uva.nl/m.derijke/wp-content/papercite-data/pdf/kamps-importance-2005.pdf)
- **부작용**: 극단적 사전확률을 쓰면 결과의 37.8%가 article, 25.8%가 bdy였다(2002, β=3). 결과가 문서 전체로 쏠린다. — [Kamps et al. 2005, Table 10](https://staff.fnwi.uva.nl/m.derijke/wp-content/papercite-data/pdf/kamps-importance-2005.pdf)
- **판정 경향의 해마다 변화**: 2002년에는 21개 주제 중 19개에 "매우 포괄적이고 매우 특정한" article이 있었지만, 2005년에는 27개 중 1개뿐이었다. 문단·절의 비중이 커졌다. 2002–2005 strict 판정에서 paragraph는 27.0%, sec는 15.0%, article은 9.3%(micro)를 차지했다. 따라서 최적 길이 편향은 판정 기준에 따라 바뀐다. — [Sigurbjörnsson 2006, Table 5.3, 5.1절](https://irlab.science.uva.nl/wp-content/papercite-data/pdf/sigurbjornsson-phd-thesis-2006.pdf)
- **혼합 모델과 같이 쓸 때 필요한 β**: Ogilvie 0.84–1.20, Sigurbjörnsson 0.5–1.0. — [Ogilvie 2010, Table 4.5](https://www.lti.cs.cmu.edu/people/alumni/alumni-thesis/ogilvie-paul-thesis.pdf); [Sigurbjörnsson 2006, Table 6.1](https://irlab.science.uva.nl/wp-content/papercite-data/pdf/sigurbjornsson-phd-thesis-2006.pdf)
- Kamps & Koolen 2011 "Focus and element length for book and Wikipedia retrieval"는 검색 요약으로만 보았다: "읽는 텍스트 양을 제한해도 요소 길이 사전확률이 문서 안 정밀도를 높인다." — [dare.uva.nl](https://dare.uva.nl/id/53b31d4d-a1a9-40f7-aa0b-a9409441b8b7) [미확인]

### 추론
- 우리 진단(근거를 모두 담는 최소 노드가 정답 절의 약 2.5배, 올라가기가 근거 노드에 닿는 비율 ~5%)은 INEX가 처음 겪은 "단위가 너무 작게 나오는" 문제와 같은 방향이다. INEX의 답은 **명시적 길이 편향**이었다. 단순하고 원칙 있는 형태는 `log 점수 + β·log(길이)`이고, 문맥 혼합과 함께 쓰면 β≈1이었다.
- 다만 코사인은 확률이 아니어서 `β·log(len)`을 그대로 더하면 척도가 맞지 않는다. 예를 들어 cos를 순위 확률처럼 바꾸거나(softmax 온도), 부모 비교 시 문턱을 길이에 따라 완화하는 식으로 옮겨야 한다. 이 변환은 INEX 근거가 아니라 우리 설계 문제다.
- 반대로 극단적 사전확률은 결과를 문서 전체로 쏠리게 했다. 토큰 예산(1k–4k)이 있는 우리 상황에서는 상한(예산 또는 정답 절 크기 수준)을 함께 둬야 한다. Kamps et al. 2005의 β>3 하락과 article 쏠림이 이 위험을 보여 준다.

### 빈틈
- Kamps 2005 표의 절대 MAP 값은 PDF 추출에서 숫자 칸이 깨져 개선율만 확보했다.
- 작은 요소(10단어 미만)를 제외한 관련 분포의 정확한 수치표는 그림으로만 제시되어 있다.

## 질문 3. 관련 텍스트가 질의와 어휘·의미상 비슷하지 않지만 일치하는 부분과 같은 절에 있을 때 도움이 되는 방법

### 핵심 정리
INEX 문헌은 이 상황을 명시적으로 "작은 관련 요소에는 질의어가 없을 수 있다"는 문제로 다뤘다. 해결책은 **맥락화**(조상·문서 점수를 요소 점수에 섞기)와 **문서·조상 언어모델 혼합**이다. 즉 비슷하지 않은 요소도 "좋은 맥락 안에 있으면" 끌어올린다. 다만 이 방법들은 "어떤 요소를 순위에 올릴지"를 바꿀 뿐, "질의와 비슷한 부분과 같은 절의 비슷하지 않은 부분을 함께 반환할지"를 직접 정하는 규칙은 아니다. 그 역할에 가장 가까운 것은 GPX의 부모 집계와 길이 사전확률이다.

### 근거
- INEX 2009 Wikipedia에서 관련 문단 중 **질의어를 하나도 포함하지 않는 비율은 0.153**이고, 관련 문서에서는 0.005다. 모든 질의어를 포함하는 비율은 문단 0.127, 문서 0.469다. 질의어 평균 출현은 문단 3.4회, 문서 45.4회다. 저자들: "관련 요소가 질의어를 포함하지 않으면 매칭되지 않으므로, 이런 요소를 찾으려면 맥락화 같은 확장 방법이 필요하다." — [Norozi & Arvola, DIR 2013, 3.2절](https://ceur-ws.org/Vol-986/paper_22.pdf)
- 맥락화의 목적: "좋은 맥락(맥락에 강한 근거) 안의 요소를, 같은 내용이지만 덜 좋은 맥락 안의 요소보다 높게 매기는 것." 그래서 작은 요소도 근거가 적다는 이유만으로 탈락하지 않게 한다. — [Norozi & Arvola 2013, 2.2절](https://ceur-ws.org/Vol-986/paper_22.pdf)
- 문서 혼합 모델의 동기(Sigurbjörnsson): 요소는 작아 통계가 희소하므로 "주변 문서로 국소 평활"을 한다. 결과는 +13~17%였다(질문 1). — [Sigurbjörnsson 2006, 6.1절](https://irlab.science.uva.nl/wp-content/papercite-data/pdf/sigurbjornsson-phd-thesis-2006.pdf)
- Ramírez et al. 2006은 작은 요소(절 제목, 이탤릭)의 점수로 부모·조상 점수를 조정했다. Sigurbjörnsson 2006의 요약에서만 확인했고, 원문 수치는 [미확인]이다. — [Sigurbjörnsson 2006, p.105](https://irlab.science.uva.nl/wp-content/papercite-data/pdf/sigurbjornsson-phd-thesis-2006.pdf)
- 조상 제목 상속(Robertson 2006): 섹션 제목·조상 제목을 각 단위의 필드로 넣으면, 본문에 질의어가 없어도 제목을 통해 매칭된다. — [Robertson et al. 2006](https://www.staff.city.ac.uk/~sbrp622/papers/RobertsonLuMacfarlane.pdf)

### 추론
- 우리 문제는 "질의와 비슷한 잎 1개 + 같은 절의 비슷하지 않은 표·목록(근거의 ~80%)"이다. INEX 기준으로 보면 이것은 "작은 요소에 질의어가 없음(문단 15%)"보다 훨씬 심하다. 그래서 **잎 단위 유사도를 모으는 규칙(평균·합)만으로는 원리적으로 해결이 어렵다.** 해결은 크기 쪽에서 와야 한다. 예를 들어 "비슷한 잎이 속한 절 단위 노드를, 길이 사전확률로 보정한 점수가 잎보다 높으면 통째로 반환"하는 식이다.
- 맥락화 식 `(1−f)·BS(x) + f·mean(BS(맥락))`은 순위용이다. 고른 잎의 **형제(같은 부모의 비슷하지 않은 잎)**에 적용하면, 비슷한 잎을 이웃으로 둔 형제 잎이 그 이웃 덕분에 순위가 올라간다. 학습 없이 바로 쓸 수 있는 "형제 끌어올리기" 규칙이 된다. 다만 예산이 작으면 비슷한 잎이 많은 다른 문서와 경쟁하므로 f 하나는 정해야 한다(INEX 최적 f는 .25–2.5로 넓었다).

### 빈틈
- "같은 절의 비슷하지 않은 부분을 함께 반환하는 비율"을 직접 측정한 INEX 연구는 찾지 못했다.
- Arvola 2011 IP&M의 granularity별 결과(문단 수준에서 맥락화 이득이 더 크다는 2008 CIKM 결과 포함)는 원문 미확보로 [미확인]이다.

## 질문 4. 학습 없이 밀집 임베딩으로 옮길 수 있는 것(단순하고 원칙 있는 것)

### 핵심 정리
옮기기 쉬운 순서는 다음과 같다.
1. **선형 혼합(요소 + 문서/뿌리)**: 이미 path score로 사용 중이다.
2. **GPX식 아래에서 위로 합 + 관련 자식 수에 따른 감쇠(1개면 부모 < 자식, 여럿이면 부모 > 자식)**와 **"조상·자손 어느 쪽보다도 점수가 높은 노드만 선택"** 규칙.
3. **길이 사전확률**: 로그 공간에서 β·log(길이), 문맥 혼합과 함께면 β≈1.
4. **조상 제목 상속**: 잎 임베딩 텍스트에 제목 경로를 붙이기.

이 중 2와 3은 우리 올라가기 조건(평균 기반)의 약점을 직접 겨냥한다. 둘 다 원문 식이 있고, 파라미터가 1–2개라 소규모 개발셋으로 정할 수 있다.

### 근거
- GPX 식 1–2, 집중 선택 규칙 — [Geva, INEX 2006 사전 논문집 p.67–69](https://www.math.unipd.it/~sperduti/INEX2006pre-proceedings.pdf)
- 길이 사전확률 식과 β 범위 — [Kamps et al. 2005](https://staff.fnwi.uva.nl/m.derijke/wp-content/papercite-data/pdf/kamps-importance-2005.pdf); [Ogilvie 2010](https://www.lti.cs.cmu.edu/people/alumni/alumni-thesis/ogilvie-paul-thesis.pdf)
- 점수 수준 선형 결합(요소 코사인 + 문서 코사인)이 언어모델 혼합과 비슷한 효과를 낸 IBM Haifa 사례 — [Ogilvie 2010, p.67](https://www.lti.cs.cmu.edu/people/alumni/alumni-thesis/ogilvie-paul-thesis.pdf); 피벗 0.5–0.54 — [Larson, INEX 2006](https://www.math.unipd.it/~sperduti/INEX2006pre-proceedings.pdf)
- 맥락화 일반식과 "맥락이 엉터리여도 기준선보다 나빠지지 않음" — [Norozi & Arvola 2013](https://ceur-ws.org/Vol-986/paper_22.pdf)
- Ogilvie의 실제 평활은 "자손 텍스트 전체로 만든 모델"과 같아지도록 했다. 즉 노드 점수 = 노드 전체 텍스트 점수다. 우리가 실패한 "노드 임베딩을 질의와 비교"와 같은 모양이다. 다만 INEX에서는 여기에 길이 사전확률을 반드시 곱했다. — [Ogilvie 2010, p.40, 식 4.7](https://www.lti.cs.cmu.edu/people/alumni/alumni-thesis/ogilvie-paul-thesis.pdf)

### 추론
- **GPX → 임베딩 옮기기(제안, 검증 안 됨)**
  - 잎 점수 Li = max(0, cos(q,잎) − τ), τ는 문서 안 상대 문턱.
  - 노드 점수 R(v) = D(k_v)·Σ_{잎∈v} Li. k_v는 τ를 넘는 잎 수이고, k=1이면 N1, k≥2면 N2이다.
  - 그 뒤 "조상·자손보다 높은 노드만" 선택하고 예산까지 채운다.
  - 합은 비슷하지 않은 형제가 벌점을 주지 않는다. 그래서 평균 기반 올라가기보다 표·목록이 섞인 절로 더 잘 올라간다. 대신 매우 큰 노드가 이기기 쉬우므로 예산 상한이 필요하다.
- **"노드 임베딩 직접 비교"가 실패한 이유**: INEX 관점에서는 길이 사전확률 없이 노드 전체 텍스트로 점수를 매긴 것에 해당한다. 단, 임베딩 코사인은 긴 텍스트에서 오히려 희석된다. INEX에서는 긴 단위가 질의어를 더 많이 포함해 유리했지만, 우리 상황은 그 반대다. 그래서 임베딩에서는 길이 사전확률의 부호와 크기가 BM25·언어모델 때와 다를 수 있고, β는 다시 정해야 한다. 이 점은 원문 근거가 없는 우리 추론이다.
- **조상 제목 상속**은 학습이 필요 없다. 다만 우리 트리는 의미 병합 트리라 제목이 없는 노드가 많다. 원본 구조(docling 제목)가 있는 문서에서만 적용할 수 있다.

### 빈틈
- INEX 방법을 밀집 임베딩에 그대로 적용해 평가한 연구는 이번 조사에서 찾지 못했다(검색 범위 제한).
- GPX의 N1·N2 권장값, 맥락화 f의 데이터셋별 최적값은 원문에 수치가 부족하다.
