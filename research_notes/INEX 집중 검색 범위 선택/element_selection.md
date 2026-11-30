# INEX(2005–2010) 겹침 없는 요소 선택 전략과 성능 — 토큰 예산 하 트리 노드 선택(RAG)으로 옮길 아이디어

> 조사 방법 메모: 원문 PDF(INEX 2005·2006·2007·2008·2009·2010 사전 논문집, UvA 저자 사본, CWI 사본, 박사논문)를 받아 본문 텍스트를 직접 뽑아 읽었다. 표 숫자는 추출된 표 머리(열 순서)에 맞춰 옮겼다. Springer(LNCS) 최종판과 ACM(Clarke 2005)은 접근이 막혀 읽지 못했고, 그 내용은 [미확인]으로 표시했다.
> 주요 원문 링크:
> - INEX 사전 논문집: [2005](https://inex.mpi-inf.mpg.de/static/proceedings/INEX2005-preproceedings.pdf) · [2006](https://inex.mpi-inf.mpg.de/static/proceedings/INEX2006-preproceedings.pdf) · [2007](https://inex.mpi-inf.mpg.de/static/proceedings/INEX2007-preproceedings.pdf) · [2008](https://inex.mpi-inf.mpg.de/static/proceedings/INEX2008-preproceedings.pdf) · [2009](https://inex.mpi-inf.mpg.de/static/proceedings/INEX2009-preproceedings.pdf) · [2010](https://inex.mpi-inf.mpg.de/static/proceedings/INEX2010-preproceedings.pdf)
> - INEX 2008 개요(Kamps 외): [kamp_over08.pdf](https://e.humanities.uva.nl/publications/2008/kamp_over08.pdf)
> - INEX 2007 평가 지표(Kamps·Pehcevski·Kazai·Lalmas·Robertson): [kamp_inex07.pdf](https://e.humanities.uva.nl/publications/2007/kamp_inex07.pdf)
> - Kamps & Koolen 2007: [kamp_rela07.pdf](https://e.humanities.uva.nl/publications/2007/kamp_rela07.pdf)
> - Kamps·Koolen·Lalmas SIGIR 2008 포스터: [kamp_loca08.pdf](https://e.humanities.uva.nl/publications/2008/kamp_loca08.pdf)
> - SIGIR 2007 Focused Retrieval 워크숍 보고(Trotman·Geva·Kamps): [trot_repo07.pdf](https://e.humanities.uva.nl/publications/2007/trot_repo07.pdf)
> - Ramírez·Westerveld·de Vries, FQAS 2006: [CWI 사본](https://ir.cwi.nl/pub/14994/14994B.pdf)
> - Sigurbjörnsson 박사논문 2006: [PDF](https://staff.fnwi.uva.nl/m.derijke/wp-content/papercite-data/pdf/sigurbjornsson-phd-thesis-2006.pdf)
> - Kamps, "Presenting Structured Text Retrieval Results"(백과사전 항목): [kamp_pres08.pdf](https://e.humanities.uva.nl/publications/2008/kamp_pres08.pdf)

---

## 1. INEX의 겹침 제거 전략: 정확한 규칙과 측정된 효과

### Takeaway
가장 많이 쓰인 규칙은 "점수순 목록을 위에서부터 훑으며, 앞에서 이미 고른 요소의 조상·자손이면 버린다"(경로마다 최고 점수 하나만 남김)이다. 이 규칙 자체는 독립 점수가 잘 매겨졌다고 가정하므로 약하다. 실제로 성능을 올린 것은 **겹침 제거 전에 점수를 바꾸는 방법**이었다. 예를 들어 노드 점수를 자식·자손 증거의 최댓값/평균으로 바꾸거나(Ramírez 외 2006, 전략 nxCG@25 strict 0.0885→0.1902), 크기·자손 분포로 부모/자식을 결정했다(IBM Haifa 2005, CO.Focussed 1위). 반대로 "길이 사전확률"로 큰 요소를 밀어 올리는 방법은 Focused 과제에서 한 번도 최고가 아니었다.

### Cited Findings
**(a) 기본 규칙: 목록 기반 제거(list-based / "Highest Rank")**
- UvA(INEX 2008): "목록을 위에서 아래로 훑으며, 앞에서 본 요소의 조상이나 자손인 요소를 그냥 제거한다. 예컨대 어떤 문서의 첫 결과가 문서 전체이면 그 문서의 다른 요소는 더 넣지 않는다." CAS 필터를 먼저 적용한 뒤 겹침을 제거해야 한다. 순서를 거꾸로 하면 점수 높은 비대상 요소 때문에 대상 요소가 먼저 지워진다. — [INEX 2008 사전 논문집, UvA 논문](https://inex.mpi-inf.mpg.de/static/proceedings/INEX2008-preproceedings.pdf)
- 같은 규칙이 2005–2007 여러 참가팀에서 "흔한 방법"으로 쓰였다. "각 경로에서 가장 높은 점수의 요소를 고른다"(2006 UvA·2007 다수 팀). 동점이면 자식을 고르는 변형도 있다(2006, "In case of two overlapping elements with the same relevance score, the child element is selected"). — [INEX 2006 사전 논문집](https://inex.mpi-inf.mpg.de/static/proceedings/INEX2006-preproceedings.pdf); [INEX 2007 사전 논문집](https://inex.mpi-inf.mpg.de/static/proceedings/INEX2007-preproceedings.pdf)
- Woodley & Geva(QUT, INEX 2005 "XCG Overlap at INEX 2004")는 두 기법을 정의했다. **Highest Rank(HR)**: 더 높은 순위의 조상이나 자손이 있으면 제거한다. **Leaves Only(LO)**: 더 높거나 낮은 순위의 자손이 하나라도 있으면 제거한다(잎만 남김). GPX thorough 실행에 적용한 결과(recall-XCG, sog 양자화 MAP)는 다음과 같다. CO: thorough 0.02393 → HR 0.05358 / LO 0.04319. VVCAS: 0.02865 → HR 0.06560 / LO 0.07026. INEX 2004 전체 제출물로 보면, 겹침을 제거한 순위와 원래 순위의 상관은 목록 길이 1500에서 낮았다(HR CO Kendall 0.5012). 짧은 길이(예: 100)에서는 높았다(0.6300, Spearman 0.8852). 저자 결론: 겹침이 많던 상위 시스템은 겹침 보상 덕이 아니라 관련 요소를 더 많이 찾았기 때문에 잘했다. — [INEX 2005 사전 논문집](https://inex.mpi-inf.mpg.de/static/proceedings/INEX2005-preproceedings.pdf)
- XFIRM(IRIT, 2005): ① 관련 경로마다 가장 관련성 높은 노드를 남기는 방식은 약 20%의 겹침이 남았다. ② 결과를 다시 훑어 겹침을 완전히 없애는 방식이 모든 지표에서 ①보다 좋았다. — [INEX 2005 사전 논문집](https://inex.mpi-inf.mpg.de/static/proceedings/INEX2005-preproceedings.pdf)

**(b) 비율·분포 기반 부모/자식 결정: IBM Haifa(Mass & Mandelbrod, INEX 2005)**
- thorough 결과를 문서별 트리로 묶고 아래에서 위로 처리한다. 점수 비교는 상대 차이 diff(N1,N2)=|s1−s2|/s1을 쓰고, ScoreThreshold=0.4 이하이면 "같다"로 본다. 세 경우로 나눈다.
  1. 자손 N2가 N1보다 뚜렷이 높으면 N1을 제거한다.
  2. "좋은" 자손(N1과 같거나 높은 자손)이 한 자식 아래에 몰려 있으면 N1을 제거한다. 기준은 |Good(N2)|/|Good(N1)| > ConcentratedThreshold=0.4이다.
  3. 좋은 자손이 고르게 퍼져 있으면 N1만 남기고 자손을 모두 제거한다. 기준은 |Good(N1)|/|Descendants(N1)| > DescendantThreshold=0.25이다.
  
  그 외에는 결정하지 않는다. 남은 겹침은 2단계에서 아래에서 위로 "score(N)이 모든 자손보다 크면 N을 남기고 자손 제거, 아니면 N 제거"로 정리한다. 결과: CO.Focussed ep/gr(generalised) MAP 0.0968로 해당 지표 1위. CO+S.Focussed는 0.0809였다. — [INEX 2005 사전 논문집, IBM Haifa 논문](https://inex.mpi-inf.mpg.de/static/proceedings/INEX2005-preproceedings.pdf)

**(c) 효용(utility) 함수: TIJAH(Mihajlović·Ramírez·Westerveld·Hiemstra·Blok·de Vries, INEX 2005)**
- 경로별 최고 점수 규칙의 두 결함을 지적한다. ① 길이를 무시해서, 점수가 높은 작은 요소 하나가 조금 낮은 더 적절한 크기의 요소들을 지운다. ② 트리 관계를 무시해서, 한 절의 문단들이 모두 높아도 일부만 반환된다. 이때는 절 전체가 낫다고 주장한다.
- 제안: 크기와 점수에 관한 효용 함수를 정의한다. 자식들 효용의 합보다 효용이 큰 노드를 반환한다. 자식을 반환해야 하면 효용이 임계값을 넘는 자식만 반환한다. "부모의 나머지 텍스트가 어느 정도라도 관련이 있으면 자식이 아니라 부모를 반환한다." 효용 함수의 정확한 형태와 결과는 "최종판에서 보고"한다고 적혀 있다(사전판에는 없음). — [INEX 2005 사전 논문집, TIJAH 논문](https://inex.mpi-inf.mpg.de/static/proceedings/INEX2005-preproceedings.pdf)

**(d) 겹침 제거 전에 점수를 구조 관계로 재계산: Ramírez·Westerveld·de Vries(FQAS 2006, INEX 2005 IEEE)**
- 기준선(겹침 제거는 모두 "경로별 최고 점수"). 열 순서는 nxCG@10, @25, @50, MAep이다.
  - generalised: LM 0.1621/0.1507/0.1557/0.0569. 30단어 미만 요소 제거(RM) 0.2189/0.2206/0.2100/0.0817. 길이 사전확률(LP) 0.2128/0.1855/0.1855/0.0717.
  - strict: LM 0.1016/0.0855/0.1207/0.0536. RM 0.0610/0.0974/0.1176/0.0197. LP 0.0940/0.0910/0.1075/0.0503. (주의: 같은 논문의 표 2·4에서는 strict LM의 nxCG@25가 0.0885로 적혀 있어 표 1의 0.0855와 다르다. 원문 안의 불일치다.)
  - 저자 해석: "길이 사전확률로 재순위하는 것은 Focused 과제에서 한 번도 최고 결과를 내지 않았다." 길이 사전확률이 밀어 올린 요소는 덜 특정적(여러 주제)이기 때문이다. — [CWI 사본](https://ir.cwi.nl/pub/14994/14994B.pdf)
- 방법: 평가 판정으로 "검색된 요소 유형 → 몇 단계 위 조상이 가장 자주 정답인가"를 센다. 예를 들어 절 제목(st)은 1단계 위가 정답이고, sec·ss1은 자기 자신이 정답인 경우가 많다. 각 유형에서 확률 봉우리 두 곳으로 링크를 만들고, 임계 0.015로 강/약 링크를 나눈다. 새 점수는 P(E)=α·P_LM(E)+β·aggr(강링크 출발 요소 점수)+γ·aggr(약링크)이다. — [CWI 사본](https://ir.cwi.nl/pub/14994/14994B.pdf)
- 결과: α=0, β=1(원래 점수를 버리고 강링크 증거만 사용)이 가장 좋았다. 전체 링크 평균 집계 기준으로 generalised 0.2206/0.2213/0.2235/0.0798, strict 0.1154/0.1561/0.1696/0.0670이다. 본문 링크만 max로 집계하면 generalised MAep 0.0805, 앞부분+본문(FM+BDY)은 generalised 0.2498/0.2413/0.2406/0.0898, strict 0.1327/0.1902/0.2134/0.0810이다. "α를 높이면 성능이 내려간다." 결론: "요소 자신의 원래 점수는 관련성의 좋은 지표가 아니다." 연결된 요소들의 **최댓값** 집계가 평균보다 대체로 좋았다(generalised). strict의 @25/@50에서는 평균이 더 좋았다. 같은 컬렉션에서 분석하고 실험했으므로 과적합 위험이 있다고 저자가 직접 밝혔다. — [CWI 사본](https://ir.cwi.nl/pub/14994/14994B.pdf)

**(e) 구조적 관련성(SR) 기반 후처리: Toronto(Ali·Consens 외, INEX 2008)**
- 세 후처리를 비교했다. ① INEX 겹침 제어: 겹치는 쌍에서 순위가 낮은 쪽을 제거한다. ② 탐색(navigation) 겹침 제어: 순위 차 10 이내의 겹침 쌍에서 탐색 모형상 "가장 덜 고립된" 요소를 제거한다. ③ 순위 목록 제어: 문서의 요소를 모두 지우지 않는 조건에서, 제거·재배치 시나리오 중 SR이 최대인 목록을 찾는다.
- 결과(top-100, 235주제, HiXEval 기반 MAiP): 부스트 없음일 때 INEX 규칙 0.111, SR-DEPTH 0.130. VISIT 부스트일 때 INEX 0.123, SR-DEPTH 0.145(최고). NAV는 최대 0.102로 나빴다. 모든 부스트에서 순서는 SR-DEPTH > INEX-NONE > SR-SS2 > NAV-DEPTH > SR-VISIT > SR-ARTICLE로 같았다. 즉 단순 "낮은 순위 제거"가 대부분의 정교한 변형보다 낫거나 비슷했고, 깊이 요약 모형만 이를 이겼다. — [INEX 2008 사전 논문집, Toronto 논문](https://inex.mpi-inf.mpg.de/static/proceedings/INEX2008-preproceedings.pdf)

**(f) 길이·단위 관련 배경(Sigurbjörnsson 2006 박사논문, IEEE 컬렉션, thorough 중심)**
- 한 문장(약 20단어)보다 짧은 요소를 색인에서 빼면 전체 요소의 82%를 지우고도 성능이 떨어지지 않았다. generalised 양자화에서는 오히려 유의하게 올랐다(len 색인 MAep 개선 +7.9%, +10%). 절과 문단만 남긴 색인(sp)은 −32%, 절 색인(sec)은 −70%로 크게 떨어졌다. — [Sigurbjörnsson 박사논문](https://staff.fnwi.uva.nl/m.derijke/wp-content/papercite-data/pdf/sigurbjornsson-phd-thesis-2006.pdf)
- 결론: 관련 요소의 길이 분포는 전체 요소 분포(대부분 매우 짧음)와 근본적으로 다르다. 그래서 "길이 정규화는 문서 검색보다 XML 요소 검색에서 더 중요하다." — [같은 논문](https://staff.fnwi.uva.nl/m.derijke/wp-content/papercite-data/pdf/sigurbjornsson-phd-thesis-2006.pdf)
- Clarke(SIGIR 2005, "Controlling overlap in content-oriented XML retrieval", pp.314–321)는 요소 순위 목록이 소수 문서의 조각으로 채워지는 문제를 재순위로 줄이는 알고리즘을 제안했다. 이 사실은 초록 수준에서만 확인했다. — [DBLP](https://dblp.org/rec/conf/sigir/Clarke05); [Microsoft Research 소개](https://www.microsoft.com/en-us/research/?p=184238)

### Inferences
- 우리 "올라가기"(부모 안 잎 평균 유사도 ≥ anchor−0.05)는 IBM Haifa의 규칙 1(자손이 뚜렷이 높으면 부모 탈락)을 평균 버전으로 바꾼 것에 가깝다. IBM의 핵심은 **비율 기반 두 조건**이다. 좋은 자손이 한 자식에 몰려 있으면 그 자식으로 내려간다(0.4). 좋은 자손이 고르게 퍼져 있으면 부모를 고른다(0.25). 평균 유사도는 "근거의 80%가 질문과 비슷하지 않다"는 우리 진단과 정면으로 충돌한다. 비슷하지 않은 세부 문단이 평균을 끌어내리기 때문이다. "좋은 자손의 비율(개수)"이나 "max 집계"가 이 문제에 덜 민감할 수 있다. 우리 데이터에서는 검증되지 않았다.
- Ramírez 외의 핵심 교훈은 "노드 자기 점수를 버리고 자식·자손 증거(최댓값)로 점수를 다시 매긴 다음, 단순 겹침 제거"이다. 이는 "경로 점수(잎+부모+조부모)"와 방향이 반대다. 우리는 위의 문맥을 아래로 내려 주는데, Ramírez는 아래의 증거를 위로 올린다. 여기에 "질문 유형/노드 유형 → 정답 노드까지 몇 단계 위인가" 분포를 개발 세트(예: GutenQA 개발 20권)로 세는 것은 학습 없이 할 수 있는 보정이다.
- 길이 사전확률 실패(Focused 최고 0회)와 "짧은 요소 제거는 이득"이라는 두 결과는 함께 읽어야 한다. 크게 만드는 것 자체보다 **너무 작은 단위를 후보에서 빼는 것**이 안전했다. 우리 잎은 약 80토큰이라 이미 이 조건을 만족한다.

### Gaps
- Clarke 2005의 재순위 공식(겹친 요소 점수를 어떻게 깎는지)과 수치: ACM 원문 접근 실패 [미확인].
- TIJAH 효용 함수의 최종 형태·결과(LNCS 3977 최종판): 접근 실패 [미확인].
- Kamps·de Rijke·Sigurbjörnsson "Length normalization in XML retrieval"(SIGIR 2004)과 Sigurbjörnsson 외 "Mixture models, overlap, and structural hints"(INEX 2004 LNCS)의 겹침 실험 수치: 직접 읽지 못함 [미확인].
- 요청한 "Thom" 계열 겹침 제거 연구는 찾지 못했다. Pehcevski·Thom은 겹침 제거보다 평가 지표(HiXEval, MAgP) 쪽이다(2·4절).

---

## 2. Relevant-in-Context(RiC) / Fetch & Browse: 문서별 묶기와 범위 선택

### Takeaway
RiC에서 이긴 방법은 거의 모두 같은 2단계였다. ① 문서 순위를 정한다(문서 자체 점수든, 문서 안 최고 요소 점수든 결과는 거의 같았다). ② 그 문서 안에서 겹침 없는 요소를 고른다. 공식 보고는 "탄탄한 문서 순위가 좋은 성능의 전제조건"이라고 반복한다. 전체 문서만 반환한 실행도 상위 10 안에 꾸준히 들었다.

### Cited Findings
- 과제 정의: 문서 순위 목록과 각 문서 안의 겹침 없는 관련 부분을 반환한다. 표시는 문서별·원래 순서이다. 평가는 문서마다 반환 텍스트와 형광펜 표시 텍스트의 문자 단위 정밀도·재현율 F로 하고, 이를 일반화 정밀도(gP)로 모아 MAgP를 낸다. 2007은 F1, 2008·2009는 F_β(β=1/4, 정밀도를 4배 중시)를 썼다. 2010은 T2I(300) 문자 정밀도로 바꿨다. — [INEX 2008 개요](https://e.humanities.uva.nl/publications/2008/kamp_over08.pdf); [INEX 2007 평가 지표](https://e.humanities.uva.nl/publications/2007/kamp_inex07.pdf); [INEX 2010 사전 논문집 개요](https://inex.mpi-inf.mpg.de/static/proceedings/INEX2010-preproceedings.pdf)
- 2005 "Fetch and browse": 먼저 관련 문서를 찾고, 그 안에서 가장 특정적이고 포괄적인 요소를 찾는다(결과는 문서별로 묶음). 2006에 RiC와 BiC로 정제되었다. 근거는 INEX 2004 상호작용 실험이다. 피험자들은 겹치는 결과 목록을 싫어했고, 같은 문서의 결과가 묶여 있기를 선호했다. — [Kamps, Presenting Structured Text Retrieval Results](https://e.humanities.uva.nl/publications/2008/kamp_pres08.pdf)
- INEX 2008 RiC 상위(MAgP):
  - Waterloo 0.2263: BM25로 내용 있는 요소에 점수를 매기고 문서별로 묶은 뒤, 최고 요소 점수로 문서를 정렬했다.
  - QUT GPX 0.2097: 겹침 없는 요소를 문서별로 묶고, 최고 요소 점수로 정렬했다.
  - Lyon3 수동 0.2092: 문서 전체만 반환했다.
  - Otago WHOLEDOC 0.1917(5위): BM25 상위 1,500 문서 전체를 반환했다.
  
  공식 정리: "탄탄한 문서 순위가 좋은 전체 성능의 전제조건으로 보인다." — [INEX 2008 개요](https://e.humanities.uva.nl/publications/2008/kamp_over08.pdf)
- Waterloo 자체 비교(2008 RiC): 문서 자체 점수로 정렬 0.22523, 최고 요소 점수로 정렬 0.22631로 차이가 거의 없다. 저자 제안: "점수가 높은 문서를 먼저 가져오고, 가져온 집합 안에서 요소 검색을 돌려도 똑같이 효과적일 수 있다." — [INEX 2008 사전 논문집, Waterloo 논문](https://inex.mpi-inf.mpg.de/static/proceedings/INEX2008-preproceedings.pdf)
- UvA 2008의 문서·요소 결합. 세 방법을 썼다. **ArtRank**: 문서 실행의 순위를 유지하고 각 문서를 요소 실행의 요소들로 바꾼다. 요소가 없으면 문서 전체를 쓴다. **Multiplication**: 요소 점수×문서 점수. **CombSUM**: 최댓값으로 정규화한 뒤 더한다.
  - RiC MAgP: Article 0.1634, Element 0.1484, ArtRank 0.1692, CombSUM 0.1665, Multiplication 0.1695. CAS 필터 판은 CombSUM 0.1752가 최고였다. 결합은 "문서 실행의 좋은 문서 순위 + 요소 실행의 더 정밀한 문서 내 텍스트"라는 양쪽 장점을 얻었다.
  - Focused 표(iP[0.00], iP[0.01], iP[0.05], iP[0.10], MAiP): Article 0.5712/0.5635/0.5189/0.4522/0.2308, Element 0.6627/0.5535/0.4586/0.4062/0.1710, ArtRank 0.6320/0.6025/0.5054/0.4569/0.1991. 전체 정밀도(MAiP)는 Article이 가장 높고, 결합은 초기 정밀도를 올렸다.
  
  — [INEX 2008 사전 논문집, UvA 논문](https://inex.mpi-inf.mpg.de/static/proceedings/INEX2008-preproceedings.pdf)
- Kamps·Koolen·Lalmas(SIGIR 2008)는 2006–2007 주제 221개, 위키 65만 문서로 실험했다. 요소들을 문서별로 묶고 겹침을 제거한 뒤, 최고 요소 점수로 문서를 정렬했다. 문서 순위 MAP은 Document 실행 0.3065 대 Element 실행 0.2587이다(p<0.001). 이유는 "요소 색인의 대부분은 작은 요소이고, 질문어 한두 개만 가진 짧은 엉뚱한 요소가 높은 점수를 받을 수 있기 때문"이다. 관련 문서 대부분은 관련 텍스트 비율 0–5% 구간에 있었다. — [kamp_loca08.pdf](https://e.humanities.uva.nl/publications/2008/kamp_loca08.pdf)
- UvA 2006: 요소 실행에 가한 모든 제약(겹침 제거, 문서별 묶기, 문서당 요소 하나 선택)은 "약간이지만 크지 않은 정밀도 손실"만 낳았다. 문서별로 묶는 것은 성능을 떨어뜨리지 않고 올릴 수도 있었다. — [INEX 2006 사전 논문집, UvA 논문](https://inex.mpi-inf.mpg.de/static/proceedings/INEX2006-preproceedings.pdf)
- 2005 UvA FetchBrowse 문서 평가(MAP, generalized): Element 0.186, Sections 0.264, Article 0.282. "요소 검색은 문서 검색을 개선하는 효과적 전략이 아닌 듯하다." XFIRM(2005)도 문서 자체 점수 순위가 최고 요소/절 점수 순위보다 나았다고 보고했다. — [INEX 2005 사전 논문집](https://inex.mpi-inf.mpg.de/static/proceedings/INEX2005-preproceedings.pdf)
- RMIT(Pehcevski·Thom 외, 2005)의 혼합 방식: Zettair로 문서를 가져오고(fetch), eXist로 그 안에서 "일관 검색 요소(CRE)"를 뽑는다(browse). 순위 규칙 TPF는 ①서로 다른 질문어 수, ②경로 길이(깊을수록 위), ③질문어 빈도 순이다. — [INEX 2005 사전 논문집, HiXEval 논문](https://inex.mpi-inf.mpg.de/static/proceedings/INEX2005-preproceedings.pdf)
- 2009·2010: 2009에 BM25 문서 수준 "참조 실행"을 제공했다. 이를 쓴 19개 제출이 "경쟁력 있었다(모든 과제 상위 10에 47개 실행)." 2010 RiC 1위 ENSM-SE(0.1977)는 참조 실행과 자기 목록에 모두 있는 문서를 먼저 내놓고, 문서 안 요소는 점수순으로 냈다. 5–9위 실행은 문서 전체만 반환했다. — [INEX 2009 사전 논문집 개요](https://inex.mpi-inf.mpg.de/static/proceedings/INEX2009-preproceedings.pdf); [INEX 2010 사전 논문집 개요](https://inex.mpi-inf.mpg.de/static/proceedings/INEX2010-preproceedings.pdf)
- Arvola & Vainio(INEX 2010): RiC는 문서가 빽빽하게 관련 있거나 관련 내용이 문서 앞에 있으면 이득이 없다. 현실적인 문서 순위에서는 대부분 주제의 상위 5개 문서 관련 밀도가 0.5 미만이었고, 첫 관련 지점이 대개 1,000자 이상 뒤에 있었다. 이 경우 문서 안 위치 찾기 노력 지표에서 집중 검색이 전체 문서 검색보다 이득이었다. — [INEX 2010 사전 논문집, Arvola & Vainio](https://inex.mpi-inf.mpg.de/static/proceedings/INEX2010-preproceedings.pdf)

### Inferences
- 우리 문제로 옮기면 "어느 영역(문서/큰 절)을 쓸지"와 "그 안에서 무엇을 담을지"를 분리하는 것이다. 영역 순위는 노드 자신의 점수든 최고 잎 점수든 큰 차이가 없었다(Waterloo). 성능을 가른 것은 **영역 안에서 정밀하게 고르는 단계**였다(ArtRank·Multiplication > Article > Element).
- 주의: 사용자가 이미 "영역 채우기"를 시도해 실패했다. INEX의 RiC 평가는 F_β(β=1/4, 정밀도 중시)나 T2I로 "덜 읽게" 하는 쪽에 상을 준다. 우리처럼 근거 전체를 덮는 것(재현율 중시)이 목표라면, INEX의 "정밀하게 고르기" 결론이 그대로 이식되지 않을 수 있다. 우리 생성 정확도 기준에서는 F_β의 β를 키운 셈이라, 문서 전체 쪽 전략이 오히려 유리해질 가능성이 있다(가설).
- "작은 요소가 엉뚱하게 높은 점수를 받는다"(Kamps 외 2008)는 문제는 우리 "잎 80토큰 + 앵커"에도 해당할 수 있다. 앵커 잎 하나가 질문과 비슷하다고 해서 그 영역이 맞다는 보장은 없다. 부모·문서 수준 점수와 결합하면(Multiplication/CombSUM 꼴) 이를 완화할 수 있다.

### Gaps
- QUT GPX의 RiC 문서 안 선택 규칙(점수 전파 계수 등)은 사전 논문집에서 원문을 따로 확인하지 못했다. 개요 서술만 인용했다 [미확인].
- RiC에서 "문서 안에서 몇 개, 얼마나 큰 범위를 골라야 하는가"를 직접 비교한 수치는 UvA 2005(문서당 최대 10개 요소) 외에는 찾지 못했다.

---

## 3. Best-in-Context(BiC)·최적 진입점(BEP)

### Takeaway
위키 컬렉션에서 BEP는 압도적으로 문서 시작점 근처였다(2008 중앙값 14자, 49%가 첫 문자. 2009 중앙값 311자). 그래서 "문서 시작을 BEP로" 내는 문서 검색 실행이 대부분의 집중 방법을 이겼다. BEP는 첫 관련 문자와 강하게 일치했다.

### Cited Findings
- BiC 평가: 문서마다 BEP와 실행이 낸 진입점의 거리 d(문자)로 점수 (n−d)/n (d<n)을 매긴다. 2008은 n=500(화면 한 장 분량), 2007은 n=1,000이다. 이를 MAgP로 모은다. — [INEX 2008 개요](https://e.humanities.uva.nl/publications/2008/kamp_over08.pdf)
- 2008 BiC 상위: Waterloo 0.2207(문서당 최고 점수 요소 하나), Lyon3 수동 0.2171(문서 시작), Renmin 0.2009, QUT 0.1970(항상 문서 전체·시작), UvA 0.1693(FOL 오프셋 0). 문서 시작을 BEP로 둔 실행이 2·4·5위였다. 공식 정리: "RiC처럼 탄탄한 문서 순위가 매우 중요하다." — [INEX 2008 개요](https://e.humanities.uva.nl/publications/2008/kamp_over08.pdf)
- UvA 2008 BiC(MAgP): Article(오프셋 0) 0.1693, 최고 점수 요소 HSE(ArtRank) 0.1580, 고정 오프셋 190(2007 BEP 중앙값) 0.1228, Element 0.1394. "2008 주제의 BEP 오프셋 중앙값은 14이고, BEP의 49%가 첫 문자에 있다." 결론: "어떤 집중 방법도 순수 Article 실행에 근접하지 못했다." 위키에는 화면 한 장에 들어가는 짧고 주제가 좁은 문서가 많기 때문이다. — [INEX 2008 사전 논문집, UvA 논문](https://inex.mpi-inf.mpg.de/static/proceedings/INEX2008-preproceedings.pdf)
- Waterloo 2008 BiC: BM25 요소 0.22065(1위), 편향 BM25(첫 10단어 tf×2) 0.20971, **통과문(passage) 검색 0.12375**(24위). "최고 점수 통과문은 최고 점수 요소와 상당히 떨어져 있는 것이 틀림없다." 저자들은 이것이 2007 통과문 기반 요소 검색이 단순 요소 검색보다 못했던 이유라고 보았다. — [INEX 2008 사전 논문집, Waterloo 논문](https://inex.mpi-inf.mpg.de/static/proceedings/INEX2008-preproceedings.pdf)
- 2007 BiC(어느 참가팀): 요소 기반이 2위였으나 통과문 기반은 기대보다 못했다. 저자 추측: 최고 점수 통과문은 문서 앞쪽에 나타나지 않는 경향이 있다. — [INEX 2007 사전 논문집](https://inex.mpi-inf.mpg.de/static/proceedings/INEX2007-preproceedings.pdf)
- 2009 통계(관련 문서 4,858개, 68주제): BEP 오프셋 중앙값 311.5·평균 2,493.2, 첫 관련 문자(FRC) 중앙값 295·평균 2,463.0. 산점도에는 "BEP=FRC" 대각선과 "관련 텍스트가 뒤에 있어도 BEP를 0에 두는" 수직선이 함께 보였다. — [INEX 2009 사전 논문집 개요](https://inex.mpi-inf.mpg.de/static/proceedings/INEX2009-preproceedings.pdf)
- UvA 2006 BiC: 요소 선택 전략(첫 요소·최고 점수 요소)이 문서 전체로 물러서는 전략보다 나았다(IEEE→위키 첫해). "best section lm.first"와 highest가 같은 성능이었다. — [INEX 2006 사전 논문집, UvA 논문](https://inex.mpi-inf.mpg.de/static/proceedings/INEX2006-preproceedings.pdf)

### Inferences
- 우리 트리로 옮기면, BEP에 해당하는 것은 "최상위 잎이 속한 절(또는 근거 덩어리)의 시작"이다. INEX에서 BEP가 첫 관련 문자와 거의 일치했다는 점은, **근거 영역의 시작부터 이어서 읽히게** 예산을 쓰는 방식(진입점 + 연속 범위)이 흩어진 조각 여러 개보다 나을 수 있음을 시사한다. 다만 우리 문서(소설·논문·보고서)는 위키보다 훨씬 길다. 2009에서 문서가 길어지자(중앙값 3,030→5,775자) 문서 검색과의 상관이 79%→51–58%로 떨어졌다. "문서 시작" 전략은 우리 쪽에서 약할 것이다(추정).
- 통과문 최고점과 요소 최고점이 멀다는 Waterloo 관찰은 "임의 창(window)보다 구조 경계에 맞춘 단위가 진입점 추정에 낫다"는 근거이다.

### Gaps
- BEP를 "어느 깊이의 노드 시작"으로 잡아야 하는지 비교한 체계적 수치(절 vs 문단)는 찾지 못했다.

---

## 4. 요소 대 통과문(passage) 비교와 문자 단위 평가가 말해 주는 것

### Takeaway
임의 통과문은 요소를 이기지 못했다. 2008·2009 공식 결론은 "경쟁력 있으나 우세하지 않음"이다. 통과문을 요소로 바꾸면 재현율은 오르고 정밀도는 떨어져 전체적으로 손해였다(Itakura & Clarke). 형광펜 근거의 절반은 한 요소에 95–100% 맞았고, 근거를 감싸는 가장 짧은 요소는 평균 2배 길었다. 문자 단위 정밀도 평가에서는 문서 전체 실행이 MAiP에서 강하고, 작은 요소가 초기 정밀도(iP[0.00])에서 강했다.

### Cited Findings
- Trotman & Geva는 평가가 요소 경계에 묶이지 않으므로 시스템도 묶이지 말아야 한다고 주장했다. Huang 외는 고정 창 통과문 검색에서 비슷한 요소 순위를 만들 수 있음을 보였다. Itakura & Clarke는 통과문 증거로 요소를 순위 매기는 것도 비슷하지만 요소의 관련성을 직접 추정하는 편이 낫다고 보였다. Kamps & Koolen은 형광펜 통과문과 문서 구조 사이에 상당한 대응이 있음을 보였다. — [INEX 2008 개요](https://e.humanities.uva.nl/publications/2008/kamp_over08.pdf)
- Itakura & Clarke(SIGIR 2007 FR 워크숍): 통과문을 요소로 바꾸려면 내용을 더하거나(TG+) 빼야(TG−) 한다. IEEE 컬렉션 INEX 2005 주제 39개, nxCG 기준으로 **요소 검색이 통과문 검색보다 나았다.** "통과문을 요소로 확장하면 재현율이 오르지만 정밀도가 내려가고 전체적으로 부정적이다." 결론: "결과에 가장 잘 맞는 요소를 반환해야 하며, 결과가 통과문 꼴이면 연속된 요소 여러 개를 반환해야 할 수 있다." — [SIGIR 2007 FR 워크숍 보고](https://e.humanities.uva.nl/publications/2007/trot_repo07.pdf)
- Kamps & Koolen(2007, INEX 2006 주제 114개): 관련 문서 5,648개에 통과문 9,086개가 있었다. 통과문 길이는 중앙값 297자·평균 1,090자, 관련 문서 길이는 중앙값 4,528자·평균 9,485자였다. 문서당 관련 텍스트는 평균 1,753자(중앙값 510)로, 문서당 평균 1.6개 통과문이다. 문서 중 형광펜 비율은 평균 31.60%, 중앙값 13.39%였다. "근거를 감싸는 가장 짧은 요소는 평균 2배 길지만, 통과문의 절반은 한 요소에 꼭 맞는다(요소의 95–100%를 덮음)." 통과문 시작은 특히 요소 시작과 일치하는 경향이 있었다. — [kamp_rela07.pdf](https://e.humanities.uva.nl/publications/2007/kamp_rela07.pdf); [워크숍 보고](https://e.humanities.uva.nl/publications/2007/trot_repo07.pdf)
- INEX 2008: 18개 제출이 범위/FOL 통과문(5개 팀)을 썼다. 세 과제 모두 최고 실행은 요소였다. 통과문 최고 순위는 Focused 상위 밖, RiC 5위, BiC 4위였다. 게다가 상당수 "통과문" 실행은 사실상 문서 전체 반환이었다. 결론: "통과문 접근은 경쟁력 있지만 요소 접근보다 우세하지는 않다." — [INEX 2008 개요](https://e.humanities.uva.nl/publications/2008/kamp_over08.pdf)
- INEX 2009: 비요소 제출은 13개, 요소 제출은 144개였다. 비요소 제출은 Focused·RiC에서 최상위와 경쟁했고 BiC에서 2위였다. 그러나 "결론을 내리기엔 너무 적다." — [INEX 2009 사전 논문집 개요](https://inex.mpi-inf.mpg.de/static/proceedings/INEX2009-preproceedings.pdf)
- Trotman·Pharo·Jenkinson(2007): 전형적 관련 통과문은 한 요소 이하 크기였다. 평가자의 약 절반은 선호하는 결과 크기가 있었다. — [워크숍 보고](https://e.humanities.uva.nl/publications/2007/trot_repo07.pdf)
- 문자 단위 지표 정의(INEX 2007–2010):
  - P[r] = Σrsize/Σsize(반환 텍스트 중 형광펜 비율), R[r] = Σrsize/Trel.
  - P[r]은 "긴 부분 하나 대신 짧은 부분 여러 개를 내는 시스템에 치우칠 수 있다(TREC 통과문 과제의 고질 문제)." 그래서 순위 대신 재현율 수준에서 보간한 정밀도 iP[x]를 쓴다. 공식 지표는 iP[0.01]이고, MAiP는 101개 재현율 점 평균이다.
  - 2008 주제당 평균 107개 통과문/69개 문서이므로 1% 재현율은 대략 관련 통과문 하나에 해당한다. 2008 Focused에서 iP[0.01] 상위 10개 실행 사이에 유의한 차이가 하나도 없었다("불안정한 지표").
  
  — [INEX 2007 평가 지표](https://e.humanities.uva.nl/publications/2007/kamp_inex07.pdf); [INEX 2008 개요](https://e.humanities.uva.nl/publications/2008/kamp_over08.pdf)
- 2008 Focused 상위 10 중 2위(MPI TopX 0.6795)·4위(Lyon3)·10위는 **문서 전체만 반환**했다. 1위는 Waterloo BM25 요소(첫 10단어 tf 2배) iP[0.01] 0.6873이었다. 저자들은 "첫 몇 단어만 점수 매겨도 될 가능성"을 효율 측면에서 언급했다. — [INEX 2008 개요](https://e.humanities.uva.nl/publications/2008/kamp_over08.pdf); [Waterloo 논문](https://inex.mpi-inf.mpg.de/static/proceedings/INEX2008-preproceedings.pdf)
- HiXEval(Pehcevski & Thom, INEX 2005): 형광펜 텍스트 양만으로 정밀도 = 반환된 관련 정보/반환된 전체 정보, 재현율 = 반환된 관련 정보/전체 관련 정보로 정의한다. 이미 본 요소는 α로 감점한다(α=1이면 겹친 정보에 점수 없음). 이 틀이 INEX 2007 이후 공식 지표의 바탕이 되었다. — [INEX 2005 사전 논문집, HiXEval](https://inex.mpi-inf.mpg.de/static/proceedings/INEX2005-preproceedings.pdf); [INEX 2007 평가 지표](https://e.humanities.uva.nl/publications/2007/kamp_inex07.pdf)

### Inferences
- "근거를 감싸는 최소 노드가 예산보다 큰 경우 66%"라는 우리 진단은 Kamps & Koolen의 "최소 감싸는 요소는 근거의 평균 2배"와 같은 현상이다. INEX의 처방은 단일 노드를 키우는 것이 아니었다. 처방은 **연속된 형제 범위(ranges of elements)**였다(Itakura & Clarke). 2007년부터 형식으로도 허용되었다. 즉 "부모로 올라가기" 대신 "앵커 잎에서 같은 부모 안 형제를 좌우로 넓히는 범위"가 문헌상 더 근거 있는 선택지이다.
- 통과문(임의 창)이 요소를 못 이겼다는 결과는 "의미 단위 경계를 존중하라"는 우리 방향을 지지한다. 다만 그 비교는 BM25/LM 어휘 검색, 위키·IEEE 문서 기준이다. 조밀 임베딩 + LLM 소비자에게도 같은지는 검증되지 않았다.

### Gaps
- Huang·Trotman·Geva(ADCS 2006) "Element retrieval using a passage retrieval approach"와 Itakura & Clarke 원문의 수치는 직접 읽지 못했다(개요·보고서 요약만 확인) [미확인].
- Lalmas "XML Retrieval"(2009) 단행본은 접근하지 못했다.

---

## 5. 예산과 비슷한 설정: 읽기 노력, 제한 과제, 관련 밀도

### Takeaway
INEX 2010은 정확히 "예산" 설정을 도입했다. Restricted Focused는 주제당 1,000자, Restricted RiC는 문서당 500자이고, 읽기 노력 지표 T2I(300)를 썼다. 1,000자 예산에서 문자 정밀도 최고는 0.41 수준이었다. 단순한 "상위 2개 문서의 앞 1,000자"가 0.34로 상위권이었다. 관련 밀도는 관련 문서당 중앙값 13–33%였다(연도별).

### Cited Findings
- INEX 2010 과제 정의: "결과 길이/읽기 노력의 영향"을 보려고 집중 검색을 "스니펫 검색"으로 본다. Restricted Focused는 주제당 정확히 1,000자(부족하면 채우고 넘으면 자름)를 내고, 공식 지표는 그 1,000자의 집합 기반 문자 정밀도(char prec)이다. Restricted RiC는 문서당 최대 500자이다. RiC(2010)의 T2I(300)에서는 사용자가 반환된 부분을 문서 순서로 읽은 다음, 문서 처음부터 남은 부분을 이어 읽는다. 무관한 문자 300개를 지나치면 멈춘다. — [INEX 2010 사전 논문집 개요](https://inex.mpi-inf.mpg.de/static/proceedings/INEX2010-preproceedings.pdf)
- Restricted Focused 결과(char prec):
  - LIP6 0.4125: 학습 순위, 요소 유형을 sec·ss·ss1–4·p로 제한.
  - Doshisha 0.3884: 수동 CAS, 이웃한 관련 조각을 합치는 "결과 재구성".
  - Helsinki 0.3435: Yahoo! 상위 2개 문서의 시작부터 합계 1,000자.
  - 참조 실행(문서 전체) 0.3199 / 0.3036.
  
  — [INEX 2010 사전 논문집 개요](https://inex.mpi-inf.mpg.de/static/proceedings/INEX2010-preproceedings.pdf)
- Restricted RiC(MAgP, T2I): Peking 0.1580(BM25 문서 → MAXLCA 후보 요소, 요소마다 앞 500자). LIA 0.1541(문서마다 첫 section의 앞 500자). 참조 실행 0.1508(요소)·0.1436(문서 전체). QUT는 상위 50개 문서마다 "검색어를 포함한 첫 요소(읽는 순서)"를 냈다. — [같은 개요](https://inex.mpi-inf.mpg.de/static/proceedings/INEX2010-preproceedings.pdf)
- 지표에 따른 순위 차이: RiC 47개 제출에서 F 점수 순위와 T2I 점수 순위의 상관은 0.488이었다. F 기준 상위 10은 T2I에서도 순위가 비슷했다(0.956). T2I 기준 상위 10은 F에서 크게 달랐다(0.467). 공식 해석: 노력 기반 지표는 "문서 수준 검색의 직관에 반하는 효과"(재현율 확보가 정밀도 확보보다 쉬움)를 바로잡는다. 그래도 "올바른 문서를 찾는 것은 여전히 전제조건"이다. — [같은 개요](https://inex.mpi-inf.mpg.de/static/proceedings/INEX2010-preproceedings.pdf)
- 관련 밀도(관련 문서 안 형광펜 비율):
  - INEX 2006: 평균 31.60%, 중앙값 13.39%(Kamps & Koolen). Kamps·Koolen·Lalmas(2008)도 관련 문서 대부분이 0–5% 구간에 있다고 보고했다.
  - INEX 2008: "절반 이상"(2009 개요의 비교 서술).
  - INEX 2009: 평균 0.44, 중앙값 0.33. 관련 문서 3,339/4,858개는 형광펜 통과문이 하나뿐이었다. 관련 텍스트는 평균 3,877.8자, 중앙값 1,137자였다.
  
  — [kamp_rela07.pdf](https://e.humanities.uva.nl/publications/2007/kamp_rela07.pdf); [kamp_loca08.pdf](https://e.humanities.uva.nl/publications/2008/kamp_loca08.pdf); [INEX 2009 사전 논문집 개요](https://inex.mpi-inf.mpg.de/static/proceedings/INEX2009-preproceedings.pdf)
  - 주의: 2009 개요 결론부는 "관련 문서 평균 길이 2008 3,030 / 2009 5,775"라고 적었지만, 같은 문서의 표에서는 이 수치가 **중앙값**이다(평균 6,793 / 11,691.5). 본문 내 표기가 일관되지 않다.
- Arvola·Kekäläinen·Junkkari의 "Expected reading effort in focused retrieval evaluation"(Information Retrieval 13(4), 2010)이 T2I·노력 기반 지표의 출처로 인용된다. — [INEX 2010 Arvola & Vainio 참고문헌](https://inex.mpi-inf.mpg.de/static/proceedings/INEX2010-preproceedings.pdf)

### Inferences
- Restricted Focused 상위권의 공통점은 두 가지다. ① 후보 단위를 절·문단 수준으로 제한했다(LIP6). ② 이웃한 관련 조각을 합쳐 연속 범위를 만들었다(Doshisha). "상위 문서 2개의 앞부분"이라는 아주 단순한 기준선이 3위였다는 점은, 작은 예산에서는 **적은 수의 확실한 영역에 연속으로 예산을 쓰는 것**이 여러 곳에 흩는 것보다 나을 수 있음을 시사한다. 이는 우리 진단("예산의 약 50%가 근거 없는 노드에 쓰임")과 맞물린다.
- 관련 밀도 중앙값이 13–33%라는 것은 "근거가 있는 절을 통째로 넣어도 대부분은 무관한 텍스트"라는 뜻이다. 근거의 80%가 질문과 비슷하지 않다는 우리 진단과 합치면, 유사도 기반 가지치기로는 근거를 남기면서 무관 텍스트만 걸러내기 어렵다. 이는 사용자가 이미 겪은 "잎 가지치기 실패"와 일치한다. INEX에서 이 문제를 잘 푼 방법은 질문 유사도가 아니라 **구조적 사전정보**였다(유형별 몇 단계 위, 첫 요소, 문서 시작).

### Gaps
- "반환된 요소 안의 관련 텍스트 밀도(시스템 출력 기준)"를 체계적으로 보고한 수치는 찾지 못했다. 위 밀도는 모두 정답(관련 문서) 기준이다.
- Pehcevski & Thom의 "focus" 측정 연구와 HiXEval 대규모 결과는 사전판 일부만 확인했다.

---

## 6. 학습 없는 조밀 임베딩 RAG(토큰 예산)로 옮길 만한 단순·원리적 아이디어

### Takeaway
옮길 만한 것은 다섯 가지다. (1) 노드 점수를 자식 증거의 max/개수 비율로 다시 매긴 뒤 단순 겹침 제거(Ramírez, IBM Haifa). (2) 부모 대신 연속 형제 범위(Itakura & Clarke, Kamps & Koolen). (3) 영역 순위와 영역 안 선택의 분리(ArtRank류). (4) 영역 시작/첫 매칭 요소를 진입점으로(BiC·QUT 2010). (5) 너무 작은 단위 배제. 모두 학습이 없거나, 개발 세트로 셀 수 있는 통계 하나면 된다.

### Cited Findings
- 근거 요약(위 절들의 출처 그대로):
  1. 원래 점수 대신 연결 요소 점수의 max 집계(α=0, β=1)가 기준선 대비 strict nxCG@25 0.0885→0.1902(FM+BDY)였다 — [Ramírez 외 2006](https://ir.cwi.nl/pub/14994/14994B.pdf).
  2. 좋은 자손 비율 > 0.25이면 부모, 한 자식에 > 0.4가 몰리면 그 자식 — [IBM Haifa 2005](https://inex.mpi-inf.mpg.de/static/proceedings/INEX2005-preproceedings.pdf).
  3. 통과문은 연속 요소 여러 개로 덮어야 한다 — [Itakura & Clarke 요약](https://e.humanities.uva.nl/publications/2007/trot_repo07.pdf).
  4. ArtRank·Multiplication이 Article·Element 둘 다를 RiC에서 이겼다 — [UvA 2008](https://inex.mpi-inf.mpg.de/static/proceedings/INEX2008-preproceedings.pdf).
  5. 문장보다 짧은 요소 제거는 무손실 또는 이득 — [Sigurbjörnsson](https://staff.fnwi.uva.nl/m.derijke/wp-content/papercite-data/pdf/sigurbjornsson-phd-thesis-2006.pdf).
  6. 1,000자 예산에서 상위 문서 앞부분이 char prec 0.3435 — [INEX 2010 개요](https://inex.mpi-inf.mpg.de/static/proceedings/INEX2010-preproceedings.pdf).

### Inferences
(모두 우리 데이터에서 검증되지 않은 제안이다. 사용자 규칙상 실행 전에 허락이 필요하다.)
- **A. 올라가기 조건 바꾸기(IBM식 비율 + max).** "부모 안 잎 평균 유사도 ≥ anchor−0.05" 대신 두 조건을 쓴다. ① 부모 안 잎 중 "좋은 잎"(예: 상위 k 또는 anchor−δ 이상)의 **비율**이 임계를 넘으면 올라간다. ② 좋은 잎이 한 자식에 몰려 있으면 그 자식에서 멈춘다. 평균은 비슷하지 않은 근거 세부에 끌려 내려가지만, 비율·max는 덜 그렇다.
- **B. 부모 대신 형제 범위 넓히기.** 앵커 잎에서 같은 부모 안의 좌우 형제를 예산이 허락하는 만큼 연속으로 붙인다. 이것이 "연속 요소 범위"이다. 최소 감싸는 노드가 예산보다 큰 66% 질문에서 부모 전체를 못 넣는 문제를 직접 겨냥한다. 넓히는 방향은 문서 순서로 하고, BEP처럼 앞쪽 우선도 고려한다.
- **C. 영역 우선 배분(fetch & browse).** 먼저 영역(최상위 절/큰 노드)을 소수만 고르고(영역 점수 = 영역 안 최고 잎 점수, 또는 영역 임베딩 점수와의 곱), 예산을 그 영역들 안에서만 쓴다. 단, 사용자가 이미 "영역 채우기"에 실패했다. 차이를 두려면 영역 안 선택을 유사도가 아니라 구조(진입점부터 연속, 형제 범위)로 해야 할 것이다.
- **D. "몇 단계 위가 정답인가" 사전분포.** Ramírez처럼 개발 세트에서 "최상위 잎 → 근거 전체를 덮는 최소 노드까지 몇 단계인가"를 노드 깊이/크기별로 세어 올라가기 기본값으로 쓴다. 학습이 아니라 집계이고, 데이터셋별로 다를 것이다.
- **E. 평가 정렬.** INEX의 교훈은 지표가 전략 순위를 크게 바꾼다는 것이다(F vs T2I 상관 0.488). 우리 비교(LLM 기준선 HiChunk+Auto-Merge 대비)에서도 근거 F1/재현율 중 무엇을 최우선으로 볼지 먼저 고정하지 않으면, INEX식 "정밀 선택" 아이디어가 재현율 지표에서는 손해로 보일 수 있다.
- 이식 한계: INEX 결과는 BM25/LM 어휘 점수, 위키(짧은 문서, 관련 텍스트가 앞쪽)와 IEEE 논문 기준이며, 소비자는 사람(읽기 노력)이었다. 우리는 조밀 임베딩, 긴 문서, LLM 소비자다. 특히 "문서 시작이 최적 진입점"이라는 결과는 위키 특성이라고 저자들이 직접 밝혔다.

### Gaps
- INEX에서 조밀 임베딩이나 LLM 하류 과제로 이 전략들을 검증한 연구는 이번 조사 범위(2005–2010)에 없다.
- 토큰 예산 아래 "노드 선택 = 배낭 문제"로 정식화해 INEX 데이터로 비교한 연구는 찾지 못했다(사용자의 gain/cost 탐욕 실패와 직접 비교할 문헌 없음).
