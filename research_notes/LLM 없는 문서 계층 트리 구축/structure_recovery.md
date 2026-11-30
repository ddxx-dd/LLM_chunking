# 구조가 없거나 깨진 문서에서 제목 계층(heading hierarchy) 복원 — 값싼 신호·모델·벤치마크·RAG 영향

작성: 2026-11-18. 원문 PDF를 직접 읽은 것은 DocHieNet(EMNLP 2024), HRDoc(AAAI 2023), StruNRAG(ACL Findings 2026) 세 편이다. 나머지는 초록이나 HTML 페이지, 검색 요약을 바탕으로 했고, 그런 항목에는 [미검증] 또는 [2차 출처]를 붙였다.

---

## 1. PDF/평문에서 제목 검출·계층 복원: 주요 데이터셋·모델과 정확도

### Takeaway
레이아웃 정보를 쓰는 중소형 모델(DHFormer, DSPS)은 논문(HRDoc)처럼 형식이 비슷한 문서에서 관계 F1 93~99를 낸다. 하지만 여러 종류가 섞인 문서(DocHieNet)에서는 F1 77.8 / TEDS 57.6에 그친다. 규칙 기반 DocParser는 같은 조건에서 F1 23 / TEDS 6.8로 크게 무너진다. "값싼 규칙"만으로는 다양한 문서에서 계층을 제대로 복원하지 못한다는 것이 공통 결론이다.

### Cited Findings
- **DocHieNet (EMNLP 2024, Xing 외, Zhejiang Univ.·Alibaba)**: 다중 페이지 문서 1,673개, 15,610쪽, 영어·중국어, 여러 문서 종류로 구성되며 교차 페이지 관계 비율은 37.4%이다. 기존 데이터셋 크기는 arXivdocs 362쪽, HRDoc 2,500개 문서(ACL/arXiv 논문만), E-Periodica 542쪽이다. 원문 표현: "most existing datasets are small-scale, or contain documents of only a single type". — [ACL Anthology](https://aclanthology.org/2024.emnlp-main.65/)
- DocHieNet 표 2(관계 F1 / TEDS)는 아래와 같다. — [ACL Anthology PDF](https://aclanthology.org/2024.emnlp-main.65.pdf)
  - DocParser(규칙 기반, Rausch 2021): arXivdocs 58.14/29.11, HRDS 56.84/28.71, HRDH 47.36/22.39, E-Periodica 35.20/18.67, **DocHieNet 23.31/6.81**
  - DSG(BiLSTM, Rausch 2023): DocHieNet 53.51/33.90
  - DSPS(Ma 2023): HRDS TEDS 81.74, HRDH 69.71
  - DHFormer(제안): arXivdocs 98.45/95.04, HRDS 99.34/98.69, HRDH 93.40/89.14, E-Periodica 92.53/84.85, **DocHieNet 77.82/57.64**
- 같은 논문에서 기존 연구를 이렇게 요약한다: "Previous works employ heuristic rules (Rausch et al., 2021) and LSTM networks (Rausch et al., 2023) for their efficiency with lengthy inputs." — [ACL Anthology](https://aclanthology.org/2024.emnlp-main.65.pdf)
- **텍스트 전용 인코더로도 상당 부분이 복원된다** (DocHieNet 표 4, DHFormer 인코더 교체 실험): XLM-RoBERTa(텍스트만) F1 69.13 / TEDS 50.61, BROS 74.10/53.39, LayoutLMv3 75.83/56.40, GeoLayoutLM 77.82/57.64. 레이아웃 사전학습을 더하면 F1이 약 +8.7 오른다. — [ACL Anthology PDF](https://aclanthology.org/2024.emnlp-main.65.pdf)
- DocHieNet에서 DHFormer는 GPT-4-turbo(ICL)와 미세조정한 Llama2보다 관계 F1이 높았고, 문서가 길어져도 성능이 거의 떨어지지 않았다(그림 5. 수치는 그래프로만 제시됨). 영어와 중국어 결과는 각각 F1 78.13/76.92, TEDS 58.02/56.53이다(표 10). — [ACL Anthology PDF](https://aclanthology.org/2024.emnlp-main.65.pdf)
- 레이아웃 분석기(CenterNet)의 예측 블록을 입력으로 쓰는 end-to-end 설정에서는 HRDS/HRDH TEDS가 98.69/89.14에서 94.32/86.87로 내려간다(표 5). 상류 분할 오류가 그대로 계층 오류로 이어진다는 뜻이다. — [ACL Anthology PDF](https://aclanthology.org/2024.emnlp-main.65.pdf)
- **HRDoc / DSPS (AAAI 2023, Ma 외, USTC·iFLYTEK)**: 문서 2,500개, 의미 단위 약 200만 개, 줄 단위로 14개 클래스(Title, Section, First-Line, Para-Line 등)와 부모·관계(Contain/Connect/Equality) 주석이 있다. — [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/25277), [arXiv 2303.13839](https://arxiv.org/abs/2303.13839v1)
- HRDoc 표 2(STEDS, Micro 기준): DocParser는 HRDoc-Simple 0.2361, Hard 0.1873이다. DSPS는 모듈을 하나씩 넣을수록 0.6149, 0.6636, 0.6830으로 오르고 전체 구성에서 **0.8143(Simple) / 0.6903(Hard)**이다. 부모 탐색을 같은 페이지로 제한하면 Simple 0.6482로 떨어진다. 원문: "both semantic and visual modalities are crucial for the DSPS model". — [arXiv PDF](https://arxiv.org/pdf/2303.13839v1.pdf)
- **텍스트만 쓴 분류기도 Section 검출은 거의 해낸다** (HRDoc 표 1, 의미 단위 분류 F1): Sentence-BERT(T3, 줄 텍스트만 사용)의 Section F1은 Simple 97.30, Hard 94.26이다. 멀티모달 DSPS 인코더(T4)는 99.60 / 96.06, 시각 정보만 쓴 ResNet+RoIAlign(T2)은 37.09 / 33.66이다. 원문: "the visual clue may be harmful when facing visually similar units". — [arXiv PDF](https://arxiv.org/pdf/2303.13839v1.pdf)
- HRDoc 관련연구에서 Tuarob 외(2015)를 이렇게 소개한다: "listed several position-related rules and used a random forest algorithm to determine whether one text line is a section name or not. With all sections detected, a set of regular expressions and rule-based strategies were used to recover the hierarchical structure of sections." — [arXiv PDF](https://arxiv.org/pdf/2303.13839v1.pdf)
- **Tuarob, Mitra, Giles (ICDAR 2015)** "A hybrid approach to discover semantic hierarchical sections in scholarly documents": 섹션 경계 검출 F 92.38%, 표준 섹션 인식 정확도 96%, 섹션 위치 결정 정확도 95.51%. [2차 출처: 초록 요약. 원문은 직접 확인하지 못함] — [PSU Pure](https://pure.psu.edu/en/publications/a-hybrid-approach-to-discover-semantic-hierarchical-sections-in-s/)
- **Heading Hierarchy Reconstruction with Level-Wise Multimodal Memory** (arXiv 2610.18238, 2026-10, 동료심사 전): 전체 벤치마크 Micro-STEDS는 PaddleX(규칙: 텍스트·번호 패턴·bbox 높이·읽기 순서) **49.60**, MinerU(제목 텍스트를 LLM이 정렬) 76.66, Pseudo-ToC 81.03, Dynamic Chunking 82.71, 제안 VLM 88.68, 제안 방법을 Qwen3.5-0.8B로 SFT한 버전 85.32이다. 이미지를 뺀 텍스트(+bbox) 버전은 83.47로, Comp-HRDoc 91.23, DocHieNet 70.96, MPDocBench-Parse 66.78, CLDoc-HHRBench 86.71이다. 새 벤치마크 CLDoc-HHRBench는 문서 250개, 11,212쪽, 10종이다. [HTML 요약으로 확인, 미검증] — [arXiv 2610.18238](https://arxiv.org/html/2610.18238v1)
- **HiPS** (arXiv 2509.00909, 2025-08, 동료심사 전): 법학 교과서 PDF 49권, 제목 9,812개를 대상으로 제목 검출, 레벨 할당, 경계 할당의 3단계를 다룬다. Docling과 GROBID는 **레벨 1 제목만 출력**해서 계층 분석에서 제외되었다. 레벨 할당에서는 PDF 목차(outline) 기반 PageParser의 트리 편집 거리가 가장 낮았다. 원문 인용: "difficult to use only rule-based approaches to detect headings, since there may be no reliable pattern", "the TOC-based PageParser can only get as good as the TOC metadata are". 수치는 그림에만 있어 확인하지 못했다. — [arXiv 2509.00909](https://arxiv.org/html/2509.00909v1)
- **ToC 추출 계열**: ICDAR Book Structure Extraction 대회(2009/2011/2013)는 디지털화한 책에서 목차를 만드는 과제였다. 2013년 정답셋은 967권이다. Wu, Mitra, Giles(ICDAR 2013)는 목차 검출, 목차 항목 파싱, 본문 페이지 연결의 3단계 규칙 방식을 썼다. FinTOC 공유과제(2019, 2021)는 금융 투자설명서의 목차 추출을 다룬다. Hu 외(arXiv 2212.02896)는 HierDoc 데이터셋과 Multimodal Tree Decoder를 내놓았고, 스스로 "first deep learning based method for ToC extraction"이라고 주장한다. — [ICDAR 대회 페이지](https://pageperso.univ-lr.fr/antoine.doucet/StructureExtraction/), [Wu 외 2013](https://clgiles.ist.psu.edu:443/pubs/ICDAR2013-ToC.pdf), [FinTOC 2021](https://preview.aclanthology.org/fix_video/2021.fnp-1.21.pdf), [arXiv 2212.02896](https://arxiv.org/pdf/2212.02896.pdf) [초록·검색 요약 수준, 세부 수치 미검증]
- **Docling의 제목 레벨 추론** (공식 문서): 신호를 다음 우선순위로 쓴다. ① PDF 북마크/outline(`use_bookmarks`, 제목·페이지 매칭 임계값 0.8) ② 번호 체계(`use_numbering`: PART/CHAPTER/ARTICLE, 로마·아라비아 숫자, 1.2.3 형식, 괄호 문자) ③ 시각 스타일(`use_style`: 글자 높이 중앙값 순위, 허용 오차 0.05, 굵기·기울임·대문자로 동점 처리. 스캔 문서는 글자 크기만 사용). 이 기능은 기본으로 꺼져 있다. 원문: "a wrong level is worse than a missing one for pipelines already tuned around flat headings". 정확도 수치는 공개하지 않는다. — [Docling heading levels](https://docling-project.github.io/docling/usage/heading_levels/)
- Docling 사용자들이 Markdown 출력에서 모든 제목이 `##`로 평평해진다고 보고했다. — [GitHub discussion #1170](https://github.com/docling-project/docling/discussions/1170)
- **HiChunk / HiCBench** (arXiv 2509.11552, ACL 2026 long): 미세조정한 LLM(Qwen3-4B)으로 청크 경계와 그 계층 레벨을 예측하고, 질의 시점에 Auto-Merge로 합친다. HiCBench는 OHRBench 문서에 다중 레벨 청크 경계를 사람이 주석했다. T1(Qwen3-32B)에서 HiChunk+AM의 근거 재현율은 81.03%, 고정 200토큰은 74.06%이다. [2차 요약(alphaXiv) 수치, 미검증] — [arXiv 2509.11552](https://arxiv.org/abs/2509.11552), [ACL Anthology](https://preview.aclanthology.org/ingest-acl/2026.acl-long.1372/)

### Inferences
- 규칙 기반 DocParser가 DocHieNet에서 TEDS 6.8, PaddleX 규칙이 STEDS 49.6에 그쳤다. 다양한 문서에 쓸 범용 규칙 복원기는 "제목 검출"은 그럭저럭 해내도 "레벨·부모"를 맞히는 데는 약하다고 보는 것이 타당하다.
- 반대로 HRDoc에서 Sentence-BERT의 Section F1이 94~97이고, DocHieNet에서 텍스트 전용 XLM-R의 관계 F1이 69이다. 그러니 "제목 여부" 판정은 작은 텍스트 분류기로도 충분하고, 어려운 부분은 레벨/부모 결정이다.
- 레벨을 정할 때 가장 믿을 만한 값싼 신호는 PDF outline(목차 메타데이터)이고 그다음이 번호 체계이다(Docling의 우선순위, HiPS의 TOC 기반 1위). 다만 outline 품질에 상한이 묶인다.

### Gaps
- GROBID, MinerU, Nougat, Docling의 **제목 레벨 정확도를 같은 벤치마크에서 비교한 수치**는 찾지 못했다. HiPS에 그림 형태로만 있고, Docling과 GROBID는 레벨 1만 출력한다고 되어 있다.
- "MultiHop TOC"라는 이름의 논문은 찾지 못했다.
- Tuarob 2015 원문의 계층 복원 정확도 세부 수치는 직접 확인하지 못했다.

---

## 2. 순수 텍스트 신호(번호 깊이, 로마자·문자 열거, 대문자, 줄 길이, 구두점)의 한계

### Takeaway
번호 패턴과 짧은 줄 같은 텍스트 휴리스틱만 따로 떼어 정확도를 정량화한 논문은 찾지 못했다. 실무 도구(Docling, kreuzberg, PaddleX)는 이 신호들을 우선순위 규칙으로 쓰고, 논문들은 대체로 "패턴이 없는 문서에서는 규칙이 무너진다"고 질적으로 지적한다.

### Cited Findings
- Docling은 번호가 깔끔하고 서체가 들쭉날쭉한 문서에는 `use_style=False`를 권한다. 번호가 없는 디자인 보고서는 전적으로 스타일에 의존한다고 설명한다. — [Docling heading levels](https://docling-project.github.io/docling/usage/heading_levels/)
- kreuzberg(PDF→Markdown, Rust)는 글자 크기 군집화와 섹션 번호 접두어 검사를 함께 쓴다. 번호가 붙은 문단을 레벨 2로 올리고 코드 블록은 제외한다. — [docs.rs kreuzberg classify.rs](https://docs.rs/crate/kreuzberg/4.3.8/source/src/pdf/markdown/classify.rs)
- Microsoft 특허 US10885282 "Document heading detection"은 서식, 구문, 의미 특징으로 제목 여부를 분류한다. 그다음 회귀로 얻은 "강도" 값을 군집화해 레벨을 정한다(특허라 평가 수치 없음). — [Google Patents](https://patents.google.com/patent/US10885282)
- Budhiraja & Mago, "A Supervised Learning Approach For Heading Detection" (arXiv 1809.01477): PDF 추출 텍스트에서 지도학습으로 제목을 검출한다. 특징과 수치는 확인하지 못했다. [미검증] — [arXiv 1809.01477](https://arxiv.org/pdf/1809.01477)
- HiPS 원문: "This makes it difficult to use only rule-based approaches to detect headings, since there may be no reliable pattern". "metadata alone is often insufficiently reliable for accurately assessing structural depth". — [arXiv 2509.00909](https://arxiv.org/html/2509.00909v1)
- PaddleX 규칙(텍스트·번호 패턴·bbox 높이·읽기 순서)은 계층 복원 Micro-STEDS 49.60을 기록했다. 같은 벤치마크에서 텍스트만 쓰는 LLM 정렬(MinerU)은 76.66이다. [미검증] — [arXiv 2610.18238](https://arxiv.org/html/2610.18238v1)
- "Table-Of-Contents generation on contemporary documents"(arXiv 1911.08836)는 평문으로 바꾸면 내부 구조가 사라진다고 지적한다. 이미지, 머리말, 꼬리말은 미리 정한 휴리스틱으로 버린다. — [ar5iv 1911.08836](https://ar5iv.arxiv.org/html/1911.08836)

### Inferences
- PaddleX 49.6과 DocParser 6.8을 보면, 번호와 크기 규칙만 쓰는 방법은 다양한 문서에서 계층 정확도의 하한선 수준이다. 번호가 일관된 문서(법령, 표준, 논문)에서는 번호 깊이(1.2.3)가 레벨을 거의 바로 알려 주지만, 번호가 없는 문서에서는 레벨 신호가 사라진다.
- 레벨을 문서 안에서 상대적으로 정하는 방식(Docling: 등장한 스타일을 순위화해 연속 레벨로 압축)은 문서마다 다른 서체 관행을 흡수하는 값싼 방법이다.

### Gaps
- 번호, 대문자, 줄 길이, 구두점 등 **신호별 기여도를 어블레이션으로 정량화한 논문은 찾지 못했다.** 직접 실험해야 할 부분이다.

---

## 3. 자기지도·약지도 학습으로 제목 위치·레벨 학습

### Takeaway
제목이 있는 문서(PDF outline, LaTeX 원문, docx 스타일)를 자동 정답으로 쓰는 "원격 지도(distant supervision)"가 사실상 표준 데이터 구축 방식이다. 다만 순수 자기지도 방식의 제목 레벨 학습 논문은 이번 조사에서 확인하지 못했다.

### Cited Findings
- HiPS는 PDF outline 메타데이터로 정답을 만들고 사람이 교정했다(제목 9,812개). — [arXiv 2509.00909](https://arxiv.org/html/2509.00909v1)
- Docling은 PDF outline을 "authoritative" 신호로 쓰고, outline과 확실히 매칭되면 리스트 항목을 제목으로 올리기도 한다. 이 매칭 방식은 그대로 약지도 라벨 생성기로 쓸 수 있다. — [Docling heading levels](https://docling-project.github.io/docling/usage/heading_levels/)
- 2610.18238은 소형 모델(Qwen3.5-0.8B)을 SFT해 Micro-STEDS 85.32를 얻었다. 대형 VLM(88.68)과 차이가 3.4점이다. 작은 모델로도 레벨 추론이 꽤 된다는 증거지만 생성형 모델이다. [미검증] — [arXiv 2610.18238](https://arxiv.org/html/2610.18238v1)

### Inferences
- 현재 프로젝트의 docx 코퍼스는 스타일(Heading 1~n)이 살아 있는 문서가 많을 것이다. 이 스타일을 정답으로 삼아 "스타일을 지운 평문"에서 레벨을 복원하는 작은 분류기(텍스트 특징 + 문장 임베딩)를 학습·평가하는 실험을 값싸게 설계할 수 있다(추정, 미검증).

### Gaps
- 제목 레벨 추론을 자기지도로 학습한 논문(예: 마스킹한 제목 복원)은 찾지 못했다.

---

## 4. 파서·구조 노이즈가 RAG(특히 구조 기반 청커)에 미치는 영향

### Takeaway
OCR·파서 노이즈가 검색 성능을 떨어뜨린다는 근거는 탄탄하다(OHRBench, StruNRAG). 하지만 **"제목이 깨지면 구조 기반 청커가 얼마나 손해를 보는가"를 직접 측정한 벤치마크는 찾지 못했다.** 간접 증거는 "구조 인식 청커는 레이아웃을 보존하는 파서와 함께 쓸 때만 단순 분할에 근접한다"는 정도이다.

### Cited Findings
- **OHRBench** ("OCR Hinders RAG", ICCV 2025): 문서 이미지 8,561장, 7개 도메인, QA 8,498쌍. 노이즈를 Semantic Noise(인식 오류)와 Formatting Noise(요소 표현 방식 불일치)로 나눈다. 원문 취지: Semantic Noise가 검색과 LLM에 더 일관되게 큰 영향을 준다. "none of the current OCR solutions" 중 고품질 RAG 지식베이스 구축에 충분한 것은 없다. — [arXiv 2412.02592](https://arxiv.org/html/2412.02592v1), [ICCV 2025](https://mlanthology.org/iccv/2025/zhang2025iccv-ocr/)
- OHRBench는 청킹을 1024토큰으로 고정했기 때문에 청킹과 파서 품질의 상호작용은 보지 않는다. [Evidence Units 논문의 서술, 2차 출처] — [arXiv 2604.00500](https://arxiv.org/html/2604.00500)
- **StruNRAG** (ACL Findings 2026, Gao 외, Tongji): 영어·중국어 QA 2,132쌍에 구조 노이즈 3종(줄 삽입, 문단 교차, 줄 교차)을 주입한다. 원문: "while structural distortions consistently degrade retrieval performance, the generation stage exhibits unexpected robustness". 표 4의 BGE-M3 검색 LCS는 다음과 같다. 영어(NYT) 문단 교차는 GT 51.83에서 노이즈 42.52로, 중국어(PD) 문단 교차는 72.16에서 54.93으로 떨어진다. 줄 삽입만 넣으면 하락폭이 작다(중국어 69.80→69.03). **제목·계층 노이즈는 다루지 않는다.** — [ACL Anthology PDF](https://aclanthology.org/2026.findings-acl.955.pdf)
- **Empirical Evaluation of PDF Parsing and Chunking for Financial QA with RAG** (arXiv 2604.12047, ACM DOI 있음): 검색 요약에 따르면 pdfplumber와 단순 분할 조합이 앞섰다. 구조 인식 청커는 레이아웃 보존 파서와 짝지을 때만 근접했고 여전히 MRR 1~5점 뒤졌다. [초록에는 수치가 없음. 2차 요약이라 미검증] — [arXiv 2604.12047](https://arxiv.org/abs/2604.12047)
- 실무 벤치마크(제목 20개, 4쪽 PDF): 7개 라이브러리 중 5개가 제목을 하나도 찾지 못했다. Docling은 20개, Unstructured는 19개를 찾았다(Unstructured 기본 모드는 207개를 보고함). 표본이 작아 일화 수준이다. — [Enablerminds 블로그](https://enablerminds.ai/a-real-benchmark-of-document-parsing-libraries-and-their-capabilities-for-rag-based-ai-applications/)
- Evidence Units(arXiv 2604.00500)는 Docling 내장 청커가 추론된 섹션 트리를 따르기 때문에 Docling이 페이지 파싱에 실패하면 출력이 없다고 지적한다. — [arXiv 2604.00500](https://arxiv.org/html/2604.00500)
- 업체 블로그(가중치 낮음): 제목이 평평해지면 "undifferentiated pile of similar-weight chunks"가 되어 섹션 단위 검색이 작동하지 않는다고 주장한다. — [Nutrient blog](https://www.nutrient.io/blog/best-pdf-parsers-for-rag/)
- HiCBench는 OHRBench 문서 위에 사람이 계층 청크 경계를 주석했으므로 "정답 구조 대비 예측 구조" 비교의 틀로 쓸 수 있다. — [arXiv 2509.11552](https://arxiv.org/abs/2509.11552)

### Inferences
- 구조 기반 청커(이 프로젝트의 section_struct, StructClimb)의 성능은 상류 제목 검출과 레벨 품질에 묶여 있다. DocHieNet 표 5에서 상류 레이아웃 오류만으로 TEDS가 2~4점 떨어진 것처럼, 구조 오류가 청크 경계로 전파될 가능성이 크다(추정).
- "제목 깨짐 → 구조 청커 손해"를 정량화한 선행연구가 없다. 그래서 정답 구조(docx 스타일)와 복원 구조(평문에서 규칙 또는 작은 분류기로 복원)를 같은 청커에 넣고 검색 지표 차이를 재는 어블레이션은 신규성 있는 기여가 될 수 있다(추정).
- Docling이 "틀린 레벨이 없는 레벨보다 나쁘다"며 레벨 추론을 기본으로 꺼 둔 것은, 구조 청커에 틀린 깊이를 주는 것보다 평평한 제목을 주는 편이 안전할 수 있다는 실무 판단으로 읽힌다(검증되지 않은 설계 주장).

### Gaps
- "Parsers break"나 ProSA라는 이름의 논문은 이번 검색 범위에서 확인하지 못했다. InduOCRBench도 확인하지 못했다.
- HiCBench 논문 안에 구조 노이즈를 분석한 대목이 있는지는 원문을 확인하지 못했다.
- 제목 레벨 오류율과 RAG 검색 지표의 용량-반응 관계를 보고한 연구는 찾지 못했다.
