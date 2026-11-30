# 문서 파싱·OCR·레이아웃 견고성과 다운스트림 RAG 청킹 (한계·향후 과제 중심)

조사일: 2026-11-18. 출처는 주로 arXiv HTML 전문, GitHub README, Docling 문서입니다. 인용문은 WebFetch 결과에 원문 그대로 나온 문장만 옮겼고, 40단어 이하입니다. 요약으로만 확인한 내용은 **[미검증: 요약만]**으로 표시했습니다.
참고: WebFetch는 소형 모델이 원문을 추출해 주는 방식입니다. 그래서 인용문의 글자 하나하나까지는 PDF 원문과 다시 대조하지 않았습니다. 논문에 그대로 옮길 인용은 원문에서 한 번 더 확인할 것을 권합니다.

## Q1. 파서·형식·구조 오류가 검색과 청킹에 어떤 영향을 주는가 (논문에 적힌 내용)

### Takeaway
OCR·파서 오류는 RAG 성능을 크게 떨어뜨립니다(OHRBench: 의미 잡음에서 대부분의 검색기·LLM이 약 50% 하락). WER/CER이 낮아도 구조가 깨지면 검색이 실패한다는 보고도 일관됩니다(InduOCRBench, ProSA). 다만 이 논문들은 모두 **청킹을 하나로 고정**해 두고 실험합니다(고정 1024토큰, HTML 트리 경계, 블록 단위 청킹 등). 그래서 "파서 오류가 청커별로 다르게 작용하는가"는 이 논문들에서 측정되지 않았습니다.

### Cited Findings
- **OHRBench** (arXiv 2412.02592, ICCV 2025): 의미 잡음(Semantic Noise)은 "results in nearly a 50% performance decline for most retrievers and LLMs." (§4.3.1) — [arXiv HTML](https://arxiv.org/html/2412.02592); 학회판 [CVF](https://openaccess.thecvf.com/content/ICCV2025/papers/Zhang_OCR_Hinders_RAG_Evaluating_the_Cascading_Impact_of_OCR_on_ICCV_2025_paper.pdf)
- OHRBench: "Formatting Noise primarily affects multimodal questions." (§4.3.1) 그리고 "Semantic Noise significantly affects each stage of RAG and the entire system." (§4.3.2) — [arXiv HTML](https://arxiv.org/html/2412.02592)
- OHRBench의 청킹 설정은 하나로 고정입니다: "The default chunk size is 1024 with no overlap." (§4.1) 청킹 방식을 바꿔 가며 비교한 실험은 없습니다. — [arXiv HTML](https://arxiv.org/html/2412.02592)
- OHRBench는 더 큰 LLM일수록 형식 잡음에 강하다고 보고합니다(§4.3.4). 의미 잡음은 모든 검색기·LLM을 떨어뜨립니다. **[미검증: 요약만]** — [arXiv HTML](https://arxiv.org/html/2412.02592)
- OHRBench는 표를 HTML로 표현하면 검색에서 Markdown·LaTeX보다 성능이 낮다고 보고합니다(형식 민감도 결과). **[미검증: 검색 요약만]** — [CVF PDF](https://openaccess.thecvf.com/content/ICCV2025/papers/Zhang_OCR_Hinders_RAG_Evaluating_the_Cascading_Impact_of_OCR_on_ICCV_2025_paper.pdf)
- **InduOCRBench** "When Good OCR Is Not Enough" (arXiv 2605.00911; Lin Sun 외, Beijing Qiyuan Technology/Qihoo360). Abstract: "structural and semantic errors can cause substantial retrieval failures even when WER/CER remains low." — [arXiv HTML](https://arxiv.org/html/2605.00911)
- InduOCRBench §3.3 "The OCR-RAG Disconnect": "conventional OCR metrics measure only lexical preservation while ignoring the retention of semantic carriers" — [arXiv HTML](https://arxiv.org/html/2605.00911)
- InduOCRBench §3.4 "Contextual Redundancy Enables Compensation Only With Structural Coherence": "OCR errors affecting structural coherence are often harder to compensate for" — [arXiv HTML](https://arxiv.org/html/2605.00911)
- InduOCRBench의 청킹은 HTML 트리 경계로 고정입니다. 청크를 "only at natural boundaries implied by the HTML tree structure"에서만 나눕니다(Appendix D.2). — [arXiv HTML](https://arxiv.org/html/2605.00911)
- **ProSA** "How Do Document Parsers Break?" (arXiv 2605.19309; Yue Chen 외). Introduction: 파서 구조 오류는 "can propagate as corrupted context, misaligned evidence, and unreliable downstream predictions." 또 "a dropped line may remove answer-bearing evidence or corrupt retrieval/QA context" — [arXiv HTML](https://arxiv.org/html/2605.19309)
- ProSA §5.2.2 (Downstream Impact): "downstream failure follows structural interaction rather than footprint alone". 검색 설정은 "uses the same block-aware chunking across all conditions." 즉 청킹을 고정했습니다. — [arXiv HTML](https://arxiv.org/html/2605.19309)
- **Evidence Units** (arXiv 2604.00500; Yeonjee Han, KT GenApp Tech; 2026-04-01, 학회 표기 없음): "Without normalization, chunking algorithms must be rewritten for each parser". 또 "Different parsers produce not merely different label strings", "OCR errors corrupt text embeddings, reducing Phase B semantic matching quality" — [arXiv HTML](https://arxiv.org/html/2604.00500)
- Evidence Units는 **같은 문서(OmniDocBench v1.0, 쓸 수 있는 1,340쪽, QA 1,551개)**를 GT·MinerU·Docling 세 출력으로 나눠 청킹·검색을 비교했습니다. Avg LCS 결과(요소 단위 → EU)는 GT 0.5006→0.8068, MinerU 0.4916→0.7624, Docling 0.4376→0.7307입니다. Recall@1(GT)은 0.1502→0.5113입니다. 헤드라인 문장: "EU-based chunking improves retrieval LCS by +0.31 over element-level chunking" — [arXiv HTML](https://arxiv.org/html/2604.00500)
- **MultiDocFusion** (arXiv 2604.12352; Shin·Park·Park·Seo·Lim). Intro: "OCR artifacts further exacerbate this issue by introducing noise and misalignments in the extracted text". DP 모델(DETR/DiT/VGT)과 OCR(EasyOCR/Tesseract/TrOCR)을 바꿔 가며 실험했고 §5.4(2)에서 "MultiDocFusion consistently achieved the highest performance (avg 0.4949)"라고 씁니다. 또 "Even with TrOCR, where the overall performance was lower, MultiDocFusion maintained a relatively high score". — [arXiv HTML](https://arxiv.org/html/2604.12352)
  - 참고: 과제 설명에는 "EMNLP 2025"로 되어 있습니다. 그런데 확인한 arXiv 페이지(v1, 2026-04-14)에는 학회 표기가 보이지 않았습니다. 학회 정보는 확인하지 못했습니다.
- **PDF 파서 비교 연구** (arXiv 2410.09871; Adhikari & Agarwal): 다운스트림 RAG·청킹 영향은 분석하지 않습니다. 동기 문장으로 "Paragraph integrity: Text flow can be disrupted by embedded formulas or images."가 있습니다. — [arXiv HTML](https://arxiv.org/html/2410.09871)
- **Docling Technical Report** (arXiv 2408.09869): 다른 PDF 라이브러리의 "poor speed or unrecoverable quality issues, such as merged text cells across far-apart text tokens or table columns"를 지적합니다(§3.1). pypdfium 백엔드는 "will come at the expense of worse quality results, especially in table structure recovery."라고 씁니다. — [arXiv HTML](https://arxiv.org/html/2408.09869)
- **Docling 청커 문서**: HierarchicalChunker는 "one chunk for each individual detected document element"를 만듭니다. HybridChunker는 그 결과를 토크나이저 기준으로 나누고(split) 합칩니다(merge, `merge_peers`는 같은 heading·caption일 때만). 문서에 파싱 품질 의존성 언급은 없습니다. 하지만 두 청커 모두 DoclingDocument 구조를 그대로 따르므로, 구조 오류가 청크 경계에 직접 전파되는 설계입니다(추론). — [Docling Chunking](https://docling-project.github.io/docling/concepts/chunking/)
- **SCAN** (arXiv 2505.14381; Ueda 외, NEC): 페이지를 주제 단위의 굵은 영역(semantic box)으로 나누는 레이아웃 분석입니다. OHR-Bench(영어)와 BizMMRAG·Allganize(일본어)에서 텍스트 RAG +2.7~9.4점, 시각 RAG +5.6~10.4점을 보고합니다. 한계로는 공간 배치만 보므로 떨어져 있지만 논리적으로 이어진 내용을 묶지 못하고, 학습 데이터가 주로 일본어라는 점을 듭니다. **[미검증: 요약만 — 페이지에 프롬프트 주입성 문구가 있어 추출기가 원문 인용을 거부함]** — [arXiv HTML](https://arxiv.org/html/2505.14381)
- **금융 PDF 파싱×청킹 실증 연구** (arXiv 2604.12047, ACM DOI 10.1145/3786583.3786911; El Bachyr 외): PDF 파서 6종 × 청킹 6종 × overlap을 금융 QA 2개(새 벤치마크 TableQuest 포함)에서 비교했습니다. 검색 요약에 따르면 pdfminer·pdfplumber가 평균 MRR이 높고 "greatest robustness to chunking strategy"를 보였습니다. 또 "Parser–chunker synergy matters"라는 절 제목이 있다고 합니다. **[미검증: 검색 요약만 — HTML 404, abs 페이지는 초록 요약만 확인]** — [arXiv abs](https://arxiv.org/abs/2604.12047), [ACM](https://dl.acm.org/doi/10.1145/3786583.3786911)

### Inferences
- 오류 유형을 나눠 보면 이렇습니다. ① 글자·의미 잡음은 대부분 임베딩 품질을 깎습니다(OHRBench, Evidence Units). ② 구조 잡음(줄 누락, 읽기 순서, 블록 병합)은 근거를 빠뜨리거나 문맥을 뒤섞습니다. 구조를 따라 경계를 정하는 청커(Docling Hierarchical/Hybrid, HTML 트리 청킹, 블록 단위 청킹)는 ②에 그대로 노출될 가능성이 높습니다.
- Evidence Units 표에서 GT→Docling 하락폭은 요소 단위 청킹이 0.063, EU가 0.076입니다. 구조 기반 청커가 기준선보다 절대 성능은 높아도 **파서 간 차이(일관성)**가 줄지는 않았습니다. 논문 자체 표의 수치로 직접 계산한 것이며, 논문은 이 해석을 하지 않습니다.

### Gaps
- OmniDocBench(CVPR 2025)와 READoc 원문의 "다운스트림 RAG 영향" 부분은 이번에 읽지 못했습니다(도구 호출 한도).
- 금융 PDF 연구(2604.12047)의 본문 수치·인용은 확보하지 못했습니다.

## Q2. 파싱 오류에 견고한 청킹을 명시적으로 요구하는가 / 파서에서 고칠 것인가, 다운스트림이 견고해야 하는가

### Takeaway
"파싱 오류에 견고한 **청킹**"을 직접 향후 과제로 적은 논문은 찾지 못했습니다. 가장 가까운 표현은 OHRBench 결론의 "OCR noise-resistant RAG systems"와 "noise robust models"입니다. 입장은 갈립니다. InduOCRBench와 PDF 파서 비교 연구는 **파서/OCR 쪽 개선**에 무게를 둡니다. OHRBench는 양쪽 모두를 말합니다. Evidence Units와 MultiDocFusion은 **다운스트림 구조화(청킹)를 파싱과 직교하는 축**으로 봅니다. ProSA는 진단만 하고 수리는 범위 밖이라고 명시합니다.

### Cited Findings
- OHRBench §5 Conclusion: "will advance the development of OCR solutions tailored for RAG and OCR noise-resistant RAG systems." — [arXiv HTML](https://arxiv.org/html/2412.02592)
- OHRBench §4.3: "offering valuable insights for developing RAG-tailored OCR solutions and noise robust models." 그리고 Appendix IV.4: "OCR quality becomes a bottleneck and leaves a room for improvement." 파서 개선과 다운스트림 견고화를 함께 말합니다. 별도 Limitations 절은 없습니다. — [arXiv HTML](https://arxiv.org/html/2412.02592)
- OHRBench §4.2: "current OCR solutions struggle to maintain robustness and effectiveness across diverse real-world RAG application scenarios." — [arXiv HTML](https://arxiv.org/html/2412.02592)
- InduOCRBench §3.4: "OCR development must simultaneously strengthen geometric robustness and preserve visual semantics". §3.5: "certain structural and semantic losses may be difficult to recover without architecture-level interventions." 결론에서는 "downstream-aware OCR assessment that prioritizes structural integrity and semantic fidelity"를 요구합니다. 즉 파서/OCR 평가·개선 쪽 입장입니다. 노이즈에 견고한 RAG나 청킹은 요구하지 않습니다. — [arXiv HTML](https://arxiv.org/html/2605.00911)
- InduOCRBench §4 Conclusion and Limitations: "the benchmark's 570-document scale emphasizes diagnostic signal over comprehensiveness". 향후 과제는 "multi-modal grounding and domain-specialized RAG workflows"입니다. — [arXiv HTML](https://arxiv.org/html/2605.00911)
- ProSA Conclusion: "These findings support structure-aware auditing without claiming automated repair". Limitations: "ProSA is a diagnostic audit, not universal robustness certification." 그리고 "B-SLR uses the clean parser output as its reference, so it measures induced instability". §5.2.3: "ProSA audits rather than repairs." 향후 과제 절은 없습니다. — [arXiv HTML](https://arxiv.org/html/2605.19309)
- Evidence Units: "how documents are structured into retrievable units matters as much as how accurately they are parsed." 그리고 "EU addresses two orthogonal dimensions of RAG quality." 청크 목표는 "parser-independent, semantically complete document chunks"입니다. "parser-independent"를 직접 정의하지는 않습니다. 한계로 "Single-page EU: cross-page references are not resolved."를 듭니다. — [arXiv HTML](https://arxiv.org/html/2604.00500)
- MultiDocFusion Limitations: "mistakes in earlier-stage components (DP/OCR) can cascade into DSHP-LLM, DFS-based chunking, retrieval, and ultimately QA". Conclusion: "remain stable under different DP, OCR, and embedding choices, underscoring the pipeline's practical reliability." 또 "Hierarchy-aware, visually grounded chunking should be a first-class design principle for RAG on long, complex"라고 씁니다. 향후 과제는 단계 사이 오류 누적을 줄이는 VLM 엔드투엔드 모델입니다 **[미검증: 요약만]**. — [arXiv HTML](https://arxiv.org/html/2604.12352)
- PDF 파서 비교 연구: 향후 과제는 "we would like to explore combining rule-based parsers with learning-based models like Nougat"입니다. 특허 문서에 대해서는 "Hence, an OCR-based approach would be more suitable for such documents."라고 결론짓습니다. 다운스트림 해결책은 논하지 않으며 파서 쪽 입장입니다. — [arXiv HTML](https://arxiv.org/html/2410.09871)
- Docling 보고서의 향후 과제는 GPU 가속·네이티브 PDF 백엔드 개선입니다("Further investment into testing and optimizing GPU acceleration"). RAG 쪽은 quackling 패키지로 "document-native optimized vector embedding and chunking"을 제공한다고만 적습니다. 라이선스: "under the MIT license agreement." — [arXiv HTML](https://arxiv.org/html/2408.09869)
- D-RAC (arXiv 2609.24220; Yellow.ai): 형식별 파서를 쓰지 않고 모든 형식을 PDF로 정규화하는 "a single pipeline ingests every document type an enterprise knowledge base contains"를 주장합니다. 그러나 실험 입력은 모두 PDF입니다: "Because all inputs are natively PDF, Stage 1 normalization is the identity in these experiments." 형식 간 일관성은 측정하지 않았습니다. — [arXiv HTML](https://arxiv.org/html/2609.24220v1)

### Inferences
- "파싱 오류에 견고한 청킹"은 문헌에서 **명시적으로 비어 있는 자리**에 가깝습니다. OHRBench는 다운스트림 견고성(RAG·모델)을 말하지만 청킹 단계를 지목하지는 않습니다. ProSA·InduOCRBench는 청킹을 고정한 채 파서만 진단합니다.
- 관심사 분리(파서 쪽 수정) 입장은 InduOCRBench·PDF 비교 연구·ProSA(진단)입니다. 다운스트림 보완 입장은 Evidence Units·MultiDocFusion·OHRBench(일부)입니다. 우리 연구가 "구조 신호가 잡음일 때도 무너지지 않는 청커"를 주장한다면, OHRBench 결론 문장과 MultiDocFusion의 오류 전파 한계 문장이 근거 인용으로 가장 적합합니다.

### Gaps
- "chunking robust to parsing errors", "parser-independent retrieval"을 향후 과제로 직접 쓴 문장은 찾지 못했습니다. 검색어는 parser-agnostic RAG chunking, cross-format consistency, same documents multiple formats 등입니다.
- MultiDocFusion은 arXiv HTML의 끝부분(약 31k자)을 읽지 못했습니다.

## Q3. 같은 문서를 서로 다른 파서·형식·잡음 수준으로 제공하는 벤치마크 / 형식·파서 간 일관성을 잰 선행연구

### Takeaway
같은 문서를 여러 잡음 수준과 파서 출력으로 제공하는 공개 벤치마크로 가장 적합한 것은 **OHRBench**입니다. GT 구조 데이터, 형식 잡음 3단계, 실제 OCR(GOT/MinerU/Qwen2.5-VL-72B) 기반 의미 잡음 3단계를 제공합니다. **같은 문서의 PDF·DOCX·HTML 버전 간 청킹/검색 일관성을 측정한 선행연구는 찾지 못했습니다.** 가장 가까운 것은 다음 세 가지입니다. ① Evidence Units: 같은 페이지의 GT·MinerU·Docling 출력에서 청킹별 검색 비교, 일관성 지표는 없음. ② 금융 PDF 연구: 파서 6종 × 청커 6종의 상호작용. ③ CReSt: HTML과 평문 이중 표현, 검색 요약만 확인.

### Cited Findings
- **OHRBench 공개물**: "8,561 carefully selected unstructured document images from seven real-world RAG application domains"(Abstract). 표 S1 기준 PDF는 1,261개입니다. QA는 후보 15,317개에서 걸러 8,498개입니다(§3.2). 도메인은 Textbook, Law, Finance, Newspaper, Manual, Academic, Administration입니다. 질문 근거 유형은 텍스트·표·수식·차트·읽기 순서입니다. — [arXiv HTML](https://arxiv.org/html/2412.02592), [GitHub](https://github.com/opendatalab/OHR-Bench)
- OHRBench 잡음 세트: "By varying the number and type of perturbations, we generate 3 distinct datasets with controlled Semantic Noise levels." (§3.3) 형식 잡음은 비율 0.1/0.3/0.6입니다(§III.1). README 파일명은 `formatting_noise_[mild/moderate/severe]`, `semantic_noise_[GOT/MinerU/Qwen2.5-VL-72B]_[mild/moderate/severe]`입니다. GT는 Mathpix Markdown 형식입니다. — [arXiv HTML](https://arxiv.org/html/2412.02592), [GitHub](https://github.com/opendatalab/OHR-Bench)
- OHRBench 파서 출력: 논문은 MinerU·Marker·GOT·Nougat·Qwen2.5-VL-72B·InternVL2.5-78B를 평가합니다. README는 Azure·MonkeyOCR 등도 평가합니다. 다만 README에서 명시적으로 제공된다고 확인되는 것은 GT와 MinerU 처리 데이터뿐입니다. 모든 파서의 원시 출력이 공개되는지는 불명확합니다. 데이터는 페이지 단위 JSON(`page_idx`, `text`)이고, 예시 검색기는 bge-m3, 생성기는 Qwen2-7B입니다. — [GitHub](https://github.com/opendatalab/OHR-Bench)
- OHRBench 라이선스: 명시된 오픈 라이선스는 없습니다. "for research purposes only and not for commercial use."로 적혀 있습니다. HF: `huggingface.co/datasets/opendatalab/OHR-Bench` — [GitHub](https://github.com/opendatalab/OHR-Bench)
- **InduOCRBench**: 산업 문서 570개, 3,402쪽, 12개 산업, 11개 난관 범주. "The benchmark dataset and evaluation code are publicly available at" [github.com/Qihoo360/InduOCRBench]. 평가한 OCR 모델들의 출력을 함께 공개하는지는 페이지에 없습니다. 데이터셋 라이선스도 명시되지 않았습니다. 윤리 절: "the released dataset contains no authentic sensitive data." — [arXiv HTML](https://arxiv.org/html/2605.00911)
- **ProSA**: PubLayNet 검증 1,000쪽 공용 풀과 DocLayNet을 씁니다. 파이프라인당 탐침 설정 29개(파이프라인마다 29,000건)를 돌립니다. 표준 손상 12설정(가우시안 잡음·블러·JPEG·밝기)도 있습니다. 주 파서는 MinerU v2.7.6과 PP-StructureV3이고, 보조로 PaddleOCR-VL-1.6을 80쪽·QA 221개로 확인합니다. 코드: github.com/ef1026/ProSA. 코드·데이터 라이선스는 명시되지 않았습니다. 같은 페이지를 이미지 교란 아래 여러 파서로 돌리는 **교란 프로토콜**이며, 형식 간 비교는 아닙니다. — [arXiv HTML](https://arxiv.org/html/2605.19309)
- **Evidence Units**: OmniDocBench v1.0 1,340쪽과 QA 1,551개로 GT·MinerU·Docling 세 출력을 비교했습니다. 지표는 Avg LCS, Recall@K(1/2/3/5), MinK입니다. "Both generation code (eval_retrieval.py) and QA data (qas.json) are publicly released"(github.com/hanyeonjee/evidence-units). 논문은 CC BY 4.0이고 코드 라이선스는 명시되지 않았습니다. — [arXiv HTML](https://arxiv.org/html/2604.00500)
- **CReSt** (arXiv 2505.17503; Upstage): 영어·한국어 사람 주석 예제 2,245개, GitHub(UpstageAI)에 공개. 검색 요약에 따르면 각 HTML 문서를 평문으로 바꿔 **이중 형식 표현**을 만들었습니다. 이 이중 형식 내용은 abs 페이지에서 확인하지 못했습니다 **[미검증: 검색 요약만]**. abs 페이지 표기 권리는 CC BY-NC-ND 4.0인데, 논문 권리인지 데이터 라이선스인지 불명확합니다. — [arXiv abs](https://arxiv.org/abs/2505.17503), [PDF](https://arxiv.org/pdf/2505.17503)
- **Summary RAG** (2026, Research and Science Today): 같은 문서 모음 15개를 PDF·DOCX 등 여러 형식으로 두고 같은 질문을 던진 소규모 파일럿이라는 검색 요약이 있습니다. 원문은 읽지 않았습니다. **[미검증: 검색 요약만, 신뢰도 낮음]** — [rstjournal](https://www.rstjournal.com/article/21.2026)
- **D-RAC**: 형식 무관 수집을 주장하지만 실험은 PDF만 썼습니다. 형식 간 일관성 측정은 없습니다. RAG-Multi-Corpus 벤치마크(github.com/udayallu/RAG-Multi-Corpus)를 링크합니다. — [arXiv HTML](https://arxiv.org/html/2609.24220v1)
- **MultiDocFusion**은 DP·OCR 엔진을 바꿔 성능 안정성을 보였지만 데이터를 새로 공개했다는 기재는 없습니다. 쓴 데이터셋은 DocHieNet 1,673 PDF, HRDH 약 1,500편, DUDE, MPVQA, CUAD 510계약, MOAMOB 2문서·QA 71개입니다. — [arXiv HTML](https://arxiv.org/html/2604.12352)
- **PDF 파서 비교 연구**: DocLayNet(약 80,000쪽) 6개 범주에서 파서 10종을 비교했습니다(텍스트는 범주당 800문서, 표는 400). 파서 출력 공개 여부는 명시되지 않았습니다. — [arXiv HTML](https://arxiv.org/html/2410.09871)

### Inferences
- "같은 문서·다른 형식(PDF vs DOCX vs MD)"에서 **청킹 결과와 검색 성능의 일관성**을 지표로 잰 연구는 찾지 못했습니다. 이 연구가 새로 기여할 수 있는 자리로 보입니다. 기존 연구는 다음 범위에 머뭅니다. (a) 같은 PDF의 파서별·잡음별 절대 성능(OHRBench, Evidence Units, MultiDocFusion, 금융 PDF). (b) 이미지 교란에 따른 파서 구조 불안정성(ProSA의 B-SLR은 깨끗한 출력 대비 변화량).
- 바로 실험에 쓸 수 있는 자원은 이렇습니다. OHRBench(GT와 잡음 6세트, QA 8,498, 페이지 단위, 비상업 연구용), OmniDocBench+Evidence Units QA(GT/MinerU/Docling 출력을 우리가 재생성), ProSA 교란 코드. DOCX와 PDF를 쌍으로 갖춘 공개 벤치마크는 찾지 못했습니다. 우리 docx 코퍼스(docx→PDF 변환 후 Docling 재파싱)로 직접 쌍을 만드는 방식이 필요해 보입니다.

### Gaps
- 직접 찾아보았지만 찾지 못한 것: 같은 문서를 PDF·DOCX·HTML 등 여러 형식으로 두고 청킹·검색 일관성(예: 청크 경계 일치도, 순위 상관, 성능 분산)을 측정한 논문. 검색어는 "parser-agnostic RAG chunking robustness different PDF parsers same documents retrieval consistency"와 "same documents multiple formats PDF DOCX HTML retrieval benchmark cross-format consistency RAG"입니다. 둘 다 확장 검색이었고, 직접 측정 사례는 나오지 않았습니다. 검색 범위가 웹 검색 2회로 제한적이었으므로 "존재하지 않는다"는 단정은 아닙니다.
- OHRBench가 MinerU 외 파서들의 원시 출력을 모두 공개하는지, HF 카드의 라이선스 필드가 무엇인지는 확인하지 못했습니다.
- OmniDocBench·READoc의 공개 형태(라이선스, 다중 파서 출력 포함 여부)는 이번에 확인하지 못했습니다.
- "format-agnostic", "structure-noise-robust" 같은 다른 검색어 조합은 도구 호출 한도 때문에 따로 시도하지 못했습니다.
