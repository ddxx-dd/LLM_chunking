# Chunking-method papers (2024–2026): what each paper says it left unsolved

How the sources were read (affects how far to trust each quote):
- **Full text read locally (PDF text extracted with PyMuPDF; quotes copied from that text):** LumberChunker (arXiv v1), Late Chunking (arXiv v3), Meta-Chunking (arXiv v3, May 2025), MoC (arXiv v2), Financial Report Chunking (arXiv 2402.05131), HiChunk (arXiv PDF **and** ACL 2026 camera-ready), cAST (ACL Anthology Findings-EMNLP 2025 PDF), Mix-of-Granularity (arXiv PDF), Dense X Retrieval (arXiv PDF, "EMNLP 2024 Main" header), FreeChunker (arXiv v2), plus extra papers: Vision-Guided Chunking (2506.16035), PDF Parsing & Chunking for Financial QA (2604.12047, ICSE-SEIP '26), StruNRAG (Findings ACL 2026), Evidence Units (2604.00500).
- **Read only through WebFetch extraction of arXiv HTML. The quotes came from a fetch model and were NOT checked against the PDF, so treat them as semi-verified:** StrucChunk (2610.26313), SmartChunk Retrieval (2602.22225).
- ⚠ HiChunk: the arXiv PDF I downloaded has **no** Limitations section. The **ACL 2026 camera-ready does have one (§7)**. Cite the ACL version.

---

## Q1. Per-paper catalog: stated limitations / future work, datasets, input format, size/budget control, venue

### Takeaway
Most method papers state limitations narrowly: LLM cost, dataset or language scope, or deeper hierarchy levels. Only StrucChunk and Financial Report Chunking connect results to **PDF/parser quality**. Only Vision-Guided Chunking, Evidence Units and StruNRAG make parser or OCR noise a central topic, and none of those three is a mainstream text-chunking method paper. The size/budget controls differ a lot: Meta-Chunking, MoC, HiChunk, Dense X and cAST control chunk length or retrieval budget. LumberChunker, SmartChunk, StrucChunk and FreeChunker do not.

### Cited Findings

**1. HiChunk** (Lu et al., Tencent Youtu; ACL 2026 Long, pp. 29738–29753; arXiv 2509.11552)
- Limitations §7 (ACL version only): "the performance gain from high-level structures exhibits a trend of diminishing marginal returns in practical scenarios." The two causes given are "Data scarcity, as publicly available training data for documents with high hierarchical levels is extremely limited" and "The funnel effect, where high-level modeling relies on the prediction accuracy of lower levels". Future work: "How to model high-level structures more efficiently will be the focus of future research." — [ACL 2026 PDF](https://aclanthology.org/2026.acl-long.1372.pdf)
- The Conclusion only summarizes contributions and has no future-work item. The arXiv version has no Limitations section. — [arXiv 2509.11552](https://arxiv.org/abs/2509.11552); [ACL PDF](https://aclanthology.org/2026.acl-long.1372.pdf)
- Datasets: LongBench (8 subsets), Qasper (1,372 QA / 416 docs), GutenQA (3,000 QA / 100 docs), OHRBench(T0) (docs >4k words), and their own HiCBench, built on the OHRBench corpus with "manually annotated the hierarchical structure". The model was trained on Gov-report, Qasper and Wiki-727, "publicly available datasets with explicit document structure"; the training set was augmented "by randomly shuffling document chapters and deleting document content". — [arXiv PDF](https://arxiv.org/pdf/2509.11552)
- Format: input is processed "with sentence chunking, assigning each sentence an independent ID" and "the length of each sentence is limited to within 100 characters". The paper does not discuss parser or OCR output, even though OHRBench documents are PDFs (the paper cites "OCR hinders RAG" only as the source of the corpus). — [arXiv PDF](https://arxiv.org/pdf/2509.11552)
- **Budget control (explicit):** "we limit the length of the retrieved context based on the number of tokens rather than the number of chunks for a fair comparison. The maximum length of the retrieved context is set to 4096 tokens." Also: "it is necessary to compare different chunking methods under the same retrieval token budget" (budget sweep from 2k to 4k). — [arXiv PDF](https://arxiv.org/pdf/2509.11552)

**2. LumberChunker** (Duarte et al.; Findings of EMNLP 2024, pp. 6473–6486; arXiv 2406.17526 v1 only)
- Limitations §7, cost: "it requires the use of an LLM, which automatically renders it more expensive and slower compared to traditional methods like Recursive chunking". — [arXiv 2406.17526](https://arxiv.org/abs/2406.17526)
- Limitations, document type: "LumberChunker is designed for narrative texts, which are somewhat unstructured… for scenarios with highly structured texts like those in the legal domain, LumberChunker may be an unnecessarily complex solution". It "would likely achieve similar segmentations as those employing document-wise structure parsing (like Markdown segmentation), but at a more expensive cost." — [arXiv](https://arxiv.org/abs/2406.17526)
- Limitations, scalability: "faces scalability issues with the length of individual documents and the volume of documents that need to be processed." — [arXiv](https://arxiv.org/abs/2406.17526)
- **Clean-input assumption:** GutenQA is described as "100 carefully parsed public domain books". "Due to the diverse HTML structures of these books, we extract the content manually. This avoids potential errors associated with automatic text extraction". — [arXiv](https://arxiv.org/abs/2406.17526)
- **No size control:** Table 9 reports average tokens per chunk of Semantic 185, Paragraph 79, Recursive 399, Proposition 12 and LumberChunker 334. The methods are compared without matching size. The paper has no explicit future-work paragraph. — [arXiv](https://arxiv.org/abs/2406.17526); venue confirmed by the HiChunk citation ("Findings… EMNLP 2024… 2024.findings-emnlp.377") — [HiChunk arXiv PDF](https://arxiv.org/pdf/2509.11552)

**3. Meta-Chunking** (Zhao et al., Renmin Univ. / IAAR; arXiv 2410.12788 v3, 21 May 2025; no venue on arXiv)
- **No Limitations section and no future-work section** in v3. The Conclusion ends with: "We anticipate that our insights will inspire further researches into text chunking". — [arXiv 2410.12788](https://arxiv.org/abs/2410.12788)
- Datasets: LongBench 2WikiMultihopQA, Qasper, MultiFieldQA-en, MultiFieldQA-zh, and CRUD (Chinese). — [arXiv](https://arxiv.org/abs/2410.12788)
- **Size control (explicit):** "we ensure that each dataset have approximately the same chunk size using different chunking methods… chunk lengths set to 122, 120, 112, 178, and 178 characters". — [arXiv](https://arxiv.org/abs/2410.12788)
- Format: plain-text benchmark contexts. Parsed or structured input is not discussed.

**4. MoC: Mixtures of Text Chunking Learners** (Zhao et al.; ACL 2025 Long, pp. 5172–5189; arXiv 2503.09600 v2)
- Limitations §6: "the current dataset size remains relatively limited compared to the massive scale and complex diversity of real-world text data". Also: "it has not yet undergone adequate multi-language adaptation and validation. We leave this aspect for future research." — [arXiv 2503.09600](https://arxiv.org/abs/2503.09600)
- Appendix motivation, which names input-structure problems MoC aims at but does not evaluate separately: "Texts often contain structured information such as tables and code, and chunking by sentence may disrupt these structures". "Sentence boundaries… are not always clear… where automatic sentence segmentation may introduce errors." — [arXiv](https://arxiv.org/abs/2503.09600)
- Datasets: CRUD, DuReader (LongBench) and WebCPM, all Chinese-centric. **Size control:** "we maintain a consistent average chunk length of 178 for various chunking methods across each dataset". top_k is 8 for CRUD and 5 for the other two. — [arXiv](https://arxiv.org/abs/2503.09600); venue from the HiChunk citation "2025.acl-long.258" — [HiChunk arXiv PDF](https://arxiv.org/pdf/2509.11552)

**5. cAST** (Zhang, Zhao et al., CMU; Findings of EMNLP 2025, pp. 8106–8116; arXiv 2506.15655)
- Limitations, Contextual Awareness: "we maintain the original retrieval-augmented code generation pipeline to parse code snippets into self-contained chunks, without explicit contextual awareness from higher chunking units in the AST." — [ACL Anthology PDF](https://aclanthology.org/2025.findings-emnlp.430.pdf)
- Limitations, Multi-view: "we mainly explore chunking with pure code files". Including other views "can potentially relieve the code completeness reliance of our cAST." — [ACL PDF](https://aclanthology.org/2025.findings-emnlp.430.pdf)
- Limitations, Inner Execution Dynamics: AST is "a static analysis"; "execution trace…, type inference…, and compilation… can potentially lead to a deep understanding of the variable dynamics." — [ACL PDF](https://aclanthology.org/2025.findings-emnlp.430.pdf)
- Datasets: RepoEval, CrossCodeEval, SWE-bench (Lite). **Size control:** chunk size is measured "by the number of non-whitespace characters rather than by lines". "max_chunk_size = 2000… chunks exhibit similar statistics (e.g., line counts and token counts) to the fixed-size chunking baseline". "max_context_length = 4000". — [ACL PDF](https://aclanthology.org/2025.findings-emnlp.430.pdf)
- The input is source code, so a parseable AST is assumed (code completeness reliance, as quoted above).

**6. StrucChunk: Structure-Aware Retrieval for Legal Document RAG** (Singh, Tripathi, Singh, independent researchers; arXiv 2610.26313 v1, 19 Oct 2026; no venue) [semi-verified, WebFetch extraction]
- Limitations §6.5: "Results should not be generalized to unstructured legal documents." "No end-to-end evaluation: We measure retrieval quality only." "PDF quality dependency: Evaluations 1–3 require well-formatted PDFs." The regex cross-reference detector "Misses implicit references (88% success rate on manual sample". The CrPC/CPC/GDPR annotations were "produced by one annotator". Cross-document retrieval was not tested. — [arXiv HTML 2610.26313](https://arxiv.org/html/2610.26313)
- Discussion: "On unstructured documents, we predict this gap approaches zero or reverses." — [arXiv HTML](https://arxiv.org/html/2610.26313)
- Future work: end-to-end generation evaluation, domain-specific legal embeddings, "cross-reference resolution could be improved using NLU-based methods rather than pattern matching", and extending to case law and other unstructured legal documents. Hybrid retrieval on NitiBench-CCL "is future work". — [arXiv HTML](https://arxiv.org/html/2610.26313)
- Datasets: LegalBench-RAG (776 q), CrPC/CPC/GDPR (501 q each, written by the authors), NitiBench-CCL (3,730 q, Thai). Format: statute PDFs parsed with pdfplumber plus custom structure detection. NitiBench is pre-structured Parquet. The paper reports parser failures: CPC's inconsistent Order headers lead to mis-parsing, and six CrPC sections were not extracted (paraphrased by the extractor). — [arXiv HTML](https://arxiv.org/html/2610.26313)
- **No size match:** baselines use "max_tokens = 512". StrucChunk keeps sections up to 1.5× that limit and appends cross-reference summaries. No statement of a matched budget. — [arXiv HTML](https://arxiv.org/html/2610.26313)

**7. SmartChunk Retrieval** (Zhang, Goswami, Oymak, Chen, Lipka, UMich/Adobe; arXiv 2602.22225 v1; no venue) [semi-verified]
- **No Limitations or Discussion section** (the full HTML was checked, including the appendix). Future work: "we plan to explore SmartChunk's application to deep research and other open-book QA tasks", and "image-text understanding using STITCH in the shared embedding space to perform multimodal document retrieval." — [arXiv HTML 2602.22225](https://arxiv.org/html/2602.22225)
- Datasets: NarrativeQA, QASPER, QuALITY, NQ (in-domain), NewsQA (out-of-domain). PDF parsing, OCR and markdown are not mentioned. Fixed baseline is 512-token chunks with K=5. No statement of a matched budget across methods. Cost claim: "less than 30% of the GPT cost" of multi-level baselines. — [arXiv HTML](https://arxiv.org/html/2602.22225)

**8. Mix-of-Granularity (MoG/MoGG)** (Zhong et al.; COLING 2025, pp. 5756–5774; arXiv 2406.00456)
- §5 "Limitations and Broader Impacts": "Our work serves as an early trial in dynamic chunking strategy". "(1) MoG(G)'s candidate granularity levels are manually assigned." "(2) Current router uses only the semantic information of the input query". "(3)… length normalization is crucial… In future work, we will also take related issues into consideration." Also: "a compromised router could redirect knowledge retrieval to malicious sources". — [arXiv 2406.00456](https://arxiv.org/abs/2406.00456)
- Cost: storage is "only 2.7 times the size of the original corpus". — [arXiv](https://arxiv.org/abs/2406.00456)
- Datasets: the MedRAG/MIRAGE setup, with QA from MMLU-Med, MedQA-US, MedMCQA, PubMedQA*, BioASQ-Y/N and corpora PubMed, StatPearls, Textbooks, Wikipedia. All are plain-text corpora. — [arXiv](https://arxiv.org/abs/2406.00456); venue from the FreeChunker reference list — [FreeChunker arXiv](https://arxiv.org/abs/2510.20356)

**9. Late Chunking** (Günther et al., Jina AI; arXiv 2409.04701 v3, "11 pages, 3rd draft"; no venue on arXiv)
- **No Limitations or future-work section.** The Conclusion only summarizes. The appendix A.1 is titled "LIMITATIONS OF LONG-CONTEXT EMBEDDING MODELS", but it is about truncation and naive chunking, not about late chunking itself. — [arXiv 2409.04701](https://arxiv.org/abs/2409.04701)
- Stated weakness in the results: "for some of the reading comprehension tasks, naive chunking works better when using large chunks" (e.g., Needle/Passkey). — [arXiv](https://arxiv.org/abs/2409.04701)
- Datasets: small BeIR sets, NFCorpus, LongEmbed (NarrativeQA, 2WikiMultiHopQA, Needle, Passkey, etc.). Comparison is naive vs. late chunking using **the same boundaries** (fixed 256 tokens, 5 sentences, semantic), so chunk sets are matched by construction. — [arXiv](https://arxiv.org/abs/2409.04701)

**10. Dense X Retrieval / Propositions** (Chen et al.; EMNLP 2024 Main, per PDF header; arXiv 2312.06648)
- Limitations: "(1) Retrieval Corpus – Our study only focuses on Wikipedia as the retrieval corpus". "(2)… In future versions, we will include and discuss results on a broader range of dense retrievers." "(3) Language – Our current study is limited to English Wikipedia only. We leave the exploration on other languages to future work." — [arXiv 2312.06648](https://arxiv.org/abs/2312.06648)
- Datasets: NQ, TQA, WebQ, SQuAD, EntityQuestions over an English Wikipedia dump (FactoidWiki). **Budget control:** downstream QA context "is capped at l = 100 or 500" tokens (EM@l). — [arXiv](https://arxiv.org/abs/2312.06648)

**11. FreeChunker** (Zhang, Jiang, Cao, Wu, ECNU; arXiv 2510.20356 v2, Feb 2026, "Submitted to arXiv, October 2025"; no venue)
- The Limitations section covers only memory: "FreeChunker requires increased GPU memory (VRAM) for encoding due to the introduction of the Cross-Granularity Encoder, this overhead is manageable." — [arXiv 2510.20356](https://arxiv.org/abs/2510.20356)
- Future direction in the Conclusion: non-contiguous sentence linking "offer promising prospects for future research into adaptive and structural document modeling." — [arXiv](https://arxiv.org/abs/2510.20356)
- Dataset: LongBench V2 only. Fairness is claimed for encoders ("identical text encoding models are utilized across all methods") and decoding. Baselines differ in size (traditional chunking uses 256 tokens; semantic chunking uses percentile 50). No retrieval-budget match is stated. — [arXiv](https://arxiv.org/abs/2510.20356)

**12. Financial Report Chunking for Effective RAG** (Jimeno Yepes et al., Unstructured.io; arXiv 2402.05131, 2024)
- Conclusions and Future Work: "we would like to perform a similar evaluation in other domains, e.g. biomedical, to understand how our findings apply outside financial reporting." Also: "studying which additional element types and/or relation between elements would support better chunking strategies for RAG", and "study the impact of RAG configuration and element type based chunking." — [arXiv 2402.05131](https://arxiv.org/abs/2402.05131)
- Discussion: "Our method relies on the structural information that is present in the document's layout to adjust the chunk size automatically." Aggregating chunkers "exceeded the GPT-4 token limit". GPT-4 grading "failed when a more elaborate answer is provided". — [arXiv](https://arxiv.org/abs/2402.05131)
- **Parsed PDF input (one parser only):** elements come from Unstructured's Chipper, "a vision encoder decoder model inspired by Donut". Data is FinanceBench: "We were able to recover only 80 documents", which leaves 141 of 150 questions. Baselines are fixed n ∈ {128, 256, 512} tokens. Element chunks are "closer in size to Base 512", so size was compared, not strictly matched. There is no separate Limitations section. — [arXiv](https://arxiv.org/abs/2402.05131)

**13. Extra papers that address heterogeneous formats or parser output**
- *Vision-Guided Chunking Is All You Need* (Tripathi et al., arXiv 2506.16035). Challenges and Limitations: problems with "extremely complex tables that span 8-9 pages or more". "the computational cost and processing time increase substantially". Effectiveness "remains dependent on the underlying LMM's vision capabilities". Future work: "a significant gap in the availability of reliable, comprehensive PDF benchmarking datasets". — [arXiv 2506.16035](https://arxiv.org/abs/2506.16035)
- *Evidence Units: Parser-Independent Retrieval* (Han, KT; arXiv 2604.00500). Limitations: "(1) Single-page EU: cross-page references are not resolved. (2) Embedding dilution: long EU chunks may reduce similarity with short queries." Also: "GT is not always an upper bound on text quality". Cross-parser test on MinerU and Docling: "∆LCS ≈+0.23–+0.31 across parsers". Dataset is OmniDocBench (1,340 pages, 1,551 QA). — [arXiv 2604.00500](https://arxiv.org/abs/2604.00500)
- *StruNRAG* (Gao et al.; Findings ACL 2026). This is a benchmark, not a chunker. Limitations: "the structural noise in our dataset is synthetically generated… may not perfectly capture the erratic distribution of errors found in diverse real-world parsing engines". The corpus is news only. The conclusion says "structural noise and character-level noise exhibit non-compositional effects… an important direction for future research." — [ACL Anthology PDF](https://aclanthology.org/2026.findings-acl.955.pdf)
- *Empirical Evaluation of PDF Parsing and Chunking for Financial QA* (El Bachyr et al.; ICSE-SEIP '26; arXiv 2604.12047). Threats to Validity: "fixed 512-token windows… and a single indexing/inference seed". "Results may not generalize to other document domains (e.g., legal or healthcare documents), alternative parsing or chunking tools". Key finding: "retriever and parser choices strongly affect performance". — [arXiv 2604.12047](https://arxiv.org/abs/2604.12047)

### Inferences
- Among the core method papers, only HiChunk, Meta-Chunking, MoC, cAST and Dense X state an explicit size or budget control. LumberChunker's own Table 9 shows that sizes ranging from 12 to 399 tokens were compared unmatched. StrucChunk, SmartChunk and FreeChunker do not claim matching. This supports a "fair-budget re-evaluation" angle.
- HiChunk's "data scarcity for deep hierarchies" and "funnel effect" are stated as universal to hierarchical chunkers. A team could take these as an explicitly invited topic.

### Gaps
- StrucChunk and SmartChunk quotes come only from WebFetch extraction of the HTML. They should be checked against the PDF before quoting in a report.
- MultiDocFusion (layout-aware hierarchical chunking, claimed robust to different OCR and layout models) and *Document Segmentation Matters for RAG* (Wang et al., Findings ACL 2025, cited in HiChunk) were found but not read. Their limitations are unverified.
- Whether the HiChunk benchmark used OHRBench's ground-truth text or OCR output is not stated clearly in the text I read.

---

## Q2. Which papers explicitly assume clean or well-structured input?

### Takeaway
Several papers explicitly assume clean or structured input: LumberChunker (manually extracted text), HiChunk (training on "explicit document structure", manual structure annotation), StrucChunk ("well-formatted PDFs") and cAST (complete, parseable code). Meta-Chunking, MoC, MoG, Dense X, Late Chunking, SmartChunk and FreeChunker assume clean input implicitly: they evaluate only on benchmark plain text and never mention parsing.

### Cited Findings
- LumberChunker: content is extracted manually to avoid "potential errors associated with automatic text extraction". — [arXiv](https://arxiv.org/abs/2406.17526)
- HiChunk: trained on "publicly available datasets with explicit document structure". HiCBench structure was "manually annotated". — [arXiv PDF](https://arxiv.org/pdf/2509.11552)
- StrucChunk: "Evaluations 1–3 require well-formatted PDFs". Results "should not be generalized to unstructured legal documents". — [arXiv HTML](https://arxiv.org/html/2610.26313)
- cAST: "code completeness reliance". Evaluated on "pure code files". — [ACL PDF](https://aclanthology.org/2025.findings-emnlp.430.pdf)
- Financial Report Chunking depends on the layout model: "relies on the structural information that is present in the document's layout". Only one parser (Chipper) was used. — [arXiv](https://arxiv.org/abs/2402.05131)
- Evidence: parser choice matters, as "retriever and parser choices strongly affect performance". — [arXiv 2604.12047](https://arxiv.org/abs/2604.12047). Structural OCR noise causes "cascading performance degradation". — [StruNRAG](https://aclanthology.org/2026.findings-acl.955.pdf)

### Inferences
- None of the core text-chunking method papers (HiChunk, LumberChunker, Meta-Chunking, MoC, FreeChunker, SmartChunk, Late Chunking) tests its own chunker on the **same documents in different formats** (clean vs. parsed PDF vs. OCR vs. docx/markdown). Evidence Units does a cross-parser check (MinerU vs. Docling) for its own method. StruNRAG and OHRBench measure noise effects but propose no chunker. The gap "does a structure-using chunker's advantage survive parser or format variation?" is therefore open, and supported by several papers' stated assumptions.

### Gaps
- No paper found that compares structure-based vs. semantic vs. LLM chunkers across controlled format variants of the same corpus. This is an absence of evidence from the search and reading done here, not an exhaustive survey.

---

## Q3. Recurring future-work themes across papers

### Takeaway
The recurring themes are: (a) extending to other domains, document types or languages, (b) LLM or compute cost and scalability, (c) richer structure modeling (deeper hierarchy, element relations, cross-references, multi-level context), and (d) robustness to unstructured or noisy layouts and the need for PDF benchmarks. Fair evaluation (budget control) appears as a method requirement in HiChunk, not as a future-work item.

### Cited Findings
- **Other domains / types / languages:** biomedical, in Financial Report Chunking ("other domains, e.g. biomedical") — [arXiv](https://arxiv.org/abs/2402.05131). Multilingual, in MoC ("multi-language adaptation") — [arXiv](https://arxiv.org/abs/2503.09600). Dense X ("other languages to future work") — [arXiv](https://arxiv.org/abs/2312.06648). StrucChunk (case law / unstructured legal) — [arXiv HTML](https://arxiv.org/html/2610.26313). LumberChunker (narrative only) — [arXiv](https://arxiv.org/abs/2406.17526). PDF Parsing study (legal/healthcare) — [arXiv](https://arxiv.org/abs/2604.12047). StruNRAG ("scientific literature or financial reports") — [ACL](https://aclanthology.org/2026.findings-acl.955.pdf).
- **Cost / scalability:** LumberChunker ("more expensive and slower"; "scalability issues") — [arXiv](https://arxiv.org/abs/2406.17526). Vision-Guided ("computational cost and processing time increase substantially") — [arXiv](https://arxiv.org/abs/2506.16035). FreeChunker (VRAM) — [arXiv](https://arxiv.org/abs/2510.20356). MoG (2.7× storage, manual granularity grid search) — [arXiv](https://arxiv.org/abs/2406.00456).
- **Richer structure:** HiChunk ("model high-level structures more efficiently") — [ACL](https://aclanthology.org/2026.acl-long.1372.pdf). Financial Report Chunking ("additional element types and/or relation between elements") — [arXiv](https://arxiv.org/abs/2402.05131). cAST ("contextual awareness from higher chunking units") — [ACL](https://aclanthology.org/2025.findings-emnlp.430.pdf). StrucChunk (NLU cross-reference resolution) — [arXiv HTML](https://arxiv.org/html/2610.26313). Evidence Units (cross-page references unresolved) — [arXiv](https://arxiv.org/abs/2604.00500).
- **Noisy layouts / parser dependence / benchmarks:** StrucChunk (PDF quality dependency) — [arXiv HTML](https://arxiv.org/html/2610.26313). Vision-Guided (lack of "reliable, comprehensive PDF benchmarking datasets") — [arXiv](https://arxiv.org/abs/2506.16035). StruNRAG (synthetic noise; noise interaction as future work) — [ACL](https://aclanthology.org/2026.findings-acl.955.pdf).
- **End-to-end / evaluation:** StrucChunk ("No end-to-end evaluation"). HiChunk (budget must be equal for a fair comparison) — [arXiv PDF](https://arxiv.org/pdf/2509.11552). MoG ("length normalization") — [arXiv](https://arxiv.org/abs/2406.00456).

### Inferences
- The strongest "explicitly invited" topics are where several of these streams meet:
  1. Chunking robustness to **format or parser variation**, with the same content as clean text, parsed PDF, OCR and docx. This is called for by StrucChunk, Vision-Guided, StruNRAG and the PDF-parsing study, and implicitly by HiChunk and LumberChunker's clean-input setups.
  2. **Cheaper structure-aware chunking** that avoids LLM calls. This is called for by LumberChunker, Vision-Guided and MoG.
  3. **Budget-matched re-evaluation** across chunk-size distributions. HiChunk insists on it; LumberChunker, FreeChunker, SmartChunk and StrucChunk lack it.
- These themes are my synthesis. No single paper proposes the combination.

### Gaps
- Several papers have no Limitations section at all: Meta-Chunking v3, SmartChunk, Late Chunking, the HiChunk arXiv version, and Financial Report Chunking (which has only Conclusions and Future Work). For these, the absence of stated limitations should not be read as the absence of limitations.
