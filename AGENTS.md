# AGENTS.md — LLM_chunking

이 저장소에서 일하는 코딩 에이전트(사람 포함)를 위한 작업 지침이다. 프로젝트 배경은 `CLAUDE.md`, 실행 방법은 `README.md`.

## 1. 목표

긴 문서·자막을 어떻게 청킹하느냐가 **검색·생성(요약) 품질**과 **번역 품질**에 어떤 영향을 주는지 같은 조건에서 비교한다.
비교 방식(검색 지표·문서 안 검색 과제)은 LumberChunker(Duarte et al., 2024, `papers/` 참고)를 참고한다.

- 비교 대상: LangChain 기준 청커 3종(fixed, recursive, semantic) + 우리가 만드는 `semantic_lumber`(2026-10-27 옛 `advanced_semantic_chunker`를 대신함) + `semantic_ward`(2026-11-06, 이웃 제약 Ward 병합)
- **모든 청커는 같은 깨끗한 텍스트를 입력으로 받는다**(3절 입력 규칙). 청커 밖에서 만든 구조 정보(제목 계층·메타데이터)는 쓰지 않는다. semantic_lumber는 텍스트 안의 빈 줄(문단)·줄바꿈만 쓴다(recursive가 쓰는 것과 같은 정보).
- `semantic_lumber`: LumberChunker 틀(문단을 θ까지 모아 내용이 바뀌는 곳에서 자르고 그 자리부터 다시)에서 LLM 판단을 **bge-m3 코사인 + 크기 균형**으로 바꿨다. 옛 동적 계획법 판(Embed-KCPD, 2026-10-17)은 git 기록에 있다.
- **2026-11-11 정리**: `semantic_lumber` 청커는 src에서 삭제(실험 1 재현은 커밋 a0ba789). 공용 단위 함수(make_units·unit_starts·token_cut)는 `src/chunking/units.py`로 옮김. 구조 기반 기준선은 Docling 재현판(`docling_struct`, 삭제) 대신 `src/chunking/section_struct.py`(청커 이름 `struct`: 제목 트리 절 단위 + max_tokens 400, 제목 트리 Ward와 같은 단위·트리 규칙). 아래 절의 semantic_lumber 설명은 기록용.
- **2026-11-13**: struct(section_struct, max 400)를 가장 강한 구조 기준선으로 확정(구조 + LangChain recursive `struct_recursive`보다 근소하게 강함). 우리 청커 `tree_ward`를 개선판 C로 교체: struct 뼈대 그대로 + struct가 크기로 채우던 큰 절 구간만 min Σ[SSE + λ](≤ θ 400)로 나눔. λ는 데이터셋마다 개발 질문으로(scripts/tree_ward_tune.py, 규칙: struct보다 0.02 넘게 지는 지표 없는 λ 중 안 지는 지표 최다 → 근거 MRR). 본 실험 scripts/run_main.py, 비교표 scripts/report_main.py.
- **2026-11-16 최종 청커 StructClimb(가칭)을 src에 반영**: ① 잎 `src/chunking/tree_ward.py`(struct 뼈대 + 큰 절만 Ward 동적 계획법, θ 400) → ② 통합 계층 `src/chunking/hierarchy.py`(절 안 Ward ΔSSE 트리 + 제목 계층, 여러 문서 숲) → ③ 질문 시점 선택 `src/rag/climb.py`(① cos(P) ≥ cos(잎) − δ, ② cos(P) ≥ cos(P 밖 다음 잎) + ε 기회비용, ③ 예산, A안: ③에서만 막히면 넘침 칸을 잎 중심 창으로 잘라 담음). 1부 공식 벤치마크(HiChunk 형식: Qasper 재구성·HiCBench) 틀은 `src/bench/`(공식 함수 그대로, 데이터 `data/bench/`). 옛 tests 실험 코드와 같은 결과임을 대조함(트리 구조·선택·문맥 77,160건 차이 0, ERec 동일). 결과·설계 기록은 `experiments/official/README.md`.
- **폴더 규칙(2026-11-16)**: `tests/` = 단위 테스트만(GPU 없이). 실험·분석·검증 스크립트는 `experiments/`(보관, src만 import하도록 유지, 서로 import는 기존 것만). 의존 방향 src ← scripts ← experiments/tests, src는 다른 폴더를 import하지 않는다.
- **2026-11-30 최종 청커(11-24 확정)를 src에 반영**: ① `src/chunking/round_tree.py`(줄마다 확정 문장 분리 → 문장 단위 → 라운드 트리: 라운드마다 각 조각이 더 닮은 이웃을 가리키고 이어진 조각을 한꺼번에 합침, 손잡이 없음 → 잎 = 200 bge-m3 토큰 이하 가장 큰 칸 → 숲: 잎과 잎의 부모·조부모 칸만 칸 글 전체(최대 8,190토큰) 임베딩) → ② `src/rag/tree_select.py`(같은 비중 경로 점수 = (잎 + 부모 + 조부모 유사도)/3, 문서 전체 칸 제외 → 칸 평균 우선순위 담기: 담은 칸의 부모를 칸 안 잎 경로 점수 평균으로 후보에 추가, 뿌리 제외 → `rag.climb.render`). 실험판(`experiments/hier_tree/improve.py` 숲 `round200e8` + 규칙 `p333_bfnr`)과 대조(`experiments/hier_tree/src_check.py`): 단위·트리·노드·선택·ERec이 같음(실험 숲 위 ERec 차이 0, src로 다시 만든 숲은 fp16 배치 차이로 HiCBench 2,952건 중 2건만 다름). 단위 테스트 `tests/test_round_tree.py`. StructClimb(tree_ward·hierarchy·climb 선택)은 이전 최종안으로 남겨 둠. 실험 기록: `experiments/hier_tree/`(트리·점수 탐색, 진단), `experiments/gen_eval/`(생성 품질: Llama-3.1-8B 생성, Qwen2.5-32B Fact-Cov 판정).
- `semantic_ward`: lumber와 같은 단위·임베딩에서, 이웃한 청크 중 합쳤을 때 흩어짐이 가장 적게 늘어나는 쌍부터 θ 안에서 합친다(아래에서 위로). lumber의 작은 조각(θ/2 미만 35%) 문제를 고치려고 tests에서 cos·rand·edge·ward 병합 순서를 비교한 뒤 ward를 골랐다(`experiments/chunking/cosine_merge.py`).

## 1-1. 연구 계획 (2026-11-07 확정, 사용자 결정)

주제: **이웃 제약 Ward 병합 기반 RAG 청킹 - 크기를 통제한 검색·생성 평가**. 제안 방법은 `semantic_ward`, 크기 통제는 공정 비교를 위한 평가 방식.
설계는 관련 논문(Chroma 2024, Qu et al. 2025, LumberChunker 2024, Meta-Chunking, 청킹 비교 2026)의 관행을 따르고, 추가 검증 단계는 덧붙이지 않는다.

- RQ1 검색: Ward vs fixed·recursive·semantic(LangChain)·**paragraph**(문단을 θ까지 담기, 의미 없음)·**LumberChunker**(원 방식, 판단 모델 Gemma)
- RQ2 원인: 크기 분포, 병합 순서 어블레이션(cos·rand·edge·ward, `experiments/chunking/cosine_merge.py`), paragraph 대비(의미를 쓴 효과), 청킹 비용
- RQ3 생성: 크기 512, 상위 청크를 토큰 2,048까지 넣고 Gemma 답변, 데이터셋당 평가 질문 500개(allganize 전체). 참고 조건: 문맥 없음, 문서 통째로(들어가는 데이터셋만). 지표: 토큰 F1·ROUGE-L·BERTScore·LLM 판정 1~5점(Meta-Chunking·Qu·2026 비교와 같은 방식). RAGAS는 쓰지 않음
- 크기 격자 **128 / 256 / 512 / 1,024**(평균 ±1%, LumberChunker는 LLM 비용 때문에 512만). 청커별 최적값 튜닝(옛 실험 2)은 하지 않고 크기 4개 결과를 모두 보여 준다
- 데이터셋 4개(allganize, vectara, docx 847편, GutenQA), bge-m3·FAISS, 통계는 문서 단위 짝지은 부트스트랩
- 본 표에서 뺀 것: 옛 `semantic_lumber`(LLM 대신 코사인을 쓴 우리 변형, 어블레이션으로만), 명제 청킹(원문을 다시 써서 위치 채점 불가), late chunking·Sequential HAC(사용자 결정으로 추가 안 함)
- Ward 출처: 식 = Ward(1963)·Murtagh & Legendre(2014)의 질량 일반형, 이웃 제약 = CONISS·adjclust. 우리가 바꾼 것 = 무게를 토큰 수로, 크기 상한으로 멈춤. 이웃 제약 single linkage 청커(2026 비교의 Sequential HAC, 임계값 0.3, 크기 제한 없음)는 있으나 Ward 기준·크기 상한 판은 찾지 못함
- 순서: paragraph + 크기 128 → LumberChunker(512) → 검색 정리·분석 → 생성 평가 → 정리(단계마다 사용자와 논의)

## 2. 반드시 지킬 것

1. **가상환경 `.venv311` 안에서만** 실행한다. 서버 전역 환경(시스템 파이썬, 전역 pip, 시스템 서비스)은 건드리지 않는다.
2. 새 패키지가 필요하면 **설치 전에 사용자에게 묻는다**(설치는 `.venv311` 안에만).
3. `env.sh`는 `HF_HUB_OFFLINE=1`이다. 모델·데이터를 새로 받을 때만 사용자 허락을 받고 잠시 연다.
4. **실제 데이터에 청킹을 돌리기 전에 크기 값(θ, chunk size, min/max 토큰)을 사용자에게 확인받는다.**
5. 파이프라인 단계마다 **실제 출력을 보여 주고 검수받은 뒤** 다음 단계로 간다(아래 6절). 여러 단계를 한꺼번에 구현하지 않는다.
6. 삭제·덮어쓰기는 대상을 먼저 보여 주고 승인받는다. 옛 코드는 지우기 전에 보존 위치를 확인한다(9절).
7. git: 개발 브랜치는 `v3`. **원격 푸시는 사용자가 한다**(이 환경에는 GitHub 인증이 없다). 강제 푸시 금지.
8. 추정치는 추정이라고 밝히고, 실패·건너뛴 단계는 그대로 보고한다.

## 3. 비교할 청커

| 이름 | 구현 | 크기 조절 |
|---|---|---|
| `fixed` | LangChain `CharacterTextSplitter` | chunk size |
| `recursive` | LangChain `RecursiveCharacterTextSplitter` | chunk size |
| `semantic` | LangChain `SemanticChunker`(`langchain_experimental`) | 경계 백분위 |
| `semantic_lumber` | 우리 구현 | θ(그룹 상한, 기본 700토큰), α(크기 균형 세기, 기본 0.5) |
| `semantic_ward` | 우리 구현(이웃 제약 Ward + 크기 상한) | θ(청크 상한, 기본 700토큰) |

- `header`(MarkdownHeaderTextSplitter)는 **제외**한다(2026-10-12): 제목 인식 품질이 고르지 않고(vectara 계층 오류, allganize는 모든 제목이 같은 수준, docx 소제목이 문단으로 들어감) LongBench에는 제목이 없다. 구조 기반 청킹과의 비교가 빠진다는 점은 한계로 적는다.
- LumberChunker처럼 문단 단위 기준선(문단 하나 = 청크 하나)을 추가할지는 A3에서 정한다.

### 입력: clean_text (모든 청커 공통)

전처리는 `src/preprocess/`: 1차 `stage1`이 원본 → Docling 변환(`data/docling_json`) → 블록 + 위치·줄 정보(`data/meta_text_v2`), 2차 `stage2`가 정리 규칙으로 단위를 만든 뒤 `clean_text.build`로 **문서 하나 = 긴 텍스트 하나**인 `data/clean_text/<데이터셋>/<doc_id>.json`을 만든다(2026-10-17 합침; 옛 `processed_para`·`processed_sen`은 지움). 규칙을 바꾸면 Docling은 다시 돌리지 않고 `stage1 --build-only`와 `stage2`만 다시 돌린다.

형식(v5, 2026-10-19): v4(Vectara 공식 코퍼스 = Open RAG Benchmark의 Mistral OCR 텍스트와 비교해 정함, 비교 도구 `experiments/clean_text/ref_compare.py`)를 만든 뒤
`src/preprocess/paragraphs.py`가 문단을 의미상 다시 묶는다(사용자 결정: 공식 형식보다 문단을 깔끔하게 나누는 것을 우선). 공식 코퍼스 대비 본문 재현 98.4%, 잡음 2.1%,
순서 98.2%, 문단 시작 재현·정밀 64.3%·79.4%(v4 74.0%·78.9%, 수식·목록을 합쳐서 예상된 하락). 시험 구현·규칙별 검사는 `experiments/clean_text/v5.py`, `experiments/clean_text/out/v5/`.
**GutenQA(2026-10-27 추가, 기록 `data/manifests/gutenqa.json`)**: HF `LumberChunker/GutenQA_Paragraphs`·`GutenQA`(questions)를 커밋 고정으로 `data/raw/gutenqa/`에 받음(논문 Lumber 청크는 받지 않음).
책 하나 = 문단을 `\n\n`으로 이은 텍스트(문단은 저자가 나눈 그대로, 공백만 정리), 장이 바뀌는 문단 앞에 `장 제목\n`(ⓑ). QA 3,000개 중 근거 문자열이 원문과 글자가 달라
논문 규칙(소문자·공백 정리 후 그대로 포함)으로 판정할 수 없는 354개와 책 안에 여러 번 나와 위치를 정할 수 없는 4개('And now,' 등, 2026-10-29)는 excluded → 사용 2,642(개발 20권 526 / 평가 80권 2,116, random.Random(0)). 근거는 다른 데이터셋과 같은 형식(text 목록 + spans + groups).

**v6(2026-10-27 교체, 결정 기록 `experiments/clean_text/out/v6_decisions.md`)**: 거대 문단(θ 700토큰 초과)을 줄이려고 ① 참고문헌을 항목마다 문단(연도 있는 줄이 절반 미만인
참고문헌 문단은 보호, 쪼개진 조각은 앞 항목에), ② 오류 수식 정리(고리 반복·잘린 수식 → 원본 글자 층, 띄어 쓴 `\intertext` 지움; 정상 수식은 LaTeX), ③ 목차 줄 지우기 T2는
docx에만 + 보호 조건, v5 목차 문단도 보호 조건으로 지움(원칙: 목차가 덜 지워져도 본문은 절대 지우지 않음), ④ 표는 그대로. vectara 거대 문단 3,978 → 2,557(토큰 비율
21.4% → 9.9%), 문단 평균 201 → 147토큰(`experiments/clean_text/out/v6_stats.md`).

| 항목 | 형식 |
|---|---|
| 문단 사이 | 빈 줄 `\n\n` |
| 제목과 본문 사이 | `\n`(마크다운 표시 없음). 단독 제목·장 번호 문단도 다음 본문 앞에 `\n`으로 붙임 |
| 짧은 조각을 붙인 자리, 끊긴 문단을 이은 자리 | 공백(앞 본문이 문장 끝 없이 끝나고 다음 본문이 소문자·`(`로 시작하면 이음, 사이 캡션·각주·표는 이은 문단 뒤로) |
| 원문 줄바꿈(표 행, Docling 블록 안) | 유지 |
| 논문 제목·저자 | 본문 앞 |
| 디스플레이 수식·코드 | `$$ LaTeX $$`를 앞 문장 뒤에 **공백으로** 붙임(문장 안에 들어간 것). 뒤가 이어지는 모양(소문자, where …)이면 뒤 문장도 공백으로 |
| 목록 | 도입 문장(`:` `—` …) + 연속 항목(글자로 쓴 조항 번호 `(a)` `(i)` `(2)` 포함)을 `\n`으로 이은 한 문단. 윗단계 글머리(□ Ⅰ. 1. Part …)에서 새 묶음, 200낱말 상한 |
| 목차 | 쪽 번호로 끝나는 연속 줄을 `\n`으로 이은 한 문단(kind toc) |
| 참고문헌 | 남김. 연속된 항목을 `\n`으로 이은 한 문단 + Docling 목록 표지(`[12]`). 제목 없는 참고문헌도 묶고, pdf 2단 배치로 본문 사이에 끼어든 묶음은 문서 끝으로 |
| 표 | 본문 안 마크다운, 캡션과 한 블록. 참고문헌 영역의 참고문헌 모양 표는 항목 줄로 폄 |
| 그림 캡션 | 남김(원래 위치). 그림 안 글자는 지움 |
| 각주 | 문서 끝 |

파일: `{doc_id, dataset, lang, title, fmt, source, n_pages, n_paras, n_tokens, text, paras[{kind, pages, block_ids}], log}`, 지운 블록은 `<doc_id>.dropped.json`. `paras`는 `text`를 빈 줄로 나눈 문단과 순서대로 대응하고 평가·추적용이다(kind: para/list/toc/caption/footnote/table/heading/references, 수식·코드는 v5에서 문단 안으로 들어감). **청커는 `text`만 쓴다.** 문장이 필요한 청커(semantic, semantic_lumber의 거대 문단)는 같은 공용 문장 함수로 `text`를 나눈다(`src/preprocess/sentences.py`의 함수: 영어 nltk + 학술 약어 + 보정, 한국어 Kiwi + 구조 표시; 청커 쪽 공용 함수는 A3에서 만든다). LongBench(NarrativeQA 책 14편; HotpotQA는 2026-10-27, GovReport는 2026-10-17 삭제)는 clean_text를 만들지 않고 `src/preprocess/longbench.py`가 원본 jsonl의 context를 그대로 청커 입력으로, input·answers를 질문·정답으로 읽는다(GovReport는 2026-10-17 삭제).

### `semantic_lumber` (`src/chunking/semantic_lumber.py`, 2026-10-27)

```
단위      문단('\n\n') 하나 = 단위 하나. θ를 넘는 문단(표·수식만 있는 문단 제외)은 줄(접힌 줄은 이음) → θ 넘는 줄은 문장(preprocess.sentences.split)
          → θ 넘는 문장·표·수식 문단은 단위 하나 그대로(= 혼자 청크). 제목 줄을 다음 줄에 붙이는 규칙은 쓰지 않음(사용자 결정)
그룹      s부터 토큰 합이 θ를 처음 넘게 만드는 단위 m까지 [s, m]
점수      자리 j마다 (1 − cos(앞 [s, j), 뒤 [j, m])) × [앞 토큰 × 뒤 토큰 / 그룹 토큰]^α, 덩어리 벡터 = 단위 벡터의 토큰 가중 평균
자르기    점수가 가장 큰 자리에서 항상 자르고 그 자리부터 다시. 겹침·최소 크기 없음
청크 글   원문을 단위 시작 위치에서 그대로 잘라 낸 부분(공백·줄바꿈 그대로)
```

| 요소 | 결정 |
|---|---|
| 판단 방식 | LumberChunker의 Gemini 판단 대신 코사인. 크기 균형 항이 없으면 한쪽이 문단 1개인 양 끝 자리가 늘 뽑혀서 넣었다(Ward 기준과 같은 꼴). α 0은 양 끝 쏠림, 1은 앞쪽 경계를 놓쳐 0.5(`experiments/chunking/split_variants.py`, 2026-10-21) |
| θ | 기본 700토큰(bge-m3). 실험에서는 θ를 목표 평균 크기에 맞춰 이분 탐색(A6 크기 맞추기, 평균 ≈ 0.6θ), α 0.5 고정 |
| 검증 | 표본 128편(vectara 60·docx 30·allganize 15·HotpotQA 20(이후 삭제)·NarrativeQA 3): 원문 보존, θ 초과 청크는 단위 하나짜리뿐, 거대 문단 없는 문서는 시험판과 청크가 같음(`experiments/chunking/lumber_units.py`, `out/lumber_units.md`) |
| 옛 판 | 동적 계획법 판(KCPD + 문단 보너스 + β 이분 탐색, HotpotQA 패시지 경계 재현율 0.75)은 2026-10-27 교체. 검색 비교(`experiments/chunking/lumber_vs_recursive.md`)는 코사인 lumber 판으로 진행해 왔다 |
| 한계 | NarrativeQA 접힌 줄 다음 줄이 대문자로 시작하면 거대 문단을 줄로 나눌 때 문장 가운데서 끊길 수 있음(표본 1곳), 보호된 참고문헌 거대 문단은 띄어 쓴 머리글자('P .')에서 문장이 갈릴 수 있음 |

### `semantic_ward` (`src/chunking/semantic_ward.py`, 2026-11-06)

```
단위      semantic_lumber.make_units 그대로(문단, θ 넘는 문단은 줄 → 문장, 표·수식 문단은 한 단위), 단위마다 bge-m3(길이 1)
시작      단위 하나 = 청크 하나
병합      이웃한 두 청크 A, B 중 ΔE(A,B) = m_A·m_B/(m_A+m_B)·‖μ_A − μ_B‖² 가 가장 작은 쌍부터 합침
          (m = 토큰 수, μ = 단위 벡터의 토큰 가중 평균; 최소 힙, 합친 뒤 양옆 쌍만 다시 계산, 동점은 왼쪽 먼저)
멈춤      합치면 θ를 넘는 쌍은 영영 합치지 않음, 합칠 쌍이 없으면 끝 → 이웃 두 청크를 합치면 반드시 θ 초과(check_maximal), 크기 대체로 θ/2~θ
청크 글   원문을 단위 시작 위치에서 잘라 낸 부분(lumber와 같음)
```

| 요소 | 결정 |
|---|---|
| 출처(같은 점) | 병합 기준 = Ward(1963) 최소 분산(식은 Murtagh & Legendre 2014의 식 (1)(2)), 이웃만 합치기 = CONISS(Grimm 1987)·adjclust(Ambroise et al. 2019) Algorithm 1, 힙 = adjclust. 문단을 이웃끼리 합쳐 글을 나누는 생각 = Yaari(1997, 코사인 = 우리 cos 판) |
| 우리가 바꾼 점 | ① 관측 무게 = 토큰 수(Murtagh & Legendre가 정리한 질량 mᵢ 일반형, 원형 CONISS는 1) ② 트리를 끝까지 만들어 자르는(broken stick·slope heuristic, Yaari notch·cliff) 대신 **θ 넘는 병합 금지 + 합칠 쌍이 없으면 멈춤**(RAG 청크 크기 상한, 다른 청커와 같은 손잡이 하나로 평균 크기 맞춤). 이웃 제약에서 생길 수 있는 역전은 높이로 자르지 않으므로 상관없음 |
| RAG 선행 연구와 차이(2026-11-06 확인) | Qu et al. 2025(군집 청커): single-linkage, 떨어진 문장도 묶음(위치 벌점 λ), 최대 크기 + 거리 임계값 0.5. Chroma ClusterSemanticChunker(2024): 청크 안 유사도 합 최대의 동적 계획법 + 최대 크기. 우리 판을 그대로 제안한 RAG 논문은 찾지 못했다(검색 한계 있음). 보고서에는 "새 알고리즘이 아니라 알려진 이웃 제약 Ward를 RAG에 맞게 고침, 기여는 같은 크기 조건의 병합 기준 비교"로 적는다(사용자 결정 (가)) |
| θ | 기본 700토큰. 실험에서는 lumber처럼 목표 평균 크기에 맞춰 이분 탐색(처음 범위 목표의 1~2.5배, 평균 ≈ 0.73θ) |
| 검증 | 단위 테스트 6개(`tests/test_chunking.py` TestSemanticWard: 주제 경계, 작은 조각 흡수(크기 가중), 원문 보존, θ 상한·연속·최대성, tests판과 무작위 200개 일치, 큰 표), 일부러 망가뜨린 3가지(크기 가중·θ 상한·순서) 모두 잡음. 실제 문서 285편 × θ 3개에서 tests판과 청크가 완전히 같음(`experiments/chunking/ward_src_check.py`, `out/ward_src_check.md`) |
| tests 실험 결과(평균 512, 옛 docx 294편) | 근거 MRR@10 docx 0.776(lumber 0.762, recursive 0.736), GutenQA 0.596(0.595, 0.571), F1·문서 MRR은 recursive 수준. vectara는 중단으로 미측정 → 실험 1에서 다시 |

## 4. 파이프라인

### 트랙 A: 검색·생성 (`src/rag/`) — pdf(vectara·allganize), docx, GutenQA(텍스트 소설 100권), NarrativeQA(요약 평가 후보)

```
원본 → 전처리(Docling → data/meta_text_v2 → data/clean_text: 문서 하나 = 긴 텍스트 하나)
     → semantic_lumber의 θ·α 찾기(개발 문서) + 청커별 청킹
     → 임베딩(bge-m3 fp16) → FAISS 정확 검색 → top-k
     → 검색 품질 측정 + top-k를 넣은 생성(질의응답·요약) 품질 측정 → 지표화
```
- 청크는 **문자열**로 다룬다. 청커는 오프셋을 모른다. 예외(2026-10-28): 근거 검색 채점(청크 구간과 근거 spans의 겹침) 때문에 **청킹이 끝난 뒤** chunks.py가 청크 글을 원문에서 차례로 찾아 `start/end`를 붙인다.
- **평가 지표(2026-10-27 확정, Qu et al. 2025의 문서 → 근거 → 생성 틀)**
  - 크기 규칙(2026-10-29 최종, 관련 연구 확인 후 사용자 결정): θ를 질문 점수로 고르지 않는다(점수로 고르면 그 크기가 lumber에 맞춘 크기가 되고, F1@5는 작은 청크·MRR은 큰 청크 쪽으로 기울어 후보 끝값이 뽑힘).
    - 실험 1(본 결과, MoC/Meta-Chunking식 평균 맞춤 + Chroma식 크기 격자): 목표 평균 크기 256 / 512 / 1,024토큰(2026-10-29 사용자 결정: 문헌 범위 256~1,024를 덮는 2의 거듭제곱 격자, Bhat et al.·Jimeno-Yepes 등과 같은 숫자, 모든 데이터셋 같은 격자)마다 네 청커의 데이터셋 전체 평균 청크 토큰을 목표 ±2%로 맞춰 비교. 손잡이: fixed·recursive chunk_size(글자), semantic 백분위, lumber θ, 이분 탐색, 겹침 0. 질문은 쓰지 않음. 채점은 전체 질문(개발 + 평가, 질문으로 고르는 것이 없으므로, 2026-10-29 사용자 결정)이 본 결과, 평가 질문만의 평균도 함께 저장해 실험 2와 같은 질문으로 비교
    - 실험 2(청커별 최적, Qu et al.식, 2026-10-29 사용자 정정): 청커마다 자기 손잡이(fixed·recursive chunk_size, semantic 백분위, lumber θ)를 실험 1 크기에 묶지 않고 격자(값 5개 정도, 평균 약 128~1,024토큰을 덮게, 실행 전 확인)로 탐색 → 데이터셋마다 개발(tune) 질문 점수가 가장 좋은 값 → 그 값의 평가(eval) 점수끼리 비교, 고른 값과 실제 평균 크기를 함께 보고. 고르는 기준은 결정 대기(근거 F1@5 = Qu 선례, 작은 값 쪽 편향 / 지표 4개 평균 / 근거 MRR@10). 실험 1과 겹치는 설정은 재사용
    - LangChain 기본값 참고 줄은 하지 않음(2026-10-29, 실험 1·2만). 결과표에는 실제 평균과 분포(중앙·상위 10%·최대·8,192 초과·20토큰 미만)를 함께 적음(semantic은 평균을 맞춰도 분포가 넓음)
    - 가능성 확인(experiments/rag/size_match_check.py, allganize): 네 청커 모두 400·600·800에 ±2%로 3~8번 만에 맞음, 손잡이 → 평균 단조 증가, 저장한 문장 거리로 자른 semantic = semantic.chunk(글자까지 같음)
  - 검색 범위: 모든 데이터셋을 코퍼스 전체 검색(데이터셋 하나 = 인덱스 하나). GutenQA 책 안 검색(LumberChunker 방식 Recall/DCG@k)은 부록
  - 문서 검색: Hit@5, MRR@10 (정답 문서의 청크가 처음 나온 순위, Qu et al.) · 근거 검색: F1@5(bge-m3 토큰 단위 = Chroma 방식, 상위 5 청크의 합집합 기준, 다른 문서 청크는 근거 0), MRR@10 (근거 묶음 하나를 통째로 담은 청크가 처음 나온 순위 = LumberChunker 포함 규칙, 표는 머리 행+행이 한 청크에). R@5·P@5도 저장. 통계(신뢰구간·유의성)는 2026-10-29 사용자 결정으로 보류: 평균 점수만 먼저 낸다(나중에 하면 Koehn 2004 짝지은 부트스트랩 + Miller 2024처럼 문서 단위 재추출, 질문별 점수 파일로 다시 검색 없이 가능)
  - 근거 = 원문 그대로의 문장(evidence.kind = string/sentences, 표는 [머리 행, 행] 묶음 groups). GutenQA Chunk Must Contain, allganize는 정답 쪽 ±1쪽에서 Gemma 5회 중 4회(2026-10-28 완료, 146문제),
    docx는 모든 질문을 QA 생성 구간(block_ids, 어긋나면 support 주변)에서 Gemma 한 번에 5개 생성 + 원래 support 보충(2026-10-28 완료, 422문제;
    support만으로는 추출형도 정답 일부만 담는 경우가 있어서), vectara는 공식 절(Mistral OCR) → 우리 clean_text 범위(12낱말 표지, 안 되면 8낱말, 비교 experiments/qa_build/vectara_align.py)
    에서 Gemma(2026-10-29 완료, 2,010문제; 원래 절은 evidence.source_section). 제외 48: 정답 내용이 표시된 절에 없음 37, 범위를 넓혀도 근거 없음 5, 범위 못 찾음 5, 참고문헌 절 1.
    근거 위치 evidence.spans = clean_text 글자 위치(후보 구간 안에서 찾음: 같은 문장이 문서 앞쪽에도 있으면 첫 위치가 틀림). 평가는 이 위치를 그대로 쓴다
  - 검색 코퍼스에서 뺄 문서는 data/manifests/<데이터셋>.json의 corpus_excluded(rag 데이터셋 로더가 반영). allganize: '3._향후_통화신용정책_방향'(다른 파일과 md5 같음).
    allganize 원본 3편은 QA 작성 문서와 다른 파일(source_mismatch)이라 그 질문 16개 제외
  - 요약(A7): 완전성·충실성(FineSurE), 일관성(BooookScore)

### 트랙 B: 자막 번역 (`src/srt/`) — srt(영화 5편, EN/KO 쌍)

```
srt → 전처리(큐 + 타임스탬프) → 청커별 청킹 → 청크 단위 번역(Gemma)
    → 원래 큐·타임스탬프로 재병합 → EN/KO 시간 정렬 → 큐 단위 번역 품질 평가
```
- **오프셋은 트랙 B에서만 쓴다.** 필요한 곳은 "청크 → 큐 조각" 계산 한 단계다(legacy `mapper.fragments`).
  1. 큐를 이어 붙인 자막 글과 큐별 글자 구간을 만든다(`srt/render.py`).
  2. 청크마다 자막 글 기준 글자 구간 [시작, 끝)을 구한다(`srt/spans.py`): 글자 단위 청커(fixed, recursive)는 LangChain `add_start_index=True`의 시작 위치, 단위(큐) 범위를 돌려주는 청커는 큐 구간을 이어서 계산.
  3. 청크 구간과 겹치는 큐 조각을 찾아 `[1] … [2] …` 번호를 붙여 번역하고, 번호로 다시 나눠 큐별로 합친다(잘린 큐는 앞뒤 조각 번역을 이어 붙인다). 원래 타임스탬프로 SRT를 저장한다.
  4. 참조 KO 큐를 시간 겹침(Jaccard)으로 정렬해 큐 단위로 채점한다.
- 큐가 실제로 잘리는 것은 글자 단위 청커뿐이다. 큐 단위로 묶는 청커(semantic_lumber, 원본 min/max 엔진)는 경계가 항상 큐 경계라 조각이 큐 전체지만 같은 매핑 코드로 처리한다.
- 원본 알고리즘(min/max 의미 분할 DP, smart)은 **수정하지 않고** 가져다 쓴다. min/max 토큰은 LLM 입력 상한·부하 분산 용도다.
- 옛 코드는 `/root/jupyter/LLM_chunking_legacy/`에서 읽고 `src/`로 옮겨 온다(import하지 않는다): srt 전처리·렌더·원본 알고리즘은 `src/srt/`, `src/chunking/sizectl/`, `src/chunking/v1/`; 번역·매핑·정렬·채점은 `legacy/src/srt/mapper.py`, `subtitle_translate.py`, `timestamp_align.py`, `legacy/src/comet_score.py`.
- 평가 후보: chrF, BLEU, BERTScore(참조 KO 자막), Gemma 판정, CometKiwi(`.venv-eval`, 모델 확보 시).

## 5. 공정한 비교 원칙

- 모든 청커는 같은 깨끗한 텍스트, 같은 임베딩(bge-m3 fp16), 같은 검색기(FAISS 정확 검색), 같은 k, 같은 생성 모델·프롬프트를 쓴다.
- 크기는 질문 없이 평균으로 맞추고(실험 1), 청커별 최적값(손잡이 격자 탐색)은 **개발 질문**에서만 고르며 평가 질문으로 보고한다(실험 2). 통계(문서 단위 부트스트랩)는 보류(2026-10-29).
- 청크 크기가 결과에 영향을 주므로 평균 청크 토큰과 top-k 총 토큰을 항상 함께 보고한다.
- 자체 설계 값(근거 논문이 없는 상수)은 그렇다고 명시한다.

## 6. 개발 방식 (단계별 검수)

각 단계: 작은 코드 작성 → **실제 데이터로 출력 확인(사용자 검수)** → 테스트 추가 → 커밋 → 다음 단계.

| 단계 | 내용 |
|---|---|
| R0 | **완료(2026-10-12)**: 코드·문서·옛 산출물을 모두 지우고 빈 폴더 구조에서 다시 시작. 환경, `AGENTS.md`, `CLAUDE.md`, requirements, `data/raw·processed(현 meta_text)·qa·manifests`만 남김 |
| A1 | 모델 로딩: bge-m3 fp16, 토크나이저, Gemma 4비트 |
| A2 | **완료(2026-10-17)**: 데이터셋 등록, 전처리 v2 이식, 문장 나누기 도구 결정(A2-3), LongBench 단위(A2-4), clean_text v4 형식(stage2에 합침). 남은 것: LongBench clean_text 형식 |
| A3 | **완료(2026-10-27)**: 청커 4종(fixed → recursive → semantic → semantic_lumber), 5개 데이터셋 알고리즘 검사(`experiments/chunking/four_check.py`). 보류: 문장 안 수식 보호, 문단 단위 기준선 |
| A4 | 데이터셋 모으기·QA 정리: GutenQA 받기(허락 후)·로더, 추가 텍스트 QA(Natural Questions 후보)·NarrativeQA 역할 결정, vectara 참고문헌 근거 4개 제외, docx 근거 위치(옛 meta_text 기준) → clean_text, allganize 정답 판정(근거 없음, 쪽 번호만), tune/eval 분할 확인 |
| A5 | `src/rag/` 공용 부품(2026-10-28 구조): datasets.py(문서 = clean_text, manifest corpus_excluded 반영 / 질문 = excluded 아님, split, evidence.spans·groups) → chunks.py(청커 4종, 최대 θ토큰·겹침 0, 청크 저장 data/chunks + 청킹 뒤 원문 위치 start·end를 붙임) → index.py(bge-m3 → FAISS, 데이터셋 하나 = 인덱스 하나, data/index 캐시) → metrics.py(문서 Hit@5·MRR@10, 근거 F1@5·MRR@10, 부트스트랩은 보류). 검증은 표본 검수 대신 단위 테스트(가짜 임베딩) + 실행 중 자동 검사(청크 위치 = 청크 글, 수 기록, 어긋나면 멈춤) |
| A6 | ① `scripts/tune.py`(크기 맞추기): 목표 평균 크기마다 데이터셋별로 fixed·recursive chunk_size, semantic 백분위(문장 거리 한 번 계산 후 재사용), lumber θ(단위 임베딩 메모)를 이분 탐색 → configs/sizes.json 고정(검수). ② `scripts/run.py`: 데이터셋 × 크기 × 청커 4종 청킹 → 인덱스 → 개발·평가 질문 채점 → 실험 1 표(크기별) + 실험 2 표(청커별 손잡이 격자에서 개발 질문으로 고른 데이터셋별 최적값의 평가 점수). ③ 분석·수정 |
| A7 | 생성·요약 평가(검색 평가 뒤 세부 결정, 2026-10-28 방향): ① 검색 기반 답변 - 같은 토큰 예산(예: 2,000)의 상위 청크로 Gemma가 답 → 정답 일치(LLM 판정)·충실성, 네 데이터셋 모두. ② 문서 요약(RFP 본 질문) - **vectara**: 초록을 뺀 본문 → 청커별 분할 → 청크마다 Gemma 요약 → 요약을 묶어 다시 요약하기를 하나가 될 때까지(계층 병합, BooookScore) → 최종 요약을 **저자 초록**과 비교(초록 핵심 사실 완전성, ROUGE·BERTScore 보조) + 원문 대비 충실성·병합 일관성. 평가 문서 일부(예: 100편). 보조: docx·allganize는 문서별 QA 정답을 핵심 사실로 정보 보존 비율. 선택: NarrativeQA 원래 줄거리 요약(허락 필요). 같은 Gemma·프롬프트·병합 방식 |
| B1–B6 | srt: 점검 → 청킹 → 번역 → 재병합·정렬 → 평가 → 실험 (A5 이후 시작) |
| Z | README(설치·실행·재현), 지표 정의서, 트러블슈팅, 한계 |

## 7. 폴더 구조 (목표, `v3`)

```
src/
  common/                       설정, 모델 로딩(bge-m3·Gemma), 공용 텍스트 함수(문장 나누기 등)
  preprocess/                   전처리: sources(문서 목록), docling_blocks(Docling 변환·블록), stage1(1차), stage2(2차 → clean_text),
                                clean_text(clean_text 형식 정리), sentences(문장 나누기 함수), longbench(LongBench 원본 읽기),
                                gutenqa(GutenQA parquet → clean_text·QA, 근거 판정 has_evidence; 실행 scripts/prepare_gutenqa.py)

  chunking/                     ── 청커 (오프셋을 모른다). 청커마다 파일 하나, 입력은 문서 텍스트(pdf·docx는 clean_text의 text, LongBench는 원본 context)
    sentences.py                  공용 문장 분리(semantic의 문장, semantic_lumber의 문단·줄): 빈 줄 = 문단, 표·수식은 한 단위, 줄(접힌 줄은 이음) → preprocess.sentences.split
    fixed.py                      LangChain CharacterTextSplitter, 글자 수(기본 separator='' = 순수 고정 길이)
    recursive.py                  LangChain RecursiveCharacterTextSplitter 기본 그대로(글자 수)
    semantic.py                   LangChain SemanticChunker 기본 그대로, 문장 분리만 sentences.split_text
    semantic_lumber.py            LumberChunker 틀 + 코사인·크기 균형 자르기(θ 700, α 0.5), θ 넘는 문단은 줄 → 문장 단위, 크기는 bge-m3 토큰
    semantic_ward.py              이웃 제약 Ward 병합(θ 상한, 무게 = 토큰), 단위는 semantic_lumber.make_units
    embeddings.py                 bge-m3 encode, LangChain Embeddings 감싸기
    section_struct.py             구조 기준선 struct(제목 트리 절 단위 + max_tokens)
    tree_ward.py                  StructClimb ① 잎(struct 뼈대 + 큰 절 Ward DP)
    hierarchy.py                  StructClimb ② 통합 계층(절 안 Ward 트리 + 제목 계층, 숲)
    round_tree.py                 최종 청커(11-24): 문장 단위 → 라운드 트리 → 잎(≤200) → 숲(부모·조부모 칸 임베딩)
    sizectl/                      srt 원본 min/max 엔진 → 단위 번호 범위 (옛 코드 이식, 수정 없이)

  rag/                          ── 트랙 A: 오프셋 없음
    chunks.py                     청커 4종 → 청크 글 + 원문 위치(start, end) 검사·저장
    index.py                      청크 → 임베딩 → FAISS 정확 검색, 캐시
    metrics.py                    검색 지표: 문서 Hit@5·MRR@10, 근거 F1@5(토큰)·MRR@10
    judge.py                      Gemma 판정, 생성(질의응답·요약) 품질
    climb.py                      StructClimb ③ 질문 시점 선택(조건 ①②③ + 넘침 칸) + 문맥 만들기
    tree_select.py                최종 청커 질문 시점: 같은 비중 경로 점수 + 칸 평균 우선순위 담기(뿌리 제외)
    tune.py                       목표 평균 크기마다 네 청커의 손잡이를 이분 탐색해 configs/sizes.json에 고정(scripts/tune.py, 질문 안 씀), 이후 scripts/run.py가 그 값으로 실험 1·2 실행
    datasets/                     docx, vectara, allganize, LongBench 로더

  srt/                          ── 트랙 B: 오프셋은 여기에만
    prep.py, validate.py          srt → 큐 JSON (옛 코드 이식)
    render.py                     큐 → 자막 글 + 큐별 글자 구간 (옛 코드 이식)
    spans.py                      어떤 청커 결과든 → 청크의 글자 구간 [시작, 끝)
    mapper.py                     청크 구간 → 큐 조각 → 번호 프롬프트 → 번역 분리 → 큐별 병합 → SRT 저장 (legacy 이식)
    translate.py                  Gemma 청크 번역, 배치 (legacy 이식)
    align.py                      EN/KO 시간 겹침 정렬 (legacy 이식)
    eval.py                       chrF/BLEU/BERTScore, 타임스탬프 무결성, CometKiwi(.venv-eval) (legacy 이식)

  bench/                        1부 공식 벤치마크(HiChunk 형식): hichunk_official(공식 함수 그대로), data(Qasper·HiCBench → data/bench, '#' 제목 구조), chunkers(공식 틀 청커·크기 맞춤), retrieval(소문자 문서별 검색·문맥·ERec)

  qa_build/                     QA 구축: evidence.py(넓은 근거 안에서 Gemma 5회 투표로 근거 문장, 표 머리 행 규칙, 원문 위치 locate). 실행 scripts/build_evidence.py --extract → 검수 → --apply

scripts/        실행 CLI (preprocess, build_qa, chunk, run, tune, srt/…)
tests/          단위 테스트만(test_*.py, 모델·GPU 없이 돈다)
experiments/    실험·분석·검증 스크립트 보관(official = 공식 틀 실험, rag = 올라가기·효과 분해, chunking·clean_text·qa_build·sent_split·preprocess = 옛 검증 도구), 출력은 experiments/*/out(git 제외)
data/           raw → docling_json → meta_text_v2 → clean_text(청커 입력) → chunks → index (git에는 qa·manifests만; LongBench는 raw를 그대로 읽음)
docs/ papers/   설계 문서 / 참고 논문 PDF(git에 올리지 않음)
```

청크 기록의 형태:

| 트랙 | 청크 기록 |
|---|---|
| rag | `{chunk_id, doc_id, text, n_tokens, start, end}` (start·end는 청킹 뒤 붙인 원문 위치, 근거 채점용) |
| srt | `{chunk_id, movie, text, start, end, cue_from, cue_to}` — `start/end`는 렌더된 자막 글 기준 글자 위치 |

- LangChain 청커는 모두 `add_start_index`로 시작 위치를 받을 수 있다(`SemanticChunker`도 지원, `langchain_experimental` 0.4.2에서 확인). 트랙 B에서만 쓴다.
지금은 폴더와 빈 `__init__.py`만 있다. 파일은 단계마다 하나씩 추가하고, 추가할 때 이 절을 실제 구조에 맞춘다.

## 8. 실행·테스트

```bash
source env.sh                                   # HF 캐시·PYTHONPATH 고정, 오프라인
.venv311/bin/python -W ignore -m unittest discover -s tests   # pytest는 설치되어 있지 않다
```
- GPU: RTX A5000 24GB. Gemma 4 12B는 `transformers` + `bitsandbytes` 4비트로 약 7.7GiB.
- 오래 걸리는 작업은 로그 파일로 남기고 백그라운드로 돌린다. CUDA 정리 단계에서 프로세스가 오래 매달린 적이 있어 GPU 스크립트는 끝에 `os._exit(0)`을 쓴다(이때 출력 버퍼가 비워지지 않으므로 결과는 파일로 저장).
- (2026-11-16) `.venv-eval`은 정리하며 삭제했다(아래는 기록). - CometKiwi는 `transformers` 버전 충돌 때문에 별도 환경 `.venv-eval`에서만 돌린다. **`.venv-eval`은 현재 실행되지 않는다**(2026-10-12 확인): `bin/python`이 이전 서버 경로(`/root/.local/share/uv/python/...`)를 가리킨다. 패키지(`unbabel-comet` 2.2.7 등)는 남아 있다. B5에서 사용자 확인 후 복구한다(파이썬 연결을 `.python/cpython-3.11.17`로 바꾸거나 `requirements-eval.txt`로 재생성). CometKiwi 모델도 아직 캐시에 없다.
- **GPU 합성곱(cuDNN) 불가**(2026-10-12 확인): torch 2.7.1+cu118이 요구하는 `nvidia-cudnn-cu11` 9.1과, `cuda-toolkit 13` 묶음으로 들어온 `nvidia-cudnn-cu13` 9.24가 **같은 파일**(`nvidia/cudnn/lib/libcudnn.so.9`)에 설치되어 9.24가 덮어썼다. 작은 `conv2d`도 `CUDNN_STATUS_NOT_INITIALIZED`로 실패한다. bge-m3·Gemma는 영향 없음. Docling pdf(레이아웃·표·OCR 모델)는 GPU에서 실패하고, CPU 변환 시도도 오류 없이 중단됐다(원인 미확인). docx 변환은 정상. A2-5에서 사용자 허락 후 `nvidia-cudnn-cu11==9.1.0.70` 재설치로 수리한다(CUDA 13 묶음을 쓰는 패키지 영향 확인 후).
- `.venv311` 점검(2026-10-12): 주요 패키지 import, CUDA(A5000, cu118), 오프라인 bge-m3 fp16 인코딩, Gemma 토크나이저, Docling 모델 캐시 정상. `pip check` 경고 4건(`unstructured`·`pdfplumber`·`pi-heif`·`nab-project`의 버전 요구)은 우리가 쓰지 않는 패키지라 그대로 둔다.

## 9. 옛 코드와 보존 위치

- 태그 `exp1-offset-chunking`(원격 브랜치 `v2-restructure`와 같은 커밋 `07a8722`): 오프셋 기반 청커 7종(A/B/E 포함), 실험 1 파이프라인.
- `/root/jupyter/LLM_chunking_legacy/`: 위 시점의 코드 전체 + 추적되지 않던 산출물(`results`, `data/chunks`, `data/index`) + 당시 패키지 목록(`requirements-freeze-venv311.txt`). 그 안의 `legacy/`는 구조 개편 이전 코드(srt 번역·재병합·시간 정렬·CometKiwi).
- `data/raw`는 git과 legacy 폴더 어디에도 사본이 없다. **삭제 금지.**
- 원격 `v2` 브랜치는 로컬과 갈라져 있다(srt 다운로더 등 4개 커밋). srt 트랙 시작 때 병합을 검토한다.

## 10. 코드 규칙

- 주변 코드의 문체를 따른다: 한국어 docstring·주석, 짧은 순수 함수, 설정값은 `common/config.py`.
- 새 기능에는 모델·GPU 없이 도는 단위 테스트를 붙인다(가짜 임베딩 사용).
- 데이터: `data/qa`, `data/manifests`만 git 추적. `papers/`의 PDF는 커밋하지 않는다.

## 11. 미결정 사항

- semantic_lumber의 데이터셋별 θ·α(개발 문서)
- 문장 분리에서 문장 안 수식(`$$ … $$`) 보호(2026-10-27 보류: vectara 수식 든 문단의 약 22%에서 수식 안이 갈림. `$$` 밖 수식(글자 층으로 바꾼 수식, 문장 속 기호)은 표시가 없어 보호 불가)
- 청크 초반 오판으로 생기는 작은 청크 대책(필요할 때)
- (2026-11-07 결정됨: 크기는 평균을 맞추는 격자 128~1,024, 문단 단위 기준선 paragraph 추가 - 1-1절)
- 제목처럼 보이는 짧은 줄까지 붙일지(2안, A2-2 통계 후), 문장 나누기 도구(A2-3 검증 후)
- pdf 재변환 대조와 cuDNN 수리(A2-5, 가상환경 변경 허락 필요)
- NarrativeQA 역할(검색 보조 / 요약 평가용), GutenQA 다운로드(허락 후)·책 단위 개발/평가 분할, 검색 범위(코퍼스 전체 / 문서 안)
- docx QA v2의 창 길이·문서당 질문 수·근거 형식
- srt 번역 평가에서 CometKiwi 사용 가능 여부
