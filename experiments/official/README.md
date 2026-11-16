# 공식 틀(HiChunk 방식 그대로) 청커 비교 — 1부

공식 벤치마크(Qasper, HiCBench)를 원 논문(HiChunk, arXiv 2509.11552)과 **같은 데이터 형식·검색·채점**으로 재현하고, 그 틀 안에서 청커들을 비교한다.
공식 코드: `data/raw_bench/hichunk_repo/src`(MIT, 2026-11-15 받은 판, 실행하지 않고 읽어서 옮김).

**2026-11-16부터 공용 로직은 src에 있다**: 공식 함수·데이터·청커·검색 = `src/bench/`(데이터 `data/bench/`), 통합 계층 = `src/chunking/hierarchy.py`, 선택·문맥 = `src/rag/climb.py`. 아래 스크립트는 그 이전에 결과를 만든 실험 기록이며, src판과 같은 결과임을 `verify_src_port.py`로 확인했다(`out/verify_src.log`, 차이 0).

## 공식 틀
| 항목 | 설정 |
|---|---|
| 데이터 | Qasper 시험 분할 416편·답 있는 질문 1,372개(공식 노트북 규칙으로 parquet에서 재구성, 근거 = 첫 주석자) / 검증 분할(튜닝용) · HiCBench 130편·1,200문항(받은 그대로) |
| 검색 | bge-m3 dense, 청크·질문 소문자화, 문서별 색인, 상위 128 |
| 문맥 | 순위대로 `\n\n` 연결 후 Llama-3.1-8B 토크나이저 4,096토큰에서 자름(공식 `tree_chunk_retrieval`). 보조 예산 2,048·1,024 |
| 지표 | ERec(공식 `eval.py` 식: 근거 문장 정규화 문자열 포함, 글자 수 가중) |
| 기준선 크기 | 데이터셋마다 우리 정적 청커 평균(bge 토큰)에 맞춤(정답 안 봄). 고정 200은 공식 그대로(200단어, 문장 단위) |

## 파일(실행 순서)
| 파일 | 역할 |
|---|---|
| `hichunk_official.py` | 공식 함수 그대로(ERec·답 F1·ROUGE-L, 고정 200 분할, 문맥 만들기) |
| `official_eval.py` | 공식 형식 데이터 만들기(`out/data/`) + 고정 200 재현 확인 |
| `official_chunkers.py` | 청커 8종 비교: 크기 맞춤 → 트리 → Qasper 검증 튜닝 → 평가(예산 3개) → 부트스트랩 (`out/chunkers/erec.json`, `report.md`, 문맥 `ctx_*`) |
| `semantic_paper.py` | 원 논문 semantic 설정(LlamaIndex 방식, 백분위 74, 상한 없음) 재현 — 임베딩만 bge-m3 |
| `analyze_semantic.py` | HiCBench에서 최종안이 크기 맞춘 semantic에 지는 이유(승패·크기 분포·순위) |
| `climb_over.py` | **A안**(최종 규칙): 조건 ③에서만 막히면 넘침 칸으로 담고 잎 중심 창으로 자름. Qasper 검증 튜닝 |
| `hic_tune.py` | HiCBench 20편 튜닝 / 110편 평가(분야 비율 유지, seed 0) |
| `final_table.py` | **최종 결과표**(각 데이터셋 자체 튜닝, `out/chunkers/final_table.md`) |

## 재현
```bash
source env.sh
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8   # 공용 서버 부하 제한
R="CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src .venv311/bin/python -W ignore"
eval $R experiments/official/official_eval.py C200      # 데이터 + 고정 200 재현
eval $R experiments/official/official_chunkers.py       # 약 2.5시간(크기 맞춤 탐색 포함)
eval $R experiments/official/semantic_paper.py
eval $R experiments/official/climb_over.py              # 약 15분
eval $R experiments/official/hic_tune.py                # 약 15분
eval $R experiments/official/final_table.py             # 약 10분
eval $R experiments/official/analyze_semantic.py        # 선택
```
필요한 것: `rouge==1.0.1`(venv311), Llama-3.1-8B-Instruct **토크나이저 파일만**(프로젝트 HF 캐시).

## 주의
- HiCBench의 `index` 필드는 중복(1,200문항에 고유 659) → 질문 대응은 **파일 순서**로.
- Qasper는 HiChunk의 `qasper_all` 파일이 공개되지 않아 재구성(문항 수 일치, 고정 200 ERec 85.5 대 논문 84.1).
- 원 논문 기준선 설정(semantic 백분위 74 등)은 논문에 없고 공개 코드에만 있음.
