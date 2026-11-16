# experiments — 실험·분석·검증 스크립트 보관

`tests/`는 단위 테스트만 둔다. 논문 결과·결정 근거를 만든 실험과 검증 도구는 여기 보관한다.
공용 로직은 모두 `src/`에 있고, 여기 스크립트는 `src`를 import한다(일부 옛 스크립트는 같은 폴더의 다른 스크립트도 import).
출력은 각 폴더의 `out/`(git 제외).

| 폴더 | 내용 |
|---|---|
| `official/` | 1부 공식 틀(HiChunk 방식) 실험: 청커 비교, 원 논문 semantic 재현, A안, HiCBench 튜닝, 최종 결과표, src 이식 검증(`verify_src_port.py`). 설명은 `official/README.md` |
| `rag/` | 올라가기(StructClimb ③) 실험: 튜닝·크기 맞춤·2×2(climb_exp), 16조합(combo16), 2×2×2·구조 손상·층별(abc_qasper), 트리 변형, 검증·분석, 생성 평가 시범 |
| `chunking/` | 청커 검증 도구(Ward 판 대조, 단위 상한, LumberChunker 단위·분할 비교, 구조 Ward) |
| `clean_text/`, `preprocess/`, `qa_build/`, `sent_split/` | 전처리·QA 구축·문장 분할 결정에 쓴 검사 도구와 기록 |

새 실험은 src 모듈(`chunking.hierarchy`, `rag.climb`, `bench.*`)을 써서 작성한다.
