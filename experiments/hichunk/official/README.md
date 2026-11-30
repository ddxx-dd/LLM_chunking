HiChunk 공식 저장소(github.com/TencentCloudADP/hichunk, MIT, 2026-11-15 받은 판) 파일 사본 — 수정 없음.
- splitter.py ← pipeline/indexing/splitter.py (merge_over_chunk, build_hi_tree, split_long_sentence)
- retrieval_algo.py ← retrieval_algo.py (tree_chunk_retrieval = HC200 문맥, tree_chunk_retrieval_auto_merge = HC200+AM 문맥)
- metrics.py: retrieval_algo.py의 import를 만족시키는 연결 파일(공식 cal_evidence_recall과 같은 함수)
