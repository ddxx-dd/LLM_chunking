#!/bin/bash
# GutenQA 사슬(빠른 판): A 절반 끝 → GPU1에서 우리 방법 평가 / B 절반 끝 → 합치기 → GPU0에서 HiChunk 문맥·ERec → 비교
cd /root/jupyter/LLM_chunking && source env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 PYTHONPATH=src PYTHONUNBUFFERED=1
O=experiments/hichunk/out
( until [ "$(grep -c . $O/splits_gutenqa25a.jsonl 2>/dev/null)" -ge 12 ]; do sleep 30; done
  sleep 20; CUDA_VISIBLE_DEVICES=1 timeout 21600 .venv311/bin/python -X faulthandler -W ignore experiments/hier_tree/phase15.py > experiments/hier_tree/out/p15.log 2>&1 ) &
( until [ "$(grep -c . $O/splits_gutenqa25b.jsonl 2>/dev/null)" -ge 13 ]; do sleep 30; done
  cat $O/splits_gutenqa25a.jsonl $O/splits_gutenqa25b.jsonl > $O/splits_gutenqa25.jsonl
  sleep 20; CUDA_VISIBLE_DEVICES=0 timeout 14400 .venv311/bin/python -X faulthandler -W ignore experiments/hichunk/run_gutenqa.py hc_eval.py gutenqa25 > $O/logs/hc_eval_gutenqa25.log 2>&1 ) &
wait
.venv311/bin/python experiments/hier_tree/gutenqa_compare.py > experiments/hier_tree/out/p15_compare.log 2>&1
echo "=== 사슬 끝 $(date +%T)" >> experiments/hier_tree/out/p15_chain.log
