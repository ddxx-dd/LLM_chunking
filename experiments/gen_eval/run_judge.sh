#!/bin/bash
# Fact-Cov 판정: 표본 400문항 × 청커 4종 × 예산 4k·1k, GPU 2장(카드당 21GB 상한은 judge.py 안에서)
cd /root/jupyter/LLM_chunking && source env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True JUDGE_BS=2 JUDGE_SUBSET=experiments/gen_eval/out/fc_subset.json
J=experiments/gen_eval/judge.py; L=experiments/gen_eval/out; PY=".venv311/bin/python -W ignore"
run() { export CUDA_VISIBLE_DEVICES=$1; $PY $J $2 --budget 4096 >> $L/log_judge_gpu$1.txt 2>&1; $PY $J $2 --budget 1024 >> $L/log_judge_gpu$1.txt 2>&1; }
run 0 round,hc & run 1 c200,rec & wait; echo 끝
