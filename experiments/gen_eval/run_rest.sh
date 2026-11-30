#!/bin/bash
# 4k 생성(run_gen.sh)이 끝나면: 1k 생성 → HiCBench Fact-Cov 판정(4k, 1k). GPU 2장에 청커를 나눔.
cd /root/jupyter/LLM_chunking && source env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
while pgrep -f "bash experiments/gen_eval/run_ge[n]" > /dev/null; do sleep 30; done
G=experiments/gen_eval/gen.py; J=experiments/gen_eval/judge.py; L=experiments/gen_eval/out; PY=".venv311/bin/python -W ignore"
run() { # $1 GPU, $2 청커들
  export CUDA_VISIBLE_DEVICES=$1
  $PY $G gutenqa25 $2 --budget 1024 >> $L/log_rest_gpu$1.txt 2>&1
  $PY $G hicbench $2 --budget 1024 >> $L/log_rest_gpu$1.txt 2>&1
  $PY $J $2 --budget 4096 >> $L/log_judge_gpu$1.txt 2>&1
  $PY $J $2 --budget 1024 >> $L/log_judge_gpu$1.txt 2>&1
}
run 0 round,g1,rcon & run 1 hc,c200,rec & wait; echo 끝
