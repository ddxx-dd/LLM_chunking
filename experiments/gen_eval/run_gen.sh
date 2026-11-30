#!/bin/bash
# 생성 실행기: GPU 2장에 청커를 나눔(카드당 21GB 상한은 gen.py 안에서)
cd /root/jupyter/LLM_chunking && source env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
G=experiments/gen_eval/gen.py; L=experiments/gen_eval/out
(CUDA_VISIBLE_DEVICES=0 .venv311/bin/python -W ignore $G gutenqa25 round,g1,rcon > $L/log_gpu0.txt 2>&1; CUDA_VISIBLE_DEVICES=0 .venv311/bin/python -W ignore $G hicbench round,g1,rcon >> $L/log_gpu0.txt 2>&1) &
(CUDA_VISIBLE_DEVICES=1 .venv311/bin/python -W ignore $G gutenqa25 hc,c200,rec > $L/log_gpu1.txt 2>&1; CUDA_VISIBLE_DEVICES=1 .venv311/bin/python -W ignore $G hicbench hc,c200,rec >> $L/log_gpu1.txt 2>&1) &
wait; echo 끝
