#!/bin/bash
# 손잡이 탐색 전체 사슬(2026-11-19). 단계마다 GPU 두 장 병렬, 작업자별 최대 3번 재시작(끝난 설정은 건너뜀), 로그 out/grid/logs/
cd /root/jupyter/LLM_chunking && source env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 PYTHONPATH=src PYTHONUNBUFFERED=1
L=experiments/hier_tree/out/grid/logs; mkdir -p $L
while pgrep -f "toc_clean.py" > /dev/null; do sleep 30; done          # 앞 실험이 GPU를 다 쓰고 끝날 때까지
run_stage () {   # $1 단계
  for w in 0 1; do
    ( for i in 1 2 3; do
        CUDA_VISIBLE_DEVICES=$w timeout 21600 .venv311/bin/python -X faulthandler -W ignore experiments/hier_tree/grid.py $1 $w 2 >> $L/stage$1_w$w.log 2>&1
        tail -n 2 $L/stage$1_w$w.log | grep -aq ALLDONE && break
      done ) &
  done
  wait
}
echo "=== 1단계 시작 $(date +%T)" >> $L/chain.log; run_stage 1
.venv311/bin/python experiments/hier_tree/grid_analysis.py stage2 >> $L/chain.log 2>&1
echo "=== 2단계 시작 $(date +%T)" >> $L/chain.log; run_stage 2
.venv311/bin/python experiments/hier_tree/grid_analysis.py final >> $L/chain.log 2>&1
echo "=== GutenQA 시작 $(date +%T)" >> $L/chain.log; run_stage guten
echo "=== 보고서 $(date +%T)" >> $L/chain.log
CUDA_VISIBLE_DEVICES=0 timeout 7200 .venv311/bin/python -W ignore experiments/hier_tree/grid_analysis.py report >> $L/report.log 2>&1
echo "=== 사슬 끝 $(date +%T)" >> $L/chain.log
