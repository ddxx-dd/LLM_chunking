#!/bin/bash
# 2단계 실행 사슬: run_p2.sh <GPU> "<데이터셋> <모드> <설정>" ["<…>" …]  — 각 단계 최대 3번 재시작(끝난 설정은 건너뜀)
cd "$(dirname "$0")/../.." && source env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=$1 PYTHONPATH=src PYTHONUNBUFFERED=1
shift; mkdir -p experiments/hier_tree/out
for job in "$@"; do
  set -- $job; LOG=experiments/hier_tree/out/p4_$1_$2.log
  for i in 1 2 3; do
    echo "=== 시도 $i $(date +%T) $job" >> $LOG
    timeout 36000 .venv311/bin/python -X faulthandler -W ignore experiments/hier_tree/phase4.py $1 $2 $3 >> $LOG 2>&1
    tail -n 3 $LOG | grep -aq ALLDONE && break
  done
done
echo "=== 사슬 끝 $(date +%T)" >> experiments/hier_tree/out/p4_chain_$CUDA_VISIBLE_DEVICES.log
