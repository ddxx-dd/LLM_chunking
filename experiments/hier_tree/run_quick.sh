#!/bin/bash
# 후보 빠른 판별 실행(비정상 종료 시 끝난 설정은 건너뛰고 최대 3번 다시 시작)
cd "$(dirname "$0")/../.." && source env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src PYTHONUNBUFFERED=1
LOG=experiments/hier_tree/out/quick.log; mkdir -p experiments/hier_tree/out
for i in 1 2 3; do
  echo "=== 시도 $i $(date +%T)" >> $LOG
  timeout 36000 .venv311/bin/python -X faulthandler -W ignore experiments/hier_tree/quick.py >> $LOG 2>&1
  grep -aq ALLDONE $LOG && break
done
echo "=== 끝 $(date +%T)" >> $LOG
