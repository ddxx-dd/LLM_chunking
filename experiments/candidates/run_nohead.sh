#!/bin/bash
# 제목 지운 판 실험 실행(비정상 종료 시 끝난 후보는 건너뛰고 최대 3번 다시 시작). 사용: run_nohead.sh <GPU> <후보,...> <결과 이름>
cd "$(dirname "$0")/../.." && source env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=$1 PYTHONPATH=src PYTHONUNBUFFERED=1
LOG=experiments/candidates/out/nohead_$3.log
for i in 1 2 3; do
  echo "=== 시도 $i $(date +%T)" >> $LOG
  timeout 36000 .venv311/bin/python -X faulthandler -W ignore experiments/candidates/nohead.py "$2" "$3" >> $LOG 2>&1
  grep -aq ALLDONE $LOG && break
done
echo "=== 끝 $(date +%T)" >> $LOG
