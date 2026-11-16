#!/bin/zsh
# 트리 후보 시험(experiments/rag/tree_variants.py) 전체 실행. 잎 하나 = 한 단계, 결과가 있으면 건너뜀, 실패하면 30초 뒤 한 번 더.
#   GPU 0: vectara A1 → docx A1 → qasper A1          (문단 잎: 잎·칸 수가 가장 많아 가장 무거움)
#   GPU 1: vectara A2 → vectara A3 → docx A2 → docx A3 → qasper A2 → qasper A3
#   사용: zsh experiments/rag/tree_variants_run.sh <GPU> "<데이터셋:잎> ..."
cd /root/jupyter/LLM_chunking && source env.sh
export PYTHONPATH=src CUDA_VISIBLE_DEVICES=$1
for job in ${=2}; do
  ds=${job%%:*}; lf=${job##*:}
  for try in 1 2; do
    echo "=== $(date +%T) $ds $lf (시도 $try)"
    .venv311/bin/python -W ignore experiments/rag/tree_variants.py --dataset $ds --leaf $lf 2>&1 | grep --line-buffered -v "Loading weights\|it/s\]"
    rc=${pipestatus[1]}; [[ $rc -eq 0 ]] && break
    echo "!!! $ds $lf 실패(코드 $rc, 시도 $try)"; sleep 30
  done
done
echo "=== $(date +%T) GPU$1 ALLDONE"
