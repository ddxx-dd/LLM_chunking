#!/bin/zsh
# 질문 시점 구조-코사인 청커 전체 실험 실행(experiments/rag/climb_exp.py 단계를 데이터셋마다 차례로).
# 단계마다 결과 파일이 있으면 건너뛰므로 다시 돌려도 이어 간다. 단계가 실패하면 30초 뒤 한 번 더, 또 실패하면 그 데이터셋 중단.
#   사용: zsh experiments/rag/climb_run.sh <데이터셋> <GPU>
cd /root/jupyter/LLM_chunking && source env.sh
export PYTHONPATH=src CUDA_VISIBLE_DEVICES=$2
steps=("tree --leaves ours" "tune --leaves ours" "match" "tree --leaves struct" "tune --leaves struct" "eval")
for step in "${steps[@]}"; do
  args=(${=step})
  for try in 1 2; do
    echo "=== $(date +%T) $1 $step (시도 $try)"
    .venv311/bin/python -W ignore experiments/rag/climb_exp.py ${args[1]} --dataset $1 ${args[2,-1]} 2>&1 | grep --line-buffered -v "Loading weights\|it/s\]"
    rc=${pipestatus[1]}
    [[ $rc -eq 0 ]] && break
    echo "!!! $1 $step 실패(코드 $rc, 시도 $try)"
    [[ $try -eq 2 ]] && { echo "!!! $1 중단"; exit 1; }
    sleep 30
  done
done
echo "=== $(date +%T) $1 ALLDONE"
