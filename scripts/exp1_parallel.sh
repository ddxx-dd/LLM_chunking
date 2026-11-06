#!/bin/bash
# 실험 1을 GPU 2장 + CPU 여러 코어로 동시에 돌린다(2026-11-03). 알고리즘·배치(32)는 그대로, 독립 작업만 나눠 돌린다.
#   source env.sh && nohup bash scripts/exp1_parallel.sh docx_corpus gutenqa vectara > results/retrieval/logs/exp1_parallel.log 2>&1 &
#
# 1단계 크기 맞추기(scripts/tune.py, 이미 맞춘 것은 건너뜀)
#   CPU    : fixed·recursive — 데이터셋마다 프로세스 하나씩 동시에(GPU 안 씀)
#   GPU 0  : semantic       — 데이터셋 순서대로
#   GPU 1  : semantic_lumber — 데이터셋 순서대로
# 2단계 검색·채점(scripts/run.py): 데이터셋을 GPU 0·1에 번갈아 맡겨 두 줄로 동시에
# 공유 기록(configs/sizes.json, results/retrieval/summary_*.json)은 src/common/filelock.py 잠금으로 보호.
# 로그: results/retrieval/logs/exp1_{tune,run}_<데이터셋>_<부분>.log, 하나라도 실패하면 끝에 실패 목록을 출력한다.
set -u
cd "$(dirname "$0")/.."
PY=".venv311/bin/python -W ignore"
L=results/retrieval/logs
mkdir -p "$L"
DS=("$@")
[ ${#DS[@]} -gt 0 ] || { echo "사용: bash scripts/exp1_parallel.sh 데이터셋…"; exit 1; }
FAIL="$L/exp1_parallel.failed"
: > "$FAIL"
step() {  # 이름 로그 명령…
  local name=$1 log=$2; shift 2
  echo "[$(date +%H:%M:%S)] 시작 $name"
  if "$@" > "$log" 2>&1; then echo "[$(date +%H:%M:%S)] 끝 $name"; else echo "[$(date +%H:%M:%S)] 실패 $name (로그 $log)"; echo "$name" >> "$FAIL"; fi
}

echo "== 1단계 크기 맞추기: ${DS[*]}"
for d in "${DS[@]}"; do
  step "tune $d fixed·recursive(CPU)" "$L/exp1_tune_${d}_fr.log" env CUDA_VISIBLE_DEVICES="" $PY scripts/tune.py --dataset "$d" --chunkers fixed,recursive &
done
( for d in "${DS[@]}"; do step "tune $d semantic(GPU0)" "$L/exp1_tune_${d}_sem.log" env CUDA_VISIBLE_DEVICES=0 $PY scripts/tune.py --dataset "$d" --chunkers semantic; done ) &
( for d in "${DS[@]}"; do step "tune $d lumber(GPU1)" "$L/exp1_tune_${d}_lum.log" env CUDA_VISIBLE_DEVICES=1 $PY scripts/tune.py --dataset "$d" --chunkers semantic_lumber; done ) &
wait
if [ -s "$FAIL" ]; then echo "== 1단계 실패가 있어 2단계를 하지 않음:"; cat "$FAIL"; exit 1; fi

echo "== 2단계 검색·채점"
for g in 0 1; do
  ( i=0; for d in "${DS[@]}"; do
      if [ $((i % 2)) -eq $g ]; then step "run $d(GPU$g)" "$L/exp1_run_${d}.log" env CUDA_VISIBLE_DEVICES=$g $PY scripts/run.py --dataset "$d"; fi
      i=$((i + 1)); done ) &
done
wait
if [ -s "$FAIL" ]; then echo "== 실패:"; cat "$FAIL"; exit 1; fi
echo "== 모두 끝 $(date +%H:%M:%S)"
