#!/bin/bash
# 목차 트리 실험 실행기(2026-11-20). 어디서 실행해도 됨. 무거운 작업은 백그라운드로 띄우고 로그 경로를 알려 준다.
# 자세한 설명: docs/혼자_실험하기.md
#
#   bash experiments/hier_tree/run.sh status                     # 지금 도는 실험, GPU, 최근 로그
#   bash experiments/hier_tree/run.sh stop                       # 이 실행기로 띄운 실험 모두 멈춤
#   bash experiments/hier_tree/run.sh smoke                      # 문서 3편 시범(1~2분, 앞에서 바로 출력) - 환경 점검용
#   bash experiments/hier_tree/run.sh proxy                      # 트리 변형(improve.py TREES) 전부 대리 지표, 개발 20편(약 5분)
#   bash experiments/hier_tree/run.sh tree <트리 이름> [GPU]      # 그 트리로 HiCBench 110편 숲 만들기 + 올라가기 규칙 17개(약 10분)
#   bash experiments/hier_tree/run.sh final <트리 이름> [규칙들]  # 모든 지표: HiCBench + GutenQA 25권(숲 없으면 만듦, GutenQA는 약 40~50분)
#   bash experiments/hier_tree/run.sh score [score.py 인자]      # 점수표(앞에서 바로 출력)
#   bash experiments/hier_tree/run.sh show <질문 번호...>         # 기본 트리에서 질문 하나의 트리·올라가기·HiChunk 비교(앞에서)
#   bash experiments/hier_tree/run.sh boundary [트리 이름]        # 경계 비교: 우리 vs HiChunk(약 5분, 앞에서)
#   bash experiments/hier_tree/run.sh sandbox [트리 이름...] [--theta N]  # 문서 5편 실험실: 실제 청킹 그림 + 요약표(몇 초, 앞에서)
#   bash experiments/hier_tree/run.sh sandbox --list             # 고를 수 있는 문서·트리 이름 목록
#   bash experiments/hier_tree/run.sh losses                     # HiChunk에 진 질문 분석 다시 만들기(기본 트리, 약 10분)
set -uo pipefail
ROOT=/root/jupyter/LLM_chunking; cd $ROOT; source env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
H=experiments/hier_tree; L=$H/out/improve/logs; mkdir -p $L
PY=".venv311/bin/python -X faulthandler -W ignore"
cmd=${1:-help}; shift || true
bg () {   # bg <로그 이름> <GPU> <명령...>
  local name=$1 gpu=$2; shift 2; local log=$L/${name}_$(date +%m%d_%H%M).log
  CUDA_VISIBLE_DEVICES=$gpu setsid nohup bash -c "$*" > $log 2>&1 < /dev/null &
  echo "시작: $name (GPU $gpu) → 로그 $log"; echo "진행 보기: tail -f $log   |   상태: bash $H/run.sh status"
}
case $cmd in
  status)
    echo "== 도는 실험"; ps -eo pid,etime,args | grep -E "[i]mprove.py|[g]rid.py|[a]nalyze_loss|[c]ompare_boundaries|[s]how_example" | grep -v "bash -c" | cut -c1-120 || echo "  없음"
    echo "== GPU"; nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader
    echo "== 최근 로그(마지막 줄)"; for f in $(ls -t $L/*.log 2>/dev/null | head -5); do echo "  $f"; grep -av "Warning\|warn\|it/s\|Loading\|Chunk size\|clean_up" $f | tail -2 | sed 's/^/     /'; done ;;
  stop)
    pkill -f "experiments/hier_tree/improve.py" ; pkill -f "experiments/hier_tree/analyze_loss.py"; echo "멈춤 요청 보냄"; sleep 2; bash $0 status ;;
  smoke)
    OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=${1:-0} $PY $H/grid.py smoke 0 1 2>&1 | grep -av "Warning\|warn\|it/s\|Loading\|clean_up"
    rm -f $H/out/grid/SMOKE_* ;;
  proxy)
    bg proxy ${1:-0} "OMP_NUM_THREADS=8 $PY $H/improve.py proxy" ;;
  tree)
    t=${1:?트리 이름을 주세요(improve.py의 TREES 키)}; g=${2:-0}
    bg tree_$t $g "OMP_NUM_THREADS=4 $PY $H/improve.py forest $t hicbench && OMP_NUM_THREADS=2 IMP_NPROC=14 $PY $H/improve.py gates $t hicbench" ;;
  final)
    t=${1:?트리 이름}; gs=${2:-m05}
    bg final_h_$t 0 "OMP_NUM_THREADS=4 $PY $H/improve.py forest $t hicbench && OMP_NUM_THREADS=2 IMP_NPROC=12 $PY $H/improve.py full $t hicbench $gs"
    bg final_g_$t 1 "OMP_NUM_THREADS=4 $PY $H/improve.py forest $t gutenqa25 && OMP_NUM_THREADS=2 IMP_NPROC=12 $PY $H/improve.py full $t gutenqa25 $gs" ;;
  score)
    $PY $H/score.py "$@" ;;
  show)
    CUDA_VISIBLE_DEVICES=0 $PY $H/show_example.py "$@" 2>&1 | grep -av "Warning\|warn\|it/s\|Loading\|^$\|clean_up" ;;
  boundary)
    $PY $H/compare_boundaries.py ${1:-base} 2>&1 | grep -a "^|\|건너뛴" ;;
  sandbox)
    CUDA_VISIBLE_DEVICES=0 $PY $H/sandbox.py "$@" 2>&1 | grep -av "Warning\|warn\|it/s\|Loading\|clean_up" ;;
  losses)
    bg losses 0 "OMP_NUM_THREADS=16 $PY $H/analyze_loss.py" ;;
  *)
    sed -n 2,16p $0 ;;
esac
