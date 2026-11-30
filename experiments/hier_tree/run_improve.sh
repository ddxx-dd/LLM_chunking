#!/bin/bash
# 개선 탐색 ③④ 사슬(2026-11-20). ①(규칙, 기본 트리)·②(대리 지표)가 끝난 뒤 시작. 로그 out/improve/logs/
cd /root/jupyter/LLM_chunking && source env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=src PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
L=experiments/hier_tree/out/improve/logs; PY=".venv311/bin/python -X faulthandler -W ignore experiments/hier_tree/improve.py"
while pgrep -f "improve.py (gates base|proxy)" > /dev/null; do sleep 20; done
echo "=== ③ 시작 $(date +%T)" >> $L/chain.log
( cd experiments/hier_tree && ../../.venv311/bin/python improve_plan.py pick3 ) >> $L/chain.log 2>&1 || exit 1
TREES=$(.venv311/bin/python -c "import json;print(' '.join(json.load(open('experiments/hier_tree/out/improve/plan3.json'))['trees']))")
i=0
for t in $TREES; do
  g=$((i % 2)); i=$((i+1))
  ( CUDA_VISIBLE_DEVICES=$g timeout 5400 $PY forest "$t" hicbench >> $L/forest_$t.log 2>&1
    CUDA_VISIBLE_DEVICES=$g IMP_NPROC=8 timeout 5400 $PY gates "$t" hicbench >> $L/gates_$t.log 2>&1 ) &
  if [ $((i % 2)) -eq 0 ]; then wait; fi
done
wait
echo "=== ④ 시작 $(date +%T)" >> $L/chain.log
( cd experiments/hier_tree && ../../.venv311/bin/python improve_plan.py pick4 ) >> $L/chain.log 2>&1 || exit 1
BT=$(.venv311/bin/python -c "import json;print(json.load(open('experiments/hier_tree/out/improve/plan4.json'))['best'][0])")
( CUDA_VISIBLE_DEVICES=0 timeout 7200 $PY forest base gutenqa25 >> $L/forest_g_base.log 2>&1 ) &
( [ "$BT" != "base" ] && CUDA_VISIBLE_DEVICES=1 timeout 7200 $PY forest "$BT" gutenqa25 >> $L/forest_g_best.log 2>&1 ) &
wait
for t in $(.venv311/bin/python -c "import json;print(' '.join(sorted({p[0] for p in json.load(open('experiments/hier_tree/out/improve/plan4.json'))['pairs']})))"); do
  GS=$(.venv311/bin/python -c "import json,sys;print(','.join(sorted({p[1] for p in json.load(open('experiments/hier_tree/out/improve/plan4.json'))['pairs'] if p[0]=='$t'})))")
  CUDA_VISIBLE_DEVICES=0 IMP_NPROC=14 timeout 5400 $PY full "$t" hicbench "$GS" >> $L/full_h_$t.log 2>&1 &
  CUDA_VISIBLE_DEVICES=1 IMP_NPROC=14 timeout 7200 $PY full "$t" gutenqa25 "$GS" >> $L/full_g_$t.log 2>&1 &
  wait
done
echo "=== 보고서 $(date +%T)" >> $L/chain.log
CUDA_VISIBLE_DEVICES=0 timeout 3600 .venv311/bin/python -W ignore experiments/hier_tree/improve_report.py >> $L/report.log 2>&1
echo "=== 사슬 끝 $(date +%T)" >> $L/chain.log
