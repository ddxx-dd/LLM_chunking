#!/bin/bash
# HiCBench 감시: 현재 최종안(round)·HiChunk+AM(hc) 답 984개가 다 나오면 채점 → HiChunk ROUGE-L이 더 높으면 생성 중지(사용자 기준 11-25)
cd /root/jupyter/LLM_chunking && source env.sh; O=experiments/gen_eval/out
until [ "$(wc -l < $O/pred_hicbench_round.jsonl 2>/dev/null)" -ge 984 ] && [ "$(wc -l < $O/pred_hicbench_hc.jsonl 2>/dev/null)" -ge 984 ]; do sleep 30; done
.venv311/bin/python -W ignore experiments/gen_eval/score.py hicbench round,hc 2>&1 | grep -v "Warn\|clean_up" | tee $O/watch_hic_result.txt
W=$(.venv311/bin/python -c "import json,numpy as np; d=json.load(open('$O/auto_hicbench.json')); print(int(np.mean(d['hc']['rl'])>np.mean(d['round']['rl'])))")
if [ "$W" = "1" ]; then pkill -f "gen_eval/gen\.py"; echo "판정: HiChunk+AM이 더 높음 → 생성 중지" | tee -a $O/watch_hic_result.txt
else echo "판정: HiChunk+AM이 더 높지 않음 → 계속" | tee -a $O/watch_hic_result.txt; fi
