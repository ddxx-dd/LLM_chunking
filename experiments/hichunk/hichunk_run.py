"""HiChunk 계층 청킹 전체 실행(이어 돌리기, 2026-11-17).

hichunk_hf.HFEngine(원본 엔진 + transformers 생성, 모델 카드 설정 window 16k·line_max_len 100·max_level 10·recurrent_type 2)으로
문서마다 [[글, 단계], …](원 저장소 HiChunk 출력 'splits'와 같은 형식)를 out/splits_<데이터셋>.jsonl에 한 줄씩 바로 저장.
  - 이미 저장된 문서는 건너뜀(끊겨도 이어 돌림), 짧은 문서부터.
  - GPU 메모리 부족이면 그 문서만 창 12k → 8k로 다시(기록: window). 그 밖의 오류는 기록하고 다음 문서로.
  - 문서마다 GPU 캐시 비움, 20분마다 실행 위치 기록(멈춤 진단).
  - 엔진의 자세한 출력(question/answer 등)은 버리고 문서별 요약만 로그로.

  source env.sh && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=6 CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src \
    .venv311/bin/python -W ignore experiments/hichunk/hichunk_run.py --dataset hicbench
"""
import argparse
import contextlib
import faulthandler
import io
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1] / "src"))
import hichunk_hf as HH  # noqa: E402

WINDOWS = [16 * 1024, 12 * 1024, 8 * 1024]


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    faulthandler.dump_traceback_later(1200, repeat=True)
    import torch
    from transformers import AutoTokenizer
    from bench import data as D
    torch.cuda.set_per_process_memory_fraction(22.0 / 23.57, 0)
    out = HH.OUT / f"splits_{a.dataset}.jsonl"
    HH.OUT.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for line in open(out, encoding="utf-8"):
            if line.strip():
                done.add(json.loads(line)["doc"])
    docs, _ = D.load(a.dataset)
    order = [d for d in sorted(docs, key=lambda d: len(docs[d])) if d not in done]
    if a.limit:
        order = order[: a.limit]
    log(f"{a.dataset}: 문서 {len(docs)}, 이미 {len(done)}, 이번 {len(order)}")
    model = HH.load_model(HH.HERE / "model")
    tok = AutoTokenizer.from_pretrained(HH.HERE / "model", trust_remote_code=True)
    t_all = time.time()
    for k, d in enumerate(order, 1):
        rec = {"doc": d, "chars": len(docs[d])}
        for w in WINDOWS:
            eng = HH.HFEngine(model, tok, window_size=w)
            t0 = time.time()
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    inp, origin = eng.pre_process(docs[d])
                    res = eng.iterative_inf(inp, recurrent_type=2)
                    chunks = eng.post_process(origin, res["global_chunk_points"])
                rec.update({"splits": [[c, int(l)] for c, l in chunks], "window": w, "error_count": res["error_count"],
                            "status": [q["status"] for q in res["raw_qa"]], "calls": eng.stats, "sec": time.time() - t0})
                break
            except torch.OutOfMemoryError:
                rec.setdefault("oom_windows", []).append(w)
                del eng
                torch.cuda.empty_cache()
                continue
            except Exception as e:                                     # noqa: BLE001
                rec.update({"error": f"{type(e).__name__}: {e}"[:500]})
                break
        if "splits" not in rec and "error" not in rec:
            rec["error"] = "모든 창에서 메모리 부족"
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        torch.cuda.empty_cache()
        peak = max((c["peak_gb"] for c in rec.get("calls", [])), default=0)
        log(f"{k}/{len(order)} {d[:40]} 글자 {rec['chars']:,} → " +
            (f"조각 {len(rec['splits'])}, 창 {rec['window']}, 호출 {len(rec['calls'])}, 해석 오류 {rec['error_count']}, "
             f"{rec['sec']:.0f}s, 최대 {peak:.1f}GB" if "splits" in rec else f"실패 {rec['error']}") +
            (f", 메모리 부족 창 {rec['oom_windows']}" if rec.get("oom_windows") else ""))
    log(f"끝: {time.time() - t_all:.0f}s")
    print("ALLDONE", flush=True)


if __name__ == "__main__":
    main()
