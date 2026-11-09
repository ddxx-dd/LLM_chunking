"""LumberChunker 원 방식(src/chunking/lumberchunker.py)을 데이터셋 전체에 돌려 경계를 저장하고, 청크·크기 기록까지 만든다(2026-11-07).

  source env.sh && CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src .venv311/bin/python -W ignore scripts/lumberchunker_run.py --dataset gutenqa --target 512

크기: LLM 판단이라 θ마다 다시 돌려야 해서 이분 탐색 대신 **보정 한 번**.
  θ0 = 목표 / 0.6(원 논문: θ 550 → 평균 334토큰) → 문서 일부(토큰의 약 10%, 시드 0)로 평균을 재서 θ1 = θ0 × 목표 / 평균 → 전체를 θ1로.
  실제 평균은 sizes.json에 그대로 남는다(다른 청커와 달리 ±1%를 보장하지 않음, 목표 ±5% 안을 기대).
저장: data/chunks/_lumberchunker/t<θ>/<데이터셋>.json(문서 글 sha1 → 단위 범위), 문서 묶음마다 저장해서 멈춰도 이어 한다.
기록: data/chunks/_lumberchunker/t<θ>/<데이터셋>.stats.json(LLM 호출 수, 해석 실패 수, 시간)
"""
import argparse
import hashlib
import json
import random
import statistics as st
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from chunking import lumberchunker as LC  # noqa: E402
from rag import chunks as C  # noqa: E402
from rag import tune as T  # noqa: E402
from rag.datasets import load  # noqa: E402

GROUP = 200          # 문서 묶음(이만큼씩 동시에 진행하고 저장)
PROTECT = 0          # 2026-11-07 본 실험: 표·수식 보호 없음(semantic_ward·paragraph와 같은 단위)


def sha(t):
    return hashlib.sha1(t.encode("utf-8")).hexdigest()


def run(ds, docs, theta, ask, count, batch, log, part_name=""):
    """docs의 경계를 θ로 만들어 저장(이미 있는 문서는 건너뜀, 같은 θ의 문서 나눔 파일 <ds>.s*.json도 확인). → (LLM 호출 수, 해석 실패 수)."""
    out_dir = C.lumber_dir(theta, PROTECT)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{ds.name}{part_name}.json"
    have = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    done = set(have)
    for f in [out_dir / f"{ds.name}.json", *out_dir.glob(f"{ds.name}.s*.json")]:
        if f != path and f.exists() and not f.name.endswith(".stats.json"):
            done |= set(json.loads(f.read_text(encoding="utf-8")))
    todo = [d for d in docs if sha(ds.docs[d]) not in done]
    calls = fails = 0
    for g in range(0, len(todo), GROUP):
        part = todo[g:g + GROUP]
        units, toks = {}, {}
        for d in part:
            units[d], toks[d] = LC.units_of(ds.docs[d], count, ds.lang, theta, bool(PROTECT))
        ranges, f, c = LC.segment_many(toks, units, ask, theta, ds.lang, batch)
        for d in part:
            have[sha(ds.docs[d])] = [list(r) for r in ranges[d]]
        calls += c; fails += sum(f.values())
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(have), encoding="utf-8")
        tmp.replace(path)
        log(f"  θ {theta}: 문서 {min(g + GROUP, len(todo))}/{len(todo)}, LLM 호출 {calls:,}, 해석 실패 {fails}")
    C._lumber_mem.pop((theta, PROTECT), None)
    return calls, fails


def mean_tokens(ds, docs, theta, count):
    pieces = [c for d in docs for c in C.split_doc(ds.docs[d], "lumberchunker", {"theta": theta, "protect": PROTECT}, ds.lang, count=count)]
    return st.mean(count(pieces))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--target", type=int, default=512)
    ap.add_argument("--batch", type=int, default=64, help="한 단계에 모을 지시문 수(실제 GPU 묶음은 --max-batch-tokens로 나눔)")
    ap.add_argument("--max-batch-tokens", type=int, default=12000, help="GPU 한 묶음의 입력 토큰 상한(가장 긴 것 × 개수)")
    ap.add_argument("--calib", type=float, default=0.1, help="보정에 쓸 토큰 비율")
    ap.add_argument("--theta", type=int, help="보정을 건너뛰고 이 θ로 전체(앞 실행의 실제 평균으로 다시 보정할 때)")
    ap.add_argument("--history", default="", help="--theta일 때 기록에 남길 앞 시도 'θ:평균,θ:평균'")
    ap.add_argument("--shard", default="", help="'i/n': 문서를 n개로 나눈 i번째만 경계를 만들고 끝(GPU 여러 장). 마지막에 --shard 없이 같은 --theta로 기록")
    a = ap.parse_args()
    log = lambda s: print(f"[{time.strftime('%H:%M:%S')}] {s}", flush=True)
    t0 = time.time()
    ds = load(a.dataset)
    import gc

    import torch
    from common.models import generate_batch, load_llm, make_token_counter
    stats = {"oom_splits": 0}
    count = make_token_counter()
    llm = load_llm()
    tok = llm[0]

    def ask(prompts, max_tokens=a.max_batch_tokens):
        """지시문 목록 → 답 목록. 길이순으로 묶되 한 묶음의 입력 토큰 합을 max_tokens 아래로, 메모리 부족이면 그 묶음만 반으로 나눠 다시."""
        lens = [len(tok(p)["input_ids"]) for p in prompts]
        order = sorted(range(len(prompts)), key=lambda i: -lens[i])
        out = [None] * len(prompts)
        groups, cur, cur_max = [], [], 0
        for i in order:                                         # 채움 때문에 묶음 크기 = 가장 긴 것 × 개수
            if cur and max(cur_max, lens[i]) * (len(cur) + 1) > max_tokens:
                groups.append(cur); cur, cur_max = [], 0
            cur.append(i); cur_max = max(cur_max, lens[i])
        if cur:
            groups.append(cur)
        stack = groups[::-1]
        while stack:
            g = stack.pop()
            oom = False
            try:
                for i, r in zip(g, generate_batch(llm, [prompts[i] for i in g], max_new_tokens=12)):
                    out[i] = r
            except torch.OutOfMemoryError:
                if len(g) == 1:
                    raise
                oom = True
            if oom:                                             # except 밖에서 메모리를 비우고 반으로(index.embed와 같은 이유)
                gc.collect(); torch.cuda.empty_cache()
                stats["oom_splits"] += 1
                stack += [g[len(g) // 2:], g[:len(g) // 2]]
        return out
    docs = sorted(ds.docs)
    if a.theta:
        hist = [[int(x.split(":")[0]), float(x.split(":")[1])] for x in a.history.split(",") if x]
        if a.shard:
            i, n = map(int, a.shard.split("/"))
            c, f = run(ds, docs[i::n], a.theta, ask, count, a.batch, log, part_name=f".s{i}")
            st_path = C.lumber_dir(a.theta, PROTECT) / f"{ds.name}.s{i}.stats.json"
            st_path.write_text(json.dumps({"shard": a.shard, "llm_calls": c, "parse_fail": f, "seconds": round(time.time() - t0, 1),
                                           "max_batch_tokens": a.max_batch_tokens, "oom_splits": stats["oom_splits"]}, indent=1), encoding="utf-8")
            log(f"문서 나눔 {a.shard} 끝: 호출 {c}, 해석 실패 {f}")
            return
        c1, f1 = run(ds, docs, a.theta, ask, count, a.batch, log)
        m1 = mean_tokens(ds, docs, a.theta, count)
        name = C.build(ds, "lumberchunker", {"theta": a.theta, "protect": PROTECT}, count=count, log_every=0)
        rec = T.record(ds, "lumberchunker", a.target, {"theta": a.theta, "protect": PROTECT}, name, hist + [[a.theta, round(m1, 2)]], t0, log=log)
        parts = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(C.lumber_dir(a.theta, PROTECT).glob(f"{ds.name}.s*.stats.json"))]
        stats = {"dataset": ds.name, "target": a.target, "theta": a.theta, "history": hist, "mean": rec["mean"],
                 "llm_calls": c1 + sum(p["llm_calls"] for p in parts), "parse_fail": f1 + sum(p["parse_fail"] for p in parts),
                 "seconds_gpu_sum": round(time.time() - t0 + sum(p["seconds"] for p in parts), 1), "shards": len(parts),
                 "judge_model": "gemma (common.models.LLM_MODEL, 4비트, 탐욕, 배치)", "max_batch_tokens": a.max_batch_tokens}
        (C.lumber_dir(a.theta, PROTECT) / f"{ds.name}.stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
        log(f"끝: {stats}")
        return
    # 1 보정(문서 일부)
    rng = random.Random(0)
    order = docs[:]
    rng.shuffle(order)
    total = sum(len(ds.docs[d]) for d in docs)
    calib, acc = [], 0
    for d in order:
        calib.append(d); acc += len(ds.docs[d])
        if acc >= a.calib * total:
            break
    theta0 = round(a.target / 0.6)
    c0, f0 = run(ds, calib, theta0, ask, count, a.batch, log)
    m0 = mean_tokens(ds, calib, theta0, count)
    theta1 = round(theta0 * a.target / m0)
    log(f"보정: 문서 {len(calib)}편(글자 {acc / total:.0%}), θ {theta0} → 평균 {m0:.1f} → θ {theta1}")
    # 2 전체
    c1, f1 = run(ds, docs, theta1, ask, count, a.batch, log)
    m1 = mean_tokens(ds, docs, theta1, count)
    name = C.build(ds, "lumberchunker", {"theta": theta1, "protect": PROTECT}, count=count, log_every=0)
    rec = T.record(ds, "lumberchunker", a.target, {"theta": theta1, "protect": PROTECT}, name, [[theta0, round(m0, 2)], [theta1, round(m1, 2)]], t0, log=log)
    stats = {"dataset": ds.name, "target": a.target, "theta_calib": theta0, "calib_docs": len(calib), "calib_mean": round(m0, 2), "theta": theta1,
             "mean": rec["mean"], "llm_calls": c0 + c1, "parse_fail": f0 + f1, "seconds": round(time.time() - t0, 1),
             "judge_model": "gemma (common.models.LLM_MODEL, 4비트, 탐욕, 배치)", "batch": a.batch, "max_batch_tokens": a.max_batch_tokens,
             "oom_splits": stats["oom_splits"]}
    (C.lumber_dir(theta1, PROTECT) / f"{ds.name}.stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"끝: {stats}")


if __name__ == "__main__":
    main()
