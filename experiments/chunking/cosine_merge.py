"""코사인 순서 병합 청커 실험(tests 전용, 2026-11-04). src/chunking은 바꾸지 않는다.

  source env.sh && CUDA_VISIBLE_DEVICES=0 .venv311/bin/python -W ignore experiments/chunking/cosine_merge.py --dataset vectara
  옵션: --variants cos,rand,edge  --target 512

알고리즘(아래에서 위로): 단위(= units.make_units와 같은 단위: 문단, θ 넘는 문단은 줄·문장, 표·수식 보호) 하나 = 조각 하나로 시작.
  이웃한 두 조각 쌍 중 점수가 가장 높은 쌍부터 합친다. 합친 토큰(단위 토큰 합)이 θ를 넘으면 그 쌍은 영영 합치지 않는다(조각은 커지기만 하므로).
  합칠 수 있는 쌍이 없으면 끝. 벌점·균형 항·임계값 없음, 매개변수는 θ 하나(평균 크기는 θ로 맞춤).
  성질: 끝난 뒤 이웃한 두 청크는 합치면 반드시 θ를 넘는다(check_maximal로 확인) → 크기가 대체로 θ/2~θ에 모인다.
판(합치는 순서만 다름)
  cos   조각 벡터(단위 벡터의 토큰 가중 평균) 사이 코사인이 높은 쌍부터
  rand  무작위 순서(문서마다 시드 고정) — 같은 크기 규칙에서 코사인이 실제로 보태는 가치를 재는 대조군
  edge  두 조각이 맞닿은 단위끼리(왼쪽 조각의 마지막 단위 · 오른쪽 조각의 첫 단위)의 코사인이 높은 쌍부터
  ward  합치면 늘어나는 청크 안 흩어짐이 가장 작은 쌍부터(인접 제약 Ward = CONISS·adjclust, 크기 = 토큰 수, 2026-11-04 개선안 1)
  (띠 평균 band2는 2026-11-04 docx에서 ward보다 낮아 사용자 결정으로 삭제)
동점은 왼쪽 위치가 앞인 쌍 먼저(결정적). 청크 글 = 원문을 단위 시작 위치에서 잘라 낸 부분(lumber와 같음).
평가: experiments/chunking/lumber_ctx.py와 같은 틀(위치 검사 → bge-m3 인덱스 → 상위 100 → 채점 → 단순 재계산 대조 → 실험 1 lumber·recursive와 부트스트랩).
출력: experiments/chunking/out/cosine_merge_<데이터셋>.md / .json, 청크·벡터는 experiments/chunking/out/cmerge/
"""
import argparse
import hashlib
import heapq
import json
import random
import statistics as st
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
sys.path.insert(0, str(HERE))

from chunking import units as L  # noqa: E402
from rag import chunks as C  # noqa: E402
from rag import experiment as X  # noqa: E402
from rag import index as I  # noqa: E402
from rag import metrics as M  # noqa: E402
from rag import tune as T  # noqa: E402
from rag.datasets import load  # noqa: E402

OUT = HERE / "out" / "cmerge"
KEYS = ("doc_hit5", "doc_mrr10", "ev_f1_5", "ev_mrr10")
CTX_OUT = HERE / "out" / "ctx"          # 옛 lumber_ctx(2026-11-11 삭제)와 같은 청크 저장 위치
SEED = 0


# ---------- 옛 lumber_ctx에서 옮긴 공용 함수(2026-11-11) ----------

def write_chunks(ds, name, pieces, count, params):
    rows = []
    for d in sorted(pieces):
        ps = pieces[d]
        spans, _ = C.align(ds.docs[d], ps, False, d)
        C.check(ds.docs[d], spans, ps, False, d)
        toks = count(ps) if ps else []
        rows += [{"chunk_id": f"{d}#{i}", "doc_id": d, "i": i, "start": s, "end": e, "n_tokens": int(t), "text": c}
                 for i, ((s, e), c, t) in enumerate(zip(spans, ps, toks))]
    out, meta, _ = C.paths(ds.name, name, CTX_OUT / "chunks")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    meta.write_text(json.dumps({"dataset": ds.name, "chunker": "lumber_ctx(tests)", "params": params, "corpus_hash": C.corpus_hash(ds.docs),
                                "chunks_version": C.VERSION, "name": name, "summary": C.summary(rows),
                                "created": datetime.now().isoformat(timespec="seconds")}, ensure_ascii=False, indent=1), encoding="utf-8")
    return rows


def boot(diff, doc_of, qids, B=1000, seed=0):
    docs = sorted({doc_of[q] for q in qids})
    pos = {d: i for i, d in enumerate(docs)}
    s, n = np.zeros(len(docs)), np.zeros(len(docs))
    for q, x in zip(qids, diff):
        s[pos[doc_of[q]]] += x
        n[pos[doc_of[q]]] += 1
    w = np.random.default_rng(seed).multinomial(len(docs), np.full(len(docs), 1 / len(docs)), size=B)
    m = (w @ s) / (w @ n)
    return float(diff.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))



def blocked_boundaries(emb, stop):
    """고정 경계(2026-11-04 (가)): 문서 안 이웃 단위 코사인 중 하위 stop%인 자리(경계 = 오른쪽 단위 번호). stop 0이면 없음."""
    if stop <= 0 or len(emb) < 2:
        return frozenset()
    sims = np.sum(np.asarray(emb[:-1], np.float64) * np.asarray(emb[1:], np.float64), axis=1)
    thr = np.percentile(sims, stop)
    return frozenset(i + 1 for i, x in enumerate(sims) if x <= thr)


def merge_ranges(tokens, emb, theta, variant, seed=0, blocked=frozenset()):
    """단위 토큰 수·단위 벡터(길이 1) → 청크 범위 [(i, j)] (j 미포함, 순서대로)."""
    n = len(tokens)
    if n == 0:
        return []
    tokens = [int(t) for t in tokens]
    emb = np.asarray(emb, dtype=np.float64)
    seg = {i: {"s": i, "e": i + 1, "tok": tokens[i], "sum": emb[i] * tokens[i], "ver": 0} for i in range(n)}
    left = {i: (i - 1 if i > 0 else None) for i in range(n)}
    right = {i: (i + 1 if i < n - 1 else None) for i in range(n)}
    rng = random.Random(seed)
    heap = []

    def score(a, b):
        if variant == "cos":
            u, v = seg[a]["sum"], seg[b]["sum"]
            return float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12))
        if variant == "edge":
            return float(emb[seg[a]["e"] - 1] @ emb[seg[b]["s"]])
        if variant == "rand":
            return rng.random()
        if variant == "ward":                            # 합치면 늘어나는 흩어짐(제곱합) = nA·nB/(nA+nB)·‖μA−μB‖², 작을수록 먼저 → 점수는 음수
            na, nb = seg[a]["tok"], seg[b]["tok"]
            d = seg[a]["sum"] / na - seg[b]["sum"] / nb
            return -float(na * nb / (na + nb) * (d @ d))
        raise ValueError(variant)

    def push(a, b):
        if a is None or b is None or seg[a]["tok"] + seg[b]["tok"] > theta or seg[b]["s"] in blocked:
            return                                       # 합치면 θ 초과(앞으로도 못 합침) 또는 고정 경계
        heapq.heappush(heap, (-score(a, b), seg[a]["s"], a, b, seg[a]["ver"], seg[b]["ver"]))

    for i in range(n - 1):
        push(i, i + 1)
    while heap:
        _, _, a, b, va, vb = heapq.heappop(heap)
        if a not in seg or b not in seg or seg[a]["ver"] != va or seg[b]["ver"] != vb or right[a] != b:
            continue                                     # 낡은 후보
        if seg[a]["tok"] + seg[b]["tok"] > theta:
            continue
        A, B = seg[a], seg.pop(b)
        A["e"], A["tok"], A["sum"], A["ver"] = B["e"], A["tok"] + B["tok"], A["sum"] + B["sum"], A["ver"] + 1
        right[a] = right.pop(b)
        left.pop(b)
        if right[a] is not None:
            left[right[a]] = a
        push(left[a], a)
        push(a, right[a])
    return sorted((v["s"], v["e"]) for v in seg.values())


def check_maximal(tokens, ranges, theta, blocked=frozenset()):
    """이웃한 두 청크는 합치면 θ를 넘거나, 둘 사이가 고정 경계여야 한다(더 합칠 수 있는데 멈추지 않았는지). 고정 경계는 모두 청크 경계여야 한다."""
    tok = np.concatenate([[0], np.cumsum(tokens)])
    cuts = {c for (_, _), (c, _) in zip(ranges, ranges[1:])}
    if not set(blocked) <= cuts:
        raise AssertionError(f"고정 경계가 청크 안에 묻힘 {sorted(set(blocked) - cuts)[:5]}")
    for (a, b), (c, d) in zip(ranges, ranges[1:]):
        assert b == c, "청크가 이어지지 않음"
        if c not in blocked and tok[d] - tok[a] <= theta:
            raise AssertionError(f"합칠 수 있는 이웃이 남음 {(a, b)}+{(c, d)}")


def chunk_all(ds, variant, theta, enc, count, check=True, stop=0):
    per, texts = {}, []
    for d in sorted(ds.docs):
        us = [u for u, _ in L.make_units(ds.docs[d], count, ds.lang, theta)]
        per[d] = us
        texts += us
    enc(list(dict.fromkeys(texts)))
    out = {}
    for d, us in per.items():
        if not us:
            out[d] = []
            continue
        toks = count(us)
        seed = int(hashlib.md5(f"{SEED}:{d}".encode()).hexdigest()[:8], 16)
        emb = enc(us)
        blocked = blocked_boundaries(emb, stop)
        ranges = merge_ranges(toks, emb, theta, variant, seed, blocked)
        if check:
            check_maximal(toks, ranges, theta, blocked)
        st0 = L.unit_starts(ds.docs[d], us) + [len(ds.docs[d])]
        out[d] = [ds.docs[d][st0[i]:st0[j]].strip() for i, j in ranges]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--variants", default="cos,rand,edge")
    ap.add_argument("--target", type=int, default=512)
    ap.add_argument("--stop", type=int, default=0, help="고정 경계: 문서 안 이웃 단위 코사인 하위 몇 %%(0이면 없음)")
    ap.add_argument("--compare", default="", help="함께 비교할 이전 실행 판(멈춤 없음, 저장된 청크·벡터로 다시 검색만), 예: cos,rand,edge")
    ap.add_argument("--tag", default="", help="결과 파일 이름 꼬리표(예: ward_band)")
    a = ap.parse_args()
    log = lambda s: print(f"[{datetime.now():%H:%M:%S}] {s}", flush=True)
    CTX_OUT = OUT                                          # write_chunks 저장 위치
    ds = load(a.dataset)
    from common.models import load_embedder, make_encode, make_token_counter
    count = make_token_counter()
    base = make_encode(load_embedder())
    enc = C.memo_encode(lambda ts: I.embed(list(ts), base)[0])
    sizes = {(r["dataset"], r["target"], r["chunker"]): r for r in T.load_sizes()}
    ref = {c: sizes[(ds.name, a.target, c)] for c in ("semantic_lumber", "recursive")}
    ref_sc = {c: {x["qid"]: x for x in map(json.loads, (M.RESULTS / ds.name / f"{r['name']}.all.scores.jsonl").read_text(encoding="utf-8").splitlines())}
              for c, r in ref.items()}
    ref_starts = {c: {(r["doc_id"], r["start"]) for r in C.load_chunks(ds, ref[c]["name"])} for c in ref}
    starts = M.token_starts(ds, log=lambda s: None)
    doc_of = {q.qid: q.doc_id for q in ds.qs}
    sfx = f"_s{a.stop}" if a.stop else ""
    out_sfx = sfx + (f"_{a.tag}" if a.tag else "")
    report = {"dataset": ds.name, "target": a.target, "stop": a.stop, "variants": {}}
    by_variant = {}
    for v in a.variants.split(","):
        t0 = time.time()
        cache = {}

        def mean_tokens(theta):
            if theta not in cache:
                ps = chunk_all(ds, v, theta, enc, count, stop=a.stop)
                cache[theta] = (ps, count([c for d in sorted(ps) for c in ps[d]]))
            return st.mean(cache[theta][1])
        theta, m, tries = T.search(mean_tokens, a.target, int(a.target * 2.5), a.target, True, 32, 50000,
                                   log=lambda s: log(f"  {v} θ{s.strip()}"))
        if abs(m - a.target) > T.TOL * a.target:
            log(f"{v}: 목표 {a.target}에 닿지 못함(가장 가까운 평균 {m:.1f}, θ {theta}) → 평가하지 않음")
            continue
        name = f"cmerge_{v}{sfx}_t{theta}"
        rows = write_chunks(ds, name, cache[theta][0], count, {"variant": v, "theta": theta, "seed": SEED})
        tk = sorted(r["n_tokens"] for r in rows)
        q = lambda f: tk[min(len(tk) - 1, int(f * len(tk)))]
        same = {c: len({(r["doc_id"], r["start"]) for r in rows} & ref_starts[c]) / len(rows) for c in ref_starts}
        log(f"{v}: θ {theta}, 평균 {m:.1f}, 중앙 {st.median(tk)}, 10~90% {q(.1)}~{q(.9)}, 청크 {len(rows):,}, "
            f"경계가 lumber와 같음 {same['semantic_lumber']:.1%} / recursive와 같음 {same['recursive']:.1%}, {time.time() - t0:.0f}s")
        I.build(ds, name, base, OUT / "chunks", OUT / "index", log=log)
        hits = I.search(ds, name, base, chunks_root=OUT / "chunks", root=OUT / "index")
        X.check_hits(hits, rows, I.TOP_K)
        sc = M.score(ds, rows, hits, starts, None)
        X.audit(ds, rows, hits, starts, sc)
        mine = {x["qid"]: x for x in sc}
        by_variant[v] = mine
        qids = sorted(mine)
        res = {"theta": theta, "mean": round(m, 1), "median": st.median(tk), "p10": q(.1), "p90": q(.9), "chunks": len(rows),
               "summary": M.summarize(sc), "same_starts": {c: round(x, 4) for c, x in same.items()},
               "top5_tokens": round(st.mean(x["top5_tokens"] for x in sc), 1), "seconds": round(time.time() - t0, 1), "vs": {}}
        for c in ("semantic_lumber", "recursive"):
            res["vs"][c] = {k: dict(zip(("diff", "lo", "hi"), (round(x, 4) for x in boot(np.array([mine[q][k] - ref_sc[c][q][k] for q in qids]), doc_of, qids))))
                            for k in KEYS}
        report["variants"][v] = res
        log(f"{v}: " + " ".join(f"{k} {res['summary'][k]:.3f}" for k in KEYS) + " | 단순 재계산 대조 일치")
    base_sum = {c: M.summarize(list(ref_sc[c].values())) for c in ref_sc}
    Ls = [f"# 코사인 순서 병합 실험: {ds.name}, 평균 {a.target}토큰" + (f", 고정 경계 = 문서 안 이웃 코사인 하위 {a.stop}%" if a.stop else "") + f" (질문 {len(ds.qs)}개, 전체 질문)", "",
          "| 판 | θ | 평균 | 중앙 | 10~90% | 상위5 토큰 | " + " | ".join(KEYS) + " | 경계 같음(lumber / recursive) |", "|" + "---|" * (7 + len(KEYS))]
    for c, lab in (("recursive", "recursive(실험 1)"), ("semantic_lumber", "lumber(실험 1)")):
        sc_all = list(ref_sc[c].values())
        Ls.append(f"| {lab} | {ref[c]['params'].get('theta', '-')} | {ref[c]['mean']} | {ref[c]['median']} | {ref[c]['p10']}~{ref[c]['p90']} | "
                  f"{st.mean(x['top5_tokens'] for x in sc_all):.0f} | " + " | ".join(f"{base_sum[c][k]:.3f}" for k in KEYS) + " | - |")
    for v, r in report["variants"].items():
        Ls.append(f"| merge-{v}{sfx} | {r['theta']} | {r['mean']} | {r['median']} | {r['p10']}~{r['p90']} | {r['top5_tokens']:.0f} | "
                  + " | ".join(f"{r['summary'][k]:.3f}" for k in KEYS) + f" | {r['same_starts']['semantic_lumber']:.0%} / {r['same_starts']['recursive']:.0%} |")
    for c in ("semantic_lumber", "recursive"):
        Ls += ["", f"## 새 판 − {c}(실험 1), 95% 구간(문서 단위 짝지은 부트스트랩 1,000번)", "", "| 판 | " + " | ".join(KEYS) + " |", "|" + "---|" * (1 + len(KEYS))]
        for v, r in report["variants"].items():
            cells = []
            for k in KEYS:
                x = r["vs"][c][k]
                cells.append(f"{'▲' if x['lo'] > 0 else ('▼' if x['hi'] < 0 else '·')} {x['diff']:+.3f} [{x['lo']:+.3f}, {x['hi']:+.3f}]")
            Ls.append(f"| merge-{v} | " + " | ".join(cells) + " |")
    if a.stop:                                            # 같은 판의 멈춤 없는 결과(이전 실행, 저장된 청크·벡터로 다시 검색만)와 짝지음
        Ls += ["", "## 같은 판의 멈춤 없는 결과(이전 실행)", "", "| 판 | θ | 평균 | 중앙 | 10~90% | 상위5 토큰 | " + " | ".join(KEYS) + " | - |", "|" + "---|" * (7 + len(KEYS))]
        prev = json.loads((HERE / "out" / f"cosine_merge_{ds.name}.json").read_text(encoding="utf-8"))["variants"]
        for v in list(by_variant):
            if v in prev:
                nm = f"cmerge_{v}_t{prev[v]['theta']}"
                rows0 = C.load_chunks(ds, nm, root=OUT / "chunks")
                h0 = I.search(ds, nm, base, chunks_root=OUT / "chunks", root=OUT / "index")
                by_variant[f"{v}(멈춤 없음)"] = {x["qid"]: x for x in M.score(ds, rows0, h0, starts, None)}
                s0 = M.summarize(list(by_variant[f"{v}(멈춤 없음)"].values()))
                Ls.append(f"| merge-{v}(멈춤 없음) | {prev[v]['theta']} | {prev[v]['mean']} | {prev[v]['median']} | {prev[v]['p10']}~{prev[v]['p90']} | "
                          f"{prev[v]['top5_tokens']:.0f} | " + " | ".join(f"{s0[k]:.3f}" for k in KEYS) + " | - |")
    if a.compare and not a.stop:                          # 이전 실행 판(같은 조건)을 저장된 청크·벡터로 다시 채점해 짝지음
        Ls += ["", "## 이전 실행 판(같은 조건, 저장된 청크·벡터로 다시 채점)", "", "| 판 | θ | 평균 | 중앙 | 10~90% | 상위5 토큰 | " + " | ".join(KEYS) + " | - |", "|" + "---|" * (7 + len(KEYS))]
        prev = json.loads((HERE / "out" / f"cosine_merge_{ds.name}.json").read_text(encoding="utf-8"))["variants"]
        for v in a.compare.split(","):
            nm = f"cmerge_{v}_t{prev[v]['theta']}"
            rows0 = C.load_chunks(ds, nm, root=OUT / "chunks")
            h0 = I.search(ds, nm, base, chunks_root=OUT / "chunks", root=OUT / "index")
            by_variant[v] = {x["qid"]: x for x in M.score(ds, rows0, h0, starts, None)}
            s0 = M.summarize(list(by_variant[v].values()))
            Ls.append(f"| merge-{v}(이전) | {prev[v]['theta']} | {prev[v]['mean']} | {prev[v]['median']} | {prev[v]['p10']}~{prev[v]['p90']} | "
                      f"{prev[v]['top5_tokens']:.0f} | " + " | ".join(f"{s0[k]:.3f}" for k in KEYS) + " | - |")
    new = [v for v in report["variants"]]
    cand = [("cos", "rand"), ("edge", "rand"), ("cos", "edge")] + [(v, f"{v}(멈춤 없음)") for v in ("cos", "edge", "rand")]
    cand += [(x, y) for x in new for y in ("rand", "cos", "edge") if x != y and (x, y) not in cand] + [(x, y) for x in new for y in new if x < y]
    pairs = [(x, y) for x, y in cand if x in by_variant and y in by_variant]
    if pairs:
        Ls += ["", "## 판끼리 차이(같은 크기 규칙에서 합치는 순서의 효과), 95% 구간", "", "| 비교 | " + " | ".join(KEYS) + " |", "|" + "---|" * (1 + len(KEYS))]
        report["pairs"] = {}
        for x, y in pairs:
            qids = sorted(by_variant[x])
            cells, rec = [], {}
            for k in KEYS:
                d, lo, hi = boot(np.array([by_variant[x][q][k] - by_variant[y][q][k] for q in qids]), doc_of, qids)
                rec[k] = {"diff": round(d, 4), "lo": round(lo, 4), "hi": round(hi, 4)}
                cells.append(f"{'▲' if lo > 0 else ('▼' if hi < 0 else '·')} {d:+.3f} [{lo:+.3f}, {hi:+.3f}]")
            report["pairs"][f"{x}-{y}"] = rec
            Ls.append(f"| {x} − {y} | " + " | ".join(cells) + " |")
    (HERE / "out").mkdir(exist_ok=True)
    (HERE / "out" / f"cosine_merge_{ds.name}{out_sfx}.md").write_text("\n".join(Ls) + "\n", encoding="utf-8")
    (HERE / "out" / f"cosine_merge_{ds.name}{out_sfx}.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n".join(Ls), flush=True)


if __name__ == "__main__":
    main()
