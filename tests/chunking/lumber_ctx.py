"""문맥 창 임베딩을 lumber 경계 판단에 쓰면 나아지나(tests 전용 실험, 2026-11-04). src/chunking은 바꾸지 않는다.

  source env.sh && CUDA_VISIBLE_DEVICES=0 .venv311/bin/python -W ignore tests/chunking/lumber_ctx.py --dataset vectara
  옵션: --variants sym,lr  --target 512

판(경계 판단에 넣는 단위 벡터만 다르고, 단위 나누기·θ까지 모으기·점수 식(1−cos)×균형^α·청크 글은 semantic_lumber와 같다)
  none  단위 하나만 임베딩(= 기존 semantic_lumber, 실험 1 결과를 그대로 비교에 씀. 여기서는 코드 대조에만 쓴다)
  sym   [앞 단위 + 나 + 뒤 단위]를 하나로 임베딩(LangChain semantic의 버퍼 방식) — 이웃 창이 겹쳐 경계가 가려질 수 있음
  lr    방향 있는 창: 앞 덩어리 평균에는 L(i) = [앞 단위 + 나], 뒤 덩어리 평균에는 R(i) = [나 + 뒤 단위]
        → 자리 j를 판단할 때 앞 덩어리의 마지막 L(j−1)은 j를, 뒤 덩어리의 첫 R(j)는 j−1을 보지 않는다(경계 너머를 안 봄)
크기: θ를 이분 탐색해 데이터셋 전체 평균 청크 토큰을 목표(기본 512) ±1%로(rag.tune.search, 창 임베딩은 메모 캐시).
평가: 기존 rag 부품 그대로(위치 검사 → bge-m3 인덱스 → 상위 100 → 채점 → 단순 재계산 대조), 저장은 tests/chunking/out/ctx/.
  비교 = 실험 1의 같은 목표 크기 lumber·recursive 질문별 점수(results/retrieval, 읽기만), 문서 단위 짝지은 부트스트랩 1,000번.
출력: tests/chunking/out/lumber_ctx_<데이터셋>.md / .json
"""
import argparse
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

from chunking import semantic_lumber as L  # noqa: E402
from rag import chunks as C  # noqa: E402
from rag import experiment as X  # noqa: E402
from rag import index as I  # noqa: E402
from rag import metrics as M  # noqa: E402
from rag import tune as T  # noqa: E402
from rag.datasets import load  # noqa: E402

OUT = HERE / "out" / "ctx"
KEYS = ("doc_hit5", "doc_mrr10", "ev_f1_5", "ev_mrr10")
JOIN = "\n"


def segment_ctx(tokens, emb_front, emb_back, theta, alpha=L.ALPHA):
    """semantic_lumber.segment와 같은 규칙. 앞 덩어리 평균은 emb_front, 뒤 덩어리 평균은 emb_back으로(둘이 같으면 원래와 같음)."""
    n = len(tokens)
    Tk = np.asarray(tokens, float)
    tok = np.concatenate([[0], np.cumsum(Tk)])
    SF = np.concatenate([np.zeros((1, emb_front.shape[1])), np.cumsum(emb_front.astype(np.float64) * Tk[:, None], axis=0)])
    SB = np.concatenate([np.zeros((1, emb_back.shape[1])), np.cumsum(emb_back.astype(np.float64) * Tk[:, None], axis=0)])

    def mean(S, a, b):
        v = (S[b] - S[a]) / max(tok[b] - tok[a], 1e-12)
        return v / (np.linalg.norm(v) + 1e-12)

    out, s = [], 0
    while s < n:
        if Tk[s] > theta:
            out.append((s, s + 1)); s += 1
            continue
        m = int(np.searchsorted(tok, tok[s] + theta, side="right")) - 1
        if m >= n:
            out.append((s, n)); break
        if Tk[m] > theta:
            out.append((s, m)); s = m
            continue
        js = np.arange(s + 1, m + 1)
        sims = np.array([mean(SF, s, j) @ mean(SB, j, m + 1) for j in js])
        bal = (tok[js] - tok[s]) * (tok[m + 1] - tok[js]) / (tok[m + 1] - tok[s])
        cut = int(js[np.argmax((1 - sims) * bal ** alpha)])
        out.append((s, cut)); s = cut
    return out


def windows(us, variant):
    """판마다 (앞 덩어리용 글, 뒤 덩어리용 글)."""
    n = len(us)
    if variant == "none":
        return us, us
    if variant == "sym":
        w = [JOIN.join(us[max(0, i - 1):i + 2]) for i in range(n)]
        return w, w
    if variant == "lr":
        return [JOIN.join(us[max(0, i - 1):i + 1]) for i in range(n)], [JOIN.join(us[i:i + 2]) for i in range(n)]
    raise ValueError(variant)


def chunk_all(ds, variant, theta, enc, count):
    """데이터셋 전체를 한 판·한 θ로 → {doc_id: 청크 글 목록}. 창 글은 모든 문서를 한 번에 임베딩(메모 캐시)."""
    per = {}
    texts = []
    for d in sorted(ds.docs):
        units = L.make_units(ds.docs[d], count, ds.lang, theta)
        us = [u for u, _ in units]
        f, b = windows(us, variant)
        per[d] = (us, f, b)
        texts += f + b
    enc(list(dict.fromkeys(texts)))                         # 새 글만 실제로 계산
    out = {}
    for d, (us, f, b) in per.items():
        if not us:
            out[d] = []
            continue
        ranges = segment_ctx(count(us), enc(f), enc(b), theta)
        st0 = L.unit_starts(ds.docs[d], us) + [len(ds.docs[d])]
        out[d] = [ds.docs[d][st0[i]:st0[j]].strip() for i, j in ranges]
    return out


def write_chunks(ds, name, pieces, count, params):
    rows = []
    for d in sorted(pieces):
        ps = pieces[d]
        spans, _ = C.align(ds.docs[d], ps, False, d)
        C.check(ds.docs[d], spans, ps, False, d)
        toks = count(ps) if ps else []
        rows += [{"chunk_id": f"{d}#{i}", "doc_id": d, "i": i, "start": s, "end": e, "n_tokens": int(t), "text": c}
                 for i, ((s, e), c, t) in enumerate(zip(spans, ps, toks))]
    out, meta, _ = C.paths(ds.name, name, OUT / "chunks")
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


def check_none_equals_lumber(ds, enc, count, n=3, theta=700):
    """none 판이 진짜 semantic_lumber.chunk와 같은 청크를 내는지(복사한 segment가 맞는지) 문서 n편으로 대조."""
    for d in sorted(ds.docs, key=lambda x: -len(ds.docs[x]))[:n]:
        units = L.make_units(ds.docs[d], count, ds.lang, theta)
        us = [u for u, _ in units]
        f, b = windows(us, "none")
        ranges = segment_ctx(count(us), enc(f), enc(b), theta)
        st0 = L.unit_starts(ds.docs[d], us) + [len(ds.docs[d])]
        mine = [ds.docs[d][st0[i]:st0[j]].strip() for i, j in ranges]
        if mine != L.chunk(ds.docs[d], enc, count, ds.lang, theta):
            raise SystemExit(f"{d}: none 판이 semantic_lumber.chunk와 다름(복사한 segment 확인 필요)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--variants", default="sym,lr")
    ap.add_argument("--target", type=int, default=512)
    a = ap.parse_args()
    log = lambda s: print(f"[{datetime.now():%H:%M:%S}] {s}", flush=True)
    ds = load(a.dataset)
    from common.models import load_embedder, make_encode, make_token_counter
    count = make_token_counter()
    base = make_encode(load_embedder())
    enc = C.memo_encode(lambda ts: I.embed(list(ts), base)[0])
    check_none_equals_lumber(ds, enc, count)
    log(f"{ds.name}: none 판 = semantic_lumber.chunk 대조 통과")
    sizes = {(r["dataset"], r["target"], r["chunker"]): r for r in T.load_sizes()}
    ref = {c: sizes[(ds.name, a.target, c)] for c in ("semantic_lumber", "recursive")}
    ref_sc = {c: {x["qid"]: x for x in map(json.loads, (M.RESULTS / ds.name / f"{r['name']}.all.scores.jsonl").read_text(encoding="utf-8").splitlines())}
              for c, r in ref.items()}
    ref_rows = C.load_chunks(ds, ref["semantic_lumber"]["name"])
    ref_starts = {(r["doc_id"], r["start"]) for r in ref_rows}
    starts = M.token_starts(ds, log=lambda s: None)
    doc_of = {q.qid: q.doc_id for q in ds.qs}
    report = {"dataset": ds.name, "target": a.target, "variants": {}}
    for v in a.variants.split(","):
        t0 = time.time()
        cache = {}

        def mean_tokens(theta):
            if theta not in cache:
                ps = chunk_all(ds, v, theta, enc, count)
                cache[theta] = (ps, count([c for d in sorted(ps) for c in ps[d]]))
            return st.mean(cache[theta][1])
        theta, m, tries = T.search(mean_tokens, a.target, int(a.target * 2.5), a.target, True, 32, 50000,
                                   log=lambda s: log(f"  {v} θ{s.strip()}"))
        name = f"lumberctx_{v}_t{theta}"
        rows = write_chunks(ds, name, cache[theta][0], count, {"variant": v, "theta": theta, "alpha": L.ALPHA})
        log(f"{v}: θ {theta}, 평균 {m:.1f}, 청크 {len(rows):,}, 기존 lumber와 같은 시작 위치 "
            f"{len({(r['doc_id'], r['start']) for r in rows} & ref_starts) / len(rows):.1%}, {time.time() - t0:.0f}s")
        I.build(ds, name, base, OUT / "chunks", OUT / "index", log=log)
        hits = I.search(ds, name, base, chunks_root=OUT / "chunks", root=OUT / "index")
        X.check_hits(hits, rows, I.TOP_K)
        sc = M.score(ds, rows, hits, starts, None)
        X.audit(ds, rows, hits, starts, sc)
        mine = {x["qid"]: x for x in sc}
        qids = sorted(mine)
        res = {"theta": theta, "mean": round(m, 1), "chunks": len(rows), "summary": M.summarize(sc),
               "same_starts_as_lumber": round(len({(r["doc_id"], r["start"]) for r in rows} & ref_starts) / len(rows), 4),
               "top5_tokens": round(st.mean(x["top5_tokens"] for x in sc), 1), "seconds": round(time.time() - t0, 1), "vs": {}}
        for c in ("semantic_lumber", "recursive"):
            res["vs"][c] = {k: dict(zip(("diff", "lo", "hi"), (round(x, 4) for x in boot(np.array([mine[q][k] - ref_sc[c][q][k] for q in qids]), doc_of, qids))))
                            for k in KEYS}
        report["variants"][v] = res
        log(f"{v}: " + " ".join(f"{k} {res['summary'][k]:.3f}" for k in KEYS) + " | 단순 재계산 대조 일치")
    # 표
    base_sum = {c: M.summarize(list(ref_sc[c].values())) for c in ref_sc}
    Ls = [f"# lumber 문맥 창 실험: {ds.name}, 평균 {a.target}토큰 (질문 {len(ds.qs)}개, 전체 질문)", "",
          "| 판 | θ | 평균 | 상위5 토큰 | " + " | ".join(KEYS) + " | 기존 lumber와 같은 시작 위치 |", "|" + "---|" * (5 + len(KEYS))]
    for c, lab in (("recursive", "recursive(실험 1)"), ("semantic_lumber", "lumber(실험 1)")):
        sc_all = list(ref_sc[c].values())
        Ls.append(f"| {lab} | {ref[c]['params'].get('theta', '-')} | {ref[c]['mean']} | {st.mean(x['top5_tokens'] for x in sc_all):.0f} | "
                  + " | ".join(f"{base_sum[c][k]:.3f}" for k in KEYS) + " | - |")
    for v, r in report["variants"].items():
        Ls.append(f"| lumber+{v} | {r['theta']} | {r['mean']} | {r['top5_tokens']:.0f} | " + " | ".join(f"{r['summary'][k]:.3f}" for k in KEYS)
                  + f" | {r['same_starts_as_lumber']:.1%} |")
    for c in ("semantic_lumber", "recursive"):
        Ls += ["", f"## 새 판 − {c}(실험 1) 차이, 95% 구간(문서 단위 짝지은 부트스트랩 1,000번)", "", "| 판 | " + " | ".join(KEYS) + " |", "|" + "---|" * (1 + len(KEYS))]
        for v, r in report["variants"].items():
            cells = []
            for k in KEYS:
                x = r["vs"][c][k]
                mark = "▲" if x["lo"] > 0 else ("▼" if x["hi"] < 0 else "·")
                cells.append(f"{mark} {x['diff']:+.3f} [{x['lo']:+.3f}, {x['hi']:+.3f}]")
            Ls.append(f"| lumber+{v} | " + " | ".join(cells) + " |")
    (HERE / "out").mkdir(exist_ok=True)
    (HERE / "out" / f"lumber_ctx_{ds.name}.md").write_text("\n".join(Ls) + "\n", encoding="utf-8")
    (HERE / "out" / f"lumber_ctx_{ds.name}.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n".join(Ls), flush=True)


if __name__ == "__main__":
    main()
