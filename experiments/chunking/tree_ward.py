"""제목 트리 Ward 청커 시험(tests 전용, 2026-11-11). src는 바꾸지 않는다.

  준비물: 구조 Ward 캐시(experiments/chunking/out/ws/cache/<ds>_t<θ>.pkl: 구조 단위 + 단위 임베딩). θ = 청크 상한(기본 1,024 = 예산 2,048의 절반).
  λ 곡선(팔꿈치):  ... tree_ward.py --dataset docx_corpus --curve
  한 λ 실행:      ... tree_ward.py --dataset docx_corpus --lam 50 [--header]     (--lam elbow 이면 곡선의 팔꿈치 값)

알고리즘(위에서부터 재귀, 기준은 하나: Ward 흩어짐 증가 ΔSSE 대 청크 비용 λ)
  ① 제목 트리: 구조 파일의 제목 수준으로 트리(같거나 높은 수준 제목이 나오면 절이 끝남). 문서 안 제목 수준이 하나뿐이면
     번호 깊이("1" → 1, "1.2" → 2, "1.2.3" → 3)로 수준을 보완. 단위는 시작 위치를 담는 가장 깊은 절에 속함.
  ② 잎 절(하위 절 없음)과 각 절의 머리 부분(첫 하위 절 앞): KCP 동적 계획법 min Σ[SSE + λ](청크 ≤ θ, 복사 단위는 청크 맨 앞)
     = 구조 없는 정확한 Ward와 같은 식(ward_struct.dp_struct, 벌점 가중 1).
  ③ 하위 절 결과를 이어 붙인 뒤, 같은 부모 안에서만 이웃 조각을 Ward로 합침: ΔSSE = SSE(A∪B) − SSE(A) − SSE(B)가 가장 작은 쌍부터,
     ΔSSE < λ이고 합친 크기 ≤ θ이며 뒤 조각이 복사 단위로 시작하지 않을 때. ΔSSE는 (m_A·m_B/(m_A+m_B))‖μ_A − μ_B‖²라
     아주 작은 조각은 거의 0 → 자동으로 더 비슷한 이웃과 합쳐짐(하한 임계값 불필요). 모두 합쳐지면 = 절 통째로 한 청크.
  ④ 머리말(--header, 임베딩용): "문서 제목\\n상위 제목들…\\n" + 청크 글(Docling contextualize와 같은 형식: 제목들을 줄바꿈으로 이은 뒤 본문).
     청크 위치(start/end/copies)는 그대로라 위치 기반 채점에 영향 없음.
λ 자동 결정(질문 안 봄): λ 격자마다 코퍼스 전체의 (청크 수 K, 총 SSE)를 구해 정규화한 곡선에서 양 끝을 잇는 직선과 가장 먼 점(Kneedle).
"""
import argparse
import json
import math
import pickle
import re
import statistics as st
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))
import ward_struct as W  # noqa: E402
from rag import chunks as C  # noqa: E402
from rag import experiment as X  # noqa: E402
from rag import index as I  # noqa: E402
from rag import metrics as M  # noqa: E402
from rag.datasets import load  # noqa: E402

OUT = HERE / "out" / "tw"
NUM = re.compile(r"^\s*(\d+(?:\.\d+)*)[.)]?\s")


# ---------- 제목 트리 ----------

def levels_of(text, heads):
    """제목마다 수준. 문서 안 수준이 하나뿐이면 번호 깊이로 보완(번호 없는 제목은 1)."""
    lv = [h["level"] if h["level"] is not None else 1 for h in heads]
    if len(set(lv)) <= 1:
        out = []
        for h in heads:
            m = NUM.match(text[h["start"]:h["end"]])
            out.append(m.group(1).count(".") + 1 if m else 1)
        return out
    return lv


def build_tree(text, srec, units):
    """→ 루트 노드 {a, b, title, kids}(a, b = 단위 번호 구간). 제목은 단위 시작 위치로 찾음(제목 단위는 다음 단위와 붙어 있을 수 있음)."""
    heads = sorted(srec["headings"], key=lambda h: h["start"])
    lv = levels_of(text, heads)
    ustart = [u["main"][0] for u in units]
    root = {"a": 0, "b": len(units), "title": None, "level": 0, "kids": []}
    stack = [root]
    for h, l in zip(heads, lv):
        i = next((k for k, s in enumerate(ustart) if s >= h["start"]), None)
        if i is None or (units[i]["main"][0] != h["start"]):     # 제목이 단위 시작에 없으면(표 안 등) 트리에 안 넣음
            continue
        while len(stack) > 1 and stack[-1]["level"] >= l:
            stack.pop()
        node = {"a": i, "b": None, "title": text[h["start"]:h["end"]].strip(), "level": l, "kids": []}
        stack[-1]["kids"].append(node)
        stack.append(node)
    def close(n, end):
        n["b"] = end
        for k, nxt in zip(n["kids"], n["kids"][1:] + [None]):
            close(k, nxt["a"] if nxt else end)
    close(root, len(units))
    return root


# ---------- Ward 조각 ----------

class Seg:
    __slots__ = ("i", "j", "m", "S", "sse")

    def __init__(self, i, j, tok, V):
        w = tok[i:j]
        self.i, self.j, self.m = i, j, float(w.sum())
        self.S = (w[:, None] * V[i:j]).sum(0)
        self.sse = self.m - float(self.S @ self.S) / self.m

    def merged(self, o):
        s = Seg.__new__(Seg)
        s.i, s.j, s.m, s.S = self.i, o.j, self.m + o.m, self.S + o.S
        s.sse = s.m - float(s.S @ s.S) / s.m
        return s


def merge_siblings(segs, lam, cap, start_only, bounds=frozenset(), cross=1.0):
    """이웃 조각 Ward 합치기(가장 작은 ΔSSE부터, ΔSSE < 문턱, 크기 ≤ θ, 뒤 조각이 복사 단위로 시작하지 않음).
    문턱 = λ, 단 두 조각 사이가 하위 절 경계(bounds: 하위 절 시작 단위 번호)면 λ·cross(2026-11-11 안 A: 하위 절을 넘는 합치기를 엄격하게).
    순서: 문턱 대비 비율(ΔSSE / 문턱)이 가장 작은 쌍부터."""
    segs = list(segs)
    while len(segs) > 1:
        best, bk = None, None
        for k in range(len(segs) - 1):
            a, b = segs[k], segs[k + 1]
            if start_only[b.i] or a.m + b.m > cap:
                continue
            c = a.merged(b)
            d = (c.sse - a.sse - b.sse) / (lam * cross if b.i in bounds else lam)
            if best is None or d < best:
                best, bk = d, k
        if best is None or best >= 1.0:
            break
        segs[bk:bk + 2] = [segs[bk].merged(segs[bk + 1])]
    return segs


def solve(node, tok, V, lam, cap, start_only, cross=1.0):
    """노드 → 조각 목록(위에서부터 재귀: 머리 부분 + 하위 절 결과를 같은 부모 안에서 합침)."""
    if not node["kids"]:
        return dp(node["a"], node["b"], tok, V, lam, cap, start_only)
    segs = dp(node["a"], node["kids"][0]["a"], tok, V, lam, cap, start_only)
    for k in node["kids"]:
        segs += solve(k, tok, V, lam, cap, start_only, cross)
    return merge_siblings(segs, lam, cap, start_only, frozenset(k["a"] for k in node["kids"]), cross)


def dp(a, b, tok, V, lam, cap, start_only):
    if b <= a:
        return []
    rg = W.dp_struct(tok[a:b].tolist(), V[a:b], cap, lam, [1.0] * (b - a), start_only[a:b])
    return [Seg(a + i, a + j, tok, V) for i, j in rg]


# ---------- 구조 기준선(2026-11-11): 제목 트리 Ward와 같은 트리·단위, 의미 판단 없이 절 단위 + max_tokens ----------

def para_starts(text, units):
    """단위마다 문단 시작인가(앞이 빈 줄이거나 문서 처음)."""
    out = []
    for u in units:
        s0 = u["main"][0]
        out.append(s0 == 0 or text[:s0].rstrip(" \t").endswith("\n\n") or not text[:s0].strip())
    return out


def pack(a, b, tok, cap, start_only, pstart):
    """[a, b) 단위를 순서대로 담기: 문단을 통째로 앞에서부터 max까지 묶고, max보다 큰 문단은 단위(문장·표 조각)로 묶음.
    복사 단위(표 둘째 조각부터)는 청크 맨 앞에만."""
    paras, k = [], a
    for i in range(a + 1, b + 1):
        if i == b or pstart[i] or start_only[i]:
            paras.append((k, i)); k = i
    out, cs, size = [], None, 0.0
    def flush():
        nonlocal cs, size
        if cs is not None:
            out.append((cs[0], cs[1])); cs, size = None, 0.0
    for p0, p1 in paras:
        ps = float(tok[p0:p1].sum())
        if ps > cap:                                   # 큰 문단 → 단위로
            flush()
            for i in range(p0, p1):
                t = float(tok[i])
                if cs is None or start_only[i] or size + t > cap:
                    flush(); cs = [i, i + 1]; size = t
                else:
                    cs[1] = i + 1; size += t
            flush()
            continue
        if cs is None or start_only[p0] or size + ps > cap:
            flush(); cs = [p0, p1]; size = ps
        else:
            cs[1] = p1; size += ps
    flush()
    return out


def solve_struct(node, tok, cap, start_only, pstart, start=None):
    """절(노드) 전체 ≤ max → 한 청크. 넘으면: 머리 부분(첫 하위 절 전까지)은 pack, 하위 절마다 재귀.
    머리 부분이 제목 단위뿐이면(본문 없음) 첫 하위 절 앞에 붙여 함께 처리(제목이 홀로 청크가 되지 않게)."""
    a = node["a"] if start is None else start
    b = node["b"]
    if float(tok[a:b].sum()) <= cap or b - a == 1:
        return [(a, b)]
    if not node["kids"]:
        return pack(a, b, tok, cap, start_only, pstart)
    first = node["kids"][0]["a"]
    out = []
    head_only = first > a and all(_is_head[i] for i in range(a, first))
    if first > a and not head_only:
        out += pack(a, first, tok, cap, start_only, pstart)
    for n, k in enumerate(node["kids"]):
        out += solve_struct(k, tok, cap, start_only, pstart, start=a if (n == 0 and head_only) else None)
    return out


_is_head = []


class Span:
    """구조 기준선 청크(임베딩 없음): 단위 구간 [i, j)와 본문 토큰 수 m."""
    __slots__ = ("i", "j", "m")

    def __init__(self, i, j, tok):
        self.i, self.j, self.m = i, j, float(tok[i:j].sum())


def run_struct(ds, cap):
    """구조 기준선: 단위는 ward_struct.struct_units를 θ = max_tokens로 만든 것(제목 트리 Ward와 같은 규칙, 상한만 max)
    → 문단 ≤ max는 한 단위, 넘으면 줄 → 문장 → 토큰으로, 표 > max는 행 조각 + 머리 행·캡션 복사. 트리는 build_tree 그대로."""
    global _is_head
    from common.models import make_token_counter
    count = make_token_counter()
    out = {}
    for d in sorted(ds.docs):
        text = ds.docs[d]
        sp = ROOT / "data/structure" / ds.name / f"{d}.json"
        srec = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else {"doc_id": d, "clean_text_sha1": W.S.sha1(text), "headings": [], "tables": []}
        units = W.struct_units(text, srec, count, ds.lang, cap)
        W.check_units(text, srec, units, cap)
        if not units:
            out[d] = (None, [], units, srec)
            continue
        n = len(units)
        tok = np.asarray([u["tok"] for u in units], dtype=np.float64)
        so = [bool(u["copies"]) for u in units]
        _is_head = [bool(u.get("head")) and not u.get("glued_head") for u in units]
        root = build_tree(text, srec, units)
        rg = solve_struct(root, tok, cap, so, para_starts(text, units))
        assert rg[0][0] == 0 and rg[-1][1] == n and all(x[1] == y[0] for x, y in zip(rg, rg[1:])), d
        out[d] = (root, [Span(i, j, tok) for i, j in rg], units, srec)
    return out


def path_of(root, i, j):
    """청크 [i, j)를 통째로 담는 가장 깊은 노드까지의 제목 경로."""
    out, n = [], root
    while True:
        nxt = next((k for k in n["kids"] if k["a"] <= i and j <= k["b"]), None)
        if nxt is None:
            return out
        out.append(nxt["title"])
        n = nxt


# ---------- 실행 ----------

def load_cache(ds_name, theta):
    with open(W.cache_path(ds_name, theta), "rb") as f:
        return pickle.load(f)


def run_all(ds, cache, lam, cross=1.0):
    """→ {doc: (root, segs, units)}"""
    V, k, out = cache["V"], 0, {}
    for d, (srec, units) in cache["docs"].items():
        n = len(units)
        Vd = V[k:k + n].astype(np.float64); k += n
        if n == 0:
            out[d] = (None, [], units)
            continue
        Vd /= np.linalg.norm(Vd, axis=1, keepdims=True)
        tok = np.asarray([u["tok"] for u in units], dtype=np.float64)
        so = [bool(u["copies"]) for u in units]
        root = build_tree(ds.docs[d], srec, units)
        out[d] = (root, solve(root, tok, Vd, lam, cache["theta"], so, cross), units)
    return out


def curve(ds, cache, lams):
    pts = []
    for lam in lams:
        res = run_all(ds, cache, lam)
        K = sum(len(s) for _, s, _ in res.values())
        E = sum(x.sse for _, s, _ in res.values() for x in s)
        tokn = sum(x.m for _, s, _ in res.values() for x in s)
        pts.append({"lam": lam, "K": K, "SSE": E, "mean_tokens": tokn / K})
        print(f"λ {lam:g}: 청크 {K:,}, 총 SSE {E:,.0f}, 평균 {tokn / K:.0f}토큰", flush=True)
    return pts


def knee(pts):
    """Kneedle: (K, SSE)를 0~1로 정규화하고 양 끝 직선에서 가장 먼 점."""
    K = np.array([p["K"] for p in pts], float); E = np.array([p["SSE"] for p in pts], float)
    x = (K - K.min()) / (K.max() - K.min()); y = (E - E.min()) / (E.max() - E.min())
    o = np.argsort(x); x, y = x[o], y[o]
    d = np.abs((y[-1] - y[0]) * x - (x[-1] - x[0]) * y + x[-1] * y[0] - y[-1] * x[0]) / math.hypot(y[-1] - y[0], x[-1] - x[0])
    return pts[int(o[int(np.argmax(d))])]["lam"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--theta", type=int, default=1024, help="청크 상한(캐시 θ와 같아야 함)")
    ap.add_argument("--curve", action="store_true")
    ap.add_argument("--lam", default=None, help="숫자 또는 elbow")
    ap.add_argument("--header", action="store_true")
    ap.add_argument("--cross", type=float, default=1.0, help="하위 절 경계를 넘는 합치기 문턱 = λ × cross(1이면 경계 비용 없음)")
    ap.add_argument("--struct-max", type=int, default=0, help="구조 기준선(의미 판단 없음): 절 단위 + 이 max_tokens. 0이면 제목 트리 Ward")
    a = ap.parse_args()
    log = lambda s: print(f"[{time.strftime('%H:%M:%S')}] {s}", flush=True)
    t0 = time.time()
    ds = load(a.dataset)
    cache = None if a.struct_max else load_cache(ds.name, a.theta)
    assert a.struct_max or (cache["corpus_hash"] == C.corpus_hash(ds.docs) and cache["theta"] == a.theta)
    OUT.mkdir(parents=True, exist_ok=True)
    cpath = OUT / f"curve_{ds.name}_t{a.theta}.json"
    if a.curve:
        pts = curve(ds, cache, [10 ** e for e in np.arange(0, 4.01, 0.25)])
        kl = knee(pts)
        cpath.write_text(json.dumps({"points": pts, "knee_lam": kl}, ensure_ascii=False, indent=1), encoding="utf-8")
        log(f"팔꿈치 λ = {kl:g}")
        return
    if a.struct_max:
        lam = 0.0
        res = run_struct(ds, a.struct_max)
    else:
        lam = json.loads(cpath.read_text())["knee_lam"] if a.lam == "elbow" else float(a.lam)
        res = run_all(ds, cache, lam, a.cross)
    from common.models import make_token_counter
    count = make_token_counter()
    rows = []
    for d in sorted(ds.docs):
        root, segs, units = res[d][:3]
        srec = res[d][3] if a.struct_max else cache["docs"][d][0]
        text = ds.docs[d]
        rg = [(s.i, s.j) for s in segs]
        chs = W.chunks_of(text, units, rg)
        W.check_chunks(text, srec, units, rg, chs)
        cj = ROOT / "data/clean_text" / ds.name / f"{d}.json"
        title = json.loads(cj.read_text(encoding="utf-8")).get("title") if (a.header and cj.exists()) else None
        texts = []
        for (i, j), c in zip(rg, chs):
            body = c["text"]
            if a.header:
                head = [t for t in ([title] if title else []) + path_of(root, i, j) if t]
                body = "\n".join(head + [body]) if head else body
            texts.append(body)
        toks = count(texts) if texts else []
        for k, (c, t, body) in enumerate(zip(chs, toks, texts)):
            row = {"chunk_id": f"{d}#{k}", "doc_id": d, "i": k, "start": c["start"], "end": c["end"], "n_tokens": int(t), "text": body}
            if c["copies"]:
                row["copies"] = c["copies"]
            rows.append(row)
    tag = ("" if a.cross == 1.0 else f"_c{a.cross:g}") + ("_h" if a.header else "")
    name = f"treeS_t{a.theta}_m{a.struct_max}" + ("_h" if a.header else "") if a.struct_max else f"treeW_t{a.theta}_l{lam:g}{tag}"
    out, meta, _ = C.paths(ds.name, name, OUT / "chunks")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    meta.write_text(json.dumps({"dataset": ds.name, "chunker": "tree_ward(tests)", "params": {"theta": a.theta, "lam": lam, "header": a.header, "cross": a.cross, "struct_max": a.struct_max},
                                "corpus_hash": C.corpus_hash(ds.docs), "chunks_version": C.VERSION, "name": name, "summary": C.summary(rows),
                                "created": datetime.now().isoformat(timespec="seconds")}, ensure_ascii=False, indent=1), encoding="utf-8")
    body_tok = [int(s.m) for v in res.values() for s in v[1]]
    q = np.percentile(body_tok, [10, 50, 90])
    log(f"{name}: 청크 {len(rows):,}, 본문 평균 {st.mean(body_tok):.1f}, 10/50/90% {q[0]:.0f}/{q[1]:.0f}/{q[2]:.0f}, 표준편차 {st.pstdev(body_tok):.0f}")
    from common.models import load_embedder, make_encode
    base = make_encode(load_embedder())
    encode = C.memo_encode(lambda texts: I.embed(texts, base, log=None)[0])
    rec = {"name": name, "corpus_hash": C.corpus_hash(ds.docs), "target": a.theta // 2, "chunker": f"treeS_m{a.struct_max}" if a.struct_max else f"treeW{tag}"}
    r2 = X.run_config(ds, rec, encode, M.token_starts(ds), chunks_root=OUT / "chunks", index_root=OUT / "index", results_root=OUT / "results", log=log)
    rec_out = {"dataset": ds.name, "name": name, "theta": a.theta, "lam": lam, "header": a.header, "cross": a.cross, "struct_max": a.struct_max, "mean": round(st.mean(body_tok), 1),
               "p10": float(q[0]), "p50": float(q[1]), "p90": float(q[2]), "std": round(st.pstdev(body_tok), 1), "chunks": len(rows),
               **{f"{sp}_{k}": r2[sp][k] for sp in ("tune", "eval", "all") for k in M.KEYS}, "seconds": round(time.time() - t0)}
    with open(OUT / "summary.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec_out, ensure_ascii=False) + "\n")
    log("끝 " + json.dumps({k: rec_out[k] for k in ("dataset", "name", "mean", "tune_ev_mrr10", "eval_ev_mrr10")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
