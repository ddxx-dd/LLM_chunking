"""제목 지운 판(HiChunk와 같은 입력 조건)에서 LLM 없는 트리 만들기 비교(experiments 전용, 2026-11-18).

배경: HiChunk는 입력에서 '#' 제목 표시를 지우고 LLM이 경계·단계를 다시 추론한다(HiCBench HC200+AM 80.5).
여기서는 같은 조건(제목 줄의 '#'만 지움, 제목 글 자체와 줄바꿈은 남음)에서 LLM 없이 트리를 만든다.

1단계(무대): current_nh(지금 방식, 제목 정보 없음), struct_nh(문단 묶기, 크기 맞춤) — 제목을 잃었을 때 얼마나 떨어지나
2단계(모양 진단): persist_c(내용만 경계 지속성) 이진 트리 대 같은 트리를 크기 층(θ·4^k)으로 눌러 여러 갈래로 만든 판(_lay), clus_cos_lay
3단계(LLM 없는 단계 매기기):
   pseudo_cur   형식 신호로 제목 줄 복원(짧은 단독 줄·번호 깊이·대문자) → 지금 방식(StructClimb) 그대로
   fmt_scale    경계 강도 = 내용 다중 척도 순위 + 복원 제목 증거(수준) → 강한 경계부터 분할 → 크기 층으로 여러 갈래
공통: 단위 = 문단(struct_units), 잎 평균 = TARGET(제목 있는 판 지금 방식의 잎 평균)에 맞춤(이분 탐색; current_nh·pseudo_cur는 λ 그대로라 맞추지 않음), 질문 시점 = rag.climb(δ 0.01 고정 — 앞선 모든 후보에서 검증 분할이 고른 값,
      기회비용 끔, 넘침 켬), 평가 = 공식 틀 ERec, 예산 4,096·2,048·1,024, Qasper 시험(1,372) + HiCBench(1,200).
추가 진단: 제목 복원의 정밀도·재현율·수준 일치율(지운 '#' 제목이 정답).
실행: python nohead.py <후보,...> <결과 이름>   결과 out/nohead_<이름>.json, 합친 표 out/nohead.md
"""
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(HERE))
import cands as K  # noqa: E402

OUT = HERE / "out"
THETA, LAM, DELTA = 400, 42.1697, 0.01
TARGET = {"hicbench": 220.0, "qasper": 214.0}   # 잎 평균 목표 = 제목 있는 판 지금 방식의 잎 평균(HiChunk HC200 178~220과도 비슷)
BUDGETS = [4096, 2048, 1024]
DSETS = ["hicbench", "qasper"]
log = K.log

NUMH = re.compile(r"^(?:(\d+(?:\.\d+)*)\.?|([IVXLC]+)\.|([A-Z])\.|\(([a-z0-9]{1,3})\))\s+\S")
SKIP = re.compile(r"^(figure|fig\.|table|tab\.)\s*\d", re.I)


def strip_heads(text):
    """'#' 제목 표시만 지움 → (새 글, 정답 제목 [(시작, 끝, 수준)])."""
    from bench import data as D
    out, gold, pos = [], [], 0
    for line in text.split("\n"):
        m = D.HEAD_RE.fullmatch(line)
        if m and len(line) <= D.HEAD_MAX:
            s = line.lstrip("#").lstrip(" \t")
            gold.append((pos, pos + len(s), len(m.group(1)))); line = s
        out.append(line); pos += len(line) + 1
    return "\n".join(out), gold


def detect_heads(text):
    """형식 신호로 제목 줄 복원 → 구조 기록. 수준: 아라비아 번호 깊이, 로마 숫자 1, 'A.' 2, '(a)' 3, 번호 없음은 전부 대문자 1·그 밖 2."""
    hs, pos = [], 0
    for line in text.split("\n"):
        s = line.strip(); a = pos + (len(line) - len(line.lstrip()))
        pos += len(line) + 1
        if not s or "|" in s or len(s) > 150 or SKIP.match(s):
            continue
        w = s.split(); m = NUMH.match(s)
        if m:
            if len(w) > 12 or (s[-1] in ".;,!?" and len(w) > 8):
                continue
            lv = (m.group(1).count(".") + 1) if m.group(1) else 1 if m.group(2) else 2 if m.group(3) else 3
        else:
            if len(w) > 12 or s[-1] in ".,;!?" or not (s[0].isupper() or s[0].isdigit()):
                continue
            lv = 1 if (s.upper() == s and any(c.isalpha() for c in s)) else 2
        hs.append({"start": a, "end": a + len(s), "level": lv, "own_line": True})
    return {"headings": hs, "tables": []}


def head_diag(gold_all, pred_all):
    tp = fp = fn = same = 0
    for d in gold_all:
        g = {s: l for s, _, l in gold_all[d]}; p = {h["start"]: h["level"] for h in pred_all[d]["headings"]}
        tp += len(g.keys() & p.keys()); fp += len(p.keys() - g.keys()); fn += len(g.keys() - p.keys())
        same += sum(g[s] == p[s] for s in g.keys() & p.keys())
    return {"precision": 100 * tp / max(tp + fp, 1), "recall": 100 * tp / max(tp + fn, 1), "level_match": 100 * same / max(tp, 1)}


def layer_tree(nodes, root, tok, th):
    """이진 트리 → 크기 층(층 k = θ·4^k 이하) 여러 갈래 트리. 부모와 층이 같은 칸은 부모에 흡수."""
    c = np.concatenate([[0], np.cumsum(tok)])
    L = lambda v: 0 if c[nodes[v]["hi"] + 1] - c[nodes[v]["lo"]] <= th else math.ceil(math.log((c[nodes[v]["hi"] + 1] - c[nodes[v]["lo"]]) / th, 4))  # noqa: E731
    new = []
    def tops(v, lp):                                        # v 아래에서 남는 칸들(원문 순서)
        if L(v) < lp or not nodes[v]["kids"]:
            return [keep(v)]
        return [x for k in nodes[v]["kids"] for x in tops(k, lp)]
    def keep(v):
        if L(v) == 0 or not nodes[v]["kids"]:
            new.append({"lo": nodes[v]["lo"], "hi": nodes[v]["hi"], "kids": []}); return len(new) - 1
        ks = [x for k in nodes[v]["kids"] for x in tops(k, L(v))]
        new.append({"lo": nodes[v]["lo"], "hi": nodes[v]["hi"], "kids": ks}); return len(new) - 1
    r = keep(root)
    return new, r


def build(cand, docs, srecs_nh, srecs_ps, count, memo, lmemo, llama, target):
    from bench import chunkers as BC, retrieval as BR
    if cand in ("current_nh", "pseudo_cur"):
        sr = srecs_nh if cand == "current_nh" else srecs_ps
        leaves = BC.chunk_docs("ours", {"lam": LAM, "theta": THETA}, docs, sr, count, memo)
        f, texts = BR.build_structclimb(docs, sr, leaves, lmemo, llama)
        return f, texts, None
    if cand == "struct_nh":
        mx, _ = BC.calibrate("struct", docs, srecs_nh, count, target, 100, 2000)
        leaves = BC.chunk_docs("struct", mx, docs, srecs_nh, count)
        f, texts = BR.build_structclimb(docs, srecs_nh, leaves, lmemo, llama)
        return f, texts, mx
    trees = {}
    for d in sorted(docs):
        sr = srecs_ps if cand == "fmt_scale" else srecs_nh
        us, hl = K.doc_units(docs[d], sr[d], count)
        if not us:
            continue
        V = K.unit_vecs(us, memo); tk = np.array([u["tok"] for u in us])
        if cand.startswith("persist_c"):
            nodes, root = K.tree_divisive(K.strength_persist(V, hl, True), len(us))
        elif cand == "clus_cos_lay":
            nodes, root = K.tree_agglo(V, tk, None, "cos")
        elif cand == "fmt_scale":
            sc = K.strength_persist(V, hl, True)
            lmax = max(int(hl.max()), 1)
            hs = np.array([(1 + (lmax + 1 - hl[j]) / lmax) if us[j].get("head") and hl[j] > 0 else 0.0 for j in range(1, len(us))])
            nodes, root = K.tree_divisive(sc + hs, len(us))
        trees[d] = (us, nodes, root, tk)
    th, _ = K.match_theta([(n_, r_, t_) for _, n_, r_, t_ in trees.values()], target)
    per = {}
    for d, (us, nodes, root, tk) in trees.items():
        if cand.endswith("_lay") or cand == "fmt_scale":
            nodes, root = layer_tree(nodes, root, tk, th)
        leaves, inner = K.cut(nodes, root, tk, th)
        per[d] = (us, leaves, inner)
    f, texts = K.make_forest(docs, per, lmemo, llama)
    assert K.check_forest(f) == 0, "트리 문제"
    return f, texts, int(th)


def main():
    import torch
    from transformers import AutoTokenizer
    from common.models import load_embedder, make_encode, make_token_counter
    from rag import chunks as C
    from bench import data as D, retrieval as BR
    cands_, name = sys.argv[1].split(","), sys.argv[2]
    torch.cuda.set_per_process_memory_fraction(22.0 / 23.57, 0)
    llama = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
    enc = make_encode(load_embedder()); count = make_token_counter()
    memo = C.memo_encode(enc); lmemo = C.memo_encode(enc)
    OUT.mkdir(parents=True, exist_ok=True)
    rp = OUT / f"nohead_{name}.json"
    res = json.loads(rp.read_text()) if rp.exists() else {}
    data = {}
    for ds in DSETS:
        docs, qas = D.load(ds)
        nh, gold = {}, {}
        for d, t in docs.items():
            nh[d], gold[d] = strip_heads(t)
        srecs_nh = {d: {"headings": [], "tables": []} for d in nh}
        srecs_ps = {d: detect_heads(t) for d, t in nh.items()}
        res.setdefault("_head_diag", {})[ds] = head_diag(gold, srecs_ps)
        data[ds] = (nh, qas, srecs_nh, srecs_ps)
        log(f"{ds}: 제목 복원 {res['_head_diag'][ds]}")
    for cand in cands_:
        for ds in DSETS:
            if "climb@1024" in res.get(cand, {}).get(ds, {}):
                log(f"{cand} {ds} 있음, 건너뜀"); continue
            nh, qas, srecs_nh, srecs_ps = data[ds]
            target = TARGET[ds]
            t0 = time.time()
            f, texts, th = build(cand, nh, srecs_nh, srecs_ps, count, memo, lmemo, llama, target)
            lt = np.array(count(texts))
            r = {"cut": th, "leaves": f.n, "inner": len(f.nodes) - f.n, "leaf_tok_mean": float(lt.mean()), "leaf_tok_median": float(np.median(lt)),
                 "build_s": time.time() - t0}
            log(f"{cand} {ds}: 잎 {f.n:,}(평균 {lt.mean():.0f}·중앙 {np.median(lt):.0f}), 위 칸 {len(f.nodes) - f.n:,}, 상한 {th}, {r['build_s']:.0f}s")
            Q = lmemo([q["input"].lower() for q in qas])
            chunks = {}
            for i in range(f.n):
                chunks.setdefault(f.docs[i], []).append({"text": texts[i]})
            for B in BUDGETS:
                r[f"flat@{B}"] = 100 * float(np.mean(BR.erec(ds, qas, BR.flat_contexts(chunks, qas, Q, lmemo, llama, B))))
                er = BR.erec(ds, qas, BR.climb_contexts(f, texts, nh, qas, Q, DELTA, None, llama, B)[0])
                r[f"climb@{B}"] = 100 * float(np.mean(er))
                if ds == "hicbench":
                    for cl in ("T1", "T2"):
                        r[f"climb@{B}_{cl}"] = 100 * float(np.mean([e for e, q in zip(er, qas) if cl in (q.get("all_classes") or [])]))
            res.setdefault(cand, {})[ds] = r
            rp.write_text(json.dumps(res, ensure_ascii=False, indent=1))
            log(f"{cand} {ds}: " + ", ".join(f"{k} {v:.1f}" for k, v in r.items() if "@" in k and "_" not in k))
    log("ALLDONE")


if __name__ == "__main__":
    main()
