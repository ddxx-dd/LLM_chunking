"""상한 제한(최대 C 토큰) 청킹 시험(2026-11-07, tests 전용, src는 바꾸지 않는다).

  source env.sh && CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src .venv311/bin/python -W ignore experiments/chunking/cap_check.py --datasets vectara,allganize
  source env.sh && CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src .venv311/bin/python -W ignore experiments/chunking/cap_check.py --datasets docx_corpus,gutenqa
  PYTHONPATH=src .venv311/bin/python experiments/chunking/cap_check.py --report      # 두 결과를 합쳐 md

상한 C에서 모든 청커가 지킬 규칙: 모든 청크 ≤ C bge-m3 토큰(Chroma 2024, Adaptive Chunking 2026과 같은 방식).
단위 만들기(cap_units): 문단 ≤ C면 그대로 → 넘으면 줄(표는 행, 수식도 줄) → 줄이 넘으면 문장 → 문장이 넘으면 띄어쓰기·글자에서 C 이하로
  (LangChain recursive, 구분자 [' ', ''], 길이 = bge-m3 토큰). 표·수식 보호는 없앤다(지금 src의 make_units는 θ 넘는 표·수식을 한 단위로 둔다).
청커(상한판)
  fixed      bge-m3 토큰 C개씩(토크나이저의 원문 위치로 잘라 원문 그대로)
  recursive  LangChain RecursiveCharacterTextSplitter(chunk_size=C, length_function=bge-m3 토큰)
  semantic   LangChain SemanticChunker(백분위) - 문서마다 백분위를 이분 탐색해 가장 큰 청크 ≤ C(Chroma KamradtModified 방식).
             가장 낮은 백분위에서도 C를 넘는 청크(C보다 긴 문장)는 같은 단위 규칙으로 다시 나눔(Adaptive Chunking의 큰 청크 재분할)
  paragraph  cap_units를 앞에서부터 C까지 담기
  ward       cap_units에 semantic_ward.merge_ranges(θ = C)
  lumber     cap_units에 lumberchunker.segment_many(θ = C) - LLM 대신 묶음 가운데 ID를 답하는 가짜 판단(규칙만 확인)
확인: ① 실제 청크 글의 토큰 수 ≤ C인 비율 ② 원문 보존(공백 뺀 글자) ③ 크기 분포 ④ 시간 ⑤ 표·수식·긴 문장이 잘린 예시
출력: experiments/chunking/out/cap_check_<데이터셋들>.json, cap_check.md
"""
import argparse
import json
import random
import statistics as st
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from chunking import lumberchunker as LCH  # noqa: E402
from chunking import paragraph as PA  # noqa: E402
from chunking import semantic_ward as W  # noqa: E402
from chunking.units import unit_starts  # noqa: E402
from chunking.sentences import is_formula, is_table, lines, paragraphs  # noqa: E402
from preprocess.sentences import split as split_sents  # noqa: E402
from rag import chunks as C  # noqa: E402
from rag import index as I  # noqa: E402
from rag import tune as T  # noqa: E402
from rag.datasets import load  # noqa: E402

OUT = HERE / "out"
CAPS = (128, 256, 512, 1024)
SAMPLE = {"allganize": None, "vectara": 300, "docx_corpus": 300, "gutenqa": 20}
CHUNKERS = ("fixed", "recursive", "semantic", "paragraph", "ward", "lumber")


def cap_units(text, count, lang, cap, kinds=None):
    """C 이하 단위 목록(원문 글자를 공백만 바꿔 담음). kinds가 주어지면 단위마다 어디서 왔는지(para/line/sent/token, 표·수식 여부)를 담는다."""
    out = []

    def add(u, how, p):
        out.append(u)
        if kinds is not None:
            kinds.append((how, "table" if is_table(p) else ("formula" if is_formula(p) else "text")))
    paras = paragraphs(text)
    for p, t in zip(paras, count(paras)):
        if t <= cap:
            add(p, "para", p); continue
        ls = lines(p)
        for ln, t2 in zip(ls, count(ls)):
            if t2 <= cap:
                add(ln, "line", p); continue
            ss = split_sents(ln, lang)
            for s, t3 in zip(ss, count(ss)):
                if t3 <= cap:
                    add(s, "sent", p); continue
                for piece in token_cut(s, cap, count):
                    add(piece, "token", p)
    return out


_TOK = None


def token_cut(text, cap, count):
    """C보다 긴 글 → C 이하 조각(원문을 그대로 잘라 이어 붙이면 원문). 토크나이저의 원문 위치에서 자르되, 앞에 공백이 있는 토큰 경계(단어 경계)를 고른다.
    단어 경계가 없으면 토큰 경계에서. 잘라 낸 글을 다시 세서 C를 넘으면 한 토큰씩 앞으로(LangChain 분할기는 띄어쓰기 없는 긴 글에서 글자를 바꿔서 바꿈)."""
    global _TOK
    if _TOK is None:
        from common.models import get_tokenizer
        _TOK = get_tokenizer()
    off = _TOK(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    n, out, s0 = len(off), [], 0
    start = lambda k: 0 if k == 0 else (off[k][0] if k < n else len(text))
    while s0 < n:
        e = min(s0 + cap, n)
        if e < n:                                          # 단어 경계(토큰 앞이 공백)까지 뒤로, 반 이상 줄어들면 포기하고 토큰 경계
            k = e
            while k > s0 + cap // 2 and not text[off[k][0] - 1:off[k][0]].isspace():
                k -= 1
            if k > s0 + cap // 2:
                e = k
        while e - s0 > 1 and count([text[start(s0):start(e)]])[0] > cap:
            e -= 1
        out.append(text[start(s0):start(e)])
        s0 = e
    return [x for x in out if x.strip()]


def slices(text, units, ranges):
    st0 = unit_starts(text, units) + [len(text)]
    return [text[st0[i]:st0[j]].strip() for i, j in ranges]


def fixed_cap(text, cap, tokenizer, count):
    """토큰 C개씩. 자르는 자리 = 다음 청크 첫 토큰의 원문 시작 위치(빈틈 없이 이어짐). 잘라 낸 글을 다시 세서 C를 넘으면 한 토큰씩 앞으로."""
    off = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    n, out, s0 = len(off), [], 0
    while s0 < n:
        e = min(s0 + cap, n)
        while True:
            a, b = off[s0][0], (off[e][0] if e < n else len(text))
            if e - s0 <= 1 or count([text[a:b]])[0] <= cap:
                break
            e -= 1
        out.append(text[(0 if s0 == 0 else a):b].strip())
        s0 = e
    return out


def recursive_cap(text, cap, count):
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    return RecursiveCharacterTextSplitter(chunk_size=cap, chunk_overlap=0, length_function=lambda s: count([s])[0]).split_text(text)


def semantic_cap(d, text, cap, sem, count, lang):
    """문서마다 백분위 p를 이분 탐색해 가장 큰 청크 ≤ C. p가 클수록 경계가 적어 청크가 커진다."""
    lo, hi, best = 0.0, 100.0, None
    for _ in range(12):
        mid = (lo + hi) / 2
        ch = sem.chunks(d, mid)
        if max(count(ch)) <= cap:
            best, lo = (mid, ch), mid
        else:
            hi = mid
    if best is None:                                      # 가장 잘게(p = 0)도 C보다 긴 문장이 있으면 그 청크만 단위 규칙으로 다시 나눔
        ch = sem.chunks(d, 0.0)
        out = []
        for c, t in zip(ch, count(ch)):
            out += [c] if t <= cap else cap_units(c, count, lang, cap)
        return 0.0, out, True
    return best[0], best[1], False


def run(ds_name, count, tokenizer, enc, log):
    ds = load(ds_name)
    ids = sorted(ds.docs)
    if SAMPLE[ds_name]:
        ids = sorted(random.Random(0).sample(ids, SAMPLE[ds_name]))
    docs = {d: ds.docs[d] for d in ids}
    log(f"{ds_name}: 문서 {len(ids)}편, 토큰 {sum(count(list(docs.values()))):,}")
    t0 = time.time()
    sem = T.SemanticCache(docs, ds.lang, enc)
    t_sem = time.time() - t0
    res, examples = {}, []
    for cap in CAPS:
        units, toks, kinds = {}, {}, {}
        t0 = time.time()
        for d in ids:
            kinds[d] = []
            units[d] = cap_units(docs[d], count, ds.lang, cap, kinds[d])
            toks[d] = count(units[d]) if units[d] else []
        t_units = time.time() - t0
        allu = list(dict.fromkeys(u for d in ids for u in units[d]))
        t0 = time.time()
        enc(allu)
        t_emb = time.time() - t0
        out, secs, extra = {c: {} for c in CHUNKERS}, {c: 0.0 for c in CHUNKERS}, {}
        for c in CHUNKERS:
            t0 = time.time()
            if c == "lumber":
                import re

                def ask(ps):                              # 가짜 판단: 묶음 문단 번호(줄 맨 앞 'ID dddd:') 중 가운데를 고름
                    out = []
                    for p in ps:
                        ids_ = [int(x) for x in re.findall(r"^ID (\d{4}):", p, re.M)]
                        out.append(f"Answer: ID {ids_[len(ids_) // 2]:04d}" if len(ids_) > 1 else "?")
                    return out
                rng, fails, calls = LCH.segment_many({d: toks[d] for d in ids if units[d]}, {d: units[d] for d in ids if units[d]}, ask, cap, ds.lang, batch=64)
                for d in ids:
                    out[c][d] = slices(docs[d], units[d], rng[d]) if units[d] else []
                extra["lumber_calls"] = calls
            elif c == "semantic":
                fb = 0
                for d in ids:
                    _, ch, fell = semantic_cap(d, docs[d], cap, sem, count, ds.lang)
                    out[c][d] = ch; fb += fell
                extra["semantic_resplit_docs"] = fb
            else:
                for d in ids:
                    if c == "fixed":
                        out[c][d] = fixed_cap(docs[d], cap, tokenizer, count)
                    elif c == "recursive":
                        out[c][d] = recursive_cap(docs[d], cap, count)
                    elif not units[d]:
                        out[c][d] = []
                    elif c == "paragraph":
                        out[c][d] = slices(docs[d], units[d], PA.pack_ranges(toks[d], cap))
                    elif c == "ward":
                        out[c][d] = slices(docs[d], units[d], W.merge_ranges(toks[d], np.asarray(enc(units[d]), np.float32), cap))
            secs[c] = time.time() - t0 + (t_units if c in ("paragraph", "ward", "lumber") else 0) + (t_emb if c == "ward" else 0) + (t_sem if c == "semantic" else 0)
        for c in CHUNKERS:
            flat = [x for d in ids for x in out[c][d]]
            n = count(flat)
            ok = all("".join("".join(out[c][d]).split()) == "".join(docs[d].split()) for d in ids)
            res[f"{c}|{cap}"] = {"chunks": len(flat), "mean": round(st.mean(n), 1), "median": int(st.median(n)),
                                  "p10": int(np.percentile(n, 10)), "p90": int(np.percentile(n, 90)), "max": max(n),
                                  "over": sum(x > cap for x in n), "over_ratio": round(sum(x > cap for x in n) / len(n), 5),
                                  "over_max": max(n) - cap, "preserved": ok, "seconds": round(secs[c], 1)}
            log(f"  C {cap} {c:9s} 청크 {len(flat):,} 평균 {res[f'{c}|{cap}']['mean']} 최대 {max(n)} 초과 {res[f'{c}|{cap}']['over']} 원문 {'보존' if ok else '깨짐'} {secs[c]:.0f}s")
        res[f"_extra|{cap}"] = extra
        kc = {}
        for d in ids:
            for how, kind in kinds[d]:
                kc[f"{how}/{kind}"] = kc.get(f"{how}/{kind}", 0) + 1
        res[f"_units|{cap}"] = kc
        if cap == 128:                                    # 잘린 예시: 표 행, 수식 토큰 조각, 긴 문장 토큰 조각
            seen = set()
            for d in ids:
                for u, (how, kind) in zip(units[d], kinds[d]):
                    key = (how, kind)
                    if how in ("line", "token") and kind in ("table", "formula") or (how == "token" and kind == "text"):
                        if key not in seen:
                            seen.add(key)
                            examples.append({"dataset": ds_name, "doc": d, "how": how, "kind": kind, "unit": u[:500]})
    return res, examples


def report():
    rows = {}
    ex = []
    for p in sorted(OUT.glob("cap_check_*.json")):
        x = json.loads(p.read_text(encoding="utf-8"))
        rows.update({ds: v for ds, v in x["results"].items()})
        ex += x["examples"]
    L = ["# 상한 제한 청킹 시험 (2026-11-07, experiments/chunking/cap_check.py)", "",
         "모든 청커: 모든 청크 ≤ C bge-m3 토큰. 단위 규칙: 문단 → 줄 → 문장 → 띄어쓰기·글자(표·수식 보호 없음).", ""]
    for ds, r in rows.items():
        L += [f"## {ds}", "", "| C | 청커 | 청크 | 평균 | 중앙 | 10~90% | 최대 | C 초과(실제 글 토큰) | 원문 | 초 |", "|---|---|---|---|---|---|---|---|---|---|"]
        for cap in CAPS:
            for c in CHUNKERS:
                v = r[f"{c}|{cap}"]
                L.append(f"| {cap} | {c} | {v['chunks']:,} | {v['mean']} | {v['median']} | {v['p10']}~{v['p90']} | {v['max']} | {v['over']}({v['over_ratio']:.2%}, 최대 +{max(0, v['over_max'])}) | {'보존' if v['preserved'] else '**깨짐**'} | {v['seconds']} |")
        L += ["", "단위가 어디서 왔나(C별, 개수): " + "; ".join(f"C{cap}: " + ", ".join(f"{k} {n:,}" for k, n in sorted(r[f'_units|{cap}'].items())) for cap in CAPS),
              "", "기타: " + "; ".join(f"C{cap} {r[f'_extra|{cap}']}" for cap in CAPS), ""]
    L += ["## 잘린 예시(C = 128, 단위 하나)", ""]
    for e in ex:
        L += [f"- **{e['dataset']} · {e['kind']} · {e['how']}** ({e['doc'][:40]})", "", "```", e["unit"], "```", ""]
    (OUT / "cap_check.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:60]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.report:
        return report()
    log = lambda s: print(f"[{time.strftime('%H:%M:%S')}] {s}", flush=True)
    from common.models import get_tokenizer, load_embedder, make_encode, make_token_counter
    tokenizer = get_tokenizer()
    count = make_token_counter(tokenizer)
    base = make_encode(load_embedder())
    enc = C.memo_encode(lambda ts: I.embed(list(ts), base)[0])
    results, examples = {}, []
    for ds in a.datasets.split(","):
        results[ds], ex = run(ds, count, tokenizer, enc, log)
        examples += ex
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"cap_check_{'_'.join(a.datasets.split(','))}.json").write_text(json.dumps({"results": results, "examples": examples}, ensure_ascii=False, indent=1), encoding="utf-8")
    log("끝")


if __name__ == "__main__":
    main()
