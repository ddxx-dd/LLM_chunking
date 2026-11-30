"""StructClimb이 실제 문서 하나에서 청크를 만드는 과정을 한 쪽 HTML로(2026-11-18).

src 코드 그대로 사용: bench.chunkers(잎, tree_ward) → bench.retrieval.build_structclimb(통합 계층) → rag.climb(선택·문맥).
올라가기 단계 기록은 climb.select와 같은 판단을 다시 따라가며 적고, 결과(담은 칸·넘침)가 실제 함수와 같은지 assert.

  source env.sh && CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src .venv311/bin/python -W ignore experiments/visualize/structclimb_demo.py
결과 results/structclimb_demo/index.html
"""
import html
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "results" / "structclimb_demo"
DOC = "329_law_DUDE_0f649220ea1397b3f4d0fb272b4427d2"
BUDGET = 2048
LAM, THETA = 42.1697, 400
KIND_KO = {"leaf": "잎", "chunk": "덩어리", "section": "절", "heading": "제목"}


def esc(s, n=None):
    s = " ".join(str(s).split())
    if n and len(s) > n:
        s = s[:n] + "…"
    return html.escape(s)


def svg_tree(f, ltx, sec_of, big, heads_lab, items=(), over=None, ranks=None, aria=""):
    """잎을 문서 순서로 맨 아래, 위 칸은 자식 가운데 위에(높이 = 1 + 자식 최대 높이). items·over = 최종 문맥 칸 강조, ranks = {잎: 순위}."""
    nodes, n = f.nodes, f.n
    kids = {}
    for v, nd in enumerate(nodes):
        if nd["parent"] is not None:
            kids.setdefault(nd["parent"], []).append(v)
    hgt = {}
    def H(v):
        if v not in hgt:
            hgt[v] = 0 if v < n else 1 + max(H(k) for k in kids[v])
        return hgt[v]
    for v in range(len(nodes)):
        H(v)
    top = max(hgt.values())
    SW, RH, LW, LH, M = 46, 62, 38, 34, 20
    W = M * 2 + n * SW
    yleaf = M + 26 + top * RH
    Ht = yleaf + LH + 70
    X = {i: M + i * SW + SW / 2 for i in range(n)}
    def xpos(v):
        if v not in X:
            X[v] = sum(xpos(k) for k in kids[v]) / len(kids[v])
        return X[v]
    for v in range(len(nodes)):
        xpos(v)
    Y = {v: yleaf - hgt[v] * RH for v in range(len(nodes))}
    chosen = set(items) | ({over[0]} if over else set())
    covered = set()
    for v in chosen:
        covered |= set(range(nodes[v]["lo"], nodes[v]["hi"] + 1))
    col = {"heading": "var(--head)", "section": "var(--sec)", "chunk": "var(--chunk)"}
    ko = {"heading": "제목", "section": "절", "chunk": "덩어리"}
    out = [f'<svg viewBox="0 0 {W} {Ht}" role="img" aria-label="{html.escape(aria)}" style="width:{W}px;max-width:none;height:auto;color:var(--fg)">']
    # 간선(부모 아래 → 자식 위, 꺾은선)
    for v in range(n, len(nodes)):
        for k in kids[v]:
            y1 = Y[v] + 13; y2 = (Y[k] - 13) if k >= n else Y[k]
            ym = y1 + 11                                   # 가로 막대는 부모 바로 아래(다른 층과 겹치지 않게)
            on = v in chosen or any(v == nodes[c]["parent"] for c in chosen)
            out.append(f'<path d="M{X[v]:.1f},{y1:.1f} V{ym:.1f} H{X[k]:.1f} V{y2:.1f}" fill="none" stroke="currentColor" stroke-opacity="{0.55 if on else 0.28}" stroke-width="1.3"/>')
    # 위 칸
    for v in range(n, len(nodes)):
        nd = nodes[v]; c = col[nd["kind"]]
        sel = v in chosen; ov = over is not None and v == over[0]
        fill = c if sel else "var(--card)"
        tc = "var(--card)" if sel else c
        dash = ' stroke-dasharray="4 3"' if ov or not f.ok[v] else ""
        tip = f'{ko[nd["kind"]]} #{v}: 잎 {nd["lo"]}–{nd["hi"]}, {nd["tok"]}토큰' + ("" if f.ok[v] else ", 임베딩 안 함(4,096 초과)") + (" · 넘침 칸(잘라 담음)" if ov else "")
        out.append(f'<g><title>{html.escape(tip)}</title><rect x="{X[v] - 26:.1f}" y="{Y[v] - 13:.1f}" width="52" height="26" rx="13" '
                   f'style="fill:{fill};stroke:{c}" stroke-width="1.6"{dash}/>'
                   f'<text x="{X[v]:.1f}" y="{Y[v] - 0.5:.1f}" text-anchor="middle" font-size="11" font-weight="700" style="fill:{tc}">{ko[nd["kind"]]}</text>'
                   f'<text x="{X[v]:.1f}" y="{Y[v] + 9:.1f}" text-anchor="middle" font-size="9" style="fill:{tc}">{nd["tok"]}</text></g>')
    # 잎
    for i in range(n):
        x0 = X[i] - LW / 2; sel = i in chosen; cov = i in covered
        base = "var(--ward)" if sec_of[i] in big else "var(--leaf)"
        stroke = "var(--acc)" if cov else "currentColor"
        tip = f'잎 {i} ({nodes[i]["tok"]}토큰): ' + " ".join(ltx[i].split())[:160]
        out.append(f'<g><title>{html.escape(tip)}</title><rect x="{x0:.1f}" y="{yleaf:.1f}" width="{LW}" height="{LH}" rx="6" '
                   f'style="fill:{"var(--acc)" if sel else base};stroke:{stroke}" stroke-opacity="{1 if cov else 0.35}" stroke-width="{2 if cov else 1}"/>'
                   f'<text x="{X[i]:.1f}" y="{yleaf + 14:.1f}" text-anchor="middle" font-size="11" font-weight="700" style="fill:{"var(--card)" if sel else "currentColor"}">{i}</text>'
                   f'<text x="{X[i]:.1f}" y="{yleaf + 27:.1f}" text-anchor="middle" font-size="9" style="fill:{"var(--card)" if sel else "currentColor"}" fill-opacity="0.8">{nodes[i]["tok"]}</text></g>')
        if ranks and i in ranks:
            out.append(f'<circle cx="{X[i] + LW / 2 - 3:.1f}" cy="{yleaf - 3:.1f}" r="8" style="fill:var(--fg)"/>'
                       f'<text x="{X[i] + LW / 2 - 3:.1f}" y="{yleaf + 0.8:.1f}" text-anchor="middle" font-size="9" font-weight="700" style="fill:var(--bg)">{ranks[i]}</text>')
    # 절 괄호(어느 제목 아래인지)
    i = 0; yb = yleaf + LH + 10
    while i < n:
        j = i
        while j + 1 < n and sec_of[j + 1] == sec_of[i]:
            j += 1
        xa, xb = X[i] - LW / 2, X[j] + LW / 2
        out.append(f'<path d="M{xa:.1f},{yb:.1f} v5 H{xb:.1f} v-5" fill="none" stroke="currentColor" stroke-opacity="0.45"/>'
                   f'<text x="{(xa + xb) / 2:.1f}" y="{yb + 18:.1f}" text-anchor="middle" font-size="10" fill="currentColor" fill-opacity="0.75">§{sec_of[i] + 1 if sec_of[i] >= 0 else 0}</text>')
        i = j + 1
    out.append("</svg>")
    return "".join(out)

def trace_select(f, order, qv, delta, eps, budget):
    """climb.select와 같은 판단 + 단계 기록."""
    nodes = f.nodes; cache = {}
    c = lambda v: cache.setdefault(v, float(f.E[v] @ qv) if f.ok[v] else -9.0)  # noqa: E731
    items, used, covered, over, steps = [], 0, set(), None, []
    for li, leaf in enumerate(order):
        if used >= budget:
            steps.append({"type": "stop", "used": used}); break
        if leaf in covered:
            steps.append({"type": "skip", "rank": li + 1, "leaf": leaf}); continue
        st = {"type": "leaf", "rank": li + 1, "leaf": leaf, "cos": c(leaf), "tok": nodes[leaf]["tok"], "ups": []}
        cur, is_over = leaf, False
        while nodes[cur]["parent"] is not None:
            P = nodes[cur]["parent"]; NP = nodes[P]
            up = {"node": P, "kind": NP["kind"], "tok": NP["tok"], "nleaf": NP["hi"] - NP["lo"] + 1, "cos": c(P),
                  "c1": c(P) >= c(leaf) - delta, "c1_need": c(leaf) - delta}
            if not up["c1"]:
                st["ups"].append({**up, "why": "①"}); break
            nxt = next((x for x in order[li + 1:] if x not in covered and not (NP["lo"] <= x <= NP["hi"])), None)
            up["next"] = nxt; up["next_cos"] = c(nxt) if nxt is not None else None
            up["c2"] = nxt is None or c(P) >= c(nxt) + eps
            if not up["c2"]:
                st["ups"].append({**up, "why": "②"}); break
            ins_p = [it for it in items if NP["lo"] <= nodes[it]["lo"] and nodes[it]["hi"] <= NP["hi"]]
            need = used + NP["tok"] - sum(nodes[it]["tok"] for it in ins_p)
            up["c3"] = need <= budget; up["need"] = need
            if not up["c3"]:
                if not ins_p:
                    cur, is_over = P, True; st["ups"].append({**up, "why": "넘침"})
                else:
                    st["ups"].append({**up, "why": "③"})
                break
            st["ups"].append({**up, "why": "올라감"}); cur = P
        if is_over:
            over = (cur, leaf); st["result"] = cur; st["over"] = True; steps.append(st); break
        N = nodes[cur]
        ins = [it for it in items if N["lo"] <= nodes[it]["lo"] and nodes[it]["hi"] <= N["hi"]]
        if ins:
            pos = min(items.index(it) for it in ins); items = [it for it in items if it not in ins]; items.insert(pos, cur)
            used += N["tok"] - sum(nodes[it]["tok"] for it in ins)
        else:
            items.append(cur); used += N["tok"]
        covered |= set(range(N["lo"], N["hi"] + 1))
        st.update({"result": cur, "replaced": ins, "used": used}); steps.append(st)
    return items, over, steps


def main():
    import torch
    from transformers import AutoTokenizer
    from common.models import load_embedder, make_encode, make_token_counter
    from bench import chunkers as BC, data as D, hichunk_official as HO, retrieval as BR
    from chunking import hierarchy as Hy
    from rag import climb
    torch.cuda.set_per_process_memory_fraction(22.0 / 23.57, 0)
    docs_all, qas_all = D.load("hicbench")
    docs = {DOC: docs_all[DOC]}; text = docs[DOC]
    qas = [q for q in qas_all if q["_id"] == DOC]
    srecs = BC.srecs_of(docs)
    llama = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
    enc = make_encode(load_embedder()); count = make_token_counter()
    tune = json.loads((ROOT / "experiments/official/out/chunkers/over.json").read_text())["tune"][str(BUDGET)]
    delta, eps = tune["delta"], tune["eps"]
    leaves = BC.chunk_docs("ours", {"lam": LAM, "theta": THETA}, docs, srecs, count, enc)
    forest, ltx = BR.build_structclimb(docs, srecs, leaves, enc, llama)
    bad = Hy.check(forest, docs, srecs)
    assert sum(bad.values()) == 0, bad
    nodes, n = forest.nodes, forest.n
    heads = srecs[DOC]["headings"]
    hstarts, par = Hy.heading_tree(text, srecs[DOC])
    from chunking.section_struct import levels_of
    lv = levels_of(text, heads)
    import bisect
    sec_of = [bisect.bisect_right(hstarts, forest.starts[i]) - 1 for i in range(n)]
    nleaf_sec = {}
    for s in sec_of:
        nleaf_sec[s] = nleaf_sec.get(s, 0) + 1
    big = {s for s, k in nleaf_sec.items() if k > 1}
    Q = enc([q["input"].lower() for q in qas])
    # 질문 고르기: T1·T2에서 올라가기가 일어난 것 우선
    demos = []
    for qi, q in enumerate(qas):
        qv = Q[qi].astype(np.float32)
        order = climb.rank_in_doc(forest, DOC, qv, 128)
        items, over = climb.select(forest, order, qv, delta, eps, BUDGET)
        t_items, t_over, steps = trace_select(forest, order, qv, delta, eps, BUDGET)
        assert (t_items, t_over) == (items, over), "기록판이 실제 함수와 다름"
        ctx = climb.render(forest, docs, items, over, llama, BUDGET, ltx)
        ev = q["evidences"]
        hit = [HO.cal_evidence_recall(e.lstrip("# ").replace(". ", "."), ctx) for e in ev]
        demos.append({"q": q, "order": order, "items": items, "over": over, "steps": steps, "ctx": ctx,
                      "ctx_tok": len(llama.encode(ctx)), "erec": HO.evidence_recall("HiCBench", ev, ctx), "hit": hit,
                      "climbed": sum(v >= n for v in items) + (over is not None)})
    pick = []
    for cl in ("T1", "T2"):
        c = [d for d in demos if cl in (d["q"].get("all_classes") or [])]
        c.sort(key=lambda d: (-d["climbed"], -d["erec"]))
        pick += c[:1]
    rest = [d for d in demos if d not in pick and d["over"] is not None]
    pick += rest[:1]
    write_html(text, heads, lv, par, forest, ltx, sec_of, big, pick, delta, eps, len(qas), bad)


def write_html(text, heads, lv, par, f, ltx, sec_of, big, pick, delta, eps, nq, bad):
    nodes, n = f.nodes, f.n
    kids = {}
    for v, nd in enumerate(nodes):
        if nd["parent"] is not None:
            kids.setdefault(nd["parent"], []).append(v)
    for k in kids:
        kids[k].sort(key=lambda v: nodes[v]["lo"])
    roots = sorted([v for v, nd in enumerate(nodes) if nd["parent"] is None], key=lambda v: nodes[v]["lo"])
    hl = lambda i: esc(text[heads[i]["start"]:heads[i]["end"]].lstrip("# "), 70) if i >= 0 else "(첫 제목 앞)"  # noqa: E731

    def leaf_box(i, mark=None):
        s = sec_of[i]
        cls = "leaf ward" if s in big else "leaf"
        m = f' <span class="tag {mark[1]}">{mark[0]}</span>' if mark else ""
        return (f'<div class="{cls}"><span class="id">잎 {i}</span><span class="tok">{nodes[i]["tok"]}토큰</span>{m}'
                f'<div class="snip">{esc(ltx[i], 140)}</div></div>')

    def tree(v, depth=0):
        nd = nodes[v]
        if v < n:
            return leaf_box(v)
        lab = KIND_KO[nd["kind"]]
        title = ""
        if nd["kind"] in ("section", "heading"):
            title = " · " + hl(sec_of[nd["lo"]] if nd["kind"] == "section" else sec_of[nd["lo"]])
        emb = "" if f.ok[v] else ' <span class="tag warn">임베딩 안 함(4,096 초과)</span>'
        inner = "".join(tree(k, depth + 1) for k in kids.get(v, []))
        op = " open" if depth < 1 else ""
        return (f'<details class="node {nd["kind"]}"{op}><summary><b>{lab} #{v}</b> 잎 {nd["lo"]}–{nd["hi"]} · {nd["tok"]}토큰{title}{emb}</summary>'
                f'<div class="kids">{inner}</div></details>')

    # 1) 구조와 잎
    outline = []
    for i in range(-1, len(heads)):
        ls = [j for j in range(n) if sec_of[j] == i]
        if not ls and i == -1:
            continue
        ind = (lv[i] - 1) if i >= 0 else 0
        cut = ' <span class="tag ward">Ward로 자른 큰 절</span>' if i in big else ""
        outline.append(f'<div class="sec" style="margin-left:{ind * 18}px"><div class="h">{"#" * (lv[i] if i >= 0 else 0)} {hl(i)}{cut}</div>'
                       + "".join(leaf_box(j) for j in ls) + "</div>")
    # 3) 질문
    qhtml = []
    for d in pick:
        q = d["q"]; cl = "/".join(q.get("all_classes") or [])
        rows = []
        for st in d["steps"]:
            if st["type"] == "skip":
                rows.append(f'<tr class="skip"><td>{st["rank"]}</td><td>잎 {st["leaf"]}</td><td colspan="3">이미 담은 칸 안 → 건너뜀</td></tr>'); continue
            if st["type"] == "stop":
                rows.append(f'<tr class="skip"><td colspan="5">예산 {BUDGET} 다 씀(쓴 양 {st["used"]}) → 끝</td></tr>'); continue
            ups = []
            for u in st["ups"]:
                c2 = (f'② {u["cos"]:.3f} ≥ {u["next_cos"] + eps:.3f}(밖 다음 잎 {u["next"]}) {"✓" if u["c2"] else "✗"}'
                      if "c2" in u and u.get("next") is not None else ("② 밖에 남은 잎 없음 ✓" if "c2" in u else ""))
                c3 = f'③ {u["need"]} ≤ {BUDGET} {"✓" if u["c3"] else "✗"}' if "c3" in u else ""
                ups.append(f'<div class="up {u["why"]}"><b>{KIND_KO[u["kind"]]} #{u["node"]}</b>({u["tok"]}토큰, 잎 {u["nleaf"]}개) cos {u["cos"]:.3f} · '
                           f'① ≥ {u["c1_need"]:.3f} {"✓" if u["c1"] else "✗"} {("· " + c2) if c2 else ""} {("· " + c3) if c3 else ""} → <b>{u["why"]}</b></div>')
            res = st["result"]
            what = ("잎 그대로" if res == st["leaf"] else f'{KIND_KO[nodes[res]["kind"]]} #{res}로 올라감') + \
                   (" <b>(넘침 칸: 남은 예산만큼 잎 중심 창으로 잘라 담음)</b>" if st.get("over") else "") + \
                   (f' · 감싼 칸 {st["replaced"]} 교체' if st.get("replaced") else "")
            rows.append(f'<tr><td>{st["rank"]}</td><td>잎 {st["leaf"]}<div class="snip">{esc(ltx[st["leaf"]], 70)}</div></td><td>{st["cos"]:.3f}</td>'
                        f'<td>{"".join(ups) or "<span class=dim>부모 없음</span>"}</td><td>{what}' +
                        (f'<div class="dim">쓴 양 {st["used"]}</div>' if "used" in st else "") + '</td></tr>')
        comp = []
        for v in d["items"] + ([d["over"][0]] if d["over"] else []):
            nd = nodes[v]
            comp.append(f'<span class="chip {nd["kind"]}">{KIND_KO[nd["kind"]]} #{v} · 잎 {nd["lo"]}–{nd["hi"]} · {nd["tok"]}토큰'
                        + (" · 넘침(잘림)" if d["over"] and v == d["over"][0] else "") + "</span>")
        evs = "".join(f'<li class="{"ok" if h else "no"}">{"✓" if h else "✗"} {esc(e, 160)}</li>' for e, h in zip(q["evidences"], d["hit"]))
        qhtml.append(f'''<section class="card"><h3>질문({cl}) · 문맥 ERec {100 * d["erec"]:.1f}</h3>
<p class="q">{esc(q["input"])}</p>
<details><summary>근거 문장 {len(q["evidences"])}개 중 문맥에 들어간 것 {int(sum(d["hit"]))}개</summary><ul class="ev">{evs}</ul></details>
<h4>올라가기 단계(잎을 질문 코사인 순으로)</h4>
<table><tr><th>순위</th><th>잎</th><th>cos</th><th>부모로 올라갈지 판단</th><th>결과</th></tr>{"".join(rows)}</table>
<h4>최종 문맥 구성(예산 {BUDGET}, 실제 {d["ctx_tok"]}토큰)</h4>
<figure class="fig"><div class="scroll">{svg_tree(f, ltx, sec_of, big, None, d["items"], d["over"], {v: r + 1 for r, v in enumerate(d["order"][:8])}, aria="이 질문의 최종 문맥에 담긴 칸")}</div>
<figcaption>색칠한 칸 = 최종 문맥에 담긴 칸(파란 테두리 잎 = 그 칸이 덮는 잎, 점선 칸 = 넘침 칸으로 잘라 담음). 잎 위 검은 원 = 질문 코사인 순위(1~8위).</figcaption></figure>
<div class="chips">{"".join(comp)}</div>
<details><summary>최종 문맥 글 보기</summary><pre>{html.escape(d["ctx"])}</pre></details></section>''')
    nk = {}
    for v in range(n, len(nodes)):
        nk[nodes[v]["kind"]] = nk.get(nodes[v]["kind"], 0) + 1
    page = f'''<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>StructClimb 청크 생성 과정</title><style>
:root{{--bg:#fafaf7;--fg:#1f2328;--dim:#6b7280;--card:#fff;--line:#e5e7eb;--leaf:#eef2ff;--ward:#fff4e5;--ok:#e7f6ec;--no:#fdecec;--acc:#3b5bdb;--sec:#0b7285;--head:#862e9c;--chunk:#5c940d}}
@media (prefers-color-scheme: dark){{:root:not([data-theme="light"]){{--bg:#16181d;--fg:#e6e6e6;--dim:#9aa0a6;--card:#1f2228;--line:#30343c;--leaf:#232a45;--ward:#3a2e1c;--ok:#1d3326;--no:#3a2222;--acc:#8ea2ff;--sec:#66d9e8;--head:#e599f7;--chunk:#a9e34b}}}}
:root[data-theme="dark"]{{--bg:#16181d;--fg:#e6e6e6;--dim:#9aa0a6;--card:#1f2228;--line:#30343c;--leaf:#232a45;--ward:#3a2e1c;--ok:#1d3326;--no:#3a2222;--acc:#8ea2ff;--sec:#66d9e8;--head:#e599f7;--chunk:#a9e34b}}
body{{background:var(--bg);color:var(--fg);font:15px/1.55 -apple-system,"Apple SD Gothic Neo","Noto Sans KR",sans-serif;margin:0;padding:24px 16px;max-width:1100px;margin:auto}}
h1{{font-size:24px;margin:0 0 4px}} h2{{font-size:19px;margin:32px 0 10px;border-bottom:2px solid var(--line);padding-bottom:6px}} h3{{font-size:16px;margin:0 0 6px}} h4{{margin:16px 0 6px;font-size:14px}}
.dim{{color:var(--dim);font-size:13px}} .card{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px;margin:14px 0}}
.steps{{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:10px}} .step{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px}} .step b{{color:var(--acc)}}
.sec{{border-left:3px solid var(--line);padding:4px 0 4px 10px;margin:8px 0}} .sec .h{{font-weight:600;margin-bottom:4px}}
.leaf{{display:inline-block;vertical-align:top;background:var(--leaf);border-radius:8px;padding:6px 8px;margin:3px;width:min(320px,100%);box-sizing:border-box;font-size:13px}} .leaf.ward{{background:var(--ward)}}
.leaf .id{{font-weight:600;margin-right:6px}} .leaf .tok{{color:var(--dim)}} .snip{{color:var(--dim);font-size:12px;margin-top:2px;word-break:break-word}}
.tag{{font-size:11px;border-radius:999px;padding:1px 8px;margin-left:6px;border:1px solid var(--line)}} .tag.ward{{background:var(--ward)}} .tag.warn{{background:var(--no)}}
details.node{{border-left:2px solid var(--line);margin:4px 0 4px 6px;padding-left:8px}} details.node>summary{{cursor:pointer;font-size:14px}} details.section>summary b{{color:var(--sec)}} details.heading>summary b{{color:var(--head)}} details.chunk>summary b{{color:var(--chunk)}}
table{{border-collapse:collapse;width:100%;font-size:13px}} th,td{{border-bottom:1px solid var(--line);padding:6px;text-align:left;vertical-align:top}} tr.skip td{{color:var(--dim)}}
.up{{margin:2px 0}} .up.올라감 b:last-child{{color:var(--chunk)}} .up.넘침 b:last-child{{color:var(--acc)}}
.chips{{display:flex;flex-wrap:wrap;gap:6px}} .chip{{border-radius:999px;padding:3px 10px;font-size:12px;border:1px solid var(--line);background:var(--leaf)}} .chip.section{{background:var(--ok)}} .chip.heading{{background:var(--ward)}} .chip.chunk{{background:var(--ok)}}
.q{{font-weight:600}} ul.ev{{font-size:13px;padding-left:18px}} li.ok{{background:var(--ok)}} li.no{{background:var(--no)}}
pre{{white-space:pre-wrap;font-size:12px;background:var(--bg);border:1px solid var(--line);border-radius:8px;padding:10px;max-height:420px;overflow:auto}}
.fig{{margin:14px 0}} .scroll{{overflow-x:auto;padding-bottom:6px}} figcaption{{font-size:13px;color:var(--dim);margin-top:6px}} .sw{{display:inline-block;width:11px;height:11px;border-radius:3px;vertical-align:middle;margin:0 3px}} ol.seclist{{font-size:13px;columns:2;padding-left:28px}} .legend span{{display:inline-block;margin-right:12px;font-size:13px}} .sw{{display:inline-block;width:12px;height:12px;border-radius:3px;vertical-align:middle;margin-right:4px}}
@media (max-width:640px){{body{{padding:16px}} td,th{{padding:4px;font-size:12px}}}}
</style></head><body>
<h1>StructClimb 청크 생성 과정 — 실제 문서 하나</h1>
<p class="dim">HiCBench 문서 <code>{DOC}</code>(법률, {len(text):,}자, 제목 {len(heads)}개, 질문 {nq}개). src 코드 그대로 실행(잎 θ {THETA}, λ {LAM}, 예산 {BUDGET} Llama 토큰, δ {delta}, ε {eps} = Qasper 검증 분할 튜닝 값). 올라가기 기록은 실제 함수(<code>rag.climb.select</code>) 결과와 같음을 검사함. 트리 불변식 검사: {bad}.</p>
<h2>한눈에 보기</h2><div class="steps">
<div class="step"><b>① 잎 만들기</b><br>제목으로 절을 나누고, 절이 {THETA}토큰 이하면 잎 하나. 소제목 없는 큰 절만 Ward(코사인)로 주제가 바뀌는 곳에서 자름.<br><span class="dim">→ 잎 {n}개</span></div>
<div class="step"><b>② 통합 계층</b><br>같은 절 안 이웃 잎을 Ward로 합쳐 덩어리·절 칸을 쌓고, 그 위에 제목 계층 칸을 이음. 칸마다 임베딩.<br><span class="dim">→ 덩어리 {nk.get("chunk", 0)} · 절 {nk.get("section", 0)} · 제목 {nk.get("heading", 0)}칸</span></div>
<div class="step"><b>③ 질문 시점 올라가기</b><br>잎을 코사인 순으로 꺼내, 부모가 ① 잎만큼 관련 있고 ② 밖의 다음 후보보다 낫고 ③ 예산 안이면 올라감. ③만 막히면 넘침 칸으로 잘라 담음.</div>
<div class="step"><b>④ 문맥</b><br>고른 칸의 원문 구간을 이어 붙이고 예산에서 자름(HiChunk 공식 방식과 같은 마무리).</div></div>
<h2>① 구조와 잎</h2><p class="legend"><span><i class="sw" style="background:var(--leaf)"></i>구조 그대로의 잎(절 하나 = 잎 하나)</span><span><i class="sw" style="background:var(--ward)"></i>Ward로 자른 큰 절의 잎</span></p>
<div class="card">{"".join(outline)}</div>
<h2>② 통합 계층 트리</h2>
<figure class="card fig"><div class="scroll">{svg_tree(f, ltx, sec_of, big, None, aria="문서의 잎 위에 덩어리·절·제목 칸이 쌓인 통합 계층")}</div>
<figcaption>맨 아래 상자 = 잎(문서 순서, 숫자 = 잎 번호·토큰 수, <span class="sw" style="background:var(--ward)"></span>Ward로 자른 큰 절의 잎). 위로 <b style="color:var(--chunk)">덩어리</b>(절 안 이웃 잎을 Ward로 합침) → <b style="color:var(--sec)">절</b>(한 절 본문 전체) → <b style="color:var(--head)">제목</b>(제목 계층) 칸이 쌓임(숫자 = 토큰 수, 점선 = 임베딩 안 함). 잎 아래 괄호 §k = 그 잎이 속한 절(아래 목록). 상자에 마우스를 올리면 글이 보임.</figcaption></figure>
<details class="card"><summary>절 번호 목록(§k → 제목)</summary><ol class="seclist" start="0">{"".join(f"<li>{hl(i)}</li>" for i in range(-1, len(heads)))}</ol></details>
<details class="card"><summary>칸 목록(펼쳐 보기)</summary>{"".join(tree(r) for r in roots)}</details>
<h2>③ 질문 시점: 올라가기와 최종 문맥</h2>{"".join(qhtml)}
</body></html>'''
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "index.html").write_text(page, encoding="utf-8")
    print("저장", OUT / "index.html", "질문", len(pick), "잎", n, "칸", len(nodes) - n)


if __name__ == "__main__":
    main()
