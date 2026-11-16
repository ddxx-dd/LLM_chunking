"""근거 문장 만들기(src/qa_build/evidence.py): 뽑기 → 검수 → 반영 두 단계.

  source env.sh && .venv311/bin/python -W ignore scripts/build_evidence.py --dataset allganize --extract [--qids q1,q2]
  source env.sh && .venv311/bin/python -W ignore scripts/build_evidence.py --dataset allganize --apply

--extract: 사용 질문(excluded 아님)마다 Gemma로 근거를 뽑아 results/qa_build/<데이터셋>_evidence.jsonl(+ 검수용 _review.md)에만 쓴다.
           이미 뽑은 질문은 건너뛴다(중간에 멈춰도 이어서). QA 파일은 건드리지 않는다.
--apply:   검수가 끝난 작업 파일을 data/qa/<데이터셋>.jsonl에 넣는다(Gemma 다시 안 돌림). evidence = {kind: sentences, text, groups, ...},
           근거가 없는 질문은 excluded = '근거 문장을 찾지 못함(Gemma 5회 중 4회 이상 뽑힌 원문 문장 없음)'.
후보 범위: allganize = 정답 쪽(gold_page) ±1쪽(Gemma 5번 차례로), docx_corpus = QA 생성 구간(block_ids, 어긋나면 support 주변) 모든 질문 Gemma
  (한 번에 5개 생성: 5문제 시험에서 순차와 근거 같고 11배 빠름) + support가 빠지면 보충.
docx 반영 때 원래 근거(span: start·end·block_ids·text·support)는 evidence.source_span에 그대로 남긴다.
"""
import argparse
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common.config import CLEAN_DIR, QA_DIR, RESULTS_DIR  # noqa: E402
from qa_build import evidence as E  # noqa: E402

NO_EVIDENCE = "근거 문장을 찾지 못함(Gemma 5회 중 4회 이상 뽑힌 원문 문장 없음)"
SCOPE = {"allganize": {"lang": "ko", "paras": lambda doc, r: E.page_paras(doc, r["gold_page"], 1), "scope": "정답 쪽 ±1쪽",
                       "gemma": lambda r: True, "batch": False},
         # docx(2026-10-28 (A)): 모든 질문을 QA를 만들 때 쓴 구간 안에서 Gemma(한 번에 5개 생성) + Gemma 근거에 support가 빠졌으면 support를 넣음.
         # 구간 = evidence.block_ids → clean_text 문단(그 안에 support가 있을 때만), 아니면 support 주변 ±2문단(block_ids가 어긋난 3문제).
         # (추출형도 support가 정답 일부만 담은 경우가 있어 support만 쓰지 않음: experiments/qa_build/out/docx_check.md)
         "docx_corpus": {"lang": "en", "paras": lambda doc, r: _docx_window(doc, r), "scope": "QA 생성 구간(block_ids)",
                         "gemma": lambda r: True, "batch": True},
         # vectara(2026-10-28): 공식 절 → clean_text 범위(NG12 → NG8). 참고문헌 절이 근거면 제외, 범위를 못 찾으면 제외.
         # 후보가 MAX_CAND를 넘으면 CHUNK개씩 나눠 각각 뽑고 합친다(Gemma 입력 길이 제한)
         "vectara": {"lang": "en", "paras": lambda doc, r: E.section_paras(doc, _section(r)["text"]), "scope": "공식 절 → clean_text 범위(NG12→NG8)",
                     "gemma": lambda r: True, "batch": True,
                     "skip": lambda r: "근거 절이 참고문헌(공식 코퍼스 절 제목)" if E.REF_TITLE.match(_section(r)["text"].lstrip()) else None}}
MAX_CAND, CHUNK = 150, 120
NO_REGION = "공식 절을 우리 clean_text에서 찾지 못함(12·8낱말 표지 5개 미만)"


def _section(r):
    return r["evidence"] if r["evidence"].get("kind") == "section_text" else r["evidence"]["source_section"]


def _merge(parts):
    """후보 조각별 extract 결과 → 하나(근거·묶음 번호를 이어 붙임)."""
    out = {"evidence": [], "groups": [], "added_header": [], "votes": [], "spans": [], "cand_ids": [], "not_located": 0, "runs": [],
           "dropped_low_votes": {}, "n_candidates": 0, "prompt_chars": 0, "parse_failed": 0, "batch": True, "n_parts": len(parts)}
    for off, rec in parts:
        k = len(out["evidence"])
        out["evidence"] += rec["evidence"]; out["votes"] += rec["votes"]; out["spans"] += rec["spans"]
        out["groups"] += [[k + j for j in g] for g in rec["groups"]]
        out["added_header"] += [k + j for j in rec["added_header"]]
        out["cand_ids"] += [off + j for j in rec["cand_ids"]]
        out["runs"].append(rec["runs"])
        out["dropped_low_votes"].update({off + int(j): v for j, v in rec["dropped_low_votes"].items()})
        for key in ("not_located", "n_candidates", "prompt_chars", "parse_failed"):
            out[key] += rec[key]
    return out


def _docx_window(doc, r):
    ev = r["evidence"] if r["evidence"].get("kind") == "span" else r["evidence"]["source_span"]
    win = E.block_paras(doc, ev["block_ids"])
    return win if any(E.locate(p, ev["support"]) for p, _ in win) else E.around(doc, ev["support"])


def paths(ds):
    out = RESULTS_DIR / "qa_build"
    out.mkdir(parents=True, exist_ok=True)
    return QA_DIR / f"{ds}.jsonl", out / f"{ds}_evidence.jsonl", out / f"{ds}_review.md"


def load_jsonl(p):
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()] if p.exists() else []


def _widen(doc, paras, k):
    """후보 문단을 앞뒤 k문단씩 넓힌다(vectara: 수식 근처에서 표지가 끊겨 범위가 절 일부만 잡힌 질문, 2026-10-29)."""
    if not paras or not k:
        return paras
    P = doc["text"].split("\n\n")
    ids = [i for _, i in paras]
    return [(P[i], i) for i in range(max(0, min(ids) - k), min(len(P), max(ids) + k + 1))]


def extract(ds, qids, widen=0):
    from common.models import load_llm
    qa_path, work, _ = paths(ds)
    R = [r for r in load_jsonl(qa_path) if not r.get("excluded")]
    if qids:
        R = [r for r in R if r["qid"] in qids]
    done = {x["qid"] for x in load_jsonl(work)}
    todo = [r for r in R if r["qid"] not in done]
    print(f"{ds}: 사용 질문 {len(R)}, 이미 뽑음 {len(R) - len(todo)}, 이번에 뽑을 것 {len(todo)}", flush=True)
    sc = SCOPE[ds]
    llm = load_llm() if any(sc["gemma"](r) for r in todo) else None
    for n, r in enumerate(todo):
        doc = json.loads((CLEAN_DIR / ds / f"{r['doc_id']}.json").read_text(encoding="utf-8"))
        reason = sc.get("skip", lambda r: None)(r)
        if reason:
            rec = {"qid": r["qid"], "doc_id": r["doc_id"], "scope": sc["scope"], "evidence": [], "exclude_reason": reason,
                   "groups": [], "added_header": [], "votes": [], "spans": [], "not_located": 0, "runs": [], "n_candidates": 0}
        elif not sc["gemma"](r):
            rec = {"qid": r["qid"], "doc_id": r["doc_id"], "scope": "support", **E.from_support(doc, r["evidence"]["support"]), "n_candidates": 0}
        else:
            paras = _widen(doc, sc["paras"](doc, r), widen)
            cand = E.candidates(paras, sc["lang"])
            rng = E.para_ranges(doc["text"], [i for _, i in paras])
            if not paras:
                rec = {"qid": r["qid"], "doc_id": r["doc_id"], "scope": sc["scope"], "evidence": [], "exclude_reason": NO_REGION,
                       "groups": [], "added_header": [], "votes": [], "spans": [], "not_located": 0, "runs": [], "n_candidates": 0}
            elif len(cand) > MAX_CAND:
                parts = [(o, E.extract(llm, doc["text"], cand[o:o + CHUNK], r["question"], r["answer"], sc["lang"], batch=sc["batch"], ranges=rng))
                         for o in range(0, len(cand), CHUNK)]
                rec = {"qid": r["qid"], "doc_id": r["doc_id"], "scope": sc["scope"] + (f" + 앞뒤 {widen}문단" if widen else ""), **_merge(parts)}
            else:
                rec = {"qid": r["qid"], "doc_id": r["doc_id"], "scope": sc["scope"] + (f" + 앞뒤 {widen}문단" if widen else ""),
                       **E.extract(llm, doc["text"], cand, r["question"], r["answer"], sc["lang"], batch=sc["batch"], ranges=rng)}
            sup = (r["evidence"].get("support") or r["evidence"].get("source_span", {}).get("support")) if isinstance(r.get("evidence"), dict) else None
            if sup:
                rec["support_covered"] = E.covers(doc["text"], rec["spans"], sup)
                if not rec["support_covered"] and E.locate(doc["text"], sup):
                    rec["evidence"].append(sup); rec["spans"].append(list(E.locate_in(doc["text"], sup, rng)[0]))
                    rec["groups"].append([len(rec["evidence"]) - 1]); rec["votes"].append(0); rec["support_added"] = True
        with open(work, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[{n + 1}/{len(todo)}] {r['qid']} 후보 {rec['n_candidates']} 근거 {len(rec['evidence'])} 머리 행 {len(rec['added_header'])} "
              f"위치 못 찾음 {rec['not_located']}", flush=True)
    review(ds)


def review(ds, n_sample=20):
    qa_path, work, md = paths(ds)
    Q = {r["qid"]: r for r in load_jsonl(qa_path)}
    W = [w for w in load_jsonl(work) if w["qid"] in Q and not Q[w["qid"]].get("excluded")]     # QA에서 제외된 질문은 검수에서 뺀다
    none = [w for w in W if not w["evidence"]]
    lost = sum(w["not_located"] for w in W)
    L = [f"# {ds} 근거 문장 검수", "", f"뽑은 질문 {len(W)}, 근거 없음 {len(none)}, 원문 위치를 못 찾아 버린 근거 {lost}, "
         f"머리 행 규칙 적용 질문 {sum(bool(w['added_header']) for w in W)}", ""]

    def block(w):
        r = Q[w["qid"]]
        out = [f"### {w['qid']} ({r.get('qtype')}, 정답 쪽 {r.get('gold_page')}, 후보 {w['n_candidates']})", "",
               f"- 질문: {r['question']}", f"- 정답: {r['answer']}", ""]
        vs = w["votes"] or [None] * len(w["evidence"])
        out += [f"- ({'support' if v is None else ('support 보충' if v == 0 and w.get('support_added') and i == len(w['evidence']) - 1 else f'{v}/{E.RUNS}')}"
                f"{', 머리 행 규칙' if i in w['added_header'] else ''}) {t}" for i, (t, v) in enumerate(zip(w["evidence"], vs))]
        return out + ([f"- 묶음 {w['groups']}"] if w["evidence"] else [f"- **근거 없음** {w.get('exclude_reason', '')}"]) + [""]
    added = [w for w in W if w.get("support_added")]
    retried = [w for w in W if w.get("parse_failed")]
    L += [f"## 원래 support를 보충한 질문 ({len(added)}) - Gemma 근거에 support가 없어 규칙으로 넣음(마지막 줄)", ""]
    for w in added:
        r = Q[w["qid"]]
        sup = r["evidence"].get("support") or r["evidence"].get("source_span", {}).get("support", "")
        L += block(w)[:-1] + [f"- 원래 support: {sup}", f"- Gemma 회차별 선택 {w['runs']}", ""]
    L += [f"## 출력 해석 실패를 다시 뽑아 채운 질문 ({len(retried)})", ""]
    for w in retried:
        L += block(w)[:-1] + [f"- 해석 실패 {w['parse_failed']}회차, 해석된 회차별 선택 {w['runs']}", ""]
    L += [f"## 근거 없음 ({len(none)}) - 범위·참고문헌으로 미리 제외한 것 먼저", ""]
    for w in sorted(none, key=lambda w: not w.get("exclude_reason")):
        L += block(w)
    parts = [w for w in W if w.get("n_parts", 1) > 1]
    if parts:
        L += [f"## 후보가 많아 조각으로 나눠 뽑은 질문 ({len(parts)})", ""]
        for w in parts:
            L += block(w)[:-1] + [f"- 조각 {w['n_parts']}개, 후보 {w['n_candidates']}", ""]
    ref = re.compile(r"^\s*\[\d+\]\s+\S|^\s*[A-Z][A-Za-z\-']+,\s+(?:[A-Z]\.\s*){1,3}(?:,|and|&)|arXiv:\d{4}\.\d{4,5}|\bProc\.\s")
    reflike = [w for w in W if w["evidence"] and sum(bool(ref.search(e)) for e in w["evidence"]) >= max(1, len(w["evidence"]) / 2)]
    if reflike:
        L += [f"## 근거 절반 이상이 참고문헌 항목 모양 ({len(reflike)})", ""]
        for w in reflike:
            L += block(w)
    rest = [w for w in W if w["evidence"]]
    tables = [w for w in rest if w["added_header"]]
    pick = random.Random(0).sample(rest, min(n_sample, len(rest)))
    pick += [w for w in tables if w not in pick][:3]
    pick = [w for w in pick if w not in retried and w not in added and w.get("n_parts", 1) == 1]
    L += [f"## 무작위 검수 {len(pick)}개(표 질문 포함)", ""]
    for w in pick:
        L += block(w)
    md.write_text("\n".join(L), encoding="utf-8")
    print("검수 파일", md, flush=True)


def relocate(ds):
    """작업 파일의 근거 위치를 후보 구간 안에서 다시 찾는다(Gemma 다시 안 돌림). 반환: 바뀐 질문 [(qid, 근거 번호, 옛 위치, 새 위치, 글)]."""
    qa_path, work, _ = paths(ds)
    Q = {r["qid"]: r for r in load_jsonl(qa_path)}
    W = load_jsonl(work)
    sc, changed = SCOPE[ds], []
    for w in W:
        r = Q[w["qid"]]
        doc = json.loads((CLEAN_DIR / ds / f"{r['doc_id']}.json").read_text(encoding="utf-8"))
        rng = E.para_ranges(doc["text"], [i for _, i in sc["paras"](doc, r)])
        new, inside = [], []
        for t in w["evidence"]:
            p, ok = E.locate_in(doc["text"], t, rng)
            new.append(list(p) if p else None)
            inside.append(ok)
        for k, (a, b) in enumerate(zip(w["spans"], new)):
            if a != b:
                changed.append((w["qid"], k, a, b, w["evidence"][k]))
        w["spans"], w["spans_in_scope"] = new, inside
    work.write_text("".join(json.dumps(w, ensure_ascii=False) + "\n" for w in W), encoding="utf-8")
    return changed


def apply(ds):
    qa_path, work, _ = paths(ds)
    W = {w["qid"]: w for w in load_jsonl(work)}
    R = load_jsonl(qa_path)
    use = [r for r in R if not r.get("excluded")]
    missing = [r["qid"] for r in use if r["qid"] not in W]
    if missing:
        raise SystemExit(f"아직 뽑지 않은 질문 {len(missing)}개: {missing[:5]} …")
    for r in use:
        w = W[r["qid"]]
        if w["evidence"]:
            old = r.get("evidence") if isinstance(r.get("evidence"), dict) else {}
            method = w.get("method") or (f"Gemma 샘플링 {E.RUNS}회 중 {E.KEEP}회 이상" + (" (한 번에 5개 생성)" if w.get("batch") else "")
                                         + f", {w['scope']}, 표 머리 행 규칙" + (", support 보충" if w.get("support_added") else ""))
            r["evidence"] = {"kind": "sentences", "text": w["evidence"], "spans": w["spans"], "groups": w["groups"], "added_header": w["added_header"],
                             "votes": w["votes"], "method": method, **({"source_span": old} if old.get("kind") == "span" else {}),
                             **({"source_section": old} if old.get("kind") == "section_text" else {})}
        else:
            r["excluded"] = w.get("exclude_reason") or NO_EVIDENCE
    qa_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in R), encoding="utf-8")
    print(f"반영: 근거 {sum(bool(W[r['qid']]['evidence']) for r in use)}, 근거 없어 제외 {sum(not W[r['qid']]['evidence'] for r in use)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=sorted(SCOPE))
    ap.add_argument("--extract", action="store_true")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--review", action="store_true")
    ap.add_argument("--relocate", action="store_true")
    ap.add_argument("--qids", default="")
    ap.add_argument("--widen", type=int, default=0)
    a = ap.parse_args()
    if a.extract:
        extract(a.dataset, set(filter(None, a.qids.split(","))), a.widen)
    elif a.apply:
        apply(a.dataset)
    elif a.relocate:
        ch = relocate(a.dataset)
        print(f"위치가 바뀐 근거 {len(ch)}개, 질문 {len({c[0] for c in ch})}개", flush=True)
        for q, k, a0, b0, t in ch:
            print(f"  {q} 근거 {k}: {a0} → {b0} | {t[:90]}", flush=True)
    elif a.review:
        review(a.dataset)


if __name__ == "__main__":
    main()
    import os
    os._exit(0)
