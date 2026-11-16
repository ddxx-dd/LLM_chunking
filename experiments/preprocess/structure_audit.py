"""data/structure 검증(2026-11-09): 만든 방식과 독립된 기준으로 다시 확인.

  PYTHONPATH=src .venv311/bin/python experiments/preprocess/structure_audit.py
A 해시      structure 파일의 clean_text_sha1 = 지금 clean_text
B 제목      찾은 위치의 글 열쇠 = Docling 제목 열쇠(만든 방식과 같은 열쇠지만 저장된 위치로 다시 잘라 비교), 줄 길이(제목인데 300자 넘는 줄은 의심)
C 표        저장된 구간 = clean_text의 '|' 줄 묶음 하나와 정확히 같음, 행 수 = Docling 표 행 수(구분선 제외), 머리 행 열쇠 = Docling 첫 줄 열쇠, 칸 수 일관
D 캡션      저장 구간 열쇠가 Docling 캡션 열쇠로 시작, 붙음이면 캡션 끝 ~ 표 시작 사이가 공백뿐
E 서로 겹침 제목이 표 안에 있지 않음, 캡션이 다른 표와 겹치지 않음
F 짝 없는 표 묶음  clean_text의 '|' 묶음 중 어떤 Docling 표와도 짝이 안 된 것(구조 Ward에서는 표로 다루지 않음) 개수와 예
G 표본      제목·표·캡션 무작위 표본을 글과 함께 out/structure_audit_samples.txt에 저장(눈 검수용)
"""
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from preprocess import structure as S  # noqa: E402

OUT = ROOT / "experiments/preprocess/out"


def cells(line):
    return line.strip().strip("|").count("|") + 1


def main():
    rng = random.Random(0)
    samples = []
    report = {}
    for ds in ("vectara", "docx_corpus", "allganize"):
        c = Counter()
        bad = {k: [] for k in ("hash", "head_key", "head_long", "tab_run", "tab_rows", "tab_header", "tab_cells", "cap_key", "cap_adj", "overlap")}
        for f in sorted((ROOT / "data/structure" / ds).glob("*.json")):
            if f.name == "_summary.json":
                continue
            rec = json.loads(f.read_text(encoding="utf-8"))
            text = json.loads((ROOT / "data/clean_text" / ds / f"{rec['doc_id']}.json").read_text(encoding="utf-8"))["text"]
            meta = json.loads((ROOT / "data/meta_text_v2" / ds / f"{rec['doc_id']}.json").read_text(encoding="utf-8"))
            c["docs"] += 1
            if rec["clean_text_sha1"] != S.sha1(text):
                bad["hash"].append(rec["doc_id"])
            S.check(rec, text)
            hkeys = Counter(S.keyed(b["text"])[0] for b in meta["blocks"] if b["type"] == "heading")
            for h in rec["headings"]:
                c["head"] += 1
                k = S.keyed(text[h["start"]:h["end"]])[0]
                if hkeys[k] == 0:
                    bad["head_key"].append((rec["doc_id"], text[h["start"]:h["end"]][:60]))
                nl = text.find("\n", h["start"])
                line = text[h["start"]:(len(text) if nl < 0 else nl)]
                if len(line) > 300:
                    bad["head_long"].append((rec["doc_id"], line[:80]))
                if rng.random() < 25 / 25000:
                    samples.append(f"[{ds} 제목 L{h['level']}] …{text[max(0, h['start'] - 60):h['start']]!r} ⟦{line[:100]}⟧")
            runs = {(r["start"], r["end"]): r for r in S.table_runs(text)}
            tblocks = [b for b in meta["blocks"] if b["type"] == "table"]
            tkeys = {S.keyed(b["text"])[0]: b for b in tblocks}
            used = set()
            for t in rec["tables"]:
                c["tab"] += 1
                if (t["start"], t["end"]) not in runs:
                    bad["tab_run"].append(rec["doc_id"])
                used.add((t["start"], t["end"]))
                tk = S.keyed(text[t["start"]:t["end"]])[0]
                b = max(tblocks, key=lambda x: S._sim(S.keyed(x["text"])[0], tk))        # 가장 닮은 Docling 표
                dl = [ln for ln in b["text"].split("\n") if ln.strip() and not S.SEP_LINE.match(ln)]
                if abs((len(dl) - 1) - len(t["rows"])) > 0:
                    bad["tab_rows"].append((rec["doc_id"], len(dl) - 1, len(t["rows"])))
                if S.keyed(dl[0])[0] != S.keyed(text[t["header"][0]:t["header"][1]])[0]:
                    bad["tab_header"].append((rec["doc_id"], dl[0][:60], text[t["header"][0]:t["header"][1]][:60]))
                n0 = cells(text[t["header"][0]:t["header"][1]])
                if any(cells(text[s:e]) != n0 for s, e in t["rows"]):
                    bad["tab_cells"].append(rec["doc_id"])
                for h in rec["headings"]:
                    if t["start"] <= h["start"] < t["end"]:
                        bad["overlap"].append((rec["doc_id"], "제목이 표 안"))
                cp = t["caption"]
                if cp:
                    c["cap"] += 1
                    ck = S.keyed(text[cp["start"]:cp["end"]])[0]
                    caps = [S.keyed(x["text"])[0] for x in meta["blocks"] if x.get("role") == "caption"]
                    if not any(ck.startswith(k0) for k0 in caps if k0):
                        bad["cap_key"].append((rec["doc_id"], text[cp["start"]:cp["end"]][:60]))
                    if cp["adjacent"]:
                        gap = text[cp["end"]:t["start"]] if cp["end"] <= t["start"] else text[t["end"]:cp["start"]]
                        if gap.strip():
                            bad["cap_adj"].append((rec["doc_id"], gap[:40]))
                    for t2 in rec["tables"]:
                        if t2 is not t and not (cp["end"] <= t2["start"] or cp["start"] >= t2["end"]):
                            bad["overlap"].append((rec["doc_id"], "캡션이 다른 표와 겹침"))
                if rng.random() < 12 / 3000:
                    samples.append(f"[{ds} 표{' + 캡션' if cp else ''}] " + (f"캡션⟦{text[cp['start']:cp['end']][:80]}⟧ " if cp else "")
                                   + f"머리⟦{text[t['header'][0]:t['header'][1]][:80]}⟧ 행 {len(t['rows'])}개, 첫 행⟦{text[t['rows'][0][0]:t['rows'][0][1]][:60] if t['rows'] else ''}⟧")
            un = [k for k in runs if k not in used]
            c["unmatched_runs"] += len(un)
            c["unmatched_run_lines"] += sum(len(runs[k]["lines"]) for k in un)
            if un and rng.random() < 0.05:
                k = un[0]
                samples.append(f"[{ds} 짝 없는 표 묶음] {text[k[0]:k[1]][:120]!r}")
        report[ds] = {**dict(c), **{f"bad_{k}": len(v) for k, v in bad.items()}, "bad_examples": {k: v[:3] for k, v in bad.items() if v}}
        print(ds, json.dumps({k: v for k, v in report[ds].items() if k != "bad_examples"}, ensure_ascii=False), flush=True)
        for k, v in report[ds]["bad_examples"].items():
            print("   ", k, v)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "structure_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT / "structure_audit_samples.txt").write_text("\n".join(samples), encoding="utf-8")


if __name__ == "__main__":
    main()
