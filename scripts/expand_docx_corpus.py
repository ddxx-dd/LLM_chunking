"""docx_corpus 확대(2026-11-04): vectara 규모(코퍼스 약 1,000 = QA 문서 약 390 + 방해 문서 약 610, 질문 약 2,000)에 맞춘다.

  source env.sh && .venv311/bin/python -W ignore scripts/expand_docx_corpus.py pool      # 1. 보관 후보 선별(다운로드 없음)

새 문서 고르는 기준은 scripts/collect_docx_distractors.py(2026-10-21 방해 문서 200편)와 **똑같다**(같은 함수 stats·fails_rules·norm·grams):
  출처 docxcorp.us(docx-corpus), 영어, 신뢰도 ≥ 0.8, 단어 4,000~24,000, Word 앱, 제목 스타일 문단 ≥ 6, 표 ≤ 3개·표 글자 ≤ 0.18,
  글상자·프레임 ≤ 2, 빈 문단 ≤ 0.24, 문단 글자 중앙값 36~383, 그림 ≤ 22, 본문 8단어 묶음 Jaccard ≥ 0.3이면 중복 제외(기존·이미 고른 문서와),
  기존 QA 근거 인용·정답이 본문에 나오면 제외. 분포: 기존 QA 문서 94편의 (주제, 유형) 칸 비율로 목표 수를 나눔(큰 나머지 방식).
후보: 2026-10-02 세션에서 받아 둔 후보 8,100편(data/raw/docx_corpus/_meta/pool_20261002/, 메타 train.parquet = docx-corpus 전체 목록).
  모자라면 같은 출처에서 칸별로 더 받는다(collect_docx_distractors.py의 plan·download 방식).
출력: data/raw/docx_corpus/_meta/expand/pool_select.json(고른 문서와 칸별 수, 탈락 사유). manifest는 아직 바꾸지 않는다.

  .venv311/bin/python -W ignore scripts/expand_docx_corpus.py plan       # 2. 부족한 칸만 API 목록에서 후보(부족 수 × OVERSAMPLE) 고르기(인터넷)
  .venv311/bin/python -W ignore scripts/expand_docx_corpus.py download   # 3. 내려받기 → data/raw/docx_corpus/expand/<주제>/ (스레드 4개, 요청 간격 0.3초)
  .venv311/bin/python -W ignore scripts/expand_docx_corpus.py select     # 4. 받은 문서에서 같은 기준으로 부족분 채우기 → dl_select.json
  2~4는 collect_docx_distractors.py의 plan·download·select와 같은 API·기준(목록에서 영어·단어 수 확인, 칸별 무작위, 시드 0).
"""
import json
import random
import re
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import collect_docx_distractors as K  # noqa: E402  (같은 기준 함수)

POOL = ROOT / "data" / "raw" / "docx_corpus" / "_meta" / "pool_20261002"
OUTD = ROOT / "data" / "raw" / "docx_corpus" / "_meta" / "expand"
NEW_TOTAL = 706          # 새 QA 문서 296 + 새 방해 문서 410(기존 294 + 706 = 1,000)
SEED = 0


def quotas(total):
    man = json.loads(K.MANIFEST.read_text(encoding="utf-8"))
    m = [e for e in man if e.get("origin") != "v3_distractor"]
    c = Counter((e["topic"], e["type"]) for e in m)
    raw = {k: v * total / len(m) for k, v in c.items()}
    q = {k: int(v) for k, v in raw.items()}
    for k in sorted(raw, key=lambda k: raw[k] - q[k], reverse=True)[:total - sum(q.values())]:
        q[k] += 1
    return q, man


def _stats(path):
    try:
        s, _ = K.stats(path)
        return str(path), s, K.fails_rules(s), None
    except Exception as e:  # noqa: BLE001
        return str(path), None, None, str(e)[:200]


_EN = set("the of and to in is that for be with as by on are this or it from at which an not".split())
_FOREIGN = set("""yang dan di untuk dengan dalam ini itu dari pada adalah atau tidak
que da do em os das dos para uma com por não pelo pela
el la los las del por con una para es
le les des du est une dans pour qui sur pas
der die das und ist mit den von zu nicht auf
il della che di per sono het een van en op voor zijn ve bir ile için bu""".split())


def english(text):
    """본문 언어 검사(2026-11-05 추가, 사용자 결정): 영어 기능어 수 > 다른 언어(인니·포르투갈·스페인·프랑스·독일·이탈리아·네덜란드·터키) 기능어 수.
    docx-corpus 메타의 language=en인데 본문이 다른 언어인 문서가 있었다(방해 문서 200편 중 3편, 보관 후보에서 고른 237편 중 5편)."""
    w = re.findall(r"[a-zà-ÿ]+", text.lower())
    return sum(x in _EN for x in w) > sum(x in _FOREIGN for x in w)


def _probes():
    """기존 QA의 원래 근거 인용(support)과 정답(기존 select()와 같은 규칙)."""
    qa = [json.loads(l) for l in K.QA.read_text(encoding="utf-8").splitlines() if l.strip()]
    probes = []
    for x in qa:
        sup = (x["evidence"].get("source_span") or {}).get("support") or ""
        for t in (sup, x["answer"]):
            g = K.grams(t)
            if g:
                probes.append((x["qid"], g, None))
            elif len(K.norm(t)) >= 30:
                probes.append((x["qid"], None, K.norm(t)))
    return probes


def pool():
    import pandas as pd
    q, man = quotas(NEW_TOTAL)
    have = {e["id"] for e in man}
    meta = pd.read_parquet(POOL / "train.parquet").set_index("id")
    files = {p.stem: p for p in POOL.rglob("*.docx")}
    cand = {}
    for did, p in files.items():
        if did in have or did not in meta.index:
            continue
        x = meta.loc[did]
        if x.language != "en" or x.confidence < K.MIN_CONF or not K.WORDS[0] <= x.word_count <= K.WORDS[1]:
            continue
        cell = (x.topic, x.type)
        if cell in q:
            cand[did] = {"path": p, "cell": cell, "filename": x.filename, "word_count": int(x.word_count), "confidence": float(x.confidence)}
    print(f"메타 기준 통과 후보 {len(cand):,}편, 구조 검사 중(병렬)", flush=True)
    cache = OUTD / "pool_stats.json"                       # 구조 검사 결과 캐시(다시 돌릴 때 python-docx 검사를 건너뜀)
    res = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
    todo = [c["path"] for d, c in cand.items() if d not in res]
    with ProcessPoolExecutor(24) as ex:
        res.update({Path(p).stem: (s, bad, err) for p, s, bad, err in ex.map(_stats, todo, chunksize=20)})
    OUTD.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    rej = Counter()
    ok = {}
    for did, (s, bad, err) in res.items():
        if err:
            rej["열기 실패"] += 1
        elif bad:
            rej.update(bad)
        else:
            ok[did] = s
    print(f"구조 기준 통과 {len(ok):,}편 / {len(cand):,}", flush=True)
    # 중복·정답 겹침(기존 select()와 같은 순서·규칙)
    seen = []
    for e in man:
        _, t = K.stats(ROOT / e["path"])
        seen.append(K.grams(t))
    probes = _probes()
    rnd = random.Random(SEED)
    by_cell = {}
    for did in ok:
        by_cell.setdefault(cand[did]["cell"], []).append(did)
    chosen, per_cell = [], {}
    for cell in sorted(q):
        items = sorted(by_cell.get(cell, []))
        rnd.shuffle(items)
        n = 0
        for did in items:
            if n >= q[cell]:
                break
            _, text = K.stats(cand[did]["path"])
            if not english(text):
                rej["영어 아님(본문)"] += 1; continue
            g = K.grams(text)
            if max((len(g & h) / max(1, len(g | h)) for h in seen), default=0) >= 0.3:
                rej["중복(본문 겹침)"] += 1; continue
            nt = K.norm(text)
            if any((pg is not None and len(pg & g) >= 0.5 * len(pg)) or (ps is not None and ps in nt) for _, pg, ps in probes):
                rej["정답 겹침"] += 1; continue
            seen.append(g)
            n += 1
            c = cand[did]
            chosen.append({"id": did, "path": str(c["path"].relative_to(ROOT)), "topic": cell[0], "type": cell[1], "orig_filename": c["filename"],
                           "word_count_meta": c["word_count"], "confidence": round(c["confidence"], 4), **ok[did]})
        per_cell["|".join(cell)] = {"target": q[cell], "chosen": n, "passed_structure": len(items)}
    OUTD.mkdir(parents=True, exist_ok=True)
    out = {"target_total": NEW_TOTAL, "chosen": len(chosen), "short": NEW_TOTAL - len(chosen), "per_cell": per_cell,
           "rejected": dict(rej.most_common()), "docs": chosen}
    (OUTD / "pool_select.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"고름 {len(chosen)} / 목표 {NEW_TOTAL}, 부족 {NEW_TOTAL - len(chosen)}", flush=True)
    print("탈락 사유:", dict(rej.most_common(10)), flush=True)
    short = {k: v["target"] - v["chosen"] for k, v in per_cell.items() if v["chosen"] < v["target"]}
    print(f"부족한 칸 {len(short)}개(합 {sum(short.values())}):", dict(sorted(short.items(), key=lambda kv: -kv[1])[:12]), flush=True)


DL = OUTD / "download"
DL_DOCX = ROOT / "data" / "raw" / "docx_corpus" / "expand"
OVERSAMPLE = 25                 # 보관 후보에서 메타 통과 → 최종 통과가 약 4%(5,786 → 221~)라 부족 수의 25배


def _taken_ids():
    """이미 쓰거나 검사한 id(manifest + 보관 후보 8,100편) - 다시 받지 않는다."""
    man = json.loads(K.MANIFEST.read_text(encoding="utf-8"))
    return {e["id"] for e in man} | {p.stem for p in POOL.rglob("*.docx")}


def plan_dl():
    import urllib.parse
    P = json.loads((OUTD / "pool_select.json").read_text(encoding="utf-8"))
    short = {tuple(k.split("|")): v["target"] - v["chosen"] for k, v in P["per_cell"].items() if v["chosen"] < v["target"]}
    have = _taken_ids()
    rnd = random.Random(SEED)
    DL.mkdir(parents=True, exist_ok=True)
    old = DL / "plan.json"
    cands = json.loads(old.read_text(encoding="utf-8"))["candidates"] if old.exists() else {}
    for (topic, typ), n in sorted(short.items()):
        need = n * OVERSAMPLE - sum(x["cell"] == [topic, typ] for x in cands.values())
        if need <= 0:
            continue
        p = dict(lang="en", topic=topic, type=typ, min_confidence=K.MIN_CONF, limit=100, page=1)
        first = K.get(K.API + "?" + urllib.parse.urlencode(p))
        pages = list(range(1, first["pages"] + 1))
        rnd.shuffle(pages)
        got = []
        for pg in pages:
            d = first if pg == 1 else K.get(K.API + "?" + urllib.parse.urlencode({**p, "page": pg}))
            ok = [x for x in d["documents"] if x["language"] == "en" and K.WORDS[0] <= x["word_count"] <= K.WORDS[1]
                  and x["id"] not in have and x["id"] not in cands]
            rnd.shuffle(ok)
            got += ok
            time.sleep(0.3)
            if len(got) >= need:
                break
        for x in got[:need]:
            cands[x["id"]] = {**x, "cell": [topic, typ]}
        print(f"[{topic} / {typ}] 부족 {n}, 후보 {min(len(got), need)} (API 전체 {first['total']}건)", flush=True)
        old.write_text(json.dumps({"short": {f"{a}|{b}": n for (a, b), n in short.items()}, "candidates": cands}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"후보 {len(cands)}개 → {old}")


def _fetch(item):
    did, x = item
    path = DL_DOCX / x["cell"][0] / f"{K.stem_of(x)}.docx"
    if path.exists():
        return did, None
    try:
        b = K.get(K.FILE.format(did), binary=True)
        if not b.startswith(b"PK"):
            raise ValueError("docx(zip)가 아님")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b)
        time.sleep(0.3)
        return did, None
    except Exception as e:  # noqa: BLE001
        return did, str(e)[:200]


def download_dl():
    from concurrent.futures import ThreadPoolExecutor
    P = json.loads((DL / "plan.json").read_text(encoding="utf-8"))
    items = list(P["candidates"].items())
    fails = {}
    with ThreadPoolExecutor(4) as ex:
        for i, (did, err) in enumerate(ex.map(_fetch, items)):
            if err:
                fails[did] = err
            if i % 200 == 0:
                print(f"  {i}/{len(items)} 실패 {len(fails)}", flush=True)
    (DL / "download_fail.json").write_text(json.dumps(fails, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"다운로드 {len(items) - len(fails)} / 실패 {len(fails)}")


def select_dl():
    """받은 문서에서 칸별 부족분을 같은 기준(구조·중복·정답 겹침)으로 채운다. 중복 비교에는 기존 manifest + 1차(보관 후보)에서 고른 문서가 들어간다."""
    P = json.loads((DL / "plan.json").read_text(encoding="utf-8"))
    S1 = json.loads((OUTD / "pool_select.json").read_text(encoding="utf-8"))
    short = {tuple(k.split("|")): v["target"] - v["chosen"] for k, v in S1["per_cell"].items() if v["chosen"] < v["target"]}
    man0 = json.loads(K.MANIFEST.read_text(encoding="utf-8"))
    for e in man0:                                    # 기존 방해 문서 중 본문이 영어가 아닌 문서 → 같은 칸에서 하나씩 더(그 문서는 manifest에서 뺄 예정)
        if e.get("origin") == "v3_distractor" and not english(K.stats(ROOT / e["path"])[1]):
            short[(e["topic"], e["type"])] = short.get((e["topic"], e["type"]), 0) + 1
            print("영어 아님(기존 방해 문서) 교체:", e["id"][:12], e["topic"], e["type"], flush=True)
    cand = {}
    for did, x in P["candidates"].items():
        path = DL_DOCX / x["cell"][0] / f"{K.stem_of(x)}.docx"
        if path.exists():
            cand[did] = {"path": path, "cell": tuple(x["cell"]), "filename": x["filename"], "word_count": int(x["word_count"]), "confidence": float(x["confidence"])}
    with ProcessPoolExecutor(24) as ex:
        res = {Path(p).stem: (s, bad, err) for p, s, bad, err in ex.map(_stats, [c["path"] for c in cand.values()], chunksize=20)}
    by_path = {c["path"].stem: d for d, c in cand.items()}
    rej, ok = Counter(), {}
    for stem, (s, bad, err) in res.items():
        if err:
            rej["열기 실패"] += 1
        elif bad:
            rej.update(bad)
        else:
            ok[by_path[stem]] = s
    print(f"받은 {len(cand)} → 구조 통과 {len(ok)}", flush=True)
    man = json.loads(K.MANIFEST.read_text(encoding="utf-8"))
    seen = [K.grams(K.stats(ROOT / e["path"])[1]) for e in man if english(K.stats(ROOT / e["path"])[1])] + [K.grams(K.stats(ROOT / d["path"])[1]) for d in S1["docs"]]
    probes = _probes()
    rnd = random.Random(SEED)
    by_cell = {}
    for did in ok:
        by_cell.setdefault(cand[did]["cell"], []).append(did)
    chosen, per_cell = [], {}
    for cell in sorted(short):
        items = sorted(by_cell.get(cell, []))
        rnd.shuffle(items)
        n = 0
        for did in items:
            if n >= short[cell]:
                break
            text = K.stats(cand[did]["path"])[1]
            if not english(text):
                rej["영어 아님(본문)"] += 1; continue
            g = K.grams(text)
            if max((len(g & h) / max(1, len(g | h)) for h in seen), default=0) >= 0.3:
                rej["중복(본문 겹침)"] += 1; continue
            nt = K.norm(text)
            if any((pg is not None and len(pg & g) >= 0.5 * len(pg)) or (ps is not None and ps in nt) for _, pg, ps in probes):
                rej["정답 겹침"] += 1; continue
            seen.append(g)
            n += 1
            c = cand[did]
            chosen.append({"id": did, "path": str(c["path"].relative_to(ROOT)), "topic": cell[0], "type": cell[1], "orig_filename": c["filename"],
                           "word_count_meta": c["word_count"], "confidence": round(c["confidence"], 4), **ok[did]})
        per_cell["|".join(cell)] = {"short": short[cell], "chosen": n, "passed_structure": len(items)}
    # 그래도 모자라면 collect_docx_distractors.select()와 같은 규칙: 모자란 주제의 다른 유형 → 그 밖의 남은 후보(구조 통과만, 같은 언어·중복·정답 겹침 검사)
    # 후보 = 받은 문서 + 보관 후보 중 구조 통과·미선택 문서
    need = sum(short.values()) - len(chosen)
    if need > 0:
        print(f"칸별로 {need}편 부족: 모자란 주제의 다른 유형 → 남은 후보 순서로 채움", flush=True)
        st = json.loads((OUTD / "pool_stats.json").read_text(encoding="utf-8"))
        import pandas as pd
        meta = pd.read_parquet(POOL / "train.parquet").set_index("id")
        used = {c["id"] for c in chosen} | {d["id"] for d in S1["docs"]}
        rest = {d: {"path": cand[d]["path"], "cell": cand[d]["cell"], "s": ok[d], "filename": cand[d]["filename"],
                    "word_count": cand[d]["word_count"], "confidence": cand[d]["confidence"]} for d in ok if d not in used}
        for pth in POOL.rglob("*.docx"):
            d = pth.stem
            if d in used or d in rest or d not in st or st[d][1] or st[d][2] or d not in meta.index:
                continue
            x = meta.loc[d]
            rest[d] = {"path": pth, "cell": (x.topic, x.type), "s": st[d][0], "filename": x.filename, "word_count": int(x.word_count), "confidence": float(x.confidence)}
        lack = Counter()
        for cell, n in short.items():
            lack[cell[0]] += n - per_cell["|".join(cell)]["chosen"]
        order = sorted(rest)
        rnd.shuffle(order)
        order.sort(key=lambda d: -lack[rest[d]["cell"][0]])
        for d in order:
            if need == 0:
                break
            text = K.stats(rest[d]["path"])[1]
            if not english(text):
                continue
            g = K.grams(text)
            if max((len(g & h) / max(1, len(g | h)) for h in seen), default=0) >= 0.3:
                continue
            nt = K.norm(text)
            if any((pg is not None and len(pg & g) >= 0.5 * len(pg)) or (ps is not None and ps in nt) for _, pg, ps in probes):
                continue
            seen.append(g)
            need -= 1
            c = rest[d]
            chosen.append({"id": d, "path": str(c["path"].relative_to(ROOT)), "topic": c["cell"][0], "type": c["cell"][1], "orig_filename": c["filename"],
                           "word_count_meta": c["word_count"], "confidence": round(c["confidence"], 4), **c["s"], "fill": "다른 칸에서 채움"})
        print(f"채운 뒤 부족 {need}편", flush=True)
    out = {"chosen": len(chosen), "short_total": sum(short.values()), "per_cell": per_cell, "rejected": dict(rej.most_common()), "docs": chosen,
           "filled_from_other_cells": sum("fill" in c for c in chosen)}
    # 쓸 수 없는 받은 문서 삭제(사용자 요청 2026-11-05): 열기 실패·구조 미통과. 구조 통과 문서는 남김(나중에 채우기에 쓸 수 있음)
    gone = 0
    for d, c in cand.items():
        s_, bad, err = res.get(c["path"].stem, (None, None, "검사 없음"))
        if err or bad:
            c["path"].unlink(missing_ok=True); gone += 1
    print(f"쓸 수 없는 받은 문서 삭제 {gone}편", flush=True)
    (OUTD / "dl_select.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"고름 {len(chosen)} / 부족 {sum(short.values())}", flush=True)
    print("아직 부족한 칸:", {k: v["short"] - v["chosen"] for k, v in per_cell.items() if v["chosen"] < v["short"]}, flush=True)


N_QA_NEW = 99           # QA 문서 목표 약 390 = 기존 94 + 기존 방해 문서 중 영어 197 + 새 99. 나머지 새 문서는 방해 문서


def apply():
    """고른 새 문서를 manifest에 넣는다(origin=v4_expand, expand_role=qa|distractor). 보관 후보에서 고른 docx는 data/raw/docx_corpus/expand/<주제>/로 복사.
    본문이 영어가 아닌 기존 방해 문서는 지우지 않고 corpus_excluded로 코퍼스에서 뺀다. 역할은 칸별 비율대로(큰 나머지), 시드 42."""
    import shutil
    man = json.loads(K.MANIFEST.read_text(encoding="utf-8"))
    if any(e.get("origin") == "v4_expand" for e in man):
        sys.exit("manifest에 이미 v4_expand가 있다: 멈춤")
    S1 = json.loads((OUTD / "pool_select.json").read_text(encoding="utf-8"))
    S2 = json.loads((OUTD / "dl_select.json").read_text(encoding="utf-8"))
    docs = S1["docs"] + S2["docs"]
    assert len({d["id"] for d in docs}) == len(docs)
    by_cell = {}
    for d in docs:
        by_cell.setdefault((d["topic"], d["type"]), []).append(d)
    raw = {c: len(v) * N_QA_NEW / len(docs) for c, v in by_cell.items()}
    q = {c: int(v) for c, v in raw.items()}
    for c in sorted(raw, key=lambda c: (raw[c] - q[c], c), reverse=True)[:N_QA_NEW - sum(q.values())]:
        q[c] += 1
    rnd = random.Random(42)
    role = {}
    for c in sorted(by_cell):
        ids = sorted(d["id"] for d in by_cell[c])
        rnd.shuffle(ids)
        for k, i in enumerate(ids):
            role[i] = "qa" if k < q[c] else "distractor"
    for e in man:
        if e.get("origin") == "v3_distractor":
            if not english(K.stats(ROOT / e["path"])[1]):
                e["corpus_excluded"] = "본문이 영어가 아님(docx-corpus 메타는 en, 2026-11-05 언어 검사)"
            else:
                e["expand_role"] = "qa"
    new = []
    for d in docs:
        src = ROOT / d["path"]
        stem = f"{K.stem_of({'filename': d['orig_filename'], 'id': d['id']})}"
        dst = DL_DOCX / d["topic"] / f"{stem}.docx"
        if src != dst:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        e = {k: v for k, v in d.items() if k not in ("path", "fill")}
        new.append({"file": dst.name, "path": str(dst.relative_to(ROOT)), "lang": "en", **e, "url": K.FILE.format(d["id"]),
                    "origin": "v4_expand", "expand_role": role[d["id"]], **({"expand_fill": d["fill"]} if "fill" in d else {})})
    assert len({e["file"] for e in man + new}) == len(man) + len(new), "파일 이름 겹침"
    K.MANIFEST.write_text(json.dumps(man + new, ensure_ascii=False, indent=1), encoding="utf-8")
    ex = sum(bool(e.get("corpus_excluded")) for e in man)
    print(f"manifest {len(man)} + 새 {len(new)} = {len(man) + len(new)} (코퍼스 제외 {ex}) | 새 QA {sum(r == 'qa' for r in role.values())}, 새 방해 {sum(r == 'distractor' for r in role.values())}")
    (OUTD / "docs_new.txt").write_text("\n".join(Path(e["file"]).stem for e in new) + "\n", encoding="utf-8")
    (OUTD / "docs_new_qa.txt").write_text("\n".join(Path(e["file"]).stem for e in new if e["expand_role"] == "qa") + "\n", encoding="utf-8")


if __name__ == "__main__":
    {"pool": pool, "plan": plan_dl, "download": download_dl, "select": select_dl, "apply": apply}[sys.argv[1]]()
