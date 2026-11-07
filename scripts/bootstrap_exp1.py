"""실험 1 신뢰구간: lumber와 다른 청커의 질문별 점수 차이를 짝지은 부트스트랩으로(2026-11-04).

  source env.sh && .venv311/bin/python -W ignore scripts/bootstrap_exp1.py                       # lumber 기준(recursive·fixed·semantic과)
  source env.sh && .venv311/bin/python -W ignore scripts/bootstrap_exp1.py --base semantic_ward  # ward 기준(나머지 4종과, 2026-11-07)

방식(Koehn 2004 짝지은 부트스트랩 + Miller 2024처럼 문서 단위로 묶어 다시 뽑기): 같은 데이터셋·같은 목표 크기에서
  질문마다 (lumber 점수 − 비교 청커 점수)를 구하고, **문서**를 복원 추출해 그 문서의 질문을 모두 넣은 평균 차이를 1,000번(시드 0) 계산 →
  2.5%·97.5% 분위가 95% 구간. 구간이 0을 포함하지 않으면 차이가 있다고 본다(sig). 질문 = 전체 질문(실험 1 본 결과와 같음).
입력: results/retrieval/<데이터셋>/<설정>.all.scores.jsonl(scripts/run.py), configs/sizes.json, data/qa(질문의 문서)
출력: results/retrieval/summary_bootstrap.json(lumber 기준) / summary_bootstrap_ward.json(ward 기준), 표를 화면에 출력
"""
import argparse
import json

import numpy as np

from rag import metrics as M
from rag import tune as T
from rag.datasets import load

B, SEED = 1000, 0
DATASETS = ("allganize", "docx_corpus", "gutenqa", "vectara")
KEYS = ("doc_hit5", "doc_mrr10", "ev_f1_5", "ev_mrr10")
BASES = {"semantic_lumber": (("recursive", "fixed", "semantic"), "summary_bootstrap.json", "lumber"),
         "semantic_ward": (("recursive", "fixed", "semantic", "semantic_lumber"), "summary_bootstrap_ward.json", "ward")}


def scores(ds_name, name):
    return {x["qid"]: x for x in map(json.loads, (M.RESULTS / ds_name / f"{name}.all.scores.jsonl").read_text(encoding="utf-8").splitlines())}


def boot(diff, doc_of, qids, rng):
    """문서 단위 짝지은 부트스트랩 → (평균 차이, 하한, 상한)."""
    docs = sorted({doc_of[q] for q in qids})
    pos = {d: i for i, d in enumerate(docs)}
    s, n = np.zeros(len(docs)), np.zeros(len(docs))
    for q, x in zip(qids, diff):
        s[pos[doc_of[q]]] += x
        n[pos[doc_of[q]]] += 1
    w = rng.multinomial(len(docs), np.full(len(docs), 1 / len(docs)), size=B)     # 문서마다 뽑힌 횟수
    means = (w @ s) / (w @ n)
    return float(diff.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="semantic_lumber", choices=sorted(BASES))
    base = ap.parse_args().base
    OTHERS, out_name, BN = BASES[base]
    OUT = M.RESULTS / out_name
    sizes = {(r["dataset"], r["target"], r["chunker"]): r["name"] for r in T.load_sizes()}
    rows = []
    for d in DATASETS:
        ds = load(d)
        doc_of = {q.qid: q.doc_id for q in ds.qs}
        for t in T.TARGETS:
            lum = scores(d, sizes[(d, t, base)])
            for o in OTHERS:
                oth = scores(d, sizes[(d, t, o)])
                qids = sorted(lum)
                assert sorted(oth) == qids and len(qids) == len(ds.qs), (d, t, o)
                for k in KEYS:
                    rng = np.random.default_rng(SEED)          # 비교마다 같은 시드 → 같은 재추출 표본
                    diff = np.array([lum[q][k] - oth[q][k] for q in qids])
                    m, lo, hi = boot(diff, doc_of, qids, rng)
                    rows.append({"dataset": d, "target": t, "vs": o, "metric": k, "diff": round(m, 4), "lo": round(lo, 4), "hi": round(hi, 4),
                                 "base": base, "sig": f"{BN} 높음" if lo > 0 else (f"{BN} 낮음" if hi < 0 else "차이 없음"),
                                 "questions": len(qids), "docs": len({doc_of[q] for q in qids}), "B": B, "seed": SEED})
    OUT.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    for o in OTHERS:
        print(f"\n### {BN} − {o} (95% 구간, 문서 단위 부트스트랩 {B}번)")
        print("| 데이터셋 | 크기 | " + " | ".join(KEYS) + " |")
        print("|" + "---|" * (2 + len(KEYS)))
        for d in DATASETS:
            for t in T.TARGETS:
                cells = []
                for k in KEYS:
                    r = next(x for x in rows if (x["dataset"], x["target"], x["vs"], x["metric"]) == (d, t, o, k))
                    mark = {f"{BN} 높음": "▲", f"{BN} 낮음": "▼", "차이 없음": "·"}[r["sig"]]
                    cells.append(f"{mark} {r['diff']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]")
                print(f"| {d} | {t} | " + " | ".join(cells) + " |")
    from collections import Counter
    print(f"\n요약(▲ {BN}가 유의하게 높음 / ▼ 낮음 / · 차이 없음, 12판씩)")
    for o in OTHERS:
        for k in KEYS:
            c = Counter(r["sig"] for r in rows if r["vs"] == o and r["metric"] == k)
            print(f"  vs {o:15s} {k:9s} ▲{c[f'{BN} 높음']} ▼{c[f'{BN} 낮음']} ·{c['차이 없음']}")
    print(f"저장 {OUT}")


if __name__ == "__main__":
    main()
