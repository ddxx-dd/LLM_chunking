"""생성 품질 평가(2026-11-25) 2단계: 자동 지표(공식 eval.py·metrics.py와 같은 정의).
  - ROUGE-L F: rouge 패키지 Rouge().get_scores([pred],[gt],avg=True)["rouge-l"]["f"], 정규화 없음, 정답 여럿이면 최댓값(공식 HiCBench·GutenQA 지표)
  - 토큰 F1: SQuAD 정규화(소문자·문장부호 제거·관사 제거) 후 겹침 F1, 정답 여럿이면 최댓값(공식 qa_f1_score)
유의성: 현재 최종안(round) 대비 문서 단위 부트스트랩 95% 구간. 수치 ×100.
사용: python score.py <데이터> [청커,...]
"""
import json, re, string, sys
from collections import Counter
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments/hier_tree"), str(HERE)]
NAMES = {"round": "현재 최종안", "g1": "G1", "rcon": "rcon", "hc": "HiChunk+AM", "c200": "고정 200", "rec": "recursive", "none": "문맥 없음", "gold": "정답 근거"}


def norm(s):
    s = s.lower(); s = "".join(ch for ch in s if ch not in set(string.punctuation)); s = re.sub(r"\b(a|an|the)\b", " ", s); return " ".join(s.split())


def f1(p, g):
    p, g = norm(p).split(), norm(g).split(); c = sum((Counter(p) & Counter(g)).values())
    if c == 0: return 0.0
    P, R = c / len(p), c / len(g); return 2 * P * R / (P + R)


def rougel(p, g):
    from rouge import Rouge
    try: return Rouge().get_scores([p], [g], avg=True)["rouge-l"]["f"]
    except Exception: return 0.0                                   # 공식: 빈 답 등 예외는 0


def load(ds, name, n=None):
    import gen
    name = name if "--budget" not in sys.argv or sys.argv[sys.argv.index("--budget") + 1] == "4096" else name + "_b" + sys.argv[sys.argv.index("--budget") + 1]
    qas = gen.questions(ds); pre = "SMOKE_" if n else ""
    R = {json.loads(l)["k"]: json.loads(l) for l in open(HERE / "out" / f"{pre}pred_{ds}_{name}.jsonl")}
    ks = range(len(qas) if n is None else n); assert all(k in R for k in ks), f"{name} 답 빠짐"
    for k in ks: assert R[k]["input"] == qas[k]["input"]
    return qas, [R[k]["pred"] for k in ks]


def main():
    import vs_hc as VH
    ds = sys.argv[1]; names = sys.argv[2].split(",") if len(sys.argv) > 2 else ["round", "g1", "rcon", "hc", "c200", "rec"]
    n = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
    S = {}
    for nm in names:
        qas, P = load(ds, nm, n)
        S[nm] = {"rl": np.array([max(rougel(p, g) for g in q["answers"]) for p, q in zip(P, qas)]),
                 "f1": np.array([max(f1(p, g) for g in q["answers"]) for p, q in zip(P, qas)]),
                 "len": np.array([len(p.split()) for p in P])}
    docs = np.array([q["_id"] for q in qas][:len(S[names[0]]["rl"])]); rng = np.random.default_rng(0); b = names[0]
    print(f"[{ds}] 질문 {len(docs)}개, 기준 = {NAMES[b]}")
    print("| 청커 | ROUGE-L | 토큰 F1 | 답 길이(단어, 중앙) |\n|---|---|---|---|")
    for nm in names:
        c = []
        for m in ("rl", "f1"):
            x = S[nm][m]; d = x - S[b][m]
            if nm == b: c.append(f"{100 * x.mean():.1f}")
            else:
                lo, hi = VH.boot(d, docs, rng); c.append(f"{100 * x.mean():.1f}({100 * d.mean():+.1f}{'*' if lo > 0 or hi < 0 else ''})")
        print(f"| {NAMES[nm]} | {c[0]} | {c[1]} | {np.median(S[nm]['len']):.0f} |")
    json.dump({nm: {m: S[nm][m].tolist() for m in ("rl", "f1")} for nm in names}, open(HERE / "out" / f"auto_{ds}{'_b' + sys.argv[sys.argv.index('--budget') + 1] if '--budget' in sys.argv else ''}{'_SMOKE' if n else ''}.json", "w"))


if __name__ == "__main__":
    main()
