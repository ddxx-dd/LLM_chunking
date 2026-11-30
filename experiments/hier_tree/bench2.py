"""공통 시험대(2026-11-23): HiCBench(HiChunk와 같은 '#' 제거 입력) + GutenQA 25권.
비교: 고정 200(C200, HiChunk 논문 FC200) / recursive(256 bge 토큰) / semantic(LangChain 기본 백분위 95) — 평면 검색(문서 안 bge-m3 소문자 상위 128을 예산까지, 공식 tree_chunk_retrieval과 같은 채우기)
      HiChunk + AM(결과 파일) / 우리 후보(improve.py gates 결과).
채점: 공정 ERec. 판정: 데이터셋 × 예산마다 '가장 강한 비교 대상보다 유의하게 낮은 칸이 없음'(문서 단위 부트스트랩).
사용: python bench2.py base   (기준선 계산, out/bench2/<데이터>_<청커>.json)
      python bench2.py judge 트리:규칙 [...]
"""
import json, os, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
for p in ("src", "experiments/candidates", "experiments/hier_tree"): sys.path.insert(0, str(ROOT / p))
OUT = HERE / "out/bench2"; BUD = [4096, 2048, 1024]
DS = {"hicbench": "hicbenchS", "gutenqa25": "gutenqa25"}          # 채점 이름 → 우리 결과 파일 이름
BASE = {"고정 200": ("C200", None), "recursive": ("recursive", 256), "semantic": ("semantic", 95.0)}

def load(ds):
    import grid as GR
    from common.models import make_token_counter
    from rag import chunks as C
    from common.models import load_embedder, make_encode
    memo = C.memo_encode(make_encode(load_embedder())); count = make_token_counter()
    texts_all, U, _, use, qas_all = GR.load_data(DS[ds], count, memo)
    qas = [q for q in qas_all if q["_id"] in set(use)]
    return {d: texts_all[d] for d in use}, qas, memo, count

def base():
    from transformers import AutoTokenizer
    from bench import chunkers as CH, retrieval as BR
    llama = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct"); OUT.mkdir(parents=True, exist_ok=True)
    for ds in DS:
        docs, qas, memo, count = load(ds); Q = np.asarray(memo([q["input"].lower() for q in qas]), np.float32)
        for nm, (cn, prm) in BASE.items():
            path = OUT / f"{ds}_{cn}.json"
            dump = os.environ.get("BENCH2_DUMPCTX")                   # 11-25 생성 평가: 문맥 저장(본 결과 파일은 건드리지 않음)
            if dump:
                if cn == "semantic": continue
                path = OUT / "ctx" / f"ctx_{ds}_{cn}.json"; path.parent.mkdir(exist_ok=True); CTX = {str(B): [] for B in BUD}
            if path.exists(): print("있음", path.name); continue
            chunks = CH.chunk_docs(cn, prm, docs, {}, count, memo)
            flat = [(d, c["text"]) for d in sorted(chunks) for c in chunks[d]]
            V = np.asarray(memo([t.lower() for _, t in flat]), np.float32); pos = {}
            for k, (d, _) in enumerate(flat): pos.setdefault(d, []).append(k)
            ntok = [len(x) for x in llama([t for _, t in flat], add_special_tokens=False)["input_ids"]]
            res = {str(B): [] for B in BUD}
            for qi, q in enumerate(qas):
                ks = pos[q["_id"]]; order = [ks[int(j)] for j in np.argsort(-(V[ks] @ Q[qi]), kind="stable")[:128]]
                for B in BUD:
                    parts, tot = [], 0
                    for k in order:                                  # 공식 tree_chunk_retrieval: 합친 길이가 예산 미만인 동안 추가 후 예산으로 자름
                        if tot >= B: break
                        parts.append(flat[k][1]); tot += ntok[k] + 2
                    ctx = llama.decode(llama.encode("\n\n".join(parts), add_special_tokens=False)[:B])
                    res[str(B)].append(float(BR.erec(ds, [q], [ctx.replace(". ", ".")])[0]))
                    if dump: CTX[str(B)].append(ctx)
            if dump: res["ctx"] = CTX
            res["_q_doc"] = [q["_id"] for q in qas]; res["_mean_tok"] = float(np.mean(ntok)); res["_n"] = len(flat)
            path.write_text(json.dumps(res)); print(ds, nm, "조각", len(flat), "평균 토큰", round(np.mean(ntok)), " ".join(f"{100*np.mean(res[str(B)]):.1f}" for B in BUD))

def judge(specs):
    import vs_hc as VH
    rng = np.random.default_rng(0)
    for spec in specs:
        t, g = spec.split(":"); print(f"\n### 후보 {spec}")
        for ds in DS:
            r = json.loads((HERE / f"out/improve/gates_{DS[ds]}_{t}.json").read_text()); qd = r["_q_doc"]; docs = np.array(qd)
            others = {"HiChunk + AM": VH.hc_erec(DS[ds], qd)}
            for nm, (cn, _) in BASE.items():
                b = json.loads((OUT / f"{ds}_{cn}.json").read_text()); assert b["_q_doc"] == qd; others[nm] = b
            row = []
            for B in BUD:
                x = np.array([v["erec"] if isinstance(v, dict) else v for v in r[g][str(B)]]); cells = []
                for nm, o in others.items():
                    y = np.array(o[str(B)]); lo, hi = VH.boot(x - y, docs, rng)
                    cells.append(("낮음" if hi < 0 else ("높음" if lo > 0 else "같음"), nm, 100 * y.mean()))
                worst = [c for c in cells if c[0] == "낮음"]
                row.append(f"{B}: 우리 {100*x.mean():.1f} | " + ", ".join(f"{nm} {v:.1f}({s})" for s, nm, v in cells) + (" ⇒ 실패" if worst else " ⇒ 통과"))
            print(f"[{ds}]"); [print("   " + x) for x in row]

if __name__ == "__main__":
    base() if sys.argv[1] == "base" else judge(sys.argv[2:])
