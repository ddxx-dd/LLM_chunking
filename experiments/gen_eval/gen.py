"""생성 품질 평가(2026-11-25) 1단계: 청커별 문맥(예산 4,096) → Llama-3.1-8B-Instruct 답 생성.
HiChunk 공식 저장소(pred.py, config/dataset2prompt.json, dataset2maxlen.json)를 따름:
  - 지시문: HiCBench 공식 지시문(GutenQA는 공식 지시문이 없어 같은 지시문 사용)
  - 채팅 형식(apply_chat_template), 탐욕 생성, 답 길이 상한 HiCBench 512 / GutenQA 128
  - 문맥: 검색 순위 순서로 칸을 '\n\n'으로 이어 붙이고 Llama 토큰 예산에서 자른 것(각 청커 문맥 파일에 이미 그렇게 저장됨)
사용: python gen.py <데이터:hicbench|gutenqa25> <청커,...> [--limit N]
      청커: round(현재 최종안) g1 rcon hc(HiChunk+AM) c200(고정 200) rec(recursive) none(문맥 없음) gold(정답 근거만)
출력: out/pred_<데이터>_<청커>.jsonl (질문 순서 = 공통 질문 목록, 이어 하기 가능)
"""
import json, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path.insert(0, str(ROOT / "src"))
OUT = HERE / "out"; B = sys.argv[sys.argv.index("--budget") + 1] if "--budget" in sys.argv else "4096"; SUF = "" if B == "4096" else f"_b{B}"
PROMPT = ("Read the following text and answer briefly.\n\n{context}\n\nNow, answer the following question based on the above text, "
          "only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:")
MAXLEN = {"hicbench": 512, "gutenqa25": 128}
IMP = ROOT / "experiments/hier_tree/out/improve/ctx"; B2 = ROOT / "experiments/hier_tree/out/bench2/ctx"; HC = ROOT / "experiments/hichunk/out"


def questions(ds):
    """공통 질문 목록: 우리 문맥 파일의 질문 순서(문서 필터 후) = 기준선 문맥 파일 순서임을 확인."""
    sys.path.insert(0, str(ROOT / "experiments/hier_tree"))
    from bench import data as D
    import grid as GR
    if ds == "gutenqa25": GR.register("gutenqa25")
    _, qas_all = D.load(ds)
    ref = json.loads((IMP / f"ctx_{ds}P_round200e8.json").read_text())["_q_doc"]
    docs = set(ref); qas = [q for q in qas_all if q["_id"] in docs]
    assert [q["_id"] for q in qas] == ref, "질문 순서 불일치"
    return qas


def contexts(ds, name, qas):
    if name in ("round", "g1", "rcon"):
        t = {"round": "round200e8", "g1": "g1200e8", "rcon": "rcon200e8"}[name]
        d = json.loads((IMP / f"ctx_{ds}P_{t}.json").read_text()); assert d["_q_doc"] == [q["_id"] for q in qas]
        return [x["ctx"] for x in d["p333_bfnr"][B]]
    if name in ("c200", "rec"):
        d = json.loads((B2 / f"ctx_{ds}_{'C200' if name == 'c200' else 'recursive'}.json").read_text()); assert d["_q_doc"] == [q["_id"] for q in qas]
        return d["ctx"][B]
    if name == "hc":
        rows = [json.loads(l) for l in open(HC / f"ctx_HC200AM_{ds}_{B}.jsonl")]
        _, qas_all = __import__("bench.data", fromlist=["load"]).load(ds)
        pos = {(q["_id"], q["input"]): k for k, q in enumerate(qas_all)}
        out = []
        for q in qas:
            r = rows[pos[(q["_id"], q["input"])]]; assert r["_id"] == q["_id"]; out.append(r["context"])
        return out
    if name == "none": return ["" for _ in qas]
    if name == "gold": return ["\n\n".join(e for e in q["evidences"] if e.strip()) for q in qas]
    raise ValueError(name)


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    ds, names = sys.argv[1], sys.argv[2].split(",")
    limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
    mid = "meta-llama/Llama-3.1-8B-Instruct"; tok = AutoTokenizer.from_pretrained(mid); tok.padding_side = "left"; tok.pad_token = tok.eos_token
    torch.cuda.set_per_process_memory_fraction(21.0 / (torch.cuda.get_device_properties(0).total_memory / 2**30))   # 사용자 제한: 카드당 22GB 미만
    model = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16, device_map="cuda:0", attn_implementation="sdpa").eval()
    qas = questions(ds); OUT.mkdir(exist_ok=True)
    for name in names:
        ctx = contexts(ds, name, qas); n = len(qas) if limit is None else limit
        path = OUT / (f"pred_{ds}_{name}{SUF}.jsonl" if limit is None else f"SMOKE_pred_{ds}_{name}{SUF}.jsonl")
        done = {json.loads(l)["k"] for l in open(path)} if path.exists() else set()
        prompts = [tok.apply_chat_template([{"role": "user", "content": PROMPT.format(context=ctx[k], input=qas[k]["input"])}], tokenize=False, add_generation_prompt=True) for k in range(n)]
        lens = [len(tok(p, add_special_tokens=False)["input_ids"]) for p in prompts]
        todo = sorted([k for k in range(n) if k not in done], key=lambda k: -lens[k]); bs = 4 if B == "4096" else 8
        t0 = time.time(); fo = open(path, "a")
        for i in range(0, len(todo), bs):
            ks = todo[i:i + bs]
            enc = tok([prompts[k] for k in ks], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda:0")
            with torch.no_grad():
                g = model.generate(**enc, max_new_tokens=MAXLEN[ds], do_sample=False, temperature=None, top_p=None, pad_token_id=tok.eos_token_id)
            for k, row in zip(ks, g[:, enc["input_ids"].shape[1]:]):
                a = tok.decode(row, skip_special_tokens=True).strip().replace("Answer: ", "")
                fo.write(json.dumps({"k": k, "_id": qas[k]["_id"], "input": qas[k]["input"], "pred": a, "prompt_tok": lens[k]}, ensure_ascii=False) + "\n")
            fo.flush()
            if i == 0 or (i // bs) % 20 == 0: print(f"[{time.strftime('%H:%M:%S')}] {ds}/{name} {i + len(ks)}/{len(todo)} {time.time() - t0:.0f}s, 최대 메모리 {torch.cuda.max_memory_allocated() / 2**30:.1f}GB", flush=True)
        fo.close(); print(f"[{time.strftime('%H:%M:%S')}] {ds}/{name} 끝 {len(todo)}개 {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
