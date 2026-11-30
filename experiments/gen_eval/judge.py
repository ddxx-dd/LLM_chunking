"""생성 품질 평가(2026-11-25) 3단계: HiCBench Fact-Cov(HiChunk 공식 cov_mertic.py의 FACT_COVERAGE_PROMPT 그대로).
공식과 다른 점(명시): 판정 모델 DeepSeek-R1-0528 → Qwen2.5-32B-Instruct(4비트, 우리 장비 한계), 무작위 5회 → 탐욕 1회(재현성).
점수: 질문별 = 맞은 사실 수 / 사실 수, 전체 = Σ맞은 사실 / Σ사실(공식 의도: fact_pt_num*100/fact_ref_num).
JSON 해석 실패 시 최대 3번 다시(공식은 무한 재시도) → 그래도 실패하면 실패로 기록해 보고(0점 처리 안 함).
사용: python judge.py <청커,...> [--limit N]
"""
import json, re, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path[:0] = [str(ROOT / "src"), str(HERE)]
PROMPT = '''
### Task
For each factual statement from the reference, determine if it's covered in the response.
Respond ONLY with a JSON object containing a "classifications" list. Each item should have:
- "statement": the exact fact from reference
- "attributed": 1 if covered, 0 if not

### Example
Response: "Seasons are caused by Earth's tilted axis"
Reference Facts: [
  "Seasonal changes result from Earth's axial tilt",
  "The axial tilt causes different hemispheres to receive varying sunlight"
]

Output:
{{
  "classifications": [
    {{"statement": "Seasonal changes result from Earth's axial tilt", "attributed": 1}},
    {{"statement": "The axial tilt causes different hemispheres to receive varying sunlight", "attributed": 0}}
  ]
}}

### Actual Input
Question: "{question}"
Response: "{response}"
Reference Facts: {facts}

### Your Response:
'''


def parse(txt, facts):
    m = re.search(r"\{.+\}", txt, re.S)
    if not m: return None
    try: cl = json.loads(m.group(0))["classifications"]
    except Exception: return None
    a = [int(c["attributed"]) for c in cl if isinstance(c, dict) and c.get("attributed") in (0, 1, "0", "1")]
    return a if len(a) == len(facts) else None                     # 사실 수가 안 맞으면 실패(공식 _validate_classifications는 잘못된 항목만 버림 → 더 엄격하게)


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    import gen
    SUF = "" if "--budget" not in sys.argv or sys.argv[sys.argv.index("--budget") + 1] == "4096" else "_b" + sys.argv[sys.argv.index("--budget") + 1]
    names = sys.argv[1].split(","); limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
    mid = "Qwen/Qwen2.5-32B-Instruct"; tok = AutoTokenizer.from_pretrained(mid); tok.padding_side = "left"
    q4 = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    torch.cuda.set_per_process_memory_fraction(21.0 / (torch.cuda.get_device_properties(0).total_memory / 2**30))   # 사용자 제한: 카드당 22GB 미만
    model = AutoModelForCausalLM.from_pretrained(mid, quantization_config=q4, device_map="cuda:0", attn_implementation="sdpa").eval()
    qas = gen.questions("hicbench"); n = len(qas) if limit is None else limit; pre = "SMOKE_" if limit else ""
    for name in names:
        P = {json.loads(l)["k"]: json.loads(l)["pred"] for l in open(HERE / "out" / f"{pre}pred_hicbench_{name}{SUF}.jsonl")}
        path = HERE / "out" / f"{pre}fc_hicbench_{name}{SUF}.jsonl"; done = {json.loads(l)["k"] for l in open(path)} if path.exists() else set()
        todo = [k for k in range(n) if k not in done]
        if __import__("os").environ.get("JUDGE_SUBSET"):           # 11-26 표본 400문항(문서별 고르게, fc_subset.json)
            sub = set(json.loads(open(__import__("os").environ["JUDGE_SUBSET"]).read())); todo = [k for k in todo if k in sub]
        mk = lambda k: tok.apply_chat_template([{"role": "user", "content": PROMPT.format(question=qas[k]["input"], response=P[k], facts=json.dumps(qas[k]["facts"], ensure_ascii=False, indent=2))}], tokenize=False, add_generation_prompt=True)  # noqa: E731
        todo.sort(key=lambda k: -len(mk(k))); bs = int(__import__("os").environ.get("JUDGE_BS", "2")); t0 = time.time(); fo = open(path, "a")
        for i in range(0, len(todo), bs):
            ks = todo[i:i + bs]; res = {k: None for k in ks}; tries = {k: 0 for k in ks}
            while True:
                rem = [k for k in ks if res[k] is None and tries[k] < 3]
                if not rem: break
                enc = tok([mk(k) for k in rem], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda:0")
                with torch.no_grad():
                    g = model.generate(**enc, max_new_tokens=60 * max(len(qas[k]["facts"]) for k in rem) + 64, do_sample=False, temperature=None, top_p=None, top_k=None)
                for k, row in zip(rem, g[:, enc["input_ids"].shape[1]:]):
                    tries[k] += 1; res[k] = parse(tok.decode(row, skip_special_tokens=True), qas[k]["facts"])
                    if res[k] is None: last = tok.decode(row, skip_special_tokens=True)
                if any(res[k] is None for k in rem): print("  해석 실패 예:", last[:300].replace("\n", " "), flush=True)
            for k in ks:
                fo.write(json.dumps({"k": k, "n_facts": len(qas[k]["facts"]), "attributed": res[k]}) + "\n")
            fo.flush()
            if i == 0 or (i // bs) % 10 == 0: print(f"[{time.strftime('%H:%M:%S')}] {name} {i + len(ks)}/{len(todo)} {time.time() - t0:.0f}s, 최대 메모리 {torch.cuda.max_memory_allocated() / 2**30:.1f}GB", flush=True)
        fo.close(); print(f"[{time.strftime('%H:%M:%S')}] {name} 끝 {len(todo)}개 {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
