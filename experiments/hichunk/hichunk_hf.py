"""HiChunk(tencent/Youtu-HiChunk)를 vLLM 없이 venv311 transformers로 돌리는 시범(tests 아님, 2026-11-16).

원본 추론 엔진(HiChunk_orig.py)을 그대로 쓰고 서버 호출 두 곳만 바꾼다:
  call_llm      vLLM chat.completions(temperature 0, max_tokens 4096, enable_thinking False) → 같은 대화 형식 + 탐욕 생성
  count_length  vLLM /tokenize(prompt 글, 특수 토큰 포함) → 같은 토크나이저 encode 길이
모델: experiments/hichunk/model(make_local_model.py가 만든 추론 전용 사본, 수식은 원본 eval 모드와 같음).
설정: 모델 카드 그대로 window_size 16*1024, line_max_len 100, max_level 10, recurrent_type 2.

  source env.sh && OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src .venv311/bin/python -W ignore experiments/hichunk/hichunk_hf.py --docs 1
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1] / "src"))
import HiChunk_orig as HC  # noqa: E402

OUT = HERE / "out"


def load_model(mdir, device=0):
    """사본 모델 불러오기 + transformers 5 meta 초기화로 0이 된 RoPE 주파수(저장 안 되는 버퍼)를 원래 식으로 다시 채움."""
    import torch
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(mdir, trust_remote_code=True, dtype=torch.bfloat16, device_map={"": device},
                                             attn_implementation="sdpa").eval()
    r, c = m.model.rotary_emb, m.config
    d = int(getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads)
    inv = 1.0 / (c.rope_theta ** (torch.arange(0, d, 2, dtype=torch.int64).float() / d))
    r.inv_freq = inv.to(r.inv_freq.device); r.original_inv_freq = r.inv_freq
    assert torch.allclose(r.inv_freq.cpu(), inv) and r.inv_freq[0].item() == 1.0
    assert m.lm_head.weight.data_ptr() == m.model.embed_tokens.weight.data_ptr(), "출력층이 임베딩과 묶이지 않음"
    return m


class HFEngine(HC.HiChunkInferenceEngine):
    def __init__(self, model, tok, window_size=16 * 1024, line_max_len=100, max_level=10, max_new=4096):
        self.window_size, self.line_max_len, self.max_level, self.prompt = window_size, line_max_len, max_level, HC.PROMPT
        self.model, self.tok, self.max_new = model, tok, max_new
        self.stats = []

    def count_length(self, text):
        return len(self.tok.encode(text))

    def call_llm(self, input_text):
        import torch
        ids = self.tok.apply_chat_template([{"role": "user", "content": input_text}], add_generation_prompt=True,
                                           enable_thinking=False, return_tensors="pt", return_dict=True)
        ids = {k: v.to(self.model.device) for k, v in ids.items()}
        t0 = time.time()
        with torch.inference_mode():
            out = self.model.generate(**ids, max_new_tokens=self.max_new, do_sample=False, temperature=None, top_p=None, top_k=None,
                                      use_cache=True)   # 설정 use_cache false(학습용) → 생성은 캐시 사용
        gen = out[0, ids["input_ids"].shape[1]:]
        self.stats.append({"in_tok": int(ids["input_ids"].shape[1]), "out_tok": int(gen.shape[0]), "sec": time.time() - t0,
                           "peak_gb": torch.cuda.max_memory_allocated() / 2 ** 30})
        return self.tok.decode(gen, skip_special_tokens=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="hicbench")
    ap.add_argument("--docs", type=int, default=1)
    a = ap.parse_args()
    import torch
    from transformers import AutoTokenizer
    from bench import data as D
    torch.cuda.set_per_process_memory_fraction(22.0 / 23.57, 0)
    mdir = HERE / "model"
    tok = AutoTokenizer.from_pretrained(mdir, trust_remote_code=True)
    model = load_model(mdir)
    print(f"불러옴: 무게 {torch.cuda.memory_allocated() / 2 ** 30:.1f}GB, 학습 모드 {model.training}", flush=True)
    eng = HFEngine(model, tok)
    docs, _ = D.load(a.dataset)
    OUT.mkdir(parents=True, exist_ok=True)
    res = {}
    for d in sorted(docs, key=lambda d: len(docs[d]))[: a.docs]:          # 짧은 문서부터
        t0 = time.time()
        eng.stats = []
        _, chunks = eng.inference(docs[d], recurrent_type=2)
        res[d] = {"chunks": chunks, "sec": time.time() - t0, "calls": eng.stats}
        lv = {}
        for _, l in chunks:
            lv[l] = lv.get(l, 0) + 1
        print(f"{d}: 글자 {len(docs[d]):,}, 조각 {len(chunks)}(수준별 {dict(sorted(lv.items()))}), {time.time() - t0:.0f}s, 호출 {eng.stats}", flush=True)
        print("  앞 조각:", [(l, c[:60]) for c, l in chunks[:6]], flush=True)
    (OUT / f"pilot_{a.dataset}.json").write_text(json.dumps(res, ensure_ascii=False))
    print("ALLDONE", flush=True)


if __name__ == "__main__":
    main()
