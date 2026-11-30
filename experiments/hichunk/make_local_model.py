"""HiChunk 공개 모델(tencent/Youtu-HiChunk)을 venv311(transformers 5)에서 추론만 하도록 코드 사본을 만든다(2026-11-16).

원본(HF 캐시)은 건드리지 않는다. 사본 폴더 = experiments/hichunk/model(git 제외 out 아님 → .gitignore 처리), 무게 파일은 캐시를 심볼릭 링크.
고치는 것(추론 수식은 원본 eval 모드와 같음):
  1) liger_kernel import 제거. 생성자가 기본 학습 모드에서 고르던 LigerRMSNorm·LigerSwiGLUMLP를 같은 수식·같은 무게 이름의
     UTUV1RMSNorm·UTUV1MLP로 바꿈(원본 eval 경로와 동일한 클래스). 학습 전용 liger 함수(RoPE 학습 경로·손실)는 호출 시 오류.
  2) transformers 5에서 사라진 transformers.utils.LossKwargs → 같은 이름의 빈 TypedDict(학습 손실 인자 타입 표시용).
  8) SDPA에도 값 차원 0 채움·잘라냄(원 코드 flash 처리와 같음, 수식 동일) → 16k 창 메모리.
  7) 압축 어텐션 키·값은 이미 머리마다 펼쳐져 있어 묶음 수 1(같은 계산).
  6) 묶인 무게 선언을 transformers 5 사전 형식으로(출력층 = 입력 임베딩, 원래 뜻 그대로).
  5) transformers 5 설정에 없는 pruned_heads는 없으면 건너뜀(가지치기 미사용).
  3)·4) transformers 5의 RoPE 설정 변화: rope_scaling 없음 → 기본값 사전, ROPE_INIT_FUNCTIONS["default"] 삭제 → 원래 의미·계산식 그대로.
"""
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SNAP = next((ROOT / ".home/.cache/huggingface/hub/models--tencent--Youtu-HiChunk/snapshots").iterdir())
OUT = Path(__file__).resolve().parent / "model"

LIGER_IMPORTS = """from liger_kernel.transformers.fused_linear_cross_entropy import LigerFusedLinearCrossEntropyLoss
from liger_kernel.transformers.rms_norm import LigerRMSNorm
from liger_kernel.transformers.rope import liger_rotary_pos_emb
from liger_kernel.transformers.swiglu import LigerSwiGLUMLP
from liger_kernel.ops.rope import LigerRopeFunction
"""
SHIM = """# [venv311 사본] liger_kernel 없이 추론: 학습 전용 함수는 호출되면 오류
def _train_only(*a, **k):
    raise RuntimeError("학습 전용 liger 연산: 이 사본은 추론만 지원")
LigerFusedLinearCrossEntropyLoss = _train_only
liger_rotary_pos_emb = _train_only
LigerSwiGLUMLP = _train_only  # MoE 층 전용(이 모델은 MoE 층 없음)
class LigerRopeFunction:
    apply = staticmethod(_train_only)
"""


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for f in SNAP.iterdir():
        if f.suffix == ".safetensors":
            t = OUT / f.name
            if t.exists() or t.is_symlink():
                t.unlink()
            t.symlink_to(f.resolve())
        elif f.name in ("config.json", "configuration_utu_v1.py", "generation_config.json", "tokenizer.json",
                        "tokenizer_config.json", "special_tokens_map.json", "model.safetensors.index.json", "LICENSE.txt"):
            shutil.copyfile(f, OUT / f.name)
    s = (SNAP / "modeling_utu_v1.py").read_text()
    n0 = s.count("LigerRMSNorm(") + s.count("LigerSwiGLUMLP(")
    assert s.count(LIGER_IMPORTS) == 1
    s = s.replace(LIGER_IMPORTS, SHIM)
    assert s.count("    LossKwargs,\n") == 1
    s = s.replace("    LossKwargs,\n", "")
    s = s.replace("from .configuration_utu_v1 import UTUV1Config\n",
                  "from .configuration_utu_v1 import UTUV1Config\nfrom typing import TypedDict\n\n"
                  "class LossKwargs(TypedDict, total=False):  # [venv311 사본] transformers 5에서 사라진 타입\n    num_items_in_batch: Optional[int]\n", 1)
    s = s.replace("LigerRMSNorm(", "UTUV1RMSNorm(").replace("LigerSwiGLUMLP(config)", "UTUV1MLP(config)")
    s = s.replace("isinstance(module, LigerRMSNorm)", "False")
    assert "LigerRMSNorm" not in s and "LigerSwiGLUMLP(config)" not in s, "남은 liger 클래스"
    # 3) transformers 5는 rope_scaling 없음(null)을 {"rope_type": "default", ...}로 바꿈 → 원래 의미(확장 없음)대로
    old = '        if self.config.rope_scaling is not None:\n            mscale_all_dim'
    assert s.count(old) == 1
    s = s.replace(old, '        if self.config.rope_scaling is not None and self.config.rope_scaling.get("rope_type", "default") != "default":\n            mscale_all_dim')
    # 4) transformers 5에서 ROPE_INIT_FUNCTIONS["default"]가 사라짐 → transformers 4의 기본 계산(1/θ^(2i/d), d = head_dim, 배율 1)
    old = '        self.rope_init_fn = ROPE_INIT_FUNCTIONS[self.rope_type]\n\n        inv_freq, self.attention_scaling = self.rope_init_fn(self.config, device)'
    assert s.count(old) == 1
    s = s.replace(old, '        if self.rope_type == "default":\n'
                  '            _d = int(getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads)\n'
                  '            _base = config.rope_scaling.get("rope_theta", None) if isinstance(config.rope_scaling, dict) else None\n'
                  '            _base = _base or config.rope_theta\n'
                  '            inv_freq = 1.0 / (_base ** (torch.arange(0, _d, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / _d))\n'
                  '            self.attention_scaling = 1.0\n'
                  '        else:\n'
                  '            self.rope_init_fn = ROPE_INIT_FUNCTIONS[self.rope_type]\n'
                  '            inv_freq, self.attention_scaling = self.rope_init_fn(self.config, device)')
    # 5) transformers 5 설정에는 pruned_heads가 없음(머리 가지치기 미사용) → 없으면 건너뜀
    old = "        if self.config.pruned_heads:"
    assert s.count(old) == 1
    s = s.replace(old, "        if getattr(self.config, \"pruned_heads\", None):")
    # 6) transformers 5는 묶인 무게를 {출력층: 원본} 사전으로 받음(설정 tie_word_embeddings true → 출력층 = 입력 임베딩)
    old = '    _tied_weights_keys = ["lm_head.weight"]'
    assert s.count(old) == 1
    s = s.replace(old, '    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}')
    # 7) 압축 어텐션은 키·값을 이미 질문 머리 수(32)로 펼침 → 묶음 수 1(원래 transformers 4.53 + torch 2.7의 SDPA enable_gqa 경로와 같은 계산)
    old = "        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads"
    assert s.count(old) == 1
    s = s.replace(old, "        self.num_key_value_groups = 1  # [venv311 사본] 키·값이 이미 머리마다 펼쳐져 있음")
    # 8) 값 차원(128) ≠ 질문·키 차원(192)이라 SDPA가 어텐션 행렬 전체를 만드는 경로로 떨어짐(16k 창에서 메모리 부족)
    #    → 원 코드의 flash_attention_2 처리와 같게 값을 0으로 192까지 늘렸다가 출력에서 잘라냄(수식 동일, 메모리 효율 커널 사용)
    old = 'self.config._attn_implementation == "flash_attention_2" and self.qk_head_dim != self.v_head_dim'
    assert s.count(old) == 2
    s = s.replace(old, 'self.config._attn_implementation in ("flash_attention_2", "sdpa") and self.qk_head_dim != self.v_head_dim')
    (OUT / "modeling_utu_v1.py").write_text(s)
    cfg = json.loads((OUT / "config.json").read_text())
    assert cfg["first_k_dense_replace"] == cfg["num_hidden_layers"], "MoE 층이 있으면 LigerSwiGLUMLP(moe) 대체가 필요"
    print(f"사본 {OUT}: liger 클래스 {n0}곳 대체, 무게 링크 {len(list(OUT.glob('*.safetensors')))}개")


if __name__ == "__main__":
    main()
