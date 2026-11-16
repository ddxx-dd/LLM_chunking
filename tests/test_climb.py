"""src/rag/climb.py: 질문 시점 선택(조건 ①②③, 넘침 칸)과 문맥 만들기. 손으로 만든 숲, 글자 단위 가짜 토크나이저."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from chunking.hierarchy import Forest  # noqa: E402
from rag import climb  # noqa: E402


class CharTok:
    """글자 하나 = 토큰 하나, encode 기본값은 시작 토큰(-1)을 붙임(실제 Llama 토크나이저와 같은 모양)."""
    def encode(self, text, add_special_tokens=True):
        return ([-1] if add_special_tokens else []) + [ord(c) for c in text]

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i) for i in ids if i >= 0)

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        if isinstance(text, list):
            return {"input_ids": [self.encode(t, add_special_tokens) for t in text]}
        out = {"input_ids": self.encode(text, add_special_tokens)}
        if return_offsets_mapping:
            out["offset_mapping"] = [(i, i + 1) for i in range(len(text))]
        return out


def forest(cos, toks, tree):
    """잎 4개(문서 'd', 글 'AAAA BBBB CCCC DDDD' 각 4글자+공백). tree: [(kind, lo, hi, 자식들)] 위 칸.
    cos: 칸마다 질문과의 코사인(벡터 = [c, sqrt(1-c²)], 질문 = [1, 0])."""
    n = 4
    nodes = [{"lo": i, "hi": i, "parent": None, "tok": toks[i], "kind": "leaf", "doc": "d"} for i in range(n)]
    for kind, lo, hi, kids in tree:
        v = len(nodes)
        nodes.append({"lo": lo, "hi": hi, "parent": None, "tok": sum(nodes[k]["tok"] for k in kids), "kind": kind, "doc": "d"})
        for k in kids:
            nodes[k]["parent"] = v
    E = np.array([[c, np.sqrt(max(0.0, 1 - c * c))] for c in cos], dtype=np.float32)
    starts, ends = [0, 5, 10, 15], [4, 9, 14, 19]
    return Forest(nodes, n, E, np.ones(len(nodes), bool), ["d"] * n, starts, ends), {"d": "AAAA BBBB CCCC DDDD"}


Q = np.array([1.0, 0.0], dtype=np.float32)
TREE = [("chunk", 0, 1, [0, 1]), ("chunk", 2, 3, [2, 3]), ("section", 0, 3, [4, 5])]   # 칸 4 = 잎 0,1 / 5 = 잎 2,3 / 6 = 전체


class TestSelect(unittest.TestCase):
    def test_static(self):
        f, _ = forest([0.9, 0.8, 0.7, 0.6, 0.5, 0.5, 0.5], [3, 3, 3, 3], TREE)
        self.assertEqual(climb.select(f, [2, 0, 1, 3], Q, None, None, 7), ([2, 0, 1], None))   # 3+3 < 7 → 하나 더, 9 ≥ 7에서 끝
        self.assertEqual(climb.select(f, [2, 0, 1, 3], Q, None, None, 6), ([2, 0], None))      # 쓴 양이 예산과 같으면 바로 끝

    def test_condition1_and_budget(self):
        f, _ = forest([0.9, 0.5, 0.7, 0.6, 0.89, 0.3, 0.2], [3, 3, 3, 3], TREE)
        self.assertEqual(climb.select(f, [0, 2, 3], Q, 0.02, None, 100, overflow=False)[0], [4, 2, 3])   # 칸 4(0.89 ≥ 0.88) 위 6은 ①에서 막힘
        self.assertEqual(climb.select(f, [0, 2, 3], Q, 0.0, None, 100, overflow=False)[0], [0, 2, 3])     # δ 0이면 못 올라감
        # 뒤에 나온 잎 1(0.5)은 칸 4(0.89 ≥ 0.5)로 올라가 이미 담은 잎 0을 그 자리에서 대신함
        self.assertEqual(climb.select(f, [0, 2, 3, 1], Q, 0.0, None, 100, overflow=False)[0], [4, 2, 3])

    def test_condition2_opportunity_cost(self):
        f, _ = forest([0.9, 0.5, 0.88, 0.6, 0.89, 0.3, 0.2], [3, 3, 3, 3], TREE)
        # 칸 4(0.89) 밖 다음 후보 잎 2(0.88): ε 0.02면 0.89 < 0.90 → 안 올라감, ε 끔(HIRO식)이면 올라감
        self.assertEqual(climb.select(f, [0, 2, 3], Q, 0.02, 0.02, 100, overflow=False)[0][0], 0)
        self.assertEqual(climb.select(f, [0, 2, 3], Q, 0.02, None, 100, overflow=False)[0][0], 4)

    def test_overflow(self):
        f, _ = forest([0.5, 0.9, 0.3, 0.2, 0.9, 0.1, 0.1], [3, 3, 3, 3], TREE)
        # 잎 0 담은 뒤(3) 잎 1 → 부모 칸 4(6)는 잎 0을 감쌈: 감싼 칸 교체는 예산 안(3+6−3=6 ≤ 8)이라 정상 교체
        self.assertEqual(climb.select(f, [0, 1, 2, 3], Q, 0.05, None, 8), ([4, 2], None))
        # 처음부터 잎 1 → 칸 4(6)가 예산 4를 넘음: 넘침 칸으로 담고 끝 / overflow 끄면 잎 1만 담고 계속
        self.assertEqual(climb.select(f, [1, 0, 2, 3], Q, 0.05, None, 4), ([], (4, 1)))
        self.assertEqual(climb.select(f, [1, 0, 2, 3], Q, 0.05, None, 4, overflow=False), ([1, 0], None))

    def test_overflow_not_over_existing_items(self):
        f, _ = forest([0.99, 0.9, 0.3, 0.2, 0.9, 0.1, 0.1], [3, 3, 3, 3], TREE)
        # 잎 0은 ①에서 머묾(0.9 < 0.94). 잎 1 → 칸 4: 3+6−3 = 6 > 5인데 이미 담은 잎 0을 감쌈 → 넘침 칸으로 쓰지 않고 잎 1에 머묾
        items, over = climb.select(f, [0, 1, 2, 3], Q, 0.05, None, 5)
        self.assertIsNone(over)
        self.assertEqual(items[:2], [0, 1])


class TestRender(unittest.TestCase):
    def test_budget_and_window_keeps_leaf(self):
        f, texts = forest([0.5, 0.9, 0.3, 0.2, 0.9, 0.1, 0.95], [3, 3, 3, 3], TREE)
        tok = CharTok()
        ctx = climb.render(f, texts, [], (6, 2), tok, 8)                    # 넘침 칸 6(전체 19글자), 잎 2(10~14) 중심 8글자 창
        self.assertLessEqual(len(tok.encode(ctx)), 8)
        self.assertIn("CCC", ctx)
        ctx2 = climb.render(f, texts, [0], (5, 3), tok, 12, leaf_texts=["L0", "L1", "L2", "L3"])
        self.assertTrue(ctx2.startswith("L0\n\n"))                       # 잎은 잎 글, 넘침 칸은 뒤에
        self.assertLessEqual(len(tok.encode(ctx2)), 12)

    def test_rank_in_doc(self):
        f, _ = forest([0.1, 0.9, 0.5, 0.9, 0.0, 0.0, 0.0], [1, 1, 1, 1], TREE)
        self.assertEqual(climb.rank_in_doc(f, "d", Q), [1, 3, 2, 0])         # 동률은 앞 잎 먼저
        self.assertEqual(climb.rank_in_doc(f, "d", Q, 2), [1, 3])
        self.assertEqual(climb.rank_in_doc(f, "없음", Q), [])


if __name__ == "__main__":
    unittest.main()
