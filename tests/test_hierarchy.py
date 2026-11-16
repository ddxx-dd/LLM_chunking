"""src/chunking/hierarchy.py: 통합 계층(StructClimb ②). 가짜 벡터, GPU 없이."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from chunking import hierarchy as Hy  # noqa: E402

E1, E2, E3 = np.eye(3, dtype=np.float32)


def doc():
    """# A(절 0) 잎 0,1,2 / ## A1(절 1, A 아래) 잎 3,4 / # B(절 2) 잎 5."""
    parts = ["# A\n", "aaa aaa\n", "aab aab\n", "ccc ccc\n", "## A1\n", "ddd\n", "eee\n", "# B\n", "fff\n"]
    text = "".join(parts)
    pos, o = [], 0
    for p in parts:
        pos.append((o, o + len(p))); o += len(p)
    heads = [{"start": pos[i][0], "end": pos[i][1] - 1, "level": lv, "own_line": True} for i, lv in ((0, 1), (4, 2), (7, 1))]
    leaves = [(pos[0][0], pos[1][1]), pos[2], pos[3], (pos[4][0], pos[5][1]), pos[6], (pos[7][0], pos[8][1])]
    return text, {"headings": heads, "tables": []}, leaves


def fake_embed(texts):
    return np.array([[1.0, 0.0, 0.0] if "a" in t else [0.0, 1.0, 0.0] for t in texts], dtype=np.float32)


def build(scope="unified", merge="ward", toks=None, embed_max=4096, vecs=None):
    text, srec, lv = doc()
    V = vecs if vecs is not None else np.stack([E1, E1, E2, E3, E3, E2])
    return Hy.build_forest({"d": text}, {"d": srec}, [("d", s, e) for s, e in lv], V, toks or [2, 2, 4, 1, 1, 3],
                           fake_embed, scope=scope, merge=merge, embed_max=embed_max), text, srec


class TestHierarchy(unittest.TestCase):
    def test_invariants_and_kinds(self):
        for scope in ("unified", "section"):
            for merge in ("ward", "position"):
                f, text, srec = build(scope, merge)
                self.assertEqual(Hy.check(f, {"d": text}, {"d": srec}), {"구간": 0, "토큰": 0, "절 섞임": 0, "문서 섞임": 0, "자식 없음": 0})
                kinds = [nd["kind"] for nd in f.nodes[f.n:]]
                self.assertEqual("heading" in kinds, scope == "unified")

    def test_ward_merges_similar_pair_first(self):
        f, _, _ = build()
        first = f.nodes[f.n]                                  # 절 0(잎 0,1,2)에서 첫 합치기
        self.assertEqual((first["lo"], first["hi"], first["kind"]), (0, 1, "chunk"))
        sec0 = [nd for nd in f.nodes if nd["kind"] == "section" and nd["lo"] == 0]
        self.assertEqual([(nd["lo"], nd["hi"]) for nd in sec0], [(0, 2)])

    def test_position_split_by_tokens(self):
        f, _, _ = build(merge="position", toks=[1, 1, 2, 1, 1, 3])
        kids = sorted((nd["lo"], nd["hi"]) for nd in f.nodes if nd["parent"] is not None and f.nodes[nd["parent"]]["lo"] == 0
                      and f.nodes[nd["parent"]]["hi"] == 2)
        self.assertEqual(kids, [(0, 1), (2, 2)])             # 토큰 1+1 = 절반(2)에서 나눔

    def test_heading_tree(self):
        f, _, _ = build()
        heads = [(nd["lo"], nd["hi"]) for nd in f.nodes if nd["kind"] == "heading"]
        self.assertEqual(heads, [(0, 4)])                     # A = A 본문(0~2) + A1(3~4); B는 자식 하나라 만들지 않음
        top = [v for v, nd in enumerate(f.nodes) if nd["parent"] is None]
        self.assertEqual(sorted((f.nodes[v]["lo"], f.nodes[v]["hi"]) for v in top), [(0, 4), (5, 5)])

    def test_tokens_and_embedding_limit(self):
        f, _, _ = build(embed_max=4)
        for v in range(f.n, len(f.nodes)):
            nd = f.nodes[v]
            self.assertEqual(nd["tok"], sum(f.nodes[i]["tok"] for i in range(nd["lo"], nd["hi"] + 1)))
            self.assertEqual(bool(f.ok[v]), nd["tok"] <= 4)

    def test_multi_doc_and_order_errors(self):
        text, srec, lv = doc()
        L = [("x", s, e) for s, e in lv] + [("y", s, e) for s, e in lv]
        V = np.tile(np.stack([E1, E1, E2, E3, E3, E2]), (2, 1))
        f = Hy.build_forest({"x": text, "y": text}, {"x": srec, "y": srec}, L, V, [1] * 12, fake_embed)
        self.assertEqual(f.leaves_of["y"], list(range(6, 12)))
        self.assertEqual(Hy.check(f, {"x": text, "y": text}, {"x": srec, "y": srec})["문서 섞임"], 0)
        with self.assertRaises(ValueError):                   # 문서 잎이 흩어짐
            Hy.build_forest({"x": text, "y": text}, {}, L[:3] + L[6:] + L[3:6], V, [1] * 12, fake_embed)
        with self.assertRaises(ValueError):                   # 원문 순서가 아님
            Hy.build_forest({"x": text}, {}, [L[1], L[0]], V[:2], [1, 1], fake_embed)


if __name__ == "__main__":
    unittest.main()
