"""src/chunking/round_tree.py(최종 청커 트리)와 src/rag/tree_select.py(경로 점수·칸 평균 담기). 모델·GPU 없이 가짜 벡터로."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from chunking import round_tree as RT  # noqa: E402
from chunking.hierarchy import Forest  # noqa: E402
from rag import tree_select as TS  # noqa: E402


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def topic_vectors(topics, dim=8, noise=0.05, seed=0):
    """topics: 단위마다 주제 번호 → 주제 축 + 작은 잡음(정규화)."""
    rng = np.random.default_rng(seed)
    V = np.zeros((len(topics), dim))
    for i, t in enumerate(topics):
        V[i, t] = 1.0
    V += noise * rng.normal(size=V.shape)
    return V / np.linalg.norm(V, axis=1, keepdims=True)


def leaves_of_tree(nodes, root):
    out = []

    def walk(v):
        if not nodes[v]["kids"]:
            out.append(v)
        for k in nodes[v]["kids"]:
            walk(k)
    walk(root)
    return out


class TestRounds(unittest.TestCase):
    def test_tree_covers_contiguously(self):
        V = topic_vectors([0, 0, 0, 1, 1, 2, 2, 2, 2, 3])
        nodes, root = RT.rounds(V, np.ones(10))
        self.assertEqual((nodes[root]["lo"], nodes[root]["hi"]), (0, 9))
        for nd in nodes:
            if nd["kids"]:
                ks = nd["kids"]
                self.assertEqual(nodes[ks[0]]["lo"], nd["lo"]); self.assertEqual(nodes[ks[-1]]["hi"], nd["hi"])
                for a, b in zip(ks, ks[1:]):
                    self.assertEqual(nodes[a]["hi"] + 1, nodes[b]["lo"])     # 자식은 이어 붙은 구간
        self.assertEqual(leaves_of_tree(nodes, root), list(range(10)))

    def test_first_round_cuts_at_topic_valleys(self):
        """같은 주제 단위끼리 먼저 합쳐짐: 첫 라운드에 만들어진 칸은 주제 경계를 넘지 않는다."""
        topics = [0, 0, 0, 1, 1, 1, 2, 2, 2]
        nodes, root = RT.rounds(topic_vectors(topics, noise=0.01), np.ones(9))
        first = [nd for nd in nodes[9:] if all(k < 9 for k in nd["kids"])]
        self.assertTrue(first)
        for nd in first:
            self.assertEqual(len({topics[i] for i in range(nd["lo"], nd["hi"] + 1)}), 1)

    def test_each_round_merges(self):
        """라운드마다 조각 수가 줄어듦(무한 반복 없음): 같은 벡터만 있어도 끝난다."""
        nodes, root = RT.rounds(np.tile(unit([1, 0, 0]), (7, 1)), np.ones(7))
        self.assertEqual((nodes[root]["lo"], nodes[root]["hi"]), (0, 6))


class TestCut(unittest.TestCase):
    def test_leaves_are_largest_under_cap(self):
        V = topic_vectors([0, 0, 1, 1, 2, 2, 3, 3])
        tok = np.array([60, 60, 60, 60, 60, 60, 60, 60])
        nodes, root = RT.rounds(V, tok)
        leaves, inner = RT.cut(nodes, root, tok, cap=200)
        self.assertEqual([x for a, b in leaves for x in range(a, b + 1)], list(range(8)))   # 잎이 빈틈없이 덮음
        for a, b in leaves:
            self.assertLessEqual(tok[a:b + 1].sum(), 200)
        # 잎의 부모(위 칸)는 cap을 넘음
        ctok = np.concatenate([[0], np.cumsum(tok)])
        for v, nd in enumerate(nodes):
            if nd["kids"] and ctok[nd["hi"] + 1] - ctok[nd["lo"]] <= 200:
                self.assertTrue(any(a <= nd["lo"] and nd["hi"] <= b for a, b in leaves))      # cap 이하 칸은 어떤 잎 안에 있음

    def test_cap_splits_cell_over_cap(self):
        """150토큰 단위 4개(주제 2개): 첫 라운드 칸은 300토큰 → cap 200이면 잎 = 단위 하나씩, cap 400이면 칸 하나씩."""
        V = topic_vectors([0, 0, 1, 1], noise=0.01); tok = np.array([150, 150, 150, 150])
        nodes, root = RT.rounds(V, tok)
        self.assertEqual(RT.cut(nodes, root, tok, cap=200)[0], [(0, 0), (1, 1), (2, 2), (3, 3)])
        self.assertEqual(RT.cut(nodes, root, tok, cap=400)[0], [(0, 1), (2, 3)])
        self.assertEqual(RT.CAP, 200)

    def test_single_big_unit_is_leaf(self):
        nodes, root = RT.rounds(topic_vectors([0, 1]), np.array([500, 10]))
        leaves, _ = RT.cut(nodes, root, np.array([500, 10]), cap=200)
        self.assertIn((0, 0), leaves)


def toy_forest(leaf_cos, toks, cells):
    """잎 cos(질문 [1,0]과), 위 칸 [(자식들, cos 또는 None=임베딩 없음)]. 마지막 칸이 뿌리."""
    n = len(leaf_cos)
    nodes = [{"lo": i, "hi": i, "parent": None, "tok": toks[i], "kind": "leaf", "doc": "d"} for i in range(n)]
    cos = list(leaf_cos)
    for kids, c in cells:
        v = len(nodes)
        nodes.append({"lo": min(nodes[k]["lo"] for k in kids), "hi": max(nodes[k]["hi"] for k in kids), "parent": None,
                      "tok": sum(nodes[k]["tok"] for k in kids), "kind": "chunk", "doc": "d"})
        for k in kids:
            nodes[k]["parent"] = v
        cos.append(c)
    E = np.array([[c, np.sqrt(1 - c * c)] if c is not None else [0, 0] for c in cos], np.float32)
    ok = np.array([c is not None for c in cos])
    return Forest(nodes, n, E, ok, ["d"] * n, list(range(0, 10 * n, 10)), list(range(10, 10 * n + 10, 10)))


class TestPathScore(unittest.TestCase):
    def test_equal_weight_root_excluded(self):
        # 잎 0..3, 칸 4 = (0,1) cos .6, 칸 5 = (2,3) 임베딩 없음, 칸 6 = (4,5) cos .5, 뿌리 7 = (6) cos .9(제외되어야 함)
        f = toy_forest([0.8, 0.2, 0.4, 0.0], [10, 10, 30, 10], [([0, 1], 0.6), ([2, 3], None), ([4, 5], 0.5), ([6], 0.9)])
        s = TS.path_scores(f, [0, 1, 2, 3], np.array([1.0, 0.0], np.float32))
        self.assertAlmostEqual(s[0], (0.8 + 0.6 + 0.5) / 3, places=5)
        c5 = (0.4 * 30 + 0.0 * 10) / 40                                   # 임베딩 없는 칸 = 잎 cos 토큰 가중 평균
        self.assertAlmostEqual(s[3], (0.0 + c5 + 0.5) / 3, places=5)

    def test_parent_is_root_dropped(self):
        f = toy_forest([0.8, 0.2], [10, 10], [([0, 1], 0.9)])                # 부모가 곧 뿌리 → 잎 점수만
        s = TS.path_scores(f, [0, 1], np.array([1.0, 0.0], np.float32))
        self.assertAlmostEqual(s[0], 0.8, places=5)


class TestSelect(unittest.TestCase):
    def setUp(self):
        self.f = toy_forest([0.9, 0.7, 0.1, 0.2, 0.3], [40, 40, 40, 40, 40],
                            [([0, 1], 0.8), ([2, 3, 4], 0.3), ([5, 6], 0.5)])

    def test_budget_and_no_overlap(self):
        sc = {0: 0.9, 1: 0.7, 2: 0.1, 3: 0.2, 4: 0.3}
        for B in (40, 80, 100, 160, 200):
            items = TS.select(self.f, [0, 1, 2, 3, 4], sc, B)
            cov = [i for v in items for i in range(self.f.nodes[v]["lo"], self.f.nodes[v]["hi"] + 1)]
            self.assertEqual(len(cov), len(set(cov)))
            self.assertLessEqual(sum(self.f.nodes[i]["tok"] for i in cov), B)

    def test_parent_replaces_children_and_root_never_taken(self):
        sc = {0: 0.9, 1: 0.7, 2: 0.1, 3: 0.2, 4: 0.3}
        items = TS.select(self.f, [0, 1, 2, 3, 4], sc, 80)
        self.assertEqual(items, [5])                                         # 잎 0 → 부모 5(점수 .8) → 잎 1은 이미 덮임
        items = TS.select(self.f, [0, 1, 2, 3, 4], sc, 200)
        self.assertNotIn(7, items)                                           # 뿌리(문서 전체)는 후보가 아님


if __name__ == "__main__":
    unittest.main()
