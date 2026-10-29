"""rag.index: 정확 검색 순위·동점, 배치 순서·메모리 부족 나눔, 벡터 검사, 저장·건너뛰기·청크 변경 거부, 질문 벡터 캐시(가짜 임베딩, 모델 없이)."""
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag import chunks as C  # noqa: E402
from rag import index as I  # noqa: E402
from rag.datasets import Dataset, Question  # noqa: E402

D = 16


def vec(t):
    seed = int(hashlib.md5(t.encode("utf-8")).hexdigest()[:8], 16)
    v = np.random.default_rng(seed).normal(size=D)
    return v / np.linalg.norm(v)


def fake_encode(texts):
    return np.asarray([vec(t) for t in texts], np.float32).reshape(len(texts), D)


def fake_count(texts):
    return [len(t.split()) for t in texts]


DOCS = {"d1": "Cats sit on mats.\n\nDogs bark at night.\n\nBirds sing at dawn.",
        "d2": "Fish swim in the sea.\n\nRain falls in spring.",
        "d3": "Snow covers the hills.\n\nWind blows from the north.\n\nThe sun sets late in summer."}


def q(qid, text, doc="d1", split="eval"):
    return Question(qid, text, "", doc, [(0, 4)], [[0]], split)


class TestTopK(unittest.TestCase):
    def test_matches_bruteforce_and_ties(self):
        rng = np.random.default_rng(0)
        V = rng.normal(size=(300, D)).astype(np.float32)
        V /= np.linalg.norm(V, axis=1, keepdims=True)
        V[200] = V[50]                                              # 동점 청크: 번호 앞(50)이 먼저
        Q = np.vstack([V[50], rng.normal(size=(5, D))]).astype(np.float32)
        Q /= np.linalg.norm(Q, axis=1, keepdims=True)
        res = I.top_k(V, Q, k=20)
        self.assertEqual([i for i, _ in res[0][:2]], [50, 200])
        for qi, r in enumerate(res):
            s = V @ Q[qi]
            ref = sorted(range(len(V)), key=lambda i: (-s[i], i))[:20]
            self.assertEqual([i for i, _ in r], ref)
            self.assertTrue(np.allclose([x for _, x in r], s[ref], atol=1e-5))

    def test_small_index(self):
        V = fake_encode(["a", "b"])
        self.assertEqual(len(I.top_k(V, fake_encode(["a"]), k=100)[0]), 2)
        self.assertEqual(I.top_k(np.zeros((0, D), np.float32), fake_encode(["a"]), k=5), [[]])


class TestEmbed(unittest.TestCase):
    def test_order_kept(self):
        texts = ["short", "a much longer text here", "mid text", "x"]
        V, splits = I.embed(texts, fake_encode, batch=2)
        np.testing.assert_allclose(V, fake_encode(texts), atol=1e-6)
        self.assertEqual(splits, 0)

    def test_oom_split_same_result(self):
        texts = [f"text number {i} " * (i % 7 + 1) for i in range(40)]
        calls = []

        def flaky(ts):
            calls.append(len(ts))
            if len(ts) > 2 and max(len(t) for t in ts) > 80:
                raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
            return fake_encode(ts)
        V, splits = I.embed(texts, flaky, batch=8)
        np.testing.assert_allclose(V, fake_encode(texts), atol=1e-6)
        self.assertGreater(splits, 0)
        self.assertIn(8, calls[splits * 2:])                        # 짧은 글 배치는 원래 크기 그대로

    def test_other_errors_raise(self):
        def broken(ts):
            raise ValueError("tokenizer broke")
        with self.assertRaises(ValueError):
            I.embed(["a", "b"], broken)

    def test_vector_checks(self):
        V = fake_encode(["a", "b"])
        I._check_vectors(V, 2, "ok")
        for why, bad, n in (("수", V, 3), ("NaN", np.vstack([V[:1], [np.nan] * D]), 2), ("길이", V * 1.1, 2)):
            with self.subTest(why), self.assertRaises(I.IndexError_):
                I._check_vectors(bad, n, why)


class TestBuildSearch(unittest.TestCase):
    def setUp(self):
        self.croot, self.iroot, self.rroot = (Path(tempfile.mkdtemp()) for _ in range(3))
        self.ds = Dataset("x", "en", dict(DOCS), [q("q1", "Dogs bark at night."), q("q2", "Rain falls in spring.", "d2"),
                                                  q("q3", "The sun sets late in summer.", "d3", "tune")])
        self.name = C.build(self.ds, "recursive", {"chunk_size": 30}, count=fake_count, root=self.croot, log_every=0)
        self.log = []

    def test_build_skip_and_search(self):
        m = I.build(self.ds, self.name, fake_encode, self.croot, self.iroot, log=self.log.append)
        self.assertEqual(m["n"], len(C.load_chunks(self.ds, self.name, root=self.croot)))
        I.build(self.ds, self.name, lambda ts: 1 / 0, self.croot, self.iroot, log=self.log.append)   # 건너뜀(인코더를 부르지 않음)
        rows = C.load_chunks(self.ds, self.name, root=self.croot)
        hits = I.search(self.ds, self.name, fake_encode, k=3, chunks_root=self.croot, root=self.iroot)
        self.assertEqual(set(hits), {"q1", "q2", "q3"})
        for qq in self.ds.qs:                                        # 질문 글 = 청크 글 → 1등, 점수 1
            i, s = hits[qq.qid][0]
            self.assertEqual(rows[i]["text"], qq.question)
            self.assertAlmostEqual(s, 1.0, places=5)
        self.assertEqual(set(I.search(self.ds, self.name, fake_encode, split="tune", chunks_root=self.croot, root=self.iroot)), {"q3"})
        again = I.search(self.ds, self.name, fake_encode, k=3, chunks_root=self.croot, root=self.iroot)
        self.assertEqual(again, hits)                                # 재현성
        p = I.save_hits(self.ds, self.name, hits, rows, self.rroot)
        back = I.load_hits("x", self.name, self.rroot)
        self.assertEqual(back["q1"][0][0], rows[hits["q1"][0][0]]["chunk_id"])
        self.assertTrue(p.exists())

    def test_changed_chunk_file_rejected(self):
        I.build(self.ds, self.name, fake_encode, self.croot, self.iroot, log=self.log.append)
        f = C.paths("x", self.name, self.croot)[0]
        rows = [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines()]
        rows[0]["text"] = rows[0]["text"] + " "                     # 수는 같고 내용만 바뀜
        f.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        with self.assertRaises(I.IndexError_):
            I.load_vectors(self.ds, self.name, self.croot, self.iroot)
        with self.assertRaises(I.IndexError_):                       # 같은 이름 다른 청크 → 덮어쓰지 않고 멈춤
            I.build(self.ds, self.name, fake_encode, self.croot, self.iroot, log=self.log.append)

    def test_question_vector_cache(self):
        calls = []
        enc = lambda ts: (calls.append(len(ts)), fake_encode(ts))[1]
        pos, V = I.question_vectors(self.ds, enc, self.iroot, log=self.log.append)
        pos2, V2 = I.question_vectors(self.ds, enc, self.iroot, log=self.log.append)
        self.assertEqual((len(calls), pos), (1, pos2))
        np.testing.assert_array_equal(V, V2)
        changed = Dataset("x", "en", dict(DOCS), [q("q1", "Changed question?")] + self.ds.qs[1:])
        _, V3 = I.question_vectors(changed, enc, self.iroot, log=self.log.append)
        self.assertEqual(len(calls), 2)                              # 질문 글이 바뀌면 다시 만듦
        np.testing.assert_allclose(V3[pos["q1"]], vec("Changed question?"), atol=1e-6)


if __name__ == "__main__":
    unittest.main()
