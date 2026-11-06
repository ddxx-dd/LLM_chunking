"""rag.tune: 이분 탐색(범위 넓히기·정수·소수), semantic 빠른 탐색 = semantic.chunk, fit의 저장·대조·건너뛰기(가짜 임베딩·가짜 토큰 세기)."""
import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from chunking import semantic  # noqa: E402
from rag import chunks as C  # noqa: E402
from rag import tune as T  # noqa: E402
from rag.datasets import Dataset  # noqa: E402


def fake_encode(texts):
    out = []
    for t in texts:
        v = np.random.default_rng(int(hashlib.md5(t.encode()).hexdigest()[:8], 16)).normal(size=16)
        out.append(v / np.linalg.norm(v))
    return np.asarray(out, np.float32).reshape(len(out), 16)


def fake_count(texts):
    return [len(t.split()) for t in texts]


WORDS = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon".split()


def doc(seed, n_par=12):
    rng = np.random.default_rng(seed)
    paras = []
    for _ in range(n_par):
        sents = [" ".join(rng.choice(WORDS, rng.integers(4, 12))).capitalize() + "." for _ in range(rng.integers(2, 6))]
        paras.append(" ".join(sents))
    return "\n\n".join(paras)


class TestSearch(unittest.TestCase):
    def test_integer_monotone(self):
        v, m, tries = T.search(lambda x: x * 0.3, 100, 200, 120, True, 1, 10000)
        self.assertEqual(v, 400)
        self.assertEqual([x[0] for x in tries[:3]], [100, 200, 400])  # 위쪽 끝(200 → 60)이 목표에 못 미쳐 범위를 넓힘

    def test_float_and_shrink_low(self):
        f = lambda p: 10 + p ** 2 / 10
        v, m, _ = T.search(f, 50.0, 99.0, 100.0, False, 0.0, 100.0)
        self.assertLessEqual(abs(m - 100) / 100, T.STOP)
        v, m, tries = T.search(lambda x: x, 500, 900, 120, True, 1, 10000)    # 아래쪽으로 넓힘
        self.assertEqual(v, 120)

    def test_unreachable_returns_closest(self):
        v, m, _ = T.search(lambda x: min(x, 50), 10, 20, 100, True, 1, 1000)
        self.assertEqual(m, 50)


class TestSemanticCache(unittest.TestCase):
    def test_same_as_semantic_chunk(self):
        docs = {f"d{i}": doc(i) for i in range(4)}
        docs["one"] = "Only one sentence here."
        sem = T.SemanticCache(docs, "en", fake_encode)
        for p in (30, 50, 80, 95, 87.3):
            for d, t in docs.items():
                self.assertEqual(sem.chunks(d, p), semantic.chunk(t, fake_encode, "en", "percentile", p), (d, p))
        ds = Dataset("x", "en", docs, [])
        T.check_semantic_cache(ds, sem, fake_encode, n=5)


class TestFit(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.ds = Dataset("x", "en", {f"d{i}": doc(i, 20) for i in range(6)}, [])
        self.sizes = self.root / "sizes.json"
        self.tpc = T.tokens_per_char(self.ds, fake_count)
        self.log = []

    def fit(self, chunker, target, sem=None):
        enc = C.memo_encode(fake_encode)
        if chunker == "semantic" and sem is None:
            sem = T.SemanticCache(self.ds.docs, "en", enc)
        m = T.Meter(self.ds, chunker, enc, fake_count, sem)
        return T.fit(self.ds, chunker, target, m, self.tpc, self.root / "c", self.sizes, self.log.append)

    def test_all_chunkers_hit_target_and_saved_matches(self):
        for c in T.CHUNKERS:
            with self.subTest(c):
                r = self.fit(c, 60)
                saved = [x["n_tokens"] for x in C.load_chunks(self.ds, r["name"], root=self.root / "c")]
                self.assertAlmostEqual(np.mean(saved), r["mean"], places=1)
                self.assertTrue(r["within_tol"], r)
                self.assertEqual(C.meta("x", r["name"], self.root / "c")["params"][T.KNOB[c]], r["params"][T.KNOB[c]])
        self.assertEqual(len(T.load_sizes(self.sizes)), len(T.CHUNKERS))

    def test_skip_and_rerun_on_corpus_change(self):
        r1 = self.fit("recursive", 60)
        n = len(self.log)
        self.fit("recursive", 60)
        self.assertIn("건너뜀", self.log[n])
        self.ds = Dataset("x", "en", {**self.ds.docs, "d0": doc(99, 20)}, [])
        with self.assertRaises(C.ChunkError):                          # 코퍼스가 바뀌면 같은 이름의 옛 청크를 덮어쓰지 않고 멈춤
            self.fit("recursive", 60)
        self.assertEqual(T.load_sizes(self.sizes)[0]["corpus_hash"], r1["corpus_hash"])   # 기록도 그대로

    def test_mismatch_raises(self):
        enc = C.memo_encode(fake_encode)
        m = T.Meter(self.ds, "fixed", enc, fake_count)
        real = m.tokens
        m.tokens = lambda v: [x + 1 for x in real(v)]                  # 탐색 평균이 저장본과 다르게
        with self.assertRaises(T.TuneError):
            T.fit(self.ds, "fixed", 60, m, self.tpc, self.root / "c", self.sizes, self.log.append)


if __name__ == "__main__":
    unittest.main()
