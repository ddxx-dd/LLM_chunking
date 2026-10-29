"""rag.experiment: 단순 재계산(naive_score) = metrics.score_question(무작위 사례 다수), 검색 결과 검사, 설정 하나 끝까지(가짜 임베딩)."""
import hashlib
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag import chunks as C  # noqa: E402
from rag import experiment as X  # noqa: E402
from rag import metrics as M  # noqa: E402
from rag import tune as T  # noqa: E402
from rag.datasets import Dataset, Question  # noqa: E402


def fake_encode(texts):
    out = []
    for t in texts:
        v = np.random.default_rng(int(hashlib.md5(t.encode()).hexdigest()[:8], 16)).normal(size=16)
        out.append(v / np.linalg.norm(v))
    return np.asarray(out, np.float32).reshape(len(out), 16)


def bow_encode(texts):
    """낱말 주머니 가짜 임베딩: 낱말이 많이 겹칠수록 비슷하다(검색이 실제로 정답 문서를 찾는지 보려고)."""
    out = []
    for t in texts:
        v = np.zeros(256)
        for w in t.lower().split():
            v[int(hashlib.md5(w.encode()).hexdigest()[:8], 16) % 256] += 1
        out.append(v / max(np.linalg.norm(v), 1e-12))
    return np.asarray(out, np.float32).reshape(len(out), 256)


def fake_count(texts):
    return [len(t.split()) for t in texts]


class TestNaiveAgrees(unittest.TestCase):
    def test_random_cases(self):
        rng = random.Random(1)
        for case in range(400):
            n = {d: rng.randint(50, 300) for d in "ABC"}
            starts = {d: np.asarray(sorted(rng.sample(range(n[d] * 3), n[d])), np.int64) for d in "ABC"}
            L = {d: n[d] * 3 for d in "ABC"}
            spans = []
            for _ in range(rng.randint(1, 4)):
                s = rng.randrange(0, L["A"] - 10)
                spans.append((s, s + rng.randint(3, 60)))
            groups = [[i] for i in range(len(spans))] if rng.random() < .6 else [list(range(len(spans)))]
            q = Question("q", "?", "", "A", spans, groups, "eval")
            if M.count(starts["A"], M.merge(spans)) == 0:
                continue
            top = []
            for _ in range(rng.randint(1, 14)):
                d = rng.choice("AAB" if rng.random() < .7 else "BC")
                s = rng.randrange(0, L[d] - 5)
                top.append((d, s, min(L[d], s + rng.randint(5, 200))))
            a, b = M.score_question(q, top, starts), X.naive_score(q, top, starts)
            for k in M.KEYS:
                self.assertAlmostEqual(a[k], b[k], places=12, msg=f"사례 {case} {k}")


class TestHitsCheck(unittest.TestCase):
    def test_bad_hits(self):
        rows = [{}] * 5
        X.check_hits({"q": [(0, .9), (1, .8), (2, .8), (3, .1), (4, 0.0)]}, rows, 100)
        for why, h in (("중복", [(0, .9), (0, .8), (2, .7), (3, .1), (4, 0)]), ("순서", [(0, .1), (1, .8), (2, .7), (3, .1), (4, 0)]),
                       ("개수", [(0, .9)])):
            with self.subTest(why), self.assertRaises(X.RunError):
                X.check_hits({"q": h}, rows, 100)


class TestRunConfig(unittest.TestCase):
    def test_end_to_end(self):
        root = Path(tempfile.mkdtemp())
        texts = {f"d{i}": "\n\n".join(f"Doc {i} paragraph {j} talks about topic {i * 10 + j}. It has a second sentence." for j in range(8))
                 for i in range(5)}
        qs = []
        for i in range(5):
            s = texts[f"d{i}"].index(f"Doc {i} paragraph 3")
            e = texts[f"d{i}"].index(".", s) + 1
            qs.append(Question(f"q{i}", texts[f"d{i}"][s:e], "", f"d{i}", [(s, e)], [[0]], "tune" if i < 2 else "eval"))
        ds = Dataset("x", "en", texts, qs)
        sizes = root / "sizes.json"
        m = T.Meter(ds, "recursive", None, fake_count)
        rec = T.fit(ds, "recursive", 30, m, T.tokens_per_char(ds, fake_count), root / "c", sizes, lambda s: None)
        starts = M.token_starts(ds, offsets_fn=lambda t: [(x.start(), x.end()) for x in __import__("re").finditer(r"\S+", t)], root=root / "i")
        out = X.run_config(ds, rec, bow_encode, starts, chunks_root=root / "c", index_root=root / "i", results_root=root / "r", log=lambda s: None)
        self.assertEqual((out["all"]["questions"], out["tune"]["questions"], out["eval"]["questions"]), (5, 2, 3))
        self.assertEqual(out["all"]["doc_hit5"], 1.0)                     # 질문 = 근거 문장(문서마다 다른 'topic 번호') → 정답 문서가 상위 5 안
        sc = [json.loads(x) for x in (root / "r" / "x" / f"{rec['name']}.all.scores.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(sorted(x["split"] for x in sc), ["eval"] * 3 + ["tune"] * 2)
        data = json.loads((root / "r" / "summary_all.json").read_text(encoding="utf-8"))
        self.assertEqual((data[0]["target"], data[0]["name"]), (30, rec["name"]))
        bad = {**rec, "corpus_hash": "다름"}
        with self.assertRaises(X.RunError):
            X.run_config(ds, bad, bow_encode, starts, chunks_root=root / "c", index_root=root / "i", results_root=root / "r", log=lambda s: None)


if __name__ == "__main__":
    unittest.main()
