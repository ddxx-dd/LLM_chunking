"""rag.metrics: 손 계산 사례와 값이 같은지, 토큰 세기 규칙, 검사(모델 없이, 가짜 토큰 = 공백으로 나눈 낱말 또는 글자 하나)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag import chunks as C  # noqa: E402
from rag import metrics as M  # noqa: E402
from rag.datasets import Dataset, Question  # noqa: E402


def char_starts(n):
    """글자 하나 = 토큰 하나(손 계산을 쉽게)."""
    return np.arange(n, dtype=np.int64)


def Q(evidence, groups, doc="A", qid="q"):
    return Question(qid, "?", "", doc, evidence, groups, "eval")


class TestHandExamples(unittest.TestCase):
    """설계 설명의 예시: 정답 문서 A, 근거 [1000,1050)·[3000,3040)(글자 = 토큰), 묶음 [[0],[1]]."""
    def setUp(self):
        self.starts = {"A": char_starts(10000), "B": char_starts(10000), "C": char_starts(10000)}
        self.q = Q([(1000, 1050), (3000, 3040)], [[0], [1]])

    def test_design_example(self):
        top = [("B", 0, 100), ("A", 900, 1400), ("A", 2950, 3020), ("C", 0, 100), ("A", 5000, 5100), ("A", 3000, 3040)]
        x = M.score_question(self.q, top, self.starts)
        p, r = 70 / (100 + 500 + 70 + 100 + 100), 70 / 90                # 근거 50 + 20 = 70, 근거 전체 90
        self.assertEqual((x["doc_hit5"], x["doc_mrr10"], x["ev_mrr10"]), (1.0, 0.5, 0.5))
        self.assertAlmostEqual(x["ev_r5"], r)
        self.assertAlmostEqual(x["ev_p5"], p)
        self.assertAlmostEqual(x["ev_f1_5"], 2 * p * r / (p + r))

    def test_other_docs_only(self):
        x = M.score_question(self.q, [("B", 0, 100)] * 5 + [("C", 0, 10)] * 5, self.starts)
        self.assertEqual([x[k] for k in M.KEYS], [0.0] * 6)

    def test_rank_beyond_10(self):
        top = [("B", i * 10, i * 10 + 10) for i in range(10)] + [("A", 990, 1100)]
        x = M.score_question(self.q, top, self.starts)
        self.assertEqual((x["doc_mrr10"], x["ev_mrr10"], x["doc_rank"]), (0.0, 0.0, None))

    def test_boundary_split_evidence(self):
        top = [("A", 900, 1030), ("A", 1030, 1200)]                     # 근거 0이 두 청크에 걸침
        x = M.score_question(Q([(1000, 1050)], [[0]]), top, self.starts)
        self.assertEqual(x["ev_mrr10"], 0.0)                              # 통째로 담은 청크 없음
        self.assertAlmostEqual(x["ev_r5"], 1.0)                           # F1은 부분 점수(둘 다 상위 5라 다 들어옴)
        self.assertAlmostEqual(x["ev_p5"], 50 / 300)

    def test_table_group_needs_header_and_row(self):
        q = Q([(100, 120), (200, 220)], [[0, 1]])                         # [머리 행, 행]
        self.assertEqual(M.score_question(q, [("A", 90, 150), ("A", 150, 300)], self.starts)["ev_mrr10"], 0.0)
        self.assertEqual(M.score_question(q, [("A", 0, 50), ("A", 90, 300)], self.starts)["ev_mrr10"], 0.5)

    def test_shared_header_counted_once(self):
        q = Q([(100, 120), (200, 220), (300, 320)], [[0, 1], [0, 2]])
        x = M.score_question(q, [("A", 90, 230)], self.starts)
        self.assertEqual(x["ev_tokens"], 60)
        self.assertAlmostEqual(x["ev_r5"], 40 / 60)
        self.assertEqual(x["ev_mrr10"], 1.0)

    def test_overlapping_evidence_counted_once(self):
        q = Q([(100, 150), (120, 170)], [[0], [1]])                       # 근거 위치끼리 겹침 → 100~170 = 70토큰
        x = M.score_question(q, [("A", 0, 160)], self.starts)
        self.assertEqual(x["ev_tokens"], 70)
        self.assertAlmostEqual(x["ev_r5"], 60 / 70)

    def test_overlapping_chunks_union(self):
        x = M.score_question(Q([(1000, 1050)], [[0]]), [("A", 900, 1100), ("A", 1000, 1200)], self.starts)
        self.assertEqual(x["top5_tokens"], 300)                           # 900~1200 한 번만
        self.assertAlmostEqual(x["ev_p5"], 50 / 300)

    def test_only_top5_for_f1_top10_for_mrr(self):
        top = [("B", 0, 10)] * 5 + [("A", 1000, 1050)]
        x = M.score_question(Q([(1000, 1050)], [[0]]), top, self.starts)
        self.assertEqual((x["ev_f1_5"], x["doc_hit5"], x["ev_mrr10"], x["doc_mrr10"]), (0.0, 0.0, 1 / 6, 1 / 6))


class TestTokens(unittest.TestCase):
    def test_token_start_skips_space_and_mid_word_cut(self):
        text = "Cats  sit on mats."
        offs = [(0, 3), (3, 4), (5, 9), (9, 12), (12, 16), (16, 17), (17, 18), (13, 13)]   # 앞 공백 포함 범위, 빈 범위
        starts = M.doc_token_starts(text, offs)
        self.assertEqual(starts.tolist(), [0, 3, 6, 10, 13, 16, 17])
        self.assertEqual(M.count(starts, [(0, 2)]) + M.count(starts, [(2, 18)]), 7)       # 'Cats' 중간에서 잘라도 합은 그대로

    def test_merge_intersect(self):
        self.assertEqual(M.merge([(5, 8), (0, 3), (2, 4), (8, 9)]), [(0, 4), (5, 9)])
        self.assertEqual(M.intersect([(0, 4), (5, 9)], [(3, 6), (8, 20)]), [(3, 4), (5, 6), (8, 9)])

    def test_zero_evidence_tokens_raise(self):
        with self.assertRaises(M.MetricError):
            M.score_question(Q([(5, 6)], [[0]]), [("A", 0, 10)], {"A": np.array([0, 7])})


class TestScoreAndSave(unittest.TestCase):
    def test_end_to_end_with_files(self):
        root = Path(tempfile.mkdtemp())
        docs = {"d1": "Alpha beta gamma.\n\nDelta epsilon zeta.", "d2": "Eta theta iota.\n\nKappa lambda mu."}
        s = docs["d1"].index("Delta")
        ds = Dataset("x", "en", docs, [Question("q1", "?", "", "d1", [(s, s + 19)], [[0]], "eval"),
                                       Question("q2", "?", "", "d2", [(0, 15)], [[0]], "tune")])
        name = C.build(ds, "recursive", {"chunk_size": 20}, count=lambda ts: [len(t.split()) for t in ts], root=root / "c", log_every=0)
        rows = C.load_chunks(ds, name, root=root / "c")
        starts = M.token_starts(ds, offsets_fn=_word_offsets, root=root / "i")
        hits = {"q1": [(i, 1.0) for i in reversed(range(len(rows)))], "q2": [(r["chunk_id"], 1.0) for r in rows]}
        sc = M.score(ds, rows, hits, starts, "eval")
        self.assertEqual([x["qid"] for x in sc], ["q1"])
        self.assertEqual([rows[i]["chunk_id"] for i, _ in hits["q1"]][2], "d1#1")      # 순서를 뒤집어 근거 청크가 3위
        self.assertEqual((sc[0]["ev_mrr10"], sc[0]["doc_rank"], sc[0]["ev_r5"]), (1 / 3, 3, 1.0))
        self.assertEqual(M.score(ds, rows, hits, starts, "tune")[0]["doc_rank"], 3)   # chunk_id 형식 결과도 읽음
        with self.assertRaises(M.MetricError):
            M.score(ds, rows, {"q2": hits["q2"]}, starts, "eval")                    # 검색 결과에 없는 질문
        M.save_scores(ds, name, sc, root=root / "r")
        p = M.update_summary(ds, name, sc, root=root / "r", chunks_root=root / "c")
        M.update_summary(ds, name, sc, root=root / "r", chunks_root=root / "c")      # 같은 줄은 바꿔 씀(중복 없음)
        data = json.loads(p.read_text(encoding="utf-8"))
        self.assertEqual(len(data), 1)
        self.assertEqual((data[0]["questions"], data[0]["ev_mrr10"]), (1, round(1 / 3, 4)))

    def test_checks(self):
        ok = {"qid": "q", "doc_rank": 1, "ev_rank": 1, **{k: 1.0 for k in M.KEYS}}
        M.check_scores([ok])
        for why, bad in (("범위", {**ok, "ev_f1_5": 1.2}), ("문서 못 찾고 근거 F1", {**ok, "doc_hit5": 0.0, "ev_f1_5": 0.3}),
                         ("근거 순위가 문서보다 앞", {**ok, "doc_rank": 3, "ev_rank": 2})):
            with self.subTest(why), self.assertRaises(M.MetricError):
                M.check_scores([bad])


def _word_offsets(t):
    import re
    return [(m.start(), m.end()) for m in re.finditer(r"\S+", t)]


if __name__ == "__main__":
    unittest.main()


class TestMultiSpan(unittest.TestCase):
    """2026-11-09 여러 구간 청크(구조 Ward 표 조각: [머리 행 복사] + 본문 구간): 근거 포함·토큰 세기·단순 재계산 일치."""
    def setUp(self):
        self.starts = {"A": char_starts(1000), "B": char_starts(1000)}
        # 표: 머리 행 [100,110), 행 [300,320) — 근거 묶음 = [머리 행, 행]
        self.q = Q([(100, 110), (300, 320)], [[0, 1]])

    def test_header_copy_counts_as_contained(self):
        one = M.score_question(self.q, [("A", 290, 400)], self.starts)                  # 행만(머리 행 없음) → 못 담음
        multi = M.score_question(self.q, [("A", [(100, 110), (290, 400)])], self.starts)  # 머리 행 복사 + 행 → 담음
        self.assertEqual(one["ev_mrr10"], 0.0)
        self.assertEqual(multi["ev_mrr10"], 1.0)
        self.assertEqual(multi["top5_tokens"], 10 + 110)                                  # 복사한 머리 행 토큰도 가져온 양
        self.assertEqual(multi["ev_r5"], 1.0)

    def test_single_span_same_as_tuple(self):
        a = M.score_question(self.q, [("A", 50, 350), ("B", 0, 10)], self.starts)
        b = M.score_question(self.q, [("A", [(50, 350)]), ("B", [(0, 10)])], self.starts)
        self.assertEqual(a, b)

    def test_naive_matches(self):
        from rag import experiment as X
        rng = np.random.default_rng(0)
        for _ in range(200):
            top = []
            for _ in range(int(rng.integers(1, 12))):
                d = "A" if rng.random() < 0.7 else "B"
                s = int(rng.integers(0, 900)); e = s + int(rng.integers(1, 100))
                sp = [(s, e)]
                if rng.random() < 0.4:
                    hs = int(rng.integers(0, 900)); sp = [(hs, hs + int(rng.integers(1, 30)))] + sp
                top.append((d, sp))
            x = M.score_question(self.q, top, self.starts)
            y = X.naive_score(self.q, top, self.starts)
            for k in M.KEYS:
                self.assertAlmostEqual(x[k], y[k], places=12)

    def test_row_spans(self):
        self.assertEqual(C.row_spans({"start": 5, "end": 9}), [(5, 9)])
        self.assertEqual(C.row_spans({"start": 5, "end": 9, "copies": [[1, 3]]}), [(1, 3), (5, 9)])
