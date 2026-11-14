"""rag.chunks: 위치 붙이기·검사(함정 사례), 진짜 청커 4종, 저장·건너뛰기·이어 하기(가짜 임베딩·가짜 토큰 세기, 모델 없이)."""
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag import chunks as C  # noqa: E402
from rag.datasets import Dataset  # noqa: E402


def fake_encode(texts):
    out = []
    for t in texts:
        seed = int(hashlib.md5(t.encode("utf-8")).hexdigest()[:8], 16)
        v = np.random.default_rng(seed).normal(size=16)
        out.append(v / np.linalg.norm(v))
    return np.asarray(out, np.float32).reshape(len(out), 16)


def fake_count(texts):
    return [len(t.split()) for t in texts]


DOC_EN = ("Introduction\nThe cat sat on the mat. The cat sat on the mat. Dogs bark at night.\n\n"
          "Results  are  shown below.\nTable 1: scores\n| model | F1 |\n| - | - |\n| A | 0.5 |\n| B | 0.7 |\n\n"
          "The cat sat on the mat. Birds sing in the morning. Fish swim in the sea. It rains often in spring.\n\n"
          "$$ x = y + 1 $$\n\nConclusion\nWe find that cats like mats. Further work is needed.   \n")
DOC_KO = "서론\n고양이가 매트 위에 앉았다. 개는 밤에 짖는다.\n\n결과는 아래와 같다.\n| 구 분 | 값 |\n| 시장 | 10 |\n\n고양이가 매트 위에 앉았다. 끝."


class TestAlign(unittest.TestCase):
    def test_repeated_sentences_get_their_own_place(self):
        text = "A b c.\n\nA b c.\n\nA b c."
        spans, amb = C.align(text, ["A b c.", "A b c.", "A b c."])
        self.assertEqual(spans, [(0, 6), (8, 14), (16, 22)])
        C.check(text, spans, ["A b c."] * 3)

    def test_whitespace_changed_chunks(self):
        text = "  First para.\n\nSecond  para\nline two.\n\n\nThird. "
        semantic_like = ["First para. Second para line two.", "Third."]          # 빈 줄·줄바꿈 → 공백
        spans, _ = C.align(text, semantic_like)
        self.assertEqual([text[s:e] for s, e in spans], ["First para.\n\nSecond  para\nline two.", "Third."])
        C.check(text, spans, semantic_like)
        recursive_like = ["First para.", "Second  para\nline two.", "Third."]     # 앞뒤 공백 지움
        spans, _ = C.align(text, recursive_like)
        C.check(text, spans, recursive_like)
        self.assertEqual(text[spans[1][0]:spans[1][1]], recursive_like[1])

    def test_bad_chunks_raise(self):
        text = "One two.\n\nThree four.\n\nFive six."
        cases = {"글자 바뀜": ["One two.", "Three f0ur.", "Five six."],
                 "가운데 빠짐": ["One two.", "Five six."],
                 "순서 바뀜": ["Three four.", "One two.", "Five six."],
                 "끝 빠짐": ["One two.", "Three four."],
                 "빈 청크": ["One two.", "  ", "Three four.", "Five six."],
                 "겹침(겹침 0 설정)": ["One two. Three", "Three four.", "Five six."]}
        for why, pieces in cases.items():
            with self.subTest(why), self.assertRaises(C.ChunkError):
                C.align(text, pieces)

    def test_overlap_mode(self):
        text = "abc def ghi jkl"
        pieces = ["abc def ghi", "ghi jkl"]
        spans, amb = C.align(text, pieces, overlap=True)
        self.assertEqual(spans, [(0, 11), (8, 15)])
        C.check(text, spans, pieces, overlap=True)
        with self.assertRaises(C.ChunkError):                     # 앞 청크 밖에서 시작(사이가 빔)
            C.align("abc def ghi jkl mno", ["abc def", "jkl mno"], overlap=True)

    def test_check_is_independent(self):
        text = "One two.\n\nThree four."
        good = [(0, 8), (10, 21)]
        C.check(text, good, ["One two.", "Three four."])
        bad = {"한 글자 밀림": [(1, 8), (10, 21)], "끝이 공백": [(0, 9), (10, 21)], "겹침": [(0, 8), (6, 21)],
               "사이 빠짐": [(0, 3), (10, 21)], "앞 빠짐": [(4, 8), (10, 21)], "문서 밖": [(0, 8), (10, 99)]}
        for why, spans in bad.items():
            with self.subTest(why), self.assertRaises(C.ChunkError):
                C.check(text, spans, [text[s:e] if e <= len(text) else "x" for s, e in spans])
        with self.assertRaises(C.ChunkError):                     # 위치는 맞는데 청크 글이 다름
            C.check(text, good, ["One two.", "Three five."])


class TestRealChunkers(unittest.TestCase):
    CONFIGS = [("fixed", {"chunk_size": 40}), ("fixed", {"chunk_size": 7}), ("recursive", {"chunk_size": 60}),
               ("semantic", {"percentile": 50}), ("semantic", {"percentile": 95}),
               ("semantic_ward", {"lam": 5}), ("paragraph", {"theta": 12}),
               ("fixed", C.LANGCHAIN_DEFAULTS["fixed"] | {"chunk_size": 80, "chunk_overlap": 30}), ("recursive", C.LANGCHAIN_DEFAULTS["recursive"] | {"chunk_size": 80, "chunk_overlap": 20})]

    def test_all_chunkers_pass_checks(self):
        for doc, lang in ((DOC_EN, "en"), (DOC_KO, "ko")):
            for chunker, params in self.CONFIGS:
                with self.subTest(chunker=chunker, params=params, lang=lang):
                    rows, _ = C.chunk_doc(doc, chunker, params, lang, fake_encode, fake_count, "d")
                    self.assertTrue(rows)
                    for r in rows:
                        self.assertEqual("".join(doc[r["start"]:r["end"]].split()), "".join(r["text"].split()))
                        self.assertEqual(r["n_tokens"], len(r["text"].split()))
                    if chunker in ("fixed", "recursive"):   # 이 둘은 청크 안 공백도 원문 그대로
                        self.assertTrue(all(doc[r["start"]:r["end"]] == r["text"] for r in rows))
                    if not C.overlapping(chunker, params):
                        self.assertTrue(all(a["end"] <= b["start"] for a, b in zip(rows, rows[1:])))

    def test_needs_encode(self):
        with self.assertRaises(ValueError):
            C.split_doc(DOC_EN, "semantic", {}, "en")


class TestConfig(unittest.TestCase):
    def test_names(self):
        self.assertEqual(C.config_name("fixed", {"chunk_size": 1360}), "fixed_c1360")
        self.assertEqual(C.config_name("recursive", {"chunk_size": 4000, "chunk_overlap": 200}), "recursive_c4000_o200")
        self.assertEqual(C.config_name("fixed", C.LANGCHAIN_DEFAULTS["fixed"]), "fixed_c4000_o200_spara")
        self.assertEqual(C.config_name("semantic", {"percentile": 87.5}), "semantic_p87.5")
        self.assertEqual(C.config_name("semantic", {"percentile": 95.0}), "semantic")

    def test_bad_params(self):
        for chunker, params in (("fixed", {}), ("fixed", {"chunk_size": 10, "theta": 3}), ("nope", {}),
                                ("fixed", {"chunk_size": 10, "separator": "|"})):
            with self.subTest(chunker=chunker, params=params), self.assertRaises(ValueError):
                C.config_name(chunker, params)


class TestBuild(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.ds = Dataset("x", "en", {"d1": DOC_EN, "d2": "Short doc. Only two sentences.", "d3": DOC_EN.replace("cat", "fox")}, [])

    def test_build_load_skip(self):
        name = C.build(self.ds, "recursive", {"chunk_size": 60}, count=fake_count, root=self.root, log_every=0)
        rows = C.load_chunks(self.ds, name, root=self.root)
        self.assertEqual({r["doc_id"] for r in rows}, {"d1", "d2", "d3"})
        m = C.meta("x", name, root=self.root)
        self.assertEqual((m["summary"]["chunks"], m["params"]["chunk_overlap"]), (len(rows), 0))
        self.assertFalse(C.paths("x", name, self.root)[2].exists())             # 중간 파일은 지움
        mtime = C.paths("x", name, self.root)[0].stat().st_mtime_ns
        C.build(self.ds, "recursive", {"chunk_size": 60}, count=fake_count, root=self.root)   # 건너뜀
        self.assertEqual(C.paths("x", name, self.root)[0].stat().st_mtime_ns, mtime)
        changed = Dataset("x", "en", {**self.ds.docs, "d2": "Changed doc."}, [])
        with self.assertRaises(C.ChunkError):                                    # 코퍼스가 바뀌면 옛 청크를 읽지 않음
            C.load_chunks(changed, name, root=self.root)
        with self.assertRaises(C.ChunkError):                                    # 같은 이름인데 코퍼스 다름 → 덮어쓰지 않고 멈춤
            C.build(changed, "recursive", {"chunk_size": 60}, count=fake_count, root=self.root)

    def test_resume_from_partial(self):
        p = {"chunk_size": 60}
        name = C.config_name("recursive", p)
        out, meta_path, part = C.paths("x", name, self.root)
        part.parent.mkdir(parents=True)
        header = {"dataset": "x", "chunker": "recursive", "params": C.full_params("recursive", p),
                  "corpus_hash": C.corpus_hash(self.ds.docs), "chunks_version": C.VERSION}
        rows1, _ = C.chunk_doc(DOC_EN, "recursive", p, "en", None, fake_count, "d1")
        rows2, _ = C.chunk_doc(self.ds.docs["d2"], "recursive", p, "en", None, fake_count, "d2")
        with open(part, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"_header": header}) + "\n")
            fh.writelines(json.dumps(r) + "\n" for r in rows1)
            fh.write(json.dumps({"_done": "d1", "n": len(rows1)}) + "\n")
            fh.writelines(json.dumps(r) + "\n" for r in rows2)                 # d2는 완료 표시 없음 → 다시 함
            fh.write('{"chunk_id": "d3#0", "doc_')                               # 끊긴 줄
        seen = []
        real = C.split_doc
        C.split_doc = lambda text, *a, **k: (seen.append(text[:10]), real(text, *a, **k))[1]
        try:
            C.build(self.ds, "recursive", p, count=fake_count, root=self.root, log_every=0)
        finally:
            C.split_doc = real
        self.assertEqual(len(seen), 2)                                           # d2, d3만 다시 청킹
        rows = C.load_chunks(self.ds, name, root=self.root)
        fresh, _ = C.chunk_doc(DOC_EN.replace("cat", "fox"), "recursive", p, "en", None, fake_count, "d3")
        self.assertEqual(rows, rows1 + rows2 + fresh)

    def test_partial_with_wrong_count_is_redone(self):
        p = {"chunk_size": 60}
        name = C.config_name("recursive", p)
        part = C.paths("x", name, self.root)[2]
        part.parent.mkdir(parents=True)
        header = {"dataset": "x", "chunker": "recursive", "params": C.full_params("recursive", p),
                  "corpus_hash": C.corpus_hash(self.ds.docs), "chunks_version": C.VERSION}
        rows1, _ = C.chunk_doc(DOC_EN, "recursive", p, "en", None, fake_count, "d1")
        with open(part, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"_header": header}) + "\n")
            fh.writelines(json.dumps(r) + "\n" for r in rows1[:-1])             # 마지막 청크 줄이 빠졌는데 완료 표시는 있음
            fh.write(json.dumps({"_done": "d1", "n": len(rows1)}) + "\n")
        self.assertEqual(C._read_partial(part, header), {})
        name = C.build(self.ds, "recursive", p, count=fake_count, root=self.root, log_every=0)
        self.assertEqual([r for r in C.load_chunks(self.ds, name, root=self.root) if r["doc_id"] == "d1"], rows1)

    def test_stale_partial_raises(self):
        name = C.config_name("fixed", {"chunk_size": 50})
        part = C.paths("x", name, self.root)[2]
        part.parent.mkdir(parents=True)
        part.write_text(json.dumps({"_header": {"dataset": "x", "old": True}}) + "\n", encoding="utf-8")
        with self.assertRaises(C.ChunkError):
            C.build(self.ds, "fixed", {"chunk_size": 50}, count=fake_count, root=self.root)

    def test_memo_encode(self):
        calls = []
        enc = C.memo_encode(lambda ts: (calls.append(list(ts)), fake_encode(ts))[1])
        a = enc(["x", "y", "x"])
        b = enc(["y", "z"])
        self.assertEqual(calls, [["x", "y"], ["z"]])
        np.testing.assert_array_equal(a[1], b[0])
        np.testing.assert_array_equal(a[0], fake_encode(["x"])[0])


if __name__ == "__main__":
    unittest.main()


class TestBaselineModes(unittest.TestCase):
    """2026-11-11 본 기준선: fixed·recursive 256 bge-m3 토큰(unit token), paragraph 문단 그대로(raw 1)."""

    @classmethod
    def setUpClass(cls):
        try:
            from common.models import make_token_counter
            cls.count = staticmethod(make_token_counter())
        except Exception as e:                       # 토크나이저 캐시가 없으면 건너뜀
            raise unittest.SkipTest(f"bge-m3 토크나이저 없음: {e}")

    def test_names(self):
        self.assertEqual(C.config_name("fixed", {"chunk_size": 256, "unit": "token"}), "fixed_c256_utoken")
        self.assertEqual(C.config_name("recursive", {"chunk_size": 256, "unit": "token"}), "recursive_c256_utoken")
        self.assertEqual(C.config_name("fixed", {"chunk_size": 1360}), "fixed_c1360")         # 옛 이름 그대로
        self.assertEqual(C.config_name("paragraph", {"raw": 1}), "para_r1")
        with self.assertRaises(ValueError):
            C.full_params("fixed", {"chunk_size": 10, "unit": "word"})

    def test_token_modes_cap_and_cover(self):
        doc = (DOC_EN + "\n\n") * 30 + DOC_KO * 10
        for chunker in ("fixed", "recursive"):
            with self.subTest(chunker):
                rows, _ = C.chunk_doc(doc, chunker, {"chunk_size": 40, "unit": "token"}, "en", fake_encode, self.count, "d")
                toks = [r["n_tokens"] for r in rows]
                self.assertLessEqual(max(toks), 40 + (2 if chunker == "fixed" else 0))  # fixed: 경계 토큰이 다시 붙어 ±1~2
                self.assertGreater(sum(toks) / len(toks), 25)
                self.assertTrue(all(a["end"] <= b["start"] for a, b in zip(rows, rows[1:])))
                self.assertEqual("".join("".join(r["text"].split()) for r in rows), "".join(doc.split()))   # 원문 빠짐없이

    def test_fixed_token_ignores_boundaries(self):
        from chunking import fixed
        text = "one two three. four five six.\n\nseven eight nine ten."
        out = fixed.chunk(text, 3, unit="token")
        self.assertEqual("".join("".join(o.split()) for o in out), "".join(text.split()))
        self.assertTrue(all(n <= 4 for n in self.count(out)))

    def test_paragraph_raw(self):
        rows, _ = C.chunk_doc(DOC_EN, "paragraph", {"raw": 1}, "en", fake_encode, self.count, "d")
        self.assertEqual([r["text"] for r in rows], [p.strip() for p in DOC_EN.split("\n\n") if p.strip()])

    def test_recursive_token_zero_token_chars_not_duplicated(self):
        doc = ("exp ( \x12 b2(t) - theta \x13 (x - A)2 + b1(t) ) " * 40).strip()      # bge-m3에서 0토큰인 제어 문자(vectara 실측)
        rows, _ = C.chunk_doc(doc, "recursive", {"chunk_size": 20, "unit": "token"}, "en", fake_encode, self.count, "d")
        self.assertEqual("".join("".join(r["text"].split()) for r in rows), "".join(doc.split()))
