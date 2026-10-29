"""rag: 데이터셋 입구(가짜 폴더로, 모델 없이)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag import datasets as D  # noqa: E402

TEXT = "첫 문단이다.\n\n표 제목\n| 구 분 | 값 |\n| 시장 | 10 |\n\n끝 문단."


def _q(qid, spans, texts, groups, split="eval", excluded=False, doc="d1"):
    return {"qid": qid, "question": "?", "answer": "!", "doc_id": doc, "qtype": "text", "split": split, "excluded": excluded,
            "evidence": {"kind": "sentences", "text": texts, "spans": spans, "groups": groups}}


class TestDatasets(unittest.TestCase):
    def make(self, qs, manifest=None, docs=None):
        root = Path(tempfile.mkdtemp())
        (root / "clean" / "x").mkdir(parents=True)
        (root / "qa").mkdir()
        (root / "man").mkdir()
        for d, t in (docs or {"d1": TEXT, "d2": "다른 글."}).items():
            (root / "clean" / "x" / f"{d}.json").write_text(json.dumps({"doc_id": d, "lang": "ko", "text": t}), encoding="utf-8")
            (root / "clean" / "x" / f"{d}.dropped.json").write_text("[]", encoding="utf-8")
        (root / "qa" / "x.jsonl").write_text("".join(json.dumps(q) + "\n" for q in qs), encoding="utf-8")
        if manifest is not None:
            (root / "man" / "x.json").write_text(json.dumps(manifest), encoding="utf-8")
        return lambda: D.load("x", root / "clean", root / "qa", root / "man")

    def test_load_filters_and_splits(self):
        H, R = "| 구 분 | 값 |", "| 시장 | 10 |"
        h, r = TEXT.index(H), TEXT.index(R)
        qs = [_q("a", [[0, 7]], ["첫 문단이다."], [[0]], "tune"),
              _q("b", [[h, h + len(H)], [r, r + len(R)]], [H, R], [[0, 1]]),
              _q("d", [[0, 7], [h, h + len(H)], [r, r + len(R)]], ["첫 문단이다.", H, R], [[0], [1, 2], [1, 2]]),   # 머리 행 함께 씀
              _q("c", [], [], [], None, excluded="이유"),
              _q("e", [], [], [], None, excluded=True)]
        ds = self.make(qs)()
        self.assertEqual((ds.lang, sorted(ds.docs)), ("ko", ["d1", "d2"]))      # .dropped.json은 문서가 아님
        self.assertEqual([q.qid for q in ds.questions("tune")], ["a"])
        self.assertEqual([q.qid for q in ds.questions("eval")], ["b", "d"])
        self.assertEqual(ds.questions("eval")[0].evidence, [(h, h + len(H)), (r, r + len(R))])
        self.assertEqual(ds.questions("eval")[0].groups, [[0, 1]])

    def test_corpus_excluded(self):
        ds = self.make([_q("a", [[0, 7]], ["첫 문단이다."], [[0]])], manifest=[{"doc_id": "d2", "corpus_excluded": "같은 파일"}])()
        self.assertEqual(sorted(ds.docs), ["d1"])
        self.assertEqual(ds.corpus_excluded, {"d2": "같은 파일"})
        with self.assertRaises(ValueError):           # 정답 문서를 코퍼스에서 뺀 경우
            self.make([_q("a", [[0, 4]], ["다른 글."], [[0]], doc="d2")], manifest=[{"doc_id": "d2", "corpus_excluded": "x"}])()

    def test_checks(self):
        with self.assertRaises(ValueError):           # 위치 글 ≠ 근거 글
            self.make([_q("a", [[0, 7]], ["끝 문단."], [[0]])])()
        with self.assertRaises(ValueError):           # 문서 밖 위치
            self.make([_q("a", [[0, 999]], ["첫"], [[0]])])()
        with self.assertRaises(ValueError):           # 묶음이 근거를 다 덮지 않음
            self.make([_q("a", [[0, 7]], ["첫 문단이다."], [])])()
        ds = self.make([_q("a", [[0, 7]], ["첫  문단 이다."], [[0]])])()   # 공백 차이는 같은 글
        self.assertEqual(len(ds.qs), 1)


if __name__ == "__main__":
    unittest.main()
