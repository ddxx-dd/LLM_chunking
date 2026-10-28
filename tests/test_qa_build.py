"""qa_build: 근거 후보·표 머리 행 규칙·원문 위치(모델 없이)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qa_build import evidence as E  # noqa: E402

TABLE = "국가별 현황\n| 구 분 | China | India |\n| - | - | - |\n| 시장규모 | 2,010조원 | 71 조원 |\n| 성장률 | 14.3% | 49.9% |"


class TestEvidence(unittest.TestCase):
    def test_candidates_table_kinds(self):
        c = E.candidates([(TABLE, 3)])
        self.assertEqual([x["kind"] for x in c], ["caption", "header", "row", "row"])
        self.assertTrue(all(x["table"] == 3 for x in c))

    def test_header_rule_and_groups(self):
        c = E.candidates([("중국이 가장 크다. 인도가 가장 작다.", 0), (TABLE, 1)])
        ids, groups, added = E.with_headers(c, [1, 5])               # 문장 1 + 시장규모 행(5)
        self.assertEqual((ids, groups, added), ([1, 4, 5], [[1], [4, 5]], [4]))
        ids, groups, added = E.with_headers(c, [4, 5])               # 머리 행을 Gemma가 직접 고른 경우: 묶음 하나, 추가 없음
        self.assertEqual((groups, added), ([[4, 5]], []))

    def test_locate_ignores_space_only(self):
        text = "혈액응고장애에 의한 뇌출혈이 1 6예 중\n1 0예로 6 2 . 5 %"
        s, e = E.locate(text, "1 6예 중 1 0예로")
        self.assertEqual(text[s:e], "1 6예 중\n1 0예로")
        self.assertIsNone(E.locate(text, "16예 중 11예로"))

    def test_parse(self):
        self.assertEqual(E.parse('```json\n{"1": [3, 5], "2": "[7]"}\n```', 6), {3, 5})
        self.assertIsNone(E.parse("모르겠습니다", 6))


    def test_support_in_table_cell(self):
        doc = {"text": "Intro text.\n\n" + TABLE, "paras": []}
        rec = E.from_support(doc, "2,010조원 | 71 조원")                      # 표 셀 일부만 인용한 support
        self.assertEqual(rec["evidence"], ["| 구 분 | China | India |", "| 시장규모 | 2,010조원 | 71 조원 |"])
        self.assertEqual((rec["groups"], rec["added_header"], rec["not_located"]), ([[0, 1]], [0], 0))
        self.assertEqual(E.from_support(doc, "Intro text.")["evidence"], ["Intro text."])

    def test_covers(self):
        text = "A one. B two. C three."
        self.assertTrue(E.covers(text, [E.locate(text, "A one. B two.")], "B two."))
        self.assertFalse(E.covers(text, [E.locate(text, "A one.")], "B two."))


if __name__ == "__main__":
    unittest.main()
