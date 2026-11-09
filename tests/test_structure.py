"""preprocess.structure: Docling 블록 → clean_text 위치(제목·표·캡션)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from preprocess import structure as S  # noqa: E402

TEXT = ("Intro text here.\n\nMethods\n\nWe did things , really.\n\nTable 1: Results of runs\n\n"
        "| A | B |\n| - | - |\n| 1 | 2 |\n| 3 | 4 |\n\nMethods again in body.\n\nResults\n\nDone.")


def meta(blocks):
    return {"doc_id": "d", "blocks": [{"id": f"b{i}", **b} for i, b in enumerate(blocks)]}


class TestStructure(unittest.TestCase):
    def test_keyed_positions(self):
        k, pos = S.keyed("A b, c!")
        self.assertEqual(k, "abc")
        self.assertEqual([("A b, c!")[i] for i in pos], ["A", "b", "c"])

    def test_heading_line_start_and_order(self):
        m = meta([{"type": "heading", "level": 1, "text": "Methods"}, {"type": "paragraph", "text": "x"},
                  {"type": "heading", "level": 1, "text": "Results"}])
        rec, st, miss = S.locate(m, TEXT)
        S.check(rec, TEXT)
        self.assertEqual([TEXT[h["start"]:h["end"]] for h in rec["headings"]], ["Methods", "Results"])
        self.assertTrue(all(h["own_line"] for h in rec["headings"]))
        self.assertEqual(st["heading_found"], 2)

    def test_heading_not_matched_mid_line(self):
        m = meta([{"type": "heading", "level": 2, "text": "again"}])        # 'again'은 줄 중간에만 있음
        rec, st, miss = S.locate(m, TEXT)
        self.assertEqual(rec["headings"], [])
        self.assertEqual(miss[0]["type"], "heading")

    def test_punctuation_spacing_ignored(self):
        m = meta([{"type": "heading", "level": 2, "text": "We did things, really ."}])
        rec, _, _ = S.locate(m, TEXT)
        self.assertEqual(len(rec["headings"]), 1)
        self.assertFalse(rec["headings"][0]["own_line"] is None)

    def test_table_rows_and_caption(self):
        m = meta([{"type": "paragraph", "role": "caption", "for": "b1", "text": "Table 1: Results of runs"},
                  {"type": "table", "text": "| A | B |\n| - | - |\n| 1 | 2 |\n| 3 | 4 |"}])
        rec, st, _ = S.locate(m, TEXT)
        S.check(rec, TEXT)
        t = rec["tables"][0]
        self.assertEqual(TEXT[t["header"][0]:t["header"][1]], "| A | B |")
        self.assertEqual([TEXT[s:e] for s, e in t["rows"]], ["| 1 | 2 |", "| 3 | 4 |"])
        self.assertEqual(len(t["sep"]), 1)
        self.assertEqual(TEXT[t["caption"]["start"]:t["caption"]["end"]], "Table 1: Results of runs")
        self.assertTrue(t["caption"]["adjacent"])

    def test_table_modified_cells_still_match_and_missing_table(self):
        m = meta([{"type": "table", "text": "| A  | B |\n| - | - |\n| 1 | 2 |\n| 3 | 4 |"},
                  {"type": "table", "text": "| totally | different | reference | table |"}])
        rec, st, miss = S.locate(m, TEXT)
        self.assertEqual(st["table_found"], 1)
        self.assertEqual(miss[0]["type"], "table")

    def test_toc_does_not_steal_later_headings(self):
        text = "Contents\n\n1 Intro 2 Method\n\nIntro\n\nbody a\n\nMethod\n\nbody b\n\nIntro to results\n\nend"
        m = meta([{"type": "heading", "level": 1, "text": "Intro"}, {"type": "heading", "level": 1, "text": "Method"}])
        rec, st, _ = S.locate(m, text)
        S.check(rec, text)
        self.assertEqual([text[h["start"]:h["end"]] for h in rec["headings"]], ["Intro", "Method"])
        self.assertEqual(rec["headings"][0]["start"], text.index("Intro\n\nbody"))     # 목차 줄 중간 'Intro'가 아님

    def test_lis_pick(self):
        cand = [(0, 50, 55), (0, 5, 9), (1, 30, 35), (2, 10, 12), (2, 40, 44)]
        self.assertEqual(S.lis_pick(cand), [(0, 5, 9), (1, 30, 35), (2, 40, 44)])

    def test_heading_not_in_table_and_long_heading_skipped(self):
        text = "Intro\n\n| Intro | x |\n| - | - |\n| a | b |\n\nbody"
        m = meta([{"type": "heading", "level": 1, "text": "Intro"}, {"type": "heading", "level": 1, "text": "x" * 200}])
        rec, st, _ = S.locate(m, text)
        self.assertEqual([h["start"] for h in rec["headings"]], [0])
        self.assertEqual(st["heading_too_long"], 1)

    def test_two_adjacent_tables_split(self):
        text = "| A | B |\n| - | - |\n| 1 | 2 |\n| C | D |\n| - | - |\n| 3 | 4 |"
        runs = S.table_runs(text)
        self.assertEqual([text[r["start"]:r["end"]] for r in runs], ["| A | B |\n| - | - |\n| 1 | 2 |", "| C | D |\n| - | - |\n| 3 | 4 |"])

    def test_nfkc_math_letters(self):
        self.assertEqual(S.keyed("\U0001d706 x")[0], S.keyed("λ x")[0])


if __name__ == "__main__":
    unittest.main()
