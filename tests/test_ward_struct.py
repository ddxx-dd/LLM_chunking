"""experiments/chunking/ward_struct.py: 구조 단위(표·캡션·제목)와 구조판 정확한 Ward(가짜 토큰 = 낱말)."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments/chunking"))
import ward_struct as W  # noqa: E402
from preprocess import structure as S  # noqa: E402


def count_words(texts):
    return [len(t.split()) for t in texts]


def doc(n_rows):
    rows = "\n".join(f"| r{k} a | r{k} b |" for k in range(n_rows))
    text = f"Intro para one two.\n\nMethods\n\nBody text here now.\n\nTable 1: Cap words\n\n| H1 | H2 |\n| - | - |\n{rows}\n\nEnd para."
    meta = {"doc_id": "d", "blocks": [
        {"id": "b0", "type": "heading", "level": 1, "text": "Methods"},
        {"id": "b1", "type": "paragraph", "role": "caption", "for": "b2", "text": "Table 1: Cap words"},
        {"id": "b2", "type": "table", "text": f"| H1 | H2 |\n| - | - |\n{rows}"}]}
    rec, _, _ = S.locate(meta, text)
    return text, rec


class TestStructUnits(unittest.TestCase):
    def test_small_table_one_unit_with_caption(self):
        text, rec = doc(3)
        us = W.struct_units(text, rec, count_words, "en", 60)
        W.check_units(text, rec, us, 60)
        tab = [u for u in us if u.get("table")]
        self.assertEqual(len(tab), 1)
        self.assertTrue(text[tab[0]["main"][0]:].startswith("Table 1: Cap words"))
        self.assertTrue(any(u["head"] and u["glued_head"] for u in us))            # 'Methods' + 다음 문단이 한 단위

    def test_big_table_pieces_with_copies(self):
        text, rec = doc(30)                                                          # 표 ≈ 140 낱말 > θ 40
        us = W.struct_units(text, rec, count_words, "en", 40)
        W.check_units(text, rec, us, 40)
        tab = [u for u in us if u.get("table")]
        self.assertGreater(len(tab), 2)
        self.assertFalse(tab[0]["copies"])                                           # 첫 조각은 원문 그대로(캡션 + 머리 행 포함)
        for u in tab[1:]:
            self.assertEqual([text[a:b] for a, b in u["copies"]], ["Table 1: Cap words", "| H1 | H2 |"])
            self.assertLessEqual(u["tok"], 40)
        rows_covered = "".join(text[u["main"][0]:u["main"][1]] for u in tab)
        for k in range(30):
            self.assertEqual(rows_covered.count(f"| r{k} a |"), 1)                  # 행이 빠지거나 두 번 나오지 않음

    def test_dp_struct_brute_force(self):
        rng = np.random.default_rng(0)
        for _ in range(150):
            n = int(rng.integers(1, 9))
            V = rng.normal(size=(n, 4)); V /= np.linalg.norm(V, axis=1, keepdims=True)
            tok = [int(x) for x in rng.integers(1, 8, size=n)]
            th, lam = int(rng.integers(6, 25)), float(rng.uniform(0, 3))
            w = [float(rng.choice([1.0, 0.5])) for _ in range(n)]
            so = [bool(rng.random() < 0.25) for _ in range(n)]
            got = W.dp_struct(tok, V, th, lam, w, so)

            def cost(segs):
                c = 0.0
                for i, j in segs:
                    m = np.asarray(tok[i:j], float); mu = (m[:, None] * V[i:j]).sum(0) / m.sum()
                    c += float((m * ((V[i:j] - mu) ** 2).sum(1)).sum()) + lam * w[i]
                return c
            best = None
            for mask in range(1 << (n - 1)):
                cuts = [0] + [k + 1 for k in range(n - 1) if mask >> k & 1] + [n]
                segs = list(zip(cuts, cuts[1:]))
                if any(j - i > 1 and sum(tok[i:j]) > th for i, j in segs) or any(so[k] for i, j in segs for k in range(i + 1, j)):
                    continue
                c = cost(segs); best = c if best is None else min(best, c)
            self.assertAlmostEqual(cost(got), best, places=7)
            self.assertFalse(any(so[k] for i, j in got for k in range(i + 1, j)))

    def test_chunks_text_and_cover(self):
        text, rec = doc(30)
        us = W.struct_units(text, rec, count_words, "en", 40)
        V = np.random.default_rng(1).normal(size=(len(us), 5)); V /= np.linalg.norm(V, axis=1, keepdims=True)
        rg = W.dp_struct([u["tok"] for u in us], V, 40, 3.0, [0.5 if u["head"] else 1 for u in us], [bool(u["copies"]) for u in us])
        chs = W.chunks_of(text, us, rg)
        W.check_chunks(text, rec, us, rg, chs)
        self.assertTrue(any(c["copies"] for c in chs))


if __name__ == "__main__":
    unittest.main()
