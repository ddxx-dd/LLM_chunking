"""src/bench: 공식 함수(HiChunk 그대로)·제목 구조·Qasper 정답 규칙. 모델 없이."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bench import data as D, hichunk_official as H  # noqa: E402


class Tok:
    def encode(self, text, add_special_tokens=True):
        return ([-1] if add_special_tokens else []) + [ord(c) for c in text]

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i) for i in ids if i >= 0)


class TestOfficial(unittest.TestCase):
    def test_evidence_recall(self):
        ctx = "The model, trained on X.It works well."
        self.assertEqual(H.cal_evidence_recall("the Model trained on x", ctx), 1.0)        # 소문자·문장부호·관사 무시
        self.assertEqual(H.evidence_recall("HiCBench", ["Trained on X. It works well."], ctx), 1.0)   # '. ' → '.'
        self.assertAlmostEqual(H.evidence_recall("HiCBench", ["trained on X", "absent sentence here"], ctx),
                               len("trained on X") / (len("trained on X") + len("absent sentence here")), places=6)
        self.assertEqual(H.evidence_recall("qasper_all", ["The model trained on X. Missing part."], ctx),
                         len("The model trained on X.") / (len("The model trained on X.") + len("Missing part.")))

    def test_fixed200_words_and_join(self):
        text = "One two three. Four five six. Seven eight nine."
        self.assertEqual(H.split_long_sentence(text, 6, "x"), ["One two three.Four five six.", "Seven eight nine."])  # 공백 없이 이음
        self.assertEqual(H.get_word_list("Hello, world-wide 2024!"), ["hello", "world", "wide", "2024"])

    def test_tree_chunk_retrieval(self):
        ctx, _ = H.tree_chunk_retrieval(["aaaa", "bbbb", "cccc"], [2, 2, 0, 1], Tok(), 8)
        self.assertEqual(ctx, "cccc\n\na")                                               # 중복 건너뜀, 시작 토큰이 1칸 차지 → 8토큰 = 7글자
        self.assertEqual(H.qa_f1_score("The cat sat", "a cat sat down"), 2 * (2 / 2) * (2 / 3) / ((2 / 2) + (2 / 3)))


class TestData(unittest.TestCase):
    def test_srec_of(self):
        t = "Title\n# Intro\ntext\n## Sub part\nmore\n#nospace\n# " + "x" * 200 + "\n"
        s = D.srec_of(t)
        self.assertEqual([(t[h["start"]:h["end"]], h["level"]) for h in s["headings"]], [("# Intro", 1), ("## Sub part", 2)])

    def test_qasper_answer(self):
        base = {"free_form_answer": "", "extractive_spans": [], "yes_no": None}
        self.assertEqual(D.qasper_answer({**base, "free_form_answer": "abc"}), "abc")
        self.assertEqual(D.qasper_answer({**base, "extractive_spans": ["a", "b"]}), "a, b")
        self.assertEqual(D.qasper_answer({**base, "yes_no": False}), "No")
        self.assertEqual(D.evidence_key("qasper_dev"), "evidences_first")
        self.assertEqual(D.evidence_key("hicbench"), "evidences")


if __name__ == "__main__":
    unittest.main()
