"""chunking: 문장 분리와 청커(fixed, recursive, semantic, semantic_ward, paragraph, section_struct, lumberchunker; 모델 없이 가짜 임베딩으로 돈다)."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from chunking import units as U  # noqa: E402
from chunking import fixed, lumberchunker, paragraph, recursive, semantic, semantic_ward  # noqa: E402
from chunking.sentences import split_text, split_units  # noqa: E402

NS = lambda t: "".join(t.split())
TOPICS = {"cat": 0, "dog": 0, "pet": 0, "stock": 1, "market": 1, "price": 1, "rain": 2, "cloud": 2}


def fake_encode(texts):
    """주제 낱말 수를 센 벡터 + 문장마다 고정된 작은 잡음(길이 1). 주제가 같으면 코사인이 높고, 같은 주제 안에서도 조금씩 다르다."""
    out = []
    for t in texts:
        v = np.full(8, 0.05)
        for w in t.lower().replace(".", " ").split():
            if w in TOPICS:
                v[TOPICS[w]] += 1
        rng = np.random.default_rng(sum(map(ord, t)))
        v[4:] += rng.uniform(0, 0.25, 4)
        out.append(v / np.linalg.norm(v))
    return np.asarray(out, dtype=np.float32)


def count_words(texts):
    return [len(t.split()) for t in texts]


PETS = "The cat is a pet. A dog is a pet too. My cat and dog play. Every pet needs care."
MARKET = "The stock market fell today. Stock price moves daily. The market price rose again."


class TestSentences(unittest.TestCase):
    def test_paragraph_heading_table_formula(self):
        text = "I. INTRODUCTION\nGames model agents. They act.\n\n| a | b |\n| - | - |\n| 1 | 2 |\n\n$$ x = 1 $$\n\nWe stop here."
        self.assertEqual(split_units(text), [("sentence", "I. INTRODUCTION"), ("sentence", "Games model agents."), ("sentence", "They act."),
                                             ("table", "| a | b |\n| - | - |\n| 1 | 2 |"), ("formula", "$$ x = 1 $$"), ("sentence", "We stop here.")])

    def test_blank_line_is_boundary(self):
        # 라이브러리만 쓰면 빈 줄을 넘어 '… plans This work was supported …'가 한 문장이 됐다
        self.assertEqual(split_text("each robot typically plans\n\nThis work was supported by ONR."),
                         ["each robot typically plans", "This work was supported by ONR."])

    def test_title_lines_kept_apart(self):
        # HotpotQA 원문: 'Passage 1:', 문서 제목이 본문 첫 문장에 붙었다
        self.assertEqual(split_text("Passage 1:\nTrusty system (prison)\nThe trusty system was a penitentiary system."),
                         ["Passage 1:", "Trusty system (prison)", "The trusty system was a penitentiary system."])

    def test_wrapped_lines_joined(self):
        # NarrativeQA 원문: 한 줄 약 70자로 접힌 줄은 이어서 문장을 나눈다
        out = split_text("Has he any objection to make to them which would justify him in\noverturning them? Was he not brought up\nby them?")
        self.assertEqual(out, ["Has he any objection to make to them which would justify him in overturning them?", "Was he not brought up by them?"])

    def test_text_preserved(self):
        text = "Title line\nBody one. Body two.\n\n| t | u |\n| - | - |\n\nLast para."
        self.assertEqual(NS("".join(split_text(text))), NS(text))


class TestFixedRecursive(unittest.TestCase):
    def test_fixed_characters(self):
        text = PETS + "\n\n" + MARKET
        out = fixed.chunk(text, chunk_size=40)
        self.assertTrue(all(len(c) <= 40 for c in out))
        self.assertEqual(NS("".join(out)), NS(text))

    def test_recursive_default(self):
        text = PETS + "\n\n" + MARKET
        out = recursive.chunk(text, chunk_size=90)
        self.assertTrue(all(len(c) <= 90 for c in out))
        self.assertEqual(out[0], PETS[:out[0].__len__()])


class TestSemantic(unittest.TestCase):
    def test_splits_at_topic_change(self):
        out = semantic.chunk(PETS + " " + MARKET, fake_encode, breakpoint_threshold_amount=80)
        self.assertEqual(len(out), 2)
        self.assertTrue(out[0].endswith("Every pet needs care.") and out[1].startswith("The stock market"))


class TestUnits(unittest.TestCase):
    PARAS = ["The cat is a pet.", "A dog is a pet too.", "My cat and dog play.", "Every pet needs care.",
             "The stock market fell today.", "Stock price moves daily.", "The market price rose again."]

    def test_big_paragraph_split_into_lines_then_sentences(self):
        big = "Section title\n" + " ".join(self.PARAS)                     # 한 문단, 32낱말
        units = [u for u, _ in U.make_units(big + "\n\nShort end.", count_words, theta=20)]
        self.assertEqual(units, ["Section title"] + self.PARAS + ["Short end."])
        small = U.make_units(big, count_words, theta=100)
        self.assertEqual(len(small), 1)                                     # θ 안이면 문단 그대로

    def test_big_table_and_formula_kept_whole(self):
        table = "Table 1\n| a | b |\n| - | - |\n" + "\n".join(f"| cat {k} | dog {k} |" for k in range(10))
        text = "The cat is a pet.\n\n" + table + "\n\n$$ " + "x + " * 20 + "y $$\n\nThe market price rose."
        us = [u for u, _ in U.make_units(text, count_words, theta=15)]
        self.assertIn(table, us)                                             # 보호(옛 규칙): θ를 넘는 표·수식은 한 단위
        self.assertTrue(any(u.startswith("$$") and u.endswith("$$") for u in us))


class TestUnitsNoProtect(unittest.TestCase):
    """protect=False(2026-11-07 본 실험): 표·수식 보호 없이 모든 단위 ≤ θ, 원문 보존."""

    def test_table_split_by_rows_and_long_sentence_cut(self):
        table = "| a | b |\n| - | - |\n" + "\n".join(f"| cat {k} | dog {k} |" for k in range(10))
        long_sent = " ".join(f"word{k}" for k in range(40)) + "."
        text = "The cat is a pet.\n\n" + table + "\n\n" + long_sent
        kept = [u for u, _ in U.make_units(text, count_words, theta=12)]
        self.assertIn(table, kept)                                          # 보호(옛 규칙): 표는 한 단위
        units = [u for u, _ in U.make_units(text, count_words, theta=12, protect=False)]
        self.assertNotIn(table, units)
        self.assertIn("| cat 3 | dog 3 |", units)                          # 표는 행으로
        self.assertTrue(all(t <= 12 for t in count_words(units)))           # 긴 문장도 θ 이하로 잘림
        self.assertEqual(NS("".join(units)), NS(text))
        self.assertEqual(U.unit_starts(text, units)[0], 0)    # 원문 위치로 이어짐(오류 없음)

    def test_chunkers_respect_theta(self):
        table = "| a | b |\n| - | - |\n" + "\n".join(f"| cat {k} | dog {k} |" for k in range(10))
        text = "\n\n".join(TestUnits.PARAS[:3] + [table] + TestUnits.PARAS[3:])
        for name, out in (("paragraph", paragraph.chunk(text, count_words, theta=15, protect=False)),
                          ("ward", semantic_ward.chunk(text, fake_encode, count_words, theta=15, protect=False))):
            with self.subTest(name):
                self.assertTrue(all(t <= 15 for t in count_words(out)), name)
                self.assertEqual(NS("".join(out)), NS(text))


class TestSemanticWardDP(unittest.TestCase):
    """2026-11-09 본 방식: 정확한 Ward(min Σ[SSE + λ], θ 상한) = 완전 탐색 최솟값."""

    @staticmethod
    def cost(rg, toks, emb, lam):
        m = np.asarray(toks, float)
        out = 0.0
        for i, j in rg:
            mu = (m[i:j, None] * emb[i:j]).sum(0) / m[i:j].sum()
            out += float((m[i:j] * ((emb[i:j] - mu) ** 2).sum(1)).sum()) + lam
        return out

    def test_equals_brute_force(self):
        rng = np.random.default_rng(0)
        for _ in range(150):
            n = int(rng.integers(1, 10))
            emb = rng.normal(size=(n, 5)); emb /= np.linalg.norm(emb, axis=1, keepdims=True)
            toks = [int(x) for x in rng.integers(1, 9, size=n)]
            theta, lam = int(rng.integers(8, 30)), float(rng.uniform(0, 3))
            got = semantic_ward.dp_ranges(toks, emb, theta, lam)
            semantic_ward.check_dp(toks, got, theta)
            best = None
            for mask in range(1 << (n - 1)):
                cuts = [0] + [k + 1 for k in range(n - 1) if mask >> k & 1] + [n]
                segs = list(zip(cuts, cuts[1:]))
                if any(j - i > 1 and sum(toks[i:j]) > theta for i, j in segs):
                    continue
                c = self.cost(segs, toks, emb, lam)
                best = c if best is None else min(best, c)
            self.assertAlmostEqual(self.cost(got, toks, emb, lam), best, places=7)
            self.assertEqual(got, semantic_ward.dp_ranges(toks, emb, theta, lam))   # 결정적

    def test_lambda_monotone_count(self):
        rng = np.random.default_rng(1)
        emb = rng.normal(size=(60, 6)); emb /= np.linalg.norm(emb, axis=1, keepdims=True)
        toks = [int(x) for x in rng.integers(1, 30, size=60)]
        counts = [len(semantic_ward.dp_ranges(toks, emb, 200, lam)) for lam in (0.01, 0.1, 1, 5, 20, 100, 1000)]
        self.assertEqual(counts, sorted(counts, reverse=True))                          # λ가 커지면 청크 수는 늘지 않음

    def test_chunk_and_registry(self):
        from rag import chunks as C
        text = "\n\n".join(TestUnits.PARAS * 3)
        out = semantic_ward.chunk(text, fake_encode, count_words, theta=60, protect=False, lam=2.0)
        self.assertEqual(NS("".join(out)), NS(text))
        self.assertTrue(all(t <= 60 for t in count_words(out)))
        self.assertEqual(C.config_name("semantic_ward", {"theta": 1024, "lam": 67.32, "protect": 0}), "ward_t1024_l67.32_pr0")
        self.assertEqual(C.config_name("semantic_ward", {"theta": 1024, "size": 509, "protect": 0}), "ward_t1024_s509_pr0")


class TestSemanticWardKcut(unittest.TestCase):
    """2026-11-08 본 방식: Ward 트리를 개수로 자르기(size → k = round(토큰 / size)), θ는 안전 상한."""

    def test_k_chunks_and_prefix_of_old_merges(self):
        rng = np.random.default_rng(0)
        for _ in range(200):
            n = int(rng.integers(1, 30))
            emb = rng.normal(size=(n, 6)); emb /= np.linalg.norm(emb, axis=1, keepdims=True)
            toks = [int(x) for x in rng.integers(1, 40, size=n)]
            theta, k = int(rng.integers(40, 200)), int(rng.integers(1, n + 1))
            old = semantic_ward.merge_ranges(toks, emb, theta)
            new = semantic_ward.merge_ranges(toks, emb, theta, k)
            semantic_ward.check_kcut(toks, new, theta, k)
            self.assertEqual(len(new), max(k, len(old)))                    # k개, θ 때문에 못 줄이면 옛 결과와 같은 개수
            self.assertTrue({i for i, _ in old} <= {i for i, _ in new})    # 옛 병합의 앞 단계(트리를 k개로 자른 것)

    def test_chunk_size_mode(self):
        text = "\n\n".join(TestUnits.PARAS * 3)
        out, us, ranges = semantic_ward.chunk(text, fake_encode, count_words, theta=60, return_ranges=True, protect=False, size=20)
        k = semantic_ward.n_chunks(count_words(us), 20)
        self.assertEqual(len(ranges), k)
        self.assertEqual(NS("".join(out)), NS(text))
        old = semantic_ward.chunk(text, fake_encode, count_words, theta=60, protect=False)
        self.assertLess(len(old), len(out))                                  # 옛 방식은 θ까지 채워 청크가 더 적음

    def test_registry_name(self):
        from rag import chunks as C
        self.assertEqual(C.config_name("semantic_ward", {"theta": 1024, "size": 514, "protect": 0}), "ward_t1024_s514_pr0")
        self.assertEqual(C.config_name("semantic_ward", {"theta": 716, "protect": 0}), "ward_t716_pr0")   # 옛 이름 그대로


class TestSemanticWard(unittest.TestCase):
    PARAS = TestUnits.PARAS

    def run_(self, text, theta=30):
        return semantic_ward.chunk(text, fake_encode, count_words, theta=theta, return_ranges=True)

    def test_cuts_at_topic_change(self):
        chunks, units, ranges = self.run_("\n\n".join(self.PARAS))
        self.assertEqual(ranges, [(0, 4), (4, 7)])                          # 같은 주제끼리 먼저 합쳐지고, 둘을 합치면 θ 초과
        self.assertEqual(chunks[0], "\n\n".join(self.PARAS[:4]))

    def test_ward_absorbs_small_unlike_fragment(self):
        """작은 조각(1토큰)이 큰 청크(8) 옆에 있으면, 더 비슷한 큰 쌍(8+4)보다 작은 조각을 먼저 흡수한다(크기 가중 = Ward의 성질).
        코사인만 보면 (1, 2)가 더 비슷하다(cos 0.5 > 0)."""
        emb = np.array([[0.0, 1.0], [1.0, 0.0], [0.5, -np.sqrt(3) / 2]])
        # ΔE(0,1) = 1·8/9 · 2 = 1.78,  ΔE(1,2) = 8·4/12 · 1 = 2.67 → (0,1) 먼저. 그 뒤 (0..1)+(2)는 13 > θ 12
        self.assertEqual(semantic_ward.merge_ranges([1, 8, 4], emb, theta=12), [(0, 2), (2, 3)])
        emb2 = emb.copy()
        emb2[2] = [np.cos(np.pi / 6), -np.sin(np.pi / 6)]                  # 오른쪽이 훨씬 비슷하면(cos 0.87, ΔE 0.71) 그쪽을 합친다
        self.assertEqual(semantic_ward.merge_ranges([1, 8, 4], emb2, theta=12), [(0, 1), (1, 3)])

    def test_text_is_original_slice(self):
        text = "Pets\nThe cat is a pet.  A dog\nis a pet too.\n\n\nThe stock market fell today.Stock price moves daily."
        chunks, _, _ = self.run_(text, theta=8)
        self.assertTrue(all(c in text for c in chunks))
        self.assertEqual(NS("".join(chunks)), NS(text))

    def test_theta_cap_contiguous_and_maximal(self):
        chunks, units, ranges = self.run_("\n\n".join(self.PARAS * 3), theta=12)
        toks = count_words(units)
        self.assertTrue(all(sum(toks[i:j]) <= 12 or j - i == 1 for i, j in ranges))
        self.assertEqual([i for i, _ in ranges][1:], [j for _, j in ranges][:-1])
        self.assertEqual((ranges[0][0], ranges[-1][1]), (0, len(units)))
        semantic_ward.check_maximal(toks, ranges, 12)                      # 더 합칠 수 있는 이웃이 없다
        self.assertGreater(len(ranges), 1)
        with self.assertRaises(AssertionError):                             # θ가 아주 크면 이웃을 더 합칠 수 있으므로 검사에 걸려야 한다
            semantic_ward.check_maximal(toks, ranges, 10 ** 6)

    def test_same_as_tests_version_and_deterministic(self):
        """experiments/chunking/cosine_merge.py의 ward 판(실험에 쓴 코드)과 같은 범위를 낸다(무작위 입력 200개)."""
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "chunking"))
        import cosine_merge as CM
        rng = np.random.default_rng(0)
        for _ in range(200):
            n = int(rng.integers(1, 40))
            toks = rng.integers(1, 60, n).tolist()
            emb = rng.normal(size=(n, 6))
            emb /= np.linalg.norm(emb, axis=1, keepdims=True)
            theta = int(rng.integers(20, 200))
            got = semantic_ward.merge_ranges(toks, emb, theta)
            self.assertEqual(got, CM.merge_ranges(toks, emb, theta, "ward"))
            self.assertEqual(got, semantic_ward.merge_ranges(toks, emb, theta))

    def test_big_table_kept_whole_and_empty(self):
        table = "Table 1\n| a | b |\n| - | - |\n" + "\n".join(f"| cat {k} | dog {k} |" for k in range(10))
        chunks, units, _ = self.run_("The cat is a pet.\n\n" + table + "\n\nThe market price rose.", theta=15)
        self.assertIn(table, chunks)
        self.assertEqual(semantic_ward.chunk("", fake_encode, count_words), [])


class TestParagraph(unittest.TestCase):
    PARAS = TestUnits.PARAS

    def run_(self, text, theta=12):
        return paragraph.chunk(text, count_words, theta=theta, return_ranges=True)

    def test_greedy_pack_within_theta(self):
        self.assertEqual(paragraph.pack_ranges([5, 6, 5, 4, 5], 12), [(0, 2), (2, 4), (4, 5)])
        self.assertEqual(paragraph.pack_ranges([20, 3, 3], 12), [(0, 1), (1, 3)])          # θ 넘는 단위는 혼자
        self.assertEqual(paragraph.pack_ranges([], 12), [])
        self.assertEqual(paragraph.pack_ranges([6, 6, 3], 12), [(0, 2), (2, 3)])            # 합이 정확히 θ면 같은 청크

    def test_full_and_maximal(self):
        chunks, units, ranges = self.run_("\n\n".join(self.PARAS * 3))
        toks = count_words(units)
        self.assertTrue(all(sum(toks[i:j]) <= 12 or j - i == 1 for i, j in ranges))
        for (i, j), (k, _) in zip(ranges, ranges[1:]):                 # 다음 단위를 더하면 θ를 넘었기 때문에 잘렸다
            self.assertGreater(sum(toks[i:j]) + toks[k], 12)
        self.assertEqual((ranges[0][0], ranges[-1][1]), (0, len(units)))

    def test_text_is_original_slice_and_same_units_as_ward(self):
        text = "Pets\nThe cat is a pet.  A dog\nis a pet too.\n\n\nThe stock market fell today.Stock price moves daily."
        chunks, units, _ = self.run_(text, theta=8)
        self.assertTrue(all(c in text for c in chunks))
        self.assertEqual(NS("".join(chunks)), NS(text))
        _, ward_units, _ = semantic_ward.chunk(text, fake_encode, count_words, theta=8, return_ranges=True)
        self.assertEqual(units, ward_units)

    def test_ignores_meaning(self):
        """주제가 바뀌어도 크기로만 자른다(임베딩을 쓰지 않음): 의미 청커는 주제 경계(4)에서 자르는 글을 θ로만 자른다."""
        _, _, ranges = self.run_("\n\n".join(self.PARAS), theta=30)
        self.assertEqual(ranges, [(0, 6), (6, 7)])                      # 단어 수 5,6,5,4,5,4,5 → 누적 29까지 θ 안, 주제 경계(4)는 무시
        _, _, ward_ranges = semantic_ward.chunk("\n\n".join(self.PARAS), fake_encode, count_words, theta=30, return_ranges=True)
        self.assertEqual(ward_ranges, [(0, 4), (4, 7)])                 # 같은 θ에서 Ward는 주제 경계에서 자른다


class TestLumberChunker(unittest.TestCase):
    def test_group_and_prompt(self):
        toks = [5, 6, 5, 4, 5]
        self.assertEqual(lumberchunker.group_end(toks, 0, 12), 2)            # 5+6+5 = 16 > 12 → 2번 단위까지 묶음
        self.assertIsNone(lumberchunker.group_end(toks, 3, 12))              # 4+5 = 9 ≤ 12
        p = lumberchunker.build_prompt(["a", "b", "c"], 0, 2, "ko")
        self.assertIn("Korean document", p)
        self.assertIn("ID 0000: a\nID 0001: b\nID 0002: c", p)
        self.assertIn("Answer: ID XXXX", p)

    def test_parse(self):
        self.assertEqual(lumberchunker.parse_answer("Answer: ID 0004", 2, 6), 4)
        self.assertIsNone(lumberchunker.parse_answer("Answer: ID 0002", 2, 6))    # 첫 문단은 안 됨
        self.assertIsNone(lumberchunker.parse_answer("Answer: ID 0009", 2, 6))    # 묶음 밖
        self.assertIsNone(lumberchunker.parse_answer("no idea", 2, 6))

    def test_segment_follows_llm_and_fallback(self):
        toks = {"a": [5, 6, 5, 4, 5, 4, 5], "b": [20, 3, 3]}
        units = {"a": [f"u{i}" for i in range(7)], "b": ["big", "x", "y"]}
        seen = []

        def ask(prompts):                                                       # 첫 묶음은 ID 1을, 그 뒤는 해석 불가 답을 낸다
            seen.append(len(prompts))
            return ["Answer: ID 0001" if "ID 0000" in p else "?" for p in prompts]
        out, fails, calls = lumberchunker.segment_many(toks, units, ask, theta=12, batch=8)
        self.assertEqual(out["b"], [(0, 1), (1, 3)])                           # θ 넘는 단위는 혼자, 남은 6 ≤ 12는 마지막 청크
        self.assertEqual(out["a"][0], (0, 1))                                  # LLM이 고른 ID 1 앞에서 자름
        self.assertEqual([i for i, _ in out["a"]][1:], [j for _, j in out["a"]][:-1])
        self.assertEqual((out["a"][0][0], out["a"][-1][1]), (0, 7))
        self.assertTrue(all(sum(toks["a"][i:j]) <= 12 for i, j in out["a"]))  # 해석 실패 때도 θ 안
        self.assertEqual(fails["a"], calls - 1)
        self.assertEqual(seen[0], 1)                                           # b는 LLM 없이 끝나고 a만 물음


if __name__ == "__main__":
    unittest.main()


class TestSectionStruct(unittest.TestCase):
    """2026-11-11 구조 기반 기준선(section_struct): 절 ≤ max면 통째로, 넘으면 하위 절로 재귀, 절 경계를 넘지 않음, 큰 표는 머리 행·캡션 복사."""

    @staticmethod
    def doc(n_rows, sub=False):
        from preprocess import structure as S
        rows = "\n".join(f"| r{k} a | r{k} b |" for k in range(n_rows))
        sub_txt = "1.1 Data\n\nData words here.\n\n1.2 Model\n\nModel words here.\n\n" if sub else ""
        text = (f"Intro one two.\n\n1 Methods\n\nBody text here now.\n\nMore body words.\n\n{sub_txt}2 Results\n\nTable 1: Cap words\n\n"
                f"| H1 | H2 |\n| - | - |\n{rows}\n\nEnd para.")
        blocks = [{"id": "b0", "type": "heading", "level": 1, "text": "1 Methods"}]
        if sub:
            blocks += [{"id": "s1", "type": "heading", "level": 2, "text": "1.1 Data"}, {"id": "s2", "type": "heading", "level": 2, "text": "1.2 Model"}]
        blocks += [{"id": "b1", "type": "heading", "level": 1, "text": "2 Results"},
                   {"id": "b2", "type": "paragraph", "role": "caption", "for": "b3", "text": "Table 1: Cap words"},
                   {"id": "b3", "type": "table", "text": f"| H1 | H2 |\n| - | - |\n{rows}"}]
        rec, _, _ = S.locate({"doc_id": "d", "blocks": blocks}, text)
        return text, rec

    def test_section_whole_and_boundaries(self):
        from chunking import section_struct as D
        text, rec = self.doc(2)
        outs = [text[c["main"][0]:c["main"][1]] for c in D.chunk_spans(text, count_words, 40, rec)]
        self.assertIn("1 Methods\n\nBody text here now.\n\nMore body words.", outs)        # 절 통째로 한 청크
        self.assertFalse(any("Body text" in o and "Results" in o for o in outs))              # 절을 넘지 않음

    def test_recurse_into_subsections(self):
        from chunking import section_struct as D
        text, rec = self.doc(2, sub=True)
        chs = D.chunk_spans(text, count_words, 10, rec)
        outs = [text[c["main"][0]:c["main"][1]] for c in chs]
        self.assertIn("1.1 Data\n\nData words here.", outs)                                 # 큰 절 → 하위 절마다
        self.assertIn("1.2 Model\n\nModel words here.", outs)
        self.assertTrue(any(c["path"] == ["1 Methods", "1.2 Model"] for c in chs))
        self.assertTrue(all(len(D.chunk_text(text, c).split()) <= 10 for c in chs))

    def test_big_table_header_repeat(self):
        from chunking import section_struct as D
        from rag import chunks as C
        text, rec = self.doc(30)
        chs = D.chunk_spans(text, count_words, 30, rec)
        rep = [c for c in chs if c["copies"]]
        self.assertTrue(rep)
        self.assertTrue(all(len(D.chunk_text(text, c).split()) <= 30 for c in chs))
        body = "".join(text[c["main"][0]:c["main"][1]] for c in chs)
        self.assertEqual(sum(body.count(f"| r{k} a |") for k in range(30)), 30)
        C.check(text, [c["main"] for c in chs], [text[a:b] for a, b in [c["main"] for c in chs]], False, "d")   # 빠짐없이 덮음

    def test_registry_rows_with_copies(self):
        from rag import chunks as C
        import chunking.section_struct as D
        text, rec = self.doc(30)
        orig = D.S.for_text
        D.S.for_text = lambda t: rec
        try:
            rows, _ = C.chunk_doc(text, "struct", {"max_tokens": 30}, "en", count=count_words, doc_id="d")
        finally:
            D.S.for_text = orig
        self.assertTrue(any("copies" in r for r in rows))
        self.assertEqual(C.config_name("struct", {}), "struct")
        self.assertEqual(C.config_name("struct", {"max_tokens": 600}), "struct_m600")


class TestTreeWard(unittest.TestCase):
    """2026-11-13 우리 방법(chunking.tree_ward, 개선판 C): struct 뼈대 그대로 + 크기로 채우던 구간만 Σ[SSE + λ] 최소로 나눔."""

    @staticmethod
    def doc():
        from preprocess import structure as S
        text = ("Report\n\n1 Pets\n\nThe cat is a pet.\n\nA dog is a pet too.\n\nMy cat and dog play.\n\n"
                "The stock market fell today.\n\nStock price moves daily.\n\nThe market price rose again.\n\n2 Notes\n\nEvery pet needs care.")
        blocks = [{"id": "h1", "type": "heading", "level": 1, "text": "1 Pets"}, {"id": "h2", "type": "heading", "level": 1, "text": "2 Notes"}]
        rec, _, _ = S.locate({"doc_id": "d", "blocks": blocks}, text)
        return text, rec

    def outs(self, lam, theta):
        from chunking import tree_ward as TW
        text, rec = self.doc()
        chs = TW.chunk_spans(text, fake_encode, count_words, lam, theta, srec=rec)
        return text, [text[c["main"][0]:c["main"][1]] for c in chs]

    def test_small_section_whole_like_struct(self):
        from chunking import section_struct as SS
        text, rec = self.doc()
        _, outs = self.outs(1.0, 1000)
        self.assertEqual(outs, [text[c["main"][0]:c["main"][1]] for c in SS.chunk_spans(text, count_words, 1000, rec)])   # 모두 θ 안 → struct와 같음

    def test_big_section_cut_at_topic_change(self):
        text, outs = self.outs(1e6, 24)
        self.assertTrue(any(o.startswith("1 Pets") and o.endswith("My cat and dog play.") for o in outs))   # 반려동물 | 시장에서 자름
        self.assertFalse(any("pet" in o and "market" in o for o in outs))
        self.assertTrue(all(n <= 24 for n in count_words(outs)))
        self.assertEqual(NS("".join(outs)), NS(text))

    def test_never_crosses_section_boundary(self):
        text, outs = self.outs(1e-6, 24)
        self.assertFalse(any("Every pet needs care." in o and "market" in o for o in outs))
        self.assertTrue(any(o.startswith("2 Notes") for o in outs))

    def test_registry(self):
        from rag import chunks as C
        import chunking.tree_ward as TW
        text, rec = self.doc()
        orig = TW.S.for_text
        TW.S.for_text = lambda t: rec
        try:
            rows, _ = C.chunk_doc(text, "tree_ward", {"lam": 1.0, "theta": 24}, "en", fake_encode, count_words, "d")
        finally:
            TW.S.for_text = orig
        self.assertTrue(rows)
        self.assertEqual(C.config_name("tree_ward", {"lam": 56.2341}), "tw_l56.2341")
        with self.assertRaises(ValueError):
            C.chunk_doc(text, "tree_ward", {"lam": 1.0}, "en", None, count_words, "d")
