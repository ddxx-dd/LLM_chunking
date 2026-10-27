"""lumber 시험 도구 공용 함수(tests 전용, 2026-10-27): 옛 compare.py(지표)와 variants.py(문단 이웃 코사인 최저 판)에서 남은 도구가 쓰는 것만 옮김.
옛 advanced_semantic 비교 도구(compare.py, compare_v2.py, tune_hotpot.py, variants.py)는 semantic_lumber 이식과 함께 지웠다(git 기록에 있음).
"""
import re

import numpy as np

W = re.compile(r"\w+")


def words(t):
    return W.findall(t.lower())


def grams(ws, n=5):
    return {tuple(ws[i:i + n]) for i in range(len(ws) - n + 1)}


def fill(order, texts, toks, budget):
    """순위대로 예산을 정확히 채운다(넘치는 청크는 낱말 비율로 자름) → [(위치, 글)]."""
    got, used = [], 0
    for k in order:
        rem = budget - used
        if rem <= 0:
            break
        if toks[k] <= rem:
            got.append((k, texts[k])); used += toks[k]
        else:
            ws = texts[k].split()
            got.append((k, " ".join(ws[:max(1, int(len(ws) * rem / toks[k]))]))); used = budget
    return got


def score(ds, gold, got_text, doc_g, doc_norm):
    if ds == "hotpotqa":
        ans = [" " + " ".join(words(a)) + " " for a in gold]
        ans = [a for a in ans if a.strip() and a in doc_norm]
        if not ans:
            return None
        g = " " + " ".join(words(got_text)) + " "
        return float(any(a in g for a in ans))
    eg = grams(words(gold)) & doc_g
    return len(eg & grams(words(got_text))) / len(eg) if eg else None


def boundary_scores(ref_b, hyp_b, tol=10):
    hyp_b = np.sort(hyp_b)
    hit = [len(hyp_b) and np.min(np.abs(hyp_b - r)) <= tol for r in ref_b]
    starts = np.concatenate([[0], hyp_b]); ends = np.concatenate([hyp_b, [np.inf]])
    pure = [not np.any((ref_b > a + tol) & (ref_b < b - tol)) for a, b in zip(starts, ends)]
    return float(np.mean(hit)), float(np.mean(pure))


def ci(x, rng, n=1000):
    x = np.asarray(x, float)
    m = rng.choice(x, (n, len(x))).mean(1)
    return x.mean(), (np.percentile(m, 97.5) - np.percentile(m, 2.5)) / 2


def lumber_min_sim(tokens, emb, theta):
    """문단 단위 LumberChunker 코사인 판(사용자 제안, 2026-10-19).
    s부터 단위를 모아 토큰 합이 θ를 넘을 때까지 그룹(넘게 만든 단위 m 포함) → 그룹 안에서 이웃한 두 단위의 코사인이 가장 낮은 자리 i
    (s+1 ≤ i ≤ m, 앞 청크 [s, i)는 θ 안)에서 자르고, i부터 다시 채워 반복한다. 남은 글이 θ 안이면 마지막 청크.
    θ보다 큰 단위(표 등): 그룹 시작이면 혼자 청크, 채우다 만나면 그 앞까지 청크로 끝내고 다음 차례에 혼자 청크."""
    n = len(tokens)
    tok = np.concatenate([[0], np.cumsum(tokens)])
    out, s = [], 0
    while s < n:
        if tokens[s] > theta:
            out.append((s, s + 1)); s += 1
            continue
        m = int(np.searchsorted(tok, tok[s] + theta, side="right")) - 1     # [s, m)이 θ 안
        if m >= n:
            out.append((s, n)); break
        if tokens[m] > theta:
            out.append((s, m)); s = m
            continue
        i = np.arange(s + 1, m + 1)
        sims = np.einsum("ij,ij->i", emb[i - 1], emb[i])
        cut = int(i[int(np.argmin(sims))])
        out.append((s, cut)); s = cut
    return out
