"""HiChunk 공식 코드(github.com/TencentCloudADP/hichunk, MIT, 2026-11-15 받은 판, 사본 data/raw_bench/hichunk_repo)에서 그대로 옮긴 함수들.
고친 곳 없음(주석·타입 표기만 줄임). 원본: metrics.py, eval.py, pipeline/indexing/splitter.py, retrieval_algo.py.
"""
import re
import string
from collections import Counter

import numpy as np
from nltk import sent_tokenize


# ---- metrics.py ----
def normalize_answer(s):
    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(filter(lambda ch: ch not in exclude, text))

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def rouge_score(prediction, ground_truth, **kwargs):
    from rouge import Rouge
    rouge = Rouge()
    try:
        scores = rouge.get_scores([prediction], [ground_truth], avg=True)
    except:  # noqa: E722  (원본 그대로)
        return 0.0
    return scores["rouge-l"]["f"]


def f1_score(prediction, ground_truth, **kwargs):
    common = Counter(prediction) & Counter(ground_truth)
    num_same = sum(common.values())
    if num_same == 0:
        return 0
    precision = 1.0 * num_same / len(prediction)
    recall = 1.0 * num_same / len(ground_truth)
    return (2 * precision * recall) / (precision + recall)


def qa_f1_score(prediction, ground_truth, **kwargs):
    return f1_score(normalize_answer(prediction).split(), normalize_answer(ground_truth).split())


def cal_evidence_recall(gt, hyp):
    return 1.0 if normalize_answer(gt) in normalize_answer(hyp) else 0.0


# ---- eval.py ----
dataset2metric = {"qasper_all": qa_f1_score, "HiCBench": rouge_score}


def scorer_one(dataset, prediction, ground_truths):
    score = 0.
    if isinstance(prediction, str):
        prediction = [prediction]
    for ground_truth in ground_truths:
        score = max(score, np.mean([dataset2metric[dataset](p.replace('Answer: ', ''), ground_truth) for p in prediction]))
    return score


def evidence_recall(dataset, evidences, context):
    """eval.py의 evidences_retrieval_metric 식 그대로(HiCBench 갈래 / qasper_all 갈래)."""
    if dataset == "qasper_all":
        ss = [es for e in evidences for es in sent_tokenize(e)]
        return sum(cal_evidence_recall(es.lstrip('# '), context) * len(es) for es in ss) / (sum(len(es) for es in ss) + 1e-20)
    return sum(cal_evidence_recall(e.lstrip('# ').replace('. ', '.'), context) * len(e) for e in evidences) / (
        sum(len(e) for e in evidences) + 1e-20)


# ---- pipeline/indexing/splitter.py (고정 크기: tokenizer=None이면 단어 수) ----
def get_word_list(s1):
    regEx = re.compile(r'[\W]')
    res = re.compile(r"([一-龥])")
    p1 = regEx.split(s1.lower())
    str1_list = []
    for s in p1:
        if res.split(s) is None:
            str1_list.append(s)
        else:
            str1_list.extend(res.split(s))
    return list(filter(lambda w: len(w.strip()) > 0, str1_list))


def get_word_len(s1, tokenizer=None):
    return len(tokenizer.tokenize(s1)) if tokenizer else len(get_word_list(s1))


def split_long_sentence(sentence, chunk_size, filename, tokenizer=None):
    chunks = []
    sentences = sent_tokenize(sentence)                 # 중국어 갈래는 쓰지 않음
    current_chunk = ""
    for s in sentences:
        if current_chunk and get_word_len(current_chunk, tokenizer) + get_word_len(s, tokenizer) <= chunk_size:
            current_chunk += (' ' if s == '' else s)    # 원본 그대로: 문장 사이 공백 없이 이어 붙임
        else:
            if current_chunk:
                chunks.append(current_chunk)
            current_chunk = s
    if current_chunk:
        chunks.append(current_chunk)
    return chunks


# ---- retrieval_algo.py: tree_chunk_retrieval(평면 청크) ----
def tree_chunk_retrieval(chunk_texts, retrieved_idx, tokenizer, token_num):
    """원본은 chunks[doc_id][p_idx]['text']; 여기서는 한 문서의 청크 글 목록과 순위 번호 목록을 받는다."""
    context_chunks, idx = [], 0
    while len(tokenizer.encode("\n\n".join(context_chunks))) < token_num and idx < len(retrieved_idx):
        if retrieved_idx[idx] in retrieved_idx[:idx]:
            idx += 1
            continue
        context_chunks.append(chunk_texts[retrieved_idx[idx]])
        idx += 1
    context_tokens = tokenizer.encode("\n\n".join(context_chunks))[:token_num]
    return tokenizer.decode(context_tokens, skip_special_tokens=True), 0
