"""평가용 데이터셋 입구: 이름 하나 → 검색 코퍼스 문서 + 사용 질문(근거 원문 위치 포함). 청킹·tune·run·생성 평가가 모두 이것만 쓴다.

  from rag.datasets import load
  ds = load("allganize")
  ds.docs                  {doc_id: text}  clean_text의 text 그대로, 매니페스트 corpus_excluded 문서는 뺌
  ds.lang                  "ko" / "en"
  ds.questions("tune")     개발 질문(크기 값 고르기용), "eval" 평가 질문, None 전부

규칙(한 곳에서만 적용)
  - 문서: data/clean_text/<이름>/<doc_id>.json (<doc_id>.dropped.json 지운 블록 기록, _report.json 실행 보고서는 문서가 아님)
  - 코퍼스 제외: data/manifests/<이름>.json 문서 항목의 corpus_excluded(예: allganize 같은 파일 두 벌)
  - 질문: data/qa/<이름>.jsonl 중 excluded가 거짓인 것. excluded는 true(원래 규칙) 또는 이유 문자열
  - 근거: evidence.spans = 원문 위치 [시작, 끝), evidence.groups = 근거 묶음(표는 [머리 행, 행]), 위치를 다시 찾지 않는다
검사(어긋나면 멈춤): 정답 문서가 코퍼스에 있나, 근거 위치가 문서 안인가, 위치로 잘라 낸 글 = 근거 글(공백·대소문자 무시, GutenQA 위치가 대소문자 무시라서)
"""
import json
from dataclasses import dataclass, field
from pathlib import Path

from common.config import CLEAN_DIR, MANIFEST_DIR, QA_DIR, REPORT_FILE

NAMES = ("gutenqa", "allganize", "docx_corpus", "vectara", "qasper")
SPLITS = ("tune", "eval")


@dataclass
class Question:
    qid: str
    question: str
    answer: str
    doc_id: str
    evidence: list          # [(시작, 끝)], 근거 글 하나마다
    groups: list            # [[근거 번호]], 묶음 하나가 청크 하나에 다 들어가야 맞힌 것
    split: str
    qtype: str = ""
    texts: list = field(default_factory=list, repr=False)   # 근거 글(검사·확인용)


@dataclass
class Dataset:
    name: str
    lang: str
    docs: dict
    qs: list
    corpus_excluded: dict = field(default_factory=dict)      # {doc_id: 이유}

    def questions(self, split=None):
        if split is not None and split not in SPLITS:
            raise ValueError(f"split은 {SPLITS} 중 하나: {split!r}")
        return [q for q in self.qs if split is None or q.split == split]


def _flat(t):
    return "".join(t.split()).lower()


def _manifest_excluded(path):
    """매니페스트에서 corpus_excluded 문서 → {doc_id: 이유}. 항목의 문서 이름 열쇠가 데이터셋마다 다르다(doc_id / paper_id / file)."""
    if not path.exists():
        return {}
    m = json.loads(path.read_text(encoding="utf-8"))
    out = {}
    for e in (m if isinstance(m, list) else []):
        if e.get("corpus_excluded"):
            d = e.get("doc_id") or e.get("paper_id") or Path(e["file"]).stem
            out[d] = e["corpus_excluded"]
    return out


def _read_docs(folder):
    docs, langs = {}, set()
    for p in sorted(folder.glob("*.json")):
        if p.name == REPORT_FILE or p.name.endswith(".dropped.json"):
            continue
        x = json.loads(p.read_text(encoding="utf-8"))
        docs[x["doc_id"]] = x["text"]
        langs.add(x["lang"])
    return docs, langs


def load(name, clean_dir=CLEAN_DIR, qa_dir=QA_DIR, manifest_dir=MANIFEST_DIR):
    clean_dir, qa_dir, manifest_dir = Path(clean_dir), Path(qa_dir), Path(manifest_dir)
    docs, langs = _read_docs(clean_dir / name)
    if not docs:
        raise FileNotFoundError(f"{name}: 문서 없음 ({clean_dir / name})")
    if len(langs) != 1:
        raise ValueError(f"{name}: 문서 언어가 하나가 아님 {sorted(langs)}")
    excl = _manifest_excluded(manifest_dir / f"{name}.json")
    missing = sorted(set(excl) - set(docs))
    if missing:
        raise ValueError(f"{name}: 코퍼스 제외 문서가 clean_text에 없음 {missing}")
    docs = {d: t for d, t in docs.items() if d not in excl}

    qs = []
    for line in (qa_dir / f"{name}.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r.get("excluded"):
            continue
        q = r["qid"]
        if r["doc_id"] not in docs:
            raise ValueError(f"{q}: 정답 문서 {r['doc_id']}가 코퍼스에 없음")
        if r.get("split") not in SPLITS:
            raise ValueError(f"{q}: split이 {SPLITS}가 아님 ({r.get('split')!r})")
        ev = r["evidence"]
        spans, texts, groups = [tuple(s) for s in ev.get("spans") or []], ev.get("text") or [], ev.get("groups") or []
        if not spans or len(spans) != len(texts):
            raise ValueError(f"{q}: 근거 위치 {len(spans)}개 / 근거 글 {len(texts)}개")
        text = docs[r["doc_id"]]
        for (s, e), t in zip(spans, texts):
            if not 0 <= s < e <= len(text):
                raise ValueError(f"{q}: 근거 위치 {(s, e)}가 문서 길이 {len(text)} 밖")
            if _flat(text[s:e]) != _flat(t):
                raise ValueError(f"{q}: 위치로 잘라 낸 글이 근거 글과 다름 {text[s:e][:60]!r} / {t[:60]!r}")
        if not groups or {i for g in groups for i in g} != set(range(len(spans))) or not all(groups):
            raise ValueError(f"{q}: 묶음 {groups}이 근거 {len(spans)}개를 덮지 않음(머리 행은 여러 묶음이 함께 쓸 수 있음)")
        qs.append(Question(q, r["question"], r["answer"], r["doc_id"], spans, groups, r["split"], r.get("qtype", ""), texts))
    if not qs:
        raise ValueError(f"{name}: 사용 질문 없음")
    return Dataset(name, langs.pop(), docs, qs, excl)
