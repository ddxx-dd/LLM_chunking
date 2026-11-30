"""최종안 보고서(2026-11-23): 라운드 트리 + 경로 점수 + 칸 평균 우선순위. → reports/최종안 칸 평균 우선순위.md
입력은 HiChunk와 같은 '#' 제거 규칙(hicbenchS, qasperS). Qasper는 개발에 쓰지 않은 사후 확인용. 문서 단위 부트스트랩.
"""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
for p in ("src", "experiments/hier_tree"): sys.path.insert(0, str(ROOT / p))
BUD = ["4096", "2048", "1024"]; M = ["erec", "full", "dens", "f1"]

def main():
    import grid as GR, vs_hc as VH
    from bench import data as D, retrieval as BR
    from bench.hichunk_official import normalize_answer as NA
    D.NAMES = tuple(D.NAMES) + ("gutenqa25",); D.ERE_BRANCH["gutenqa25"] = "HiCBench"
    rng = np.random.default_rng(0)
    L = ["# 최종안: 라운드 트리 + 경로 점수 + 칸 평균 우선순위 (2026-11-24 갱신)\n",
         "## 알고리즘", "- **단위**: 줄바꿈으로 나눈 뒤 줄마다 문장 분리(영어 nltk punkt + 학술 약어 보완, 한국어 Kiwi + 구조 표시; src/preprocess/sentences.split). 줄에 걸친 문장은 잘리지만 라운드 1에서 이웃과 다시 합쳐짐. 11-24 사용자 결정(입력 형식에 기대지 않는 직관적 단위).", "- **트리(색인)**: 문장 단위 bge-m3 벡터. 한 라운드마다 각 조각이 양옆 중 더 닮은(토큰 가중 평균 벡터 코사인) 이웃을 가리키고, 이어진 조각들을 한꺼번에 합쳐 한 단계를 만든다. 조각이 하나가 될 때까지 반복. 잎 = 200토큰 이하 가장 큰 칸. 위 칸은 bge-m3 최대 입력(8,190 bge 토큰) 안이면 칸 글 전체를 임베딩, 넘으면 잎 점수 평균으로 대신(11-24, 이전 4,096 Llama 토큰).",
         "- **잎 점수(검색)**: 경로 점수 = (sim(잎) + sim(부모 칸) + sim(조부모 칸)) / 3(같은 비중, 11-24; 이전 0.4·0.3·0.3과 유의차 없음) (bge-m3 코사인, 칸 벡터 = 칸 글 임베딩). 문서 전체(뿌리) 칸은 조상에서 뺌(11-24).",
         "- **담기**: 모든 칸(잎 포함)을 '칸 안 잎들의 경로 점수 토큰 가중 평균'으로 줄 세우고, 높은 칸부터 예산에 드는 것을 겹치지 않게 담는다(문서 전체 칸은 후보 아님)(안에 이미 담긴 작은 칸은 큰 칸으로 대체, 예산은 새 부분만). 문턱 없음. 2,952번 검색에서 중복 0·예산 초과 0 확인.",
         "- 11-24 실험: 서로 가리킬 때만 합치기는 HiCBench 2k·1k 유의 하락(트리가 이진처럼 깊어져 조상 칸이 작아짐)으로 기각, 경로 점수 제거(잎 유사도만)는 두 데이터 모두 유의 하락(−3~−6)으로 경로 점수 필수 확인.",
         "- 올라가기 문턱판과의 차이: 이전에는 잎을 차례로 찍고 '부모 칸 잎 평균 ≥ 찍은 잎 − 0.05'이면 올라갔다(문턱 0.05). 지금은 넓히기와 새로 찍기가 같은 점수로 경쟁한다.\n",
         "## 평가 조건", "- HiChunk + AM(공식 모델·프롬프트 재현)과 같은 검색기(bge-m3, 소문자, 문서 안 상위 128), 같은 예산(Llama 토큰 4k/2k/1k), 공정 채점('. '→'.' 모든 문맥에 적용), **같은 입력**(모든 줄 맨 앞 '#' 제거, HiChunk 전처리와 동일 규칙).",
         "- 개발(설계 판단)은 HiCBench·GutenQA를 보며 했고, **Qasper는 개발에 쓰지 않은 사후 확인용**. 유의성은 문서 단위 부트스트랩(같은 문서 질문의 상관 반영) 95%.\n"]
    for ds, title, base_ds in (("hicbenchS", "HiCBench 평가 110편(구조 문서)", "hicbench"), ("gutenqa25", "GutenQA 25권(긴 소설)", "gutenqa25"), ("qasperS", "Qasper(사후 확인, 개발에 안 씀)", "qasper")):
        r = json.loads((HERE / f"out/improve/full_{ds}_round200.json").read_text()); qd = r["_q_doc"]
        rf = json.loads((HERE / f"out/improve/full_{ds}_round200e8.json").read_text()); assert rf["_q_doc"] == qd; PARA = rf["p333_bfnr"]   # 문단 단위판
        rp = json.loads((HERE / f"out/improve/full_{base_ds}P_round200e8.json").read_text()); assert rp["_q_doc"] == qd; FIN = rp["p333_bfnr"]   # 11-24 최종안: 문장 단위
        _, qas_all = D.load(base_ds); docs = set(qd); qi = [i for i, q in enumerate(qas_all) if q["_id"] in docs]; qas = [qas_all[i] for i in qi]
        assert [q["_id"] for q in qas] == qd
        hc = {}
        for B in BUD:
            rows = [json.loads(l) for l in open(ROOT / f"experiments/hichunk/out/ctx_HC200AM_{base_ds}_{B}.jsonl")]
            hc[B] = [GR.ctx_metrics(base_ds, qas[j], rows[i]["context"], BR, NA) for j, i in enumerate(qi)]
        sets = [("**최종안(11-24, 문장 단위)**", FIN), ("문단 단위판(같은 설정)", PARA), ("11-23 칸 평균 우선순위(4,096 한도, 문서 전체 포함)", r["p433_bf"]), ("이전 최종안(올라가기 문턱 0.05)", r["p433_m05"]), ("HiChunk + AM(LLM)", hc)]
        base = {}
        if base_ds in ("hicbench", "gutenqa25"):
            for nm, cn in (("고정 200", "C200"), ("recursive", "recursive"), ("semantic", "semantic")):
                b = json.loads((HERE / f"out/bench2/{base_ds}_{cn}.json").read_text()); assert b["_q_doc"] == qd; base[nm] = b
        L += [f"\n## {title}\n", "| 방법 | ERec 4k / 2k / 1k | 완전 회수(4k) | 근거 밀도(4k) | F1(4k) |", "|---|---|---|---|---|"]
        for nm, x in sets:
            v = lambda k, B: 100 * np.mean([y[k] for y in x[B]])  # noqa: E731
            L.append(f"| {nm} | {v('erec','4096'):.1f} / {v('erec','2048'):.1f} / {v('erec','1024'):.1f} | {v('full','4096'):.1f} | {v('dens','4096'):.1f} | {v('f1','4096'):.1f} |")
        for nm, b in base.items():
            L.append(f"| {nm}(평면 검색) | {100*np.mean(b['4096']):.1f} / {100*np.mean(b['2048']):.1f} / {100*np.mean(b['1024']):.1f} | – | – | – |")
        ours = {B: np.array([y["erec"] for y in FIN[B]]) for B in BUD}; dd_docs = np.array(qd)
        comp = [("HiChunk + AM", {B: np.array([y["erec"] for y in hc[B]]) for B in BUD}), ("문단 단위판", {B: np.array([y["erec"] for y in PARA[B]]) for B in BUD}), ("11-23 칸 평균 우선순위", {B: np.array([y["erec"] for y in r["p433_bf"][B]]) for B in BUD}), ("올라가기 문턱판", {B: np.array([y["erec"] for y in r["p433_m05"][B]]) for B in BUD})]
        comp += [(nm, {B: np.array(b[B]) for B in BUD}) for nm, b in base.items()]
        L.append("\n최종안 − 비교 대상(문서 단위 95%):")
        for nm, o in comp:
            parts = []
            for B in BUD:
                d = ours[B] - o[B]; lo, hi = VH.boot(d, dd_docs, rng)
                parts.append(f"{B}: {100*d.mean():+.1f} [{100*lo:+.1f}, {100*hi:+.1f}]{'*' if lo > 0 or hi < 0 else ''}")
            L.append(f"- {nm}: " + " | ".join(parts))
    L += ["\n## 판정", "- HiCBench·GutenQA: 모든 예산에서 어떤 비교 대상보다도 유의하게 낮지 않음(HiChunk와 같음, 고정 200·recursive·semantic보다 대체로 유의하게 높음, GutenQA에서 HiChunk보다 유의하게 높음).",
          "- Qasper(사후 확인): 문장 단위는 4k·2k HiChunk와 같지만 1k에서 유의하게 낮음(−2.6), 문단 단위판보다 2k −1.7 유의 → 남은 개선 과제. 기준선 3종은 Qasper에서 아직 같은 조건으로 재지 않음.",
          "- 한계: 근거 회수만 평가(답변 품질은 LLM 다운로드 필요), 구조 문서에서는 HiChunk와 '같음'이지 '이김'은 아님. 이웃 문맥 섞기는 HiCBench에서 이겼지만 Qasper에서 실패해 채택하지 않음."]
    (ROOT / "reports/최종안 칸 평균 우선순위.md").write_text("\n".join(L), encoding="utf-8"); print("\n".join(L))

if __name__ == "__main__":
    main()
