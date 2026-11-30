"""GutenQA 25권용 실행 감싸기(2026-11-19): 공식 데이터 목록(bench.data.NAMES)에 gutenqa25*를 실행 중에만 추가하고,
ERec 갈래는 공식 eval.py와 같이 GutenQA = HiCBench 갈래(evidences 목록). 사용: python run_gutenqa.py <hichunk_run.py|hc_eval.py> <인자…>"""
import runpy
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from bench import data as D  # noqa: E402
for n in ("gutenqa25", "gutenqa25a", "gutenqa25b"):
    D.NAMES = tuple(D.NAMES) + (n,); D.ERE_BRANCH[n] = "HiCBench"
script = sys.argv[1]; sys.argv = [script] + sys.argv[2:]
runpy.run_path(str(Path(__file__).resolve().parent / script), run_name="__main__")
