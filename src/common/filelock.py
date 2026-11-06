"""여러 프로세스가 같은 기록 파일(configs/sizes.json, results/retrieval/summary_*.json)을 읽고-고치고-쓸 때 쓰는 잠금(2026-11-03).

  with locked(path):
      data = 읽기(path); 고치기; 쓰기(path)

`<파일>.lock`에 POSIX 잠금(fcntl.lockf)을 건다. 같은 서버의 프로세스끼리 순서대로 들어가므로, 데이터셋·청커를 여러 프로세스로
동시에 돌려도 다른 프로세스가 쓴 줄을 덮어 지우지 않는다.
"""
import fcntl
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def locked(path):
    lp = Path(str(path) + ".lock")
    lp.parent.mkdir(parents=True, exist_ok=True)
    with open(lp, "a") as fh:
        fcntl.lockf(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.lockf(fh, fcntl.LOCK_UN)
