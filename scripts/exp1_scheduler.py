"""실험 1 작업 배치(2026-11-03): 이미 돌고 있는 exp1_parallel.sh의 남은 일을 더 잘게 나눠 CPU·GPU가 놀지 않게 한다.

  source env.sh && nohup .venv311/bin/python -u scripts/exp1_scheduler.py > results/retrieval/logs/exp1_scheduler.log 2>&1 &

하는 일(설정 하나를 두 프로세스가 동시에 만들지 않게, sizes.json에 저장된 것을 확인한 뒤에만 멈춘다)
  1 exp1_parallel.sh 맨 위 셸을 멈춘다(2단계 검색·채점을 여기서 대신 배치). 그 아래 크기 맞추기 프로세스는 그대로 둔다.
  2 GutenQA·vectara: fixed 1,024가 sizes.json에 저장되면 fixed·recursive 프로세스를 멈추고 recursive 256·512·1,024를 CPU 프로세스 3개로 동시에.
  3 vectara lumber: 1,024는 지금 GPU 0에서 따로 시작, 기존 프로세스는 512가 저장되면 멈춘다.
  4 데이터셋의 12설정이 모두 저장되고 그 데이터셋 크기 맞추기 프로세스가 모두 끝나면, 검색·채점(run.py)을 일이 적은 GPU에 바로 시작.
  5 docx 검색·채점(이미 GPU 0에서 실행 중)과 GutenQA·vectara 검색·채점이 모두 끝나면 "모두 끝".
로그: 이 파일 출력 + results/retrieval/logs/exp1_{tune,run}_<데이터셋>_*.log
"""
import json
import os
import signal
import subprocess
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
PY = [".venv311/bin/python", "-W", "ignore"]
LOG = ROOT / "results" / "retrieval" / "logs"
SIZES = ROOT / "configs" / "sizes.json"
TARGETS = (256, 512, 1024)
CHUNKERS = ("fixed", "recursive", "semantic", "semantic_lumber")
POLL = 15


def log(s):
    print(f"[{datetime.now():%H:%M:%S}] {s}", flush=True)


def sizes():
    try:
        return {(r["dataset"], r["target"], r["chunker"]) for r in json.loads(SIZES.read_text(encoding="utf-8"))}
    except (OSError, json.JSONDecodeError):          # 다른 프로세스가 바꾸는 순간(원자적 교체라 드묾) → 다음 차례에 다시
        return None


def pids(pattern):
    out = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True, errors="replace").stdout.splitlines()[1:]   # 다른 프로세스 이름에 깨진 글자가 있어도
    me = os.getpid()
    return [int(l.split(None, 1)[0]) for l in out if pattern in l and int(l.split(None, 1)[0]) != me and "exp1_scheduler" not in l]


def stop(pid, why):
    try:
        os.kill(pid, signal.SIGTERM)
        log(f"멈춤 pid {pid}: {why}")
    except ProcessLookupError:
        log(f"이미 끝남 pid {pid}: {why}")


class Adopted:
    """다시 시작했을 때 이미 돌고 있던 같은 작업(같은 명령줄)을 이어서 관리한다."""
    def __init__(self, name, pid, gpu):
        self.name, self.gpu, self.pid, self.returncode = name, gpu, pid, 0
        log(f"이어서 관리 {name} (pid {pid})")

    def done(self):
        try:
            os.kill(self.pid, 0)
            st = open(f"/proc/{self.pid}/stat").read().split()[2]
            return st == "Z"
        except (ProcessLookupError, FileNotFoundError):
            return True


def start(name, args, gpu, logfile):
    """같은 명령줄의 프로세스가 이미 있으면 새로 띄우지 않고 그것을 관리한다."""
    have = pids(" ".join(args))
    if have:
        return Adopted(name, have[0], gpu)
    return Job(name, args, gpu, logfile)


class Job:
    def __init__(self, name, args, gpu, logfile):
        self.name, self.gpu = name, gpu
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "" if gpu is None else str(gpu),
               "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}   # 메모리 조각남 줄이기(결과에는 영향 없음)
        self.fh = open(LOG / logfile, "w")
        self.p = subprocess.Popen(PY + args, env=env, stdout=self.fh, stderr=subprocess.STDOUT)
        self.pid = self.p.pid
        log(f"시작 {name} (GPU {gpu if gpu is not None else '없음'}, pid {self.p.pid})")

    @property
    def returncode(self):
        return self.p.returncode

    def done(self):
        return self.p.poll() is not None


def main():
    jobs, failed = [], []
    # exp1_parallel.sh 맨 위 셸(2단계 검색·채점 담당)은 11:55:42 첫 실행에서 멈췄다. 남은 셸은 크기 맞추기 단계를 감싼 것이라 건드리지 않는다.
    jobs.append(start("tune vectara lumber 1024", ["scripts/tune.py", "--dataset", "vectara", "--chunkers", "semantic_lumber", "--targets", "1024"],
                    0, "exp1_tune_vectara_lum1024.log"))
    split_done = {"gutenqa": False, "vectara": False}
    lum_stopped = False
    run_started = {"docx_corpus": False, "gutenqa": False, "vectara": False}   # docx도 여기서(12:10 GPU 0이 꽉 차 GPU 1로 옮김)
    docx_run = []
    while True:
        have = sizes()
        if have is None:
            time.sleep(POLL); continue
        for d in ("gutenqa", "vectara"):
            if not split_done[d] and (d, 1024, "fixed") in have:
                for pid in pids(f"scripts/tune.py --dataset {d} --chunkers fixed,recursive"):
                    stop(pid, f"{d} fixed 1,024 저장됨 → recursive를 3개로 나눠 동시에")
                for t in TARGETS:
                    if (d, t, "recursive") not in have:
                        jobs.append(start(f"tune {d} recursive {t}", ["scripts/tune.py", "--dataset", d, "--chunkers", "recursive", "--targets", str(t)],
                                        None, f"exp1_tune_{d}_rec{t}.log"))
                split_done[d] = True
        if not lum_stopped and ("vectara", 512, "semantic_lumber") in have:
            for pid in pids("scripts/tune.py --dataset vectara --chunkers semantic_lumber"):
                if pid not in [j.pid for j in jobs]:
                    stop(pid, "vectara lumber 512 저장됨 → 1,024는 따로 도는 프로세스가 맡음")
            lum_stopped = True
        for j in jobs:
            if j.done() and not getattr(j, "reported", False):
                j.reported = True
                (log if j.returncode == 0 else lambda s: (log(s), failed.append(j.name)))(f"{'끝' if j.returncode == 0 else '실패'} {j.name} (코드 {j.returncode})")
        for d in ("docx_corpus", "gutenqa", "vectara"):
            all12 = all((d, t, c) in have for t in TARGETS for c in CHUNKERS)
            tuning = pids(f"scripts/tune.py --dataset {d}")
            if not run_started[d] and all12 and not tuning and not failed:
                busy = {0: 0, 1: 0}
                for j in jobs:
                    if not j.done() and j.gpu in busy:
                        busy[j.gpu] += 1
                free = [g for g in (1, 0) if busy[g] == 0]        # GPU 한 장에 GPU 작업 하나만(OOM 방지), 빈 GPU가 없으면 다음 차례까지 기다림
                if free:
                    jobs.append(start(f"run {d}", ["scripts/run.py", "--dataset", d], free[0], f"exp1_run_{d}.log"))
                    run_started[d] = True
        if failed:
            log(f"실패가 있어 새 작업을 더 시작하지 않음: {failed}")
        running = [j for j in jobs if not j.done()] + [p for p in docx_run if pids(f"scripts/run.py --dataset docx_corpus")]
        if all(run_started.values()) and not running:
            log("모두 끝" if not failed else f"끝(실패: {failed})")
            return
        if failed and not running:
            log(f"멈춤(실패: {failed})")
            return
        time.sleep(POLL)


if __name__ == "__main__":
    main()
