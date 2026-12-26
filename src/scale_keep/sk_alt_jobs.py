"""대안 비교 (sk_alt) 의 학습 여러 개를 한 GPU 에서 돌리는 실행기 — 한꺼번에 --par 개까지, 죽으면 last.pt 에서 다시 (--retry 번), 로그가 오래 그대로면 멈춘 것으로 보고 다시.
표준 라이브러리만 쓴다. 학습 자체는 sk_alt.py train (따로 도는 프로세스) — 같이 돌려도 서로의 난수 · 값에 영향이 없다.
  --jobs '[{"tag": "enc_main", "args": ["--arm", "enc", …], "env": {"DV_STOP_AT": "200"}}, …]'
  --keep_dir <폴더> --keep_h 3   이어 할 수 있는 저장본 (last.pt) 을 3 시간마다 zip (압축 없음) 으로 결과 폴더에 — 작업이 중간에 끊겨도 처음부터 다시 하지 않게.
                                 그 학습이 끝나면 저장본 대신 <태그>_final.zip (final.pt + 기록) 을 남긴다 — 다른 학습이 아직 도는 동안 작업이 끊겨도 끝난 것은 받을 수 있게 (12-26)
    python3 sk_alt_jobs.py --py <학습 python> --par 2 --logdir <폴더> --jobs '…'      → 모두 끝나면 0, 하나라도 끝내 실패하면 1
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS, CKPT = Path.home() / "data/dvsilog/scale_keep/stage", Path.home() / "checkpoints/dvsilog/scale_keep/stage"


def say(s):
    print(f"[jobs] {time.strftime('%H:%M')} {s}", flush=True)


class Job:
    def __init__(self, a, d):
        self.a, self.tag, self.args, self.env = a, d["tag"], list(d["args"]), dict(d.get("env", {}))
        self.log = Path(a.logdir) / f"{d.get('log', self.tag)}.log"
        self.p, self.tries, self.state, self.t0 = None, 0, "wait", None
        self.size, self.moved, self.kept = -1, 0.0, 0.0

    def finished(self):                                                # 학습과 검증 채점까지 끝남 (시험용으로 중간에 멈추는 학습은 로그의 끝 줄로)
        return self.log.exists() and any(("EXIT 0" in x) or ("에서 멈춤 (시험)" in x) for x in self.tail(6))

    def tail(self, n):
        try:
            with open(self.log, "rb") as f:
                f.seek(max(0, os.path.getsize(self.log) - 6000))
                return [x for x in f.read().decode("utf-8", "replace").splitlines() if x.strip()][-n:]
        except OSError:
            return []

    def start(self):
        self.tries += 1
        cmd = [self.a.py, "-I", "-B", "-u", str(HERE / "sk_alt.py"), "train", "--tag", self.tag] + self.args + (["--resume"] if "--resume" not in self.args else [])
        self.p = subprocess.Popen(cmd, stdout=open(self.log, "ab"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env={**os.environ, **self.env}, start_new_session=True)
        self.state, self.moved, self.size = "run", time.time(), -1
        self.t0, self.kept = self.t0 or time.time(), time.time()
        say(f"시작 {self.tag}" + (f" (다시 {self.tries - 1}/{self.a.retry} — 저장본이 있으면 거기서)" if self.tries > 1 else ""))

    def kill(self):
        for s, w in ((signal.SIGTERM, 20), (signal.SIGKILL, 10)):
            try:
                os.killpg(self.p.pid, s)
            except ProcessLookupError:
                pass
            try:
                return self.p.wait(w)
            except subprocess.TimeoutExpired:
                continue

    def poll(self):
        rc = self.p.poll()
        size = self.log.stat().st_size if self.log.exists() else 0
        if size != self.size:
            self.size, self.moved = size, time.time()
        elif rc is None and time.time() - self.moved > self.a.stall_min * 60:
            say(f"!!! {self.tag}: 로그가 {self.a.stall_min:g} 분 동안 그대로 — 멈춘 것으로 보고 끈다")
            self.kill()
            rc = 124
        if rc is None:
            self.keep()
            return
        # 묶음으로 띄운 일꾼이 남지 않게
        try:
            os.killpg(self.p.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        if rc == 0 and self.finished():
            self.state = "done"
            say(f"끝 {self.tag} · {(time.time() - self.t0) / 60:.1f} 분 · {self.last_row()}")
            self.keep_final()
            return
        why = [x for x in self.tail(40) if x and not x.startswith((" ", "\t"))][-1:] or ["?"]
        say(f"!!! {self.tag}: 종료 코드 {rc} — {why[0][:260]}")
        self.state = "wait" if self.tries <= self.a.retry else "fail"

    def last_row(self):
        rows = [x for x in self.tail(12) if "/" in x and "상대 깊이" in x]
        return rows[-1].split("] ", 1)[-1].replace("남은", "앞으로")[:260] if rows else "아직 100 걸음 전"

    def zip_path(self, kind="last"):
        return Path(self.a.keep_dir) / f"{self.tag}_{kind}.zip" if self.a.keep_dir else None

    def keep_final(self):
        """끝난 학습의 가중치 (final.pt) 와 기록을 바로 결과 폴더에 — 같은 작업의 다른 학습이 도는 동안 작업이 끊겨도 잃지 않게. 다 쓴 다음에 이어 할 저장본을 지운다."""
        z = self.zip_path("final")
        if not z:
            return
        z.parent.mkdir(parents=True, exist_ok=True)
        files = [(CKPT / self.tag / "final.pt", f"ckpt/{self.tag}.pt")] + [(f, f"runs/{self.tag}/{f.name}") for f in sorted((RUNS / self.tag).glob("*")) if f.is_file()]
        tmp = z.with_suffix(".tmp")
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED, allowZip64=True) as f:
            for src, name in files:
                if src.exists():
                    f.write(src, name)
        tmp.replace(z)
        self.zip_path().unlink(missing_ok=True)
        say(f"{self.tag}: 가중치와 기록을 결과 폴더에 ({z.stat().st_size / 2 ** 30:.2f} GiB)")

    def keep(self):
        z, src = self.zip_path(), CKPT / self.tag / "last.pt"
        if not z or time.time() - self.kept < self.a.keep_h * 3600 or not src.exists():
            return
        self.kept = time.time()
        z.parent.mkdir(parents=True, exist_ok=True)
        tmp = z.with_suffix(".tmp")
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED, allowZip64=True) as f:    # last.pt 는 이름 바꾸기로 저장되므로 (tmp → last.pt) 읽는 동안 바뀌어도 열어 둔 파일은 그대로다
            f.write(src, f"{self.tag}/last.pt")
        tmp.replace(z)
        say(f"{self.tag}: 이어 할 수 있는 저장본을 결과 폴더에 ({z.stat().st_size / 2 ** 30:.2f} GiB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--py", default=sys.executable)
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--par", type=int, default=1)
    ap.add_argument("--retry", type=int, default=2)
    ap.add_argument("--stall_min", type=float, default=60)
    ap.add_argument("--progress_sec", type=int, default=1800)
    ap.add_argument("--logdir", required=True)
    ap.add_argument("--keep_dir", default="")
    ap.add_argument("--keep_h", type=float, default=3.0)
    ap.add_argument("--poll", type=float, default=3.0)
    a = ap.parse_args()
    Path(a.logdir).mkdir(parents=True, exist_ok=True)
    jobs = [Job(a, d) for d in json.loads(a.jobs)]
    stop = []
    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, lambda *_: stop.append(1))
    shown = time.time()
    while True:
        for j in jobs:
            if j.state == "run":
                j.poll()
        if stop:
            for j in jobs:
                if j.state == "run":
                    j.kill()
            say("멈춤 신호 — 도는 학습을 끔")
            return 130
        busy = sum(j.state == "run" for j in jobs)
        for j in jobs:
            if busy < a.par and j.state == "wait":
                if j.tries == 0 and j.finished():
                    j.state = "done"
                    say(f"{j.tag} 는 이미 끝남 — 건너뜀")
                    continue
                j.start()
                busy += 1
        if not busy and not any(j.state == "wait" for j in jobs):
            break
        if time.time() - shown >= a.progress_sec:
            shown = time.time()
            for j in jobs:
                if j.state == "run":
                    say(f"{j.tag} {j.last_row()}")
        time.sleep(a.poll)
    bad = [j.tag for j in jobs if j.state == "fail"]
    say("모두 끝" if not bad else "!!! 실패: " + " · ".join(bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
