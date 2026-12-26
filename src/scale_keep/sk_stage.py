"""순서 3 준비 (RECORD 10 절): '한 번에 대 나눠서' 비교의 학습을 이 세션에서 돌리는 감싸개.
다른 세션의 코드 (coarse_branch) 는 import 해서 그대로 쓰고 고치지 않는다. 이 프로세스 안에서만 저장 경로 (scale_keep/stage) 와 아래 한 가지씩을 바꿔 낀다.
  s1flip   1 단계 (기하 토큰) — abl_LU_s1 과 같은 사진 · 순서 · 조리법 (cb3_stage1 · stream s1), 다른 것은 증강뿐: 사진 전체 · 뒤집기만 (자르기 · 색 흔들기 · 흐림 없음)
  s2joint  2 단계 '두 헤드 같이' — heads8 과 같은 조리법 (cb5_sch_joint3 · stream s2 · 사진 전체 · 뒤집기만), 토큰만 --read 로 준 것을 쓴다
  build    '한 번에' 의 학습 순서 (1 단계 사진 + 2 단계 사진을 고르게 섞은 한 줄) 를 cb6_one_stage.build 와 같은 식으로 scale_keep 쪽에 만든다 (GPU 없음)
  one      한 번에 (cb6_one_stage.train 그대로 — 토큰 + 상대 깊이 헤드 + 배율 후보 여덟을 처음부터 같이) — 학습 순서만 위에서 만든 파일을 읽게 한다
  buildL   (12-10 · RECORD 11 절) '한 번에 · 정답 사진만' 의 학습 순서 = 위 한 줄에서 정답 사진 줄만 남긴 것 (순서 · 번호 · 뒤집기 그대로 · GPU 없음) → one --stream oneL 로 학습
    ~/venv/depthvlm/bin/python -I -B -u sk_stage.py s1flip --tag two_flip_s1 --workers 10 --resume [--limit N] [--eval_limit N]
    ~/venv/depthvlm/bin/python -I -B -u sk_stage.py s2joint --read <1 단계 final.pt> --tag two_flip --workers 6 --resume [--limit N] [--val_limit N]
    ~/venv/main/bin/python -I -B sk_stage.py build
    ~/venv/depthvlm/bin/python -I -B -u sk_stage.py one --tag one374 --workers 6 --resume [--limit N] [--val_limit N]
    ~/venv/main/bin/python -I -B sk_stage.py buildL
    ~/venv/depthvlm/bin/python -I -B -u sk_stage.py one --stream oneL --tag oneL125 --workers 6 --resume [--limit N] [--val_limit N]
  → ~/checkpoints/dvsilog/scale_keep/stage/<tag>/{last,final}.pt · ~/data/dvsilog/scale_keep/stage/<tag>/
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CB = HERE.parent / "coarse_branch"
RUNS, CKPT = Path.home() / "data/dvsilog/scale_keep/stage", Path.home() / "checkpoints/dvsilog/scale_keep/stage"
FLAGS = ["--inline", "--n_geo", "600", "--detail", "conv"]
STRUCT_READ = str(Path.home() / "checkpoints/dvsilog/coarse_branch/v2/abl_LU_s1/final.pt")   # '한 번에' 가 구조를 붙이는 데만 쓰는 1 단계 체크포인트 (값은 버린다 — cb6_one_stage)
ONE_STREAM = RUNS / "stream_one.parquet"
ONE_L_STREAM = RUNS / "stream_oneL.parquet"                            # 정답 사진만 (12-10)
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(CB))


def stage2_module():
    """cb3_stage2 를 논문과 같은 구성 (메모 없는 토큰 600 개 · 합치기 전 특징 conv) 으로 불러오고 저장 경로를 scale_keep 쪽으로."""
    keep = sys.argv[:]
    sys.argv = sys.argv[:1] + FLAGS
    import cb3_stage2 as W
    sys.argv = keep
    assert not W.S2.ARGV and W.INLINE and W.N_GEO == 600 and W.DETAIL == "conv"
    W.S2.RUNS, W.S2.CKPT = RUNS, CKPT
    return W


def s1flip(args):
    sys.argv = [sys.argv[0], "train", "--arm", "read", "--stream", "s1", "--inline", "--n_geo", "600", "--sets", "val", "hyper"] + args
    import cb3_stage1 as W1
    import sk_stage_data as SD
    S1, D = W1.S1, W1.D
    assert W1.INLINE and D.N_GEO == 600
    S1.RUNS, S1.CKPT = RUNS, CKPT
    _load = S1.load_stream
    S1.load_stream = lambda name, limit=0: SD.whole(_load(name, limit))
    D.StreamSet = SD.FlipOnlySet
    print(f"[sk_stage] 1 단계 · 사진 전체 · 뒤집기만 (자르기 · 색 흔들기 · 흐림 없음) · 저장 {CKPT}", flush=True)
    S1.main()


def s2joint(args):
    W = stage2_module()
    sys.argv = [sys.argv[0]] + args + FLAGS
    import cb5_sch_joint3 as J
    print(f"[sk_stage] 2 단계 '두 헤드 같이' (heads8 조리법) · 저장 {CKPT}", flush=True)
    J.main()


def build_one():
    """cb6_one_stage.build 와 같은 식 (같은 섞는 열쇠 · 같은 열 · 같은 번호) — 저장만 scale_keep 쪽에. 8 화소 선생 지도가 없는 무라벨은 뺀다."""
    import numpy as np
    import pandas as pd
    import cb2_common as C
    import cb6_one_stage as O
    s1, s2 = pd.read_parquet(C.V2 / "stream_s1.parquet"), pd.read_parquet(C.V2 / "stream_s2.parquet")
    assert not (set(zip(s1.kind, s1.src)) & set(zip(s2.kind, s2.src))), "1 · 2 단계 사진이 겹침"
    s1["part"], s2["part"] = 1, 2
    lab = s1[s1.kind == "L"]
    miss_gt = int(sum(not C.map_path(O.GT8_L1, int(i)).exists() for i in lab.src))
    assert miss_gt == 0, f"1 단계 정답 사진의 8 화소 정답이 {miss_gt} 장 없음"
    has8 = np.array([(k == "L") or C.map_path(C.V2 / "teacher/m8", int(s)).exists() for k, s in zip(s1.kind, s1.src)])
    print(f"[sk_stage build] 1 단계 사진 {len(s1)} 장 (정답 {len(lab)} · 무라벨 {(s1.kind == 'U').sum()}) 중 8 화소 선생 지도가 없는 무라벨 {int((~has8).sum())} 장 → 뺌", flush=True)
    s1 = s1[has8]
    key = np.concatenate([(np.arange(len(s1)) + 0.5) / len(s1), (np.arange(len(s2)) + 0.5) / len(s2)])
    t = pd.concat([s1, s2], ignore_index=True).iloc[np.argsort(key, kind="stable")][["kind", "src", "ph", "pw", "flip", "part"]].reset_index(drop=True)
    t.insert(0, "k", 30_000_000 + np.arange(len(t)))
    RUNS.mkdir(parents=True, exist_ok=True)
    t.to_parquet(ONE_STREAM, index=False)
    print(f"[sk_stage build] 한 줄 {len(t)} 장 · 정답 {(t.kind == 'L').sum()} · 무라벨 {(t.kind == 'U').sum()} · 2 단계 사진 {(t.part == 2).sum()} · 앞 12 줄의 몫 {t.part.iloc[:12].tolist()} → {ONE_STREAM}", flush=True)
    if int((~has8).sum()) == 0:                                       # 빠진 것이 없으면 그쪽 build (--dry) 와 같은 표여야 한다
        ref = O.build(True)
        assert ref.equals(t), "cb6_one_stage.build 와 다른 표"
        print("[sk_stage build] cb6_one_stage.build (--dry) 와 같은 표임을 확인", flush=True)


def build_one_l():
    """'한 번에 · 정답 사진만' 의 학습 순서: '한 번에' 의 한 줄 (stream_one) 에서 무라벨 줄만 뺀다 — 남은 정답 사진의 순서 · 번호 (k) · 뒤집기는 그대로."""
    import pandas as pd
    t = pd.read_parquet(ONE_STREAM)
    lab = t[t.kind == "L"].reset_index(drop=True)
    assert len(lab) and (lab.k.diff().dropna() > 0).all() and not lab.duplicated(["kind", "src"]).any()
    lab.to_parquet(ONE_L_STREAM, index=False)
    tok = lambda d: float((d.ph * d.pw).mean())
    print(f"[sk_stage buildL] 한 줄 {len(t)} 장 (정답 {len(lab)} · 무라벨 {len(t) - len(lab)}) → 정답 사진만 {len(lab)} 장 · 걸음 {len(lab) // 4} · 2 단계 사진 {(lab.part == 2).sum()}"
          f" · 앞 12 줄의 몫 {lab.part.iloc[:12].tolist()} · 사진마다 토큰 수 평균 {tok(lab):.0f} (전체 {tok(t):.0f}) → {ONE_L_STREAM}", flush=True)


def one(args):
    W = stage2_module()
    import pandas as pd
    _read = pd.read_parquet

    mine = {ONE_STREAM.name, ONE_L_STREAM.name}

    def read_parquet(path, *a, **k):                                  # 학습 순서 'one' · 'oneL' 만 scale_keep 쪽 파일에서 (그쪽 폴더에는 만들지 않았다)
        name = Path(str(path)).name
        return _read(RUNS / name if name in mine else path, *a, **k)

    pd.read_parquet = read_parquet
    sys.argv = [sys.argv[0], "--read", STRUCT_READ] + args + FLAGS
    import cb6_one_stage as O
    stream = RUNS / f"stream_{args[args.index('--stream') + 1] if '--stream' in args else 'one'}.parquet"
    assert stream.name in mine and stream.exists(), stream
    print(f"[sk_stage] 한 번에 (토큰 + 상대 깊이 헤드 + 배율 후보를 처음부터 같이) · 학습 순서 {stream} · 저장 {CKPT}", flush=True)
    O.train()


if __name__ == "__main__":
    mode, rest = sys.argv[1], sys.argv[2:]
    del sys.argv[1:]
    dict(s1flip=lambda: s1flip(rest), s2joint=lambda: s2joint(rest), build=build_one, buildL=build_one_l, one=lambda: one(rest))[mode]()
