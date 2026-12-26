"""(12-24 · RECORD '대안 비교') DepthVLM 에 기하 정보를 더하는 자리를 바꾼 세 갈래의 학습 — 우리 (읽기 전용 토큰) · 인코더 직접 학습 · 마스크 없는 토큰.
학습은 최종 모델과 같은 코드 (cb6_one_stage.train) 를 고치지 않고 그대로 부른다. 바뀌는 것은 sk_alt_model.patch_stage2 가 갈아 끼우는 '자리' 하나뿐이다
→ 손실과 그 무게 · 사진과 순서 · 뒤집기 · 배치 1 × 누적 4 · 걸음 수 · warmup · cosine · 헤드 구조와 초기값 · 배율 후보 · 저장 꼴이 세 갈래에서 같다.

  train  --arm tok|enc|open --tag <이름> [--stream one] [--seed 0] [--lr_lora 1e-4] [--limit N] [--sets val] [--val_limit N] [--workers 8] [--resume]
         --seed s : 초기값의 씨앗 1111 + s (0 = 로컬에서 학습한 최종 모델과 같은 초기값). 사진 순서와 뒤집기는 학습 순서 파일에 있어 씨앗과 무관하다.
  pick   [--name <줄>] --tags <이름 …>   학습률 고르기: 검증 사진 (7 데이터셋 × 100) 의 SILog 평균이 가장 낮은 것 (평가 6 세트는 쓰지 않는다)
  eval   --arm … --heads <final.pt> --tag <이름> [--sets …] [--limit N] [--bands]     평가 6 세트 (sk_struct.evaluate 그대로) — 로컬에서
  → ~/checkpoints/dvsilog/scale_keep/stage/<tag>/{last,final}.pt · ~/data/dvsilog/scale_keep/stage/<tag>/{train_log.csv, scale_val.csv, meta.json}
환경 변수: DV_DEVICE=cpu (흐름 시험) · DV_FP32=1 (fp32 로 올림 — 시험) · DV_CKPT=1 (중간값을 다시 계산해 메모리를 아낌) · DV_STOP_AT=N (전체 일정 그대로 N 걸음에서 멈춤 — 시험) · DV_SAVE_EVERY=N (저장 간격 — 시험)
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_TOKEN_PATH", "/nonexistent/token")          # 가중치는 받아 둔 것만 쓴다 — 이 PC 에 저장된 로그인은 읽지 않는다
os.environ.setdefault("HF_STORED_TOKENS_PATH", "/nonexistent/stored_tokens")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "coarse_branch"))
RUNS, CKPT = Path.home() / "data/dvsilog/scale_keep/stage", Path.home() / "checkpoints/dvsilog/scale_keep/stage"
DEVICE, FP32 = os.environ.get("DV_DEVICE", "cuda"), os.environ.get("DV_FP32", "0") == "1"


def take(args, name, default=None, cast=str):
    if name not in args:
        return default
    i = args.index(name)
    v = cast(args[i + 1])
    del args[i:i + 2]
    return v


def stage2(arm):
    """cb3_stage2 를 최종 모델과 같은 구성으로 불러오고 (sk_stage.stage2_module) '자리' 만 바꿔 낀다 → W."""
    import sk_stage as ST
    ST.STRUCT_READ = struct_file()
    W = ST.stage2_module()
    if DEVICE != "cuda" or FP32:
        to_device(W)
    import sk_alt_model as A
    A.patch_stage2(W, arm)
    return W


def to_device(W):
    """시험용: 다른 장치 · fp32 로. 학습 코드의 'cuda' 상수와 모델을 올리는 자리만 바꾼다."""
    import torch
    import geo_mix as G
    S2 = W.S2
    for m in (S2, S2.S1, S2.B, G):
        if hasattr(m, "DEV"):
            m.DEV = DEVICE
    from model import Qwen3VLForConditionalGeneration as Q
    if not hasattr(Q, "_sk_alt"):
        orig = Q.from_pretrained.__func__

        def load(cls, *a, **k):
            k["device_map"] = DEVICE if DEVICE != "cuda" else "cuda:0"
            if FP32:
                k["torch_dtype"] = torch.float32
            return orig(cls, *a, **k)
        Q.from_pretrained, Q._sk_alt = classmethod(load), True


def struct_file():
    """cb3_stage2.attach 가 '구조' 를 붙이려고 읽는 파일. 값은 cb6_one_stage.train 이 곧바로 버리므로 (LoRA · 시작 벡터 · 하늘 탐침을 새로 초기화) 없으면 0 으로 채워 만든다."""
    real = Path.home() / "checkpoints/dvsilog/coarse_branch/v2/abl_LU_s1/final.pt"
    if real.exists():
        return str(real)
    p = CKPT / "struct_zero.pt"
    if not p.exists():
        import torch
        d, inner, L, r = 1024, 4096, 24, 64
        dims = ((d, 3 * d), (d, d), (d, inner), (inner, d))
        geo = dict(A=[torch.zeros(r, i) for _ in range(L) for i, _ in dims], B=[torch.zeros(o, r) for _ in range(L) for _, o in dims], e=torch.zeros(d), taps=(5, 11, 17, 23))
        sky = {"0.weight": torch.ones(d), "0.bias": torch.zeros(d), "1.weight": torch.zeros(1, d), "1.bias": torch.full((1,), -2.0)}
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(str(p) + f".{os.getpid()}")
        torch.save(dict(state=dict(geo=geo, sky=sky)), tmp)
        tmp.replace(p)
    return str(p)


def stream_patch():
    """학습 순서 파일은 scale_keep 쪽 폴더에서 읽는다 (sk_stage.one 과 같은 방식)."""
    import pandas as pd
    _read = pd.read_parquet

    def read_parquet(path, *a, **k):
        name = Path(str(path)).name
        mine = RUNS / name
        return _read(mine if name.startswith("stream_") and mine.exists() else path, *a, **k)
    pd.read_parquet = read_parquet


def fingerprint(W, out):
    """학습을 시작하는 값의 지문을 남긴다: 상대 깊이 헤드 · LoRA · 하늘 탐침 — 같은 씨앗이면 세 갈래가 같아야 한다 (바뀐 것이 '자리' 하나뿐이라는 근거)."""
    import hashlib
    hold, attach, optimizers = {}, W.S2.Net.attach, W.S2D.optimizers

    def md5(ts):
        h = hashlib.md5()
        for t in ts:
            h.update(t.detach().float().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()[:12]

    def attach_(self):
        attach(self)
        hold["net"] = self

    def optimizers_(heads, *a, **k):
        net, R = hold["net"], heads["prop"]
        rows = dict(head=md5(R.parameters()), lora=md5(list(net.geo.A) + list(net.geo.B) + [net.geo.e]), sky=md5(net.sky.parameters()),
                    n_head=sum(q.numel() for q in R.parameters()), n_lora=sum(q.numel() for q in net.geo.parameters() if q.requires_grad), trainable_vlm=sum(q.numel() for q in net.vlm.parameters() if q.requires_grad))
        (out / "init.json").write_text(json.dumps(rows))
        print(f"[sk_alt] 시작 값 지문: 헤드 {rows['head']} · LoRA {rows['lora']} · 하늘 탐침 {rows['sky']} · 학습하는 매개변수 헤드 {rows['n_head'] / 1e6:.2f} M · LoRA {rows['n_lora'] / 1e6:.2f} M · 원래 VLM {rows['trainable_vlm']}", flush=True)
        return optimizers(heads, *a, **k)
    W.S2.Net.attach, W.S2D.optimizers = attach_, optimizers_


def train(args):
    arm, seed, lr = take(args, "--arm"), take(args, "--seed", 0, int), take(args, "--lr_lora", None, float)
    tag, stream = args[args.index("--tag") + 1], args[args.index("--stream") + 1] if "--stream" in args else "one"
    W = stage2(arm)
    import torch
    import sk_alt_model as A
    import sk_stage as ST
    HP1 = W.S2.S1.HP
    HP1["seed"] += seed
    if lr is not None:
        HP1["lr_lora"] = lr
    stream_patch()
    assert (RUNS / f"stream_{stream}.parquet").exists(), stream
    if "--stream" not in args:
        args += ["--stream", stream]
    out = RUNS / tag
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(arm=arm, seed=HP1["seed"], lr_lora=HP1["lr_lora"], stream=stream, args=args, ckpt_mode=A.CKPT, device=DEVICE, torch=torch.__version__,
                gpu=torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu", start=time.strftime("%F %T"))
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    fingerprint(W, out)
    sys.argv = [sys.argv[0], "--read", ST.STRUCT_READ] + args + ST.FLAGS
    go = one_stage_train()
    print(f"[sk_alt] {A.NAME[arm]} · 학습 순서 {stream} · 씨앗 {HP1['seed']} · LoRA 학습률 {HP1['lr_lora']:g} · {meta['gpu']} · 중간값 다시 계산 {'켬' if A.CKPT else '끔'} · 저장 {ST.CKPT / tag}", flush=True)
    go()


def one_stage_train():
    """cb6_one_stage.train. 시험할 때만 (DV_STOP_AT · DV_SAVE_EVERY) 저장 줄 하나를 바꿔 끼운다: 저장 간격 · 정한 걸음에서 멈춤 (학습률 일정은 전체 길이 그대로)."""
    import cb6_one_stage as O
    stop, every = int(os.environ.get("DV_STOP_AT", "0")), int(os.environ.get("DV_SAVE_EVERY", "0"))
    if stop or every:
        import inspect
        src = inspect.getsource(O.train)
        old = '        if step % 1000 == 0 and step < total:\n            save(ck / "last.pt", True, step, log)\n'
        assert src.count(old) == 1
        new = old.replace("step % 1000", f"step % {every or 1000}")
        if stop:
            new += f'        if step == {stop}:\n            print(f"[{{a.tag}}] {{step}}/{{total}} 에서 멈춤 (시험)", flush=True)\n            return\n'
        exec(compile(src.replace(old, new), "cb6_one_stage.train (시험)", "exec"), O.__dict__)
    return O.train


def val_score(tag):
    """검증 700 장: 데이터셋 (100 장씩) 평균의 평균 — 학습률을 고르는 값."""
    import pandas as pd
    t = pd.read_csv(RUNS / tag / "scale_val.csv")
    return float(t.groupby("ds").silog_prop.mean().mean()), float(t.groupby("ds").silog_orig.mean().mean()), len(t), t.ds.nunique()


def pick(args):
    name = take(args, "--name", "lr")
    tags = args[args.index("--tags") + 1:]
    rows = []
    import sk_alt_model as A
    for g in tags:
        m, f = json.load(open(RUNS / g / "meta.json")) if (RUNS / g / "meta.json").exists() else dict(lr_lora=float("nan"), arm="tok"), RUNS / g / "scale_val.csv"
        rows.append((m["lr_lora"], *(val_score(g) if f.exists() else (float("inf"), float("nan"), 0, 0)), g, m["arm"]))
    rows.sort()
    for lr, v, o, n, k, g, arm in rows:
        print(f"[sk_alt pick] {A.NAME[arm]} · LoRA 학습률 {lr:g}: 검증 SILog {v:.3f} (원래 DepthVLM {o:.3f} · {n} 장 · 데이터셋 {k})" + ("" if n else " — 학습이 끝나지 않음 (고르지 않는다)"), flush=True)
    if name == "run":                                                  # 본 실행의 검증 값만 (고르지 않는다)
        return
    best = min(range(len(rows)), key=lambda i: rows[i][1])
    edge = "low" if best == 0 else "high" if best == len(rows) - 1 else "no"
    assert rows[best][3], "끝난 학습이 없음"
    print(f"[sk_alt pick] 고른 LoRA 학습률 {rows[best][0]:g} · 가장자리 {edge}", flush=True)
    (RUNS / f"lr_pick_{name}.json").write_text(json.dumps(dict(lr=rows[best][0], edge=edge, rows=[dict(lr=r[0], val=r[1], orig=r[2], n=r[3], tag=r[5]) for r in rows]), indent=1))


def evaluate(args):
    arm, heads, tag, limit = take(args, "--arm"), take(args, "--heads"), take(args, "--tag"), take(args, "--limit", 0, int)
    bands = "--bands" in args
    import sk_struct as SS
    sets = args[args.index("--sets") + 1:] if "--sets" in args else list(SS.SETS6) + list(SS.SELS)
    W = stage2(arm)
    import argparse
    import sk_common as K
    K.import_stage2 = lambda: (W, W.S2)                                # 이미 '자리' 를 바꿔 낀 것을 그대로 쓴다
    a = argparse.Namespace(exp="stage", read=struct_file(), heads=Path(heads), tag=tag, sets=sets, limit=limit, bands=bands, runs=[], workers=int(os.environ.get("DV_WORKERS", "4")))
    SS.evaluate(a)


if __name__ == "__main__":
    mode, rest = sys.argv[1], sys.argv[2:]
    del sys.argv[1:]
    dict(train=train, pick=pick, eval=evaluate)[mode](rest)
