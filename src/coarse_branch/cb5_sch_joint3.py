"""(11-23 사용자 '1 · 2 단계 구조를 빠르게 결정해서 배율 헤드를 무엇으로 할 것인지 결정') 배율 헤드 여덟 조합을 한 실행에서 비교 — 2 단계 '두 헤드 같이'.
cb5_sch_joint2.py (joint2) 와 같은 사진 · 순서 · 걸음 · 학습률 일정 · 뒤집기만 · 상대 깊이 헤드 (같은 씨앗 → 같은 초기값) · z 는 기울기를 끊고 씀. 기하 토큰은 예전 것 (abl_LU_s1, 배율 토큰 없음) 고정.
다른 것은 배율 후보뿐. 모두 'VLM 특징 (F3 · F4) 을 칸마다 읽어 토큰 칸의 절대 로그 깊이 m 을 내고, 하늘 아닌 칸의 (m − 칸 평균 ln z) 가운데 값을 사진 배율로' (cb2_stage2.compose) 쓰는 헤드. 세 갈림 2 × 2 × 2:
  구조      sm = 작은 헤드 (cb2_stage2.ScaleHead · 2.79 M · 처음부터)          fp = 앞부분 헤드 (cb3_scale2 CoarseDPT · 18.13 M · 원래 깊이 헤드의 굵은 앞부분 가중치에서 시작 + 새 출력층)
  정답 사진  cell = 칸 깊이 (각 칸이 자기 칸의 정답 평균을 맞힘)                  vote = 칸 투표 (하늘 아닌 모든 칸의 (m − 칸 평균 ln z) 가 z 를 정답에 맞추는 배율 s* 를 가리킴)
  정답 없는 사진  a = 붙잡기 (원래 DepthVLM 값: cell 은 원래 헤드 칸 값 m0 · vote 는 s0)   l = 정답만 (그 사진은 이 후보의 학습에 안 씀 — 원래 DepthVLM 값을 목표로 한 번도 안 씀)
  이름 = <구조>_<목표>_<정답 없는 사진>  예: fp_vote_a = 지금까지 규칙이 고른 것 (joint2 의 dptv 와 같은 구조 · 목표 · 학습률).
같은 구조의 네 후보는 같은 시작 가중치 (다른 것은 목표 · 정답 없는 사진뿐). 학습률은 cb3_scale2 와 같음 (작은 헤드 = 모두 lr_scale · 앞부분 헤드 = 가져온 층 lr_proj · 새 층 lr_scale). 손실 식도 cb3_scale2.losses 와 같음.
저장 ~/checkpoints/dvsilog/coarse_branch/v2/<tag>/final.pt = R (prop) · H · cfg. 끝에 검증 700 · HyperSim 500 (보고만). 채점 · 판정은 cb5_eval_heads.py.
    ~/venv/depthvlm/bin/python -I -B -u cb5_sch_joint3.py --read <1 단계 final.pt> --tag <꼬리표> --inline --n_geo 600 --detail conv [--limit N] [--val_limit N] [--resume]
"""
import argparse
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import cb_common as B  # noqa: E402
import cb2_common as C  # noqa: E402
import cb2_data as D  # noqa: E402
import cb3_scale2 as S3  # noqa: E402
from cb5_sch_joint import JointSet  # noqa: E402  (같은 자료 클래스 — 사진 전체 · 뒤집기만)

CANDS = tuple(f"{s}_{t}_{u}" for s in ("sm", "fp") for t in ("cell", "vote") for u in ("a", "l"))
BUILD = dict(sm="gt", fp="dpt")                                      # cb3_scale2.build_heads 의 이름 (구조만 씀: gt → small · dpt → dpt1)


def build_cands(S2, base):
    """여덟 후보 — 앞부분 헤드를 먼저 만든다 (joint2 의 dptv 와 같은 난수 자리). 같은 구조끼리는 같은 시작 가중치."""
    first = {s: S3.build_heads(S2, base, [BUILD[s]])[BUILD[s]] for s in ("fp", "sm")}
    H = {}
    for k in CANDS:
        s = k[:2]
        H[k] = S3.build_heads(S2, base, [BUILD[s]])[BUILD[s]]
        H[k].load_state_dict(first[s].state_dict())
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--read", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--stream", default="s2")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--val_limit", type=int, default=0)
    ap.add_argument("--sets", nargs="*", default=["val", "hyper"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--resume", action="store_true")
    a, rest = ap.parse_known_args()
    sys.argv = sys.argv[:1] + rest                                    # 남은 인자 (--inline · --n_geo · --detail) 는 cb3_stage2 가 읽는다
    import cb3_stage2 as W
    S2 = W.S2
    assert not S2.ARGV, ("모르는 인자", S2.ARGV)
    assert W.INLINE and W.DETAIL == "conv" and W.N_GEO == 600, "abl_LU 와 같은 구성 (--inline --n_geo 600 --detail conv) 이어야 한다"
    HP, DEV, F, S1 = S2.HP, S2.DEV, S2.F, S2.S1
    import resource
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (65536 if hard == resource.RLIM_INFINITY else min(hard, 65536), hard))

    torch.manual_seed(S1.HP["seed"])                                  # cb5_sch_joint · joint2 와 같은 순서 (씨앗 → 모델 → heads()) — 상대 깊이 헤드의 초기값이 같다
    out, ck = S2.RUNS / a.tag, S2.CKPT / a.tag
    out.mkdir(parents=True, exist_ok=True)
    ck.mkdir(parents=True, exist_ok=True)
    stream = pd.read_parquet(C.V2 / f"stream_{a.stream}.parquet")
    if a.limit:
        stream = stream.iloc[: a.limit]
    net = S2.Net(a.read)
    Rs, _ = net.heads()
    R = Rs["prop"]
    del Rs
    H = {k: v.to(DEV) for k, v in build_cands(S2, net.base).items()}
    cfg = dict(read=str(a.read), stream=a.stream, n=len(stream), flags=rest, cands=list(CANDS), aug="flip_only", z_for_scale="current_detached")

    opt = dict(prop=W.S2D.optimizers({"prop": R}, HP, torch)["prop"])
    for k in CANDS:                                                   # cb3_scale2 와 같은 묶음 · 학습률
        if k.startswith("fp"):
            new = {id(q) for q in H[k].new_params()}
            opt[k] = torch.optim.AdamW([dict(params=[q for q in H[k].parameters() if id(q) not in new], lr=HP["lr_proj"]), dict(params=H[k].new_params(), lr=HP["lr_scale"])], weight_decay=0.0)
        else:
            opt[k] = torch.optim.AdamW(H[k].parameters(), lr=HP["lr_scale"], weight_decay=0.0)
    params = dict(prop=list(R.parameters()), **{k: list(H[k].parameters()) for k in CANDS})
    base_lr = {k: [g["lr"] for g in o.param_groups] for k, o in opt.items()}
    acc = HP["accum"]
    total = len(stream) // acc
    warm = min(HP["warmup"], max(1, total // 10))
    sched = lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, total))))

    def base3(z, feats, ph, pw, ln0, sky_logit):
        """배율 후보가 보는 값 — z 는 기울기를 끊은 지금 상대 깊이 (cb5_sch_joint.base3 · cb3_scale2.base 와 같은 식)."""
        lz = z.detach().float().clamp_min(1e-4).log()
        clear = sky_logit <= 0
        if not bool(clear.any()):
            clear = torch.ones_like(clear)
        m0 = F.avg_pool2d(ln0[None, None], 4)[0, 0]
        zc = F.avg_pool2d(lz[None, None], 32)[0, 0]
        return dict(feats=[f.detach() for f in feats], ph=ph, pw=pw, lz=lz, zc=zc, m0=m0, sky=sky_logit, clear=clear, s0=S2.compose(lz, m0, sky_logit))

    cells = lambda k, b: H[k](b["feats"], b["ph"], b["pw"])            # 토큰 칸마다 절대 로그 깊이 m
    scale = lambda k, b: S2.compose(b["lz"], cells(k, b), b["sky"])   # 추론 규칙 그대로 (하늘 아닌 칸의 가운데 값)

    def losses(it):
        p0, feats, ph, pw = net.main_pass(it["inp"])
        assert (ph, pw) == (int(it["nh"]), int(it["nw"])), ("토큰 격자가 다름", ph, pw, it["nh"], it["nw"])
        geo, sky_logit = net.geo_feats(ph, pw)
        ln0 = S2.cell_log(p0, ph, pw)
        # 상대 깊이 헤드 — cb5_sch_joint · joint2 그대로
        tgt = {k: (it[k][None] if torch.is_tensor(it[k]) and it[k].dim() == 2 else torch.tensor([float(it[k])], device=DEV)) for k in ("Gc", "wg", "Tc", "qc", "skyc", "has", "gate", "unl")}
        q = (1.0 - tgt["skyc"]).clamp(0, 1)
        if float(q.sum()) <= 0:
            q = torch.ones_like(q)
        z = net.predict(R, feats, geo, ph, pw)
        r8 = S2.cell_log(z, ph, pw)[None]
        l_shape, p = S1.stage1_loss(r8, None, tgt, HP["shape"])
        l_anchor = HP["w_anchor"] * (B.wmean(r8, q) - B.wmean(ln0[None], q)).pow(2).mean()
        parts = {f"rel_{k}": v for k, v in p.items() if k in ("loss", "gt", "fill", "gm")}
        L = dict(prop=l_shape + l_anchor)
        # 배율 후보 — cb3_scale2.losses 와 같은 식 (z 기울기 끊음)
        b = base3(z, feats, ph, pw, ln0, sky_logit)
        G16, w16, cl = it["G16"], it["w16"], b["clear"]
        has = float((w16 > 0).float().mean()) >= S3.MIN_GT
        if has:
            Gt, wt = (x[0] for x in B.mpool(G16[None], w16[None], ph, pw))                    # 토큰 칸의 정답 평균 · 정답 몫
            s_star = (w16 * (G16 - F.avg_pool2d(b["lz"][None, None], 16)[0, 0])).sum() / w16.sum()   # z 에 딱 맞는 배율
        for k in CANDS:
            _, tg, un = k.split("_")
            if not has and un == "l":
                continue                                              # 정답만: 정답 없는 사진은 이 후보의 학습에 안 씀
            m = cells(k, b)
            if tg == "cell":
                L[k] = (wt * (m - Gt).abs()).sum() / wt.sum() if has else (m - b["m0"]).abs()[cl].mean()
            else:
                L[k] = (m - b["zc"] - (s_star if has else b["s0"])).abs()[cl].mean()
        return L, parts, has

    @torch.no_grad()
    def validate(name, limit=0):
        mods = [R] + list(H.values())
        for h in mods:
            h.eval()
        ds = S3.val_set(S2, limit) if name == "val" else S3.HyperSet(limit)
        rows = []
        for it in torch.utils.data.DataLoader(ds, batch_size=None, collate_fn=S2.one_item, **D.mp(a.workers)):
            it = S2.to_dev(it)
            p0, feats, ph, pw = net.main_pass(it["inp"])
            geo, sky_logit = net.geo_feats(ph, pw)
            z = net.predict(R, feats, geo, ph, pw)
            ln0 = S2.cell_log(p0, ph, pw)
            b = base3(z, feats, ph, pw, ln0, sky_logit)
            G_, w_ = it["G"][None], it["w"][None]
            t = ds.t.iloc[int(it["n"])]
            r8 = S2.cell_log(z, ph, pw)
            mu = lambda s: B.score((r8 + s)[None], G_, w_)[1].item()
            row = dict(i=int(t.i), ds=t.ds, grp=str(t.grp))
            row["silog_orig"], row["mu_orig"] = (x.item() for x in B.score(ln0[None], G_, w_))
            row["silog_prop"] = B.score(r8[None], G_, w_)[0].item()
            row["mu_head0"] = mu(b["s0"])
            for k in CANDS:
                row["mu_" + k] = mu(scale(k, b))
            rows.append(row)
        for h in mods:
            h.train()
        return pd.DataFrame(rows).sort_values("i").reset_index(drop=True)

    def save(path, with_opt, step, log):
        tmp = Path(str(path) + ".tmp")
        torch.save(dict(R={"prop": R.state_dict()}, H={k: H[k].state_dict() for k in CANDS}, opt={k: o.state_dict() for k, o in opt.items()} if with_opt else None,
                        step=step, log=log, n=len(stream), cfg=cfg, hp=HP), tmp)
        tmp.replace(path)

    step, log = 0, []
    if a.resume and (ck / "last.pt").exists():
        st = torch.load(ck / "last.pt", map_location="cpu", weights_only=False)
        assert st["n"] == len(stream) and st["cfg"] == cfg, (st["n"], st["cfg"])
        R.load_state_dict(st["R"]["prop"])
        for k in CANDS:
            H[k].load_state_dict(st["H"][k])
        for k, o in opt.items():
            o.load_state_dict(st["opt"][k])
        step, log = st["step"], st["log"]
        print(f"[{a.tag}] 이어 하기: 걸음 {step}/{total}", flush=True)
    print(f"[{a.tag}] 토큰 {a.read} · 사진 {len(stream)} 장 (stream {a.stream} · 뒤집기만) · 걸음 {total} · 학습하는 매개변수 (M) 상대 깊이 헤드 {sum(q.numel() for q in params['prop']) / 1e6:.1f} · "
          + " · ".join(f"{k} {sum(q.numel() for q in H[k].parameters()) / 1e6:.2f}" for k in CANDS), flush=True)
    dl = torch.utils.data.DataLoader(JointSet(stream), batch_size=None, sampler=range(step * acc, total * acc), collate_fn=S2.one_item, prefetch_factor=4, **D.mp(a.workers))
    t0, run, n0, n_in, n_gt = time.time(), {}, step, 0, 0
    for it in dl:
        it = S2.to_dev(it)
        if n_in == 0:
            for k, o in opt.items():
                for g, lr0 in zip(o.param_groups, base_lr[k]):
                    g["lr"] = lr0 * sched(step)
                o.zero_grad(set_to_none=True)
        L, parts, has = losses(it)
        n_gt += has
        for k, v in L.items():
            (v / acc).backward()
            run.setdefault(k, []).append((v.item(), 1.0))
        for k, v in parts.items():
            run.setdefault(k, []).append(v)
        n_in += 1
        if n_in < acc:
            continue
        n_in = 0
        for k, o in opt.items():
            if not all(torch.isfinite(q.grad).all() for q in params[k] if q.grad is not None):
                raise RuntimeError(f"기울기가 유한하지 않음 ({k}, 걸음 {step})")
            torch.nn.utils.clip_grad_norm_(params[k], HP["clip"])
            o.step()
        step += 1
        if step % 100 == 0 or step == total:
            row = dict(step=step, sec_per_img=(time.time() - t0) / ((step - n0) * acc), gpu_gb=torch.cuda.max_memory_allocated() / 2 ** 30, gt_frac=n_gt / ((step - n0) * acc),
                       **{k: sum(x for x, _ in v) / max(1.0, sum(c for _, c in v)) for k, v in run.items()})
            log.append(row)
            run = {}
            print(f"[{a.tag}] {step}/{total} 상대 깊이 {row['prop']:.4f} (정답 {row['rel_gt']:.4f} · 채움 {row['rel_fill']:.4f} · 기울기 {row['rel_gm']:.4f}) · 배율 "
                  + " · ".join(f"{k} {row.get(k, float('nan')):.4f}" for k in CANDS) + f" | 정답 사진 몫 {row['gt_frac']:.2f} · {row['sec_per_img']:.2f} 초/장 · GPU {row['gpu_gb']:.1f} GB"
                  f" · 남은 {(total - step) * acc * row['sec_per_img'] / 60:.0f} 분", flush=True)
            pd.DataFrame(log).to_csv(out / "train_log.csv", index=False)
        if step % 1000 == 0 and step < total:
            save(ck / "last.pt", True, step, log)
    save(ck / "final.pt", False, step, log)
    for name in a.sets:
        validate(name, a.val_limit).to_csv(out / f"scale_{name}.csv", index=False)
        print(f"[{a.tag}] {name} 채점 끝 (숫자는 cb5_eval_heads report 에서)", flush=True)
    print(f"[{a.tag}] 끝 · {(time.time() - t0) / 60:.1f} 분 · EXIT 0", flush=True)


if __name__ == "__main__":
    main()
