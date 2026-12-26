"""표 5 (단계 나누기 실험) 의 '토큰 → 두 헤드 같이' 줄 (사용자 11-21: '스테이지를 왜 나누나 · 증강 없이 한 경우도 · 같은 학습량으로 공정 비교').
줄인 규모 기하 토큰 (abl_LU_s1, 고정) 위에서 상대 깊이 헤드 (2 단계의 제안 팔) 와 배율 헤드 (3 단계의 후보 넷) 를 한 실행에서 같이 학습한다.
  사진 · 순서 · 걸음 · 학습률 일정 = abl_LU 의 2 단계 (stream s2 = 떼어 둔 정답 16,634 + 1 단계가 안 본 무라벨 33,268 을 한 번 · 누적 4 → 12,475 걸음 · 200 걸음 올린 뒤 코사인).
  증강 = 뒤집기만 (stream 에 적힌 뒤집기 그대로) · 자르기 · 색 흔들기 · 흐림 없음 (= 3 단계 배율 헤드의 조건 — 두 헤드를 한 번에 배우려면 이 조건이어야 함).
  상대 깊이 헤드: 2 단계와 같은 헤드 · 손실 · 학습률 (cb2_stage2.losses 의 제안 팔 · cb3_stage2 의 --detail conv). 대조 팔은 표 5 에 안 쓰므로 뺌 (제안 팔의 계산 · 초기값과 무관).
  예전 작은 배율 헤드 (2 단계의 S — 원래 헤드 칸 값을 따라 함): 2 단계처럼 같이 학습 (저장 형식을 2 단계와 같게 — 평가 6 세트의 '예전 작은 헤드' 줄).
  배율 후보 넷 (cb4_scale_token: dptv · tok · tokl · pool): 3 단계와 같은 구조 · 목표 · 손실 · 학습률 · 옵티마이저 (각자).
     다만 z 는 지금 학습 중인 상대 깊이 헤드의 출력 — 기울기를 끊고 씀 (MoGe-2 식: 배율 손실이 상대 깊이를 흔들지 않게). 목표도 그때그때 지금 z 로:
     정답 사진 (16 화소 칸 정답이 2 % 이상) = z 를 정답에 맞추는 배율 s* · 정답 없는 사진 = 원래 헤드 칸 값으로 낸 배율 s0.
저장 ~/checkpoints/dvsilog/coarse_branch/v2/<tag>/final.pt = R (prop) · S · H (후보 넷) · cfg → cb5_st1_eval6.py 에 --r · --ckpt 둘 다 이 파일을 준다.
끝에 검증 700 (상대 깊이 SILog · 배율 오차) · HyperSim 500 (배율 오차) — 보고만 (cb4_scale_token 의 검증과 같은 식 · 같은 csv 열).
자료 읽기 일꾼 (forkserver) 이 이 파일을 다시 읽으므로 자료 클래스는 맨 위에 두고, 무거운 일은 main() 안에서만 한다.
    ~/venv/depthvlm/bin/python -I -B -u cb5_sch_joint.py --read <abl_LU_s1 final.pt> --tag sch_joint --inline --n_geo 600 --detail conv [--limit N] [--val_limit N] [--resume]
    ~/venv/depthvlm/bin/python -I -B cb5_sch_joint.py data [--n 6]      (GPU 없이: 자료 한 줄을 2 단계 자료 (cb2_data.S2Set) 와 비교)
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
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
import cb_common as B  # noqa: E402
import cb2_common as C  # noqa: E402
import cb2_data as D  # noqa: E402
import cb3_scale2 as S3  # noqa: E402

CANDS = ("dptv", "tok", "tokl", "pool")


class JointSet(torch.utils.data.Dataset):
    """학습 순서의 자리 → 본 통과 입력 (사진 전체 · 뒤집기만) + 8 화소 칸 목표 (cb2_data.S2Set 과 같은 식) + 16 화소 칸 정답 G16 · w16 (cb3_scale2.TrainSet 과 같은 식)."""

    def __init__(self, stream):
        self.s, self.U = stream.reset_index(drop=True), None

    def __len__(self):
        return len(self.s)

    def __getitem__(self, n):
        torch.set_num_threads(1)
        r = self.s.iloc[n]
        k, ph, pw, src, flip = int(r.k), int(r.ph), int(r.pw), int(r.src), bool(r.flip)
        if r.kind == "L":
            rec = D.recs("train")[src]
            path, full, maps = D.DATA / rec["image"].lstrip("/"), D.canon_frac(rec), D.labeled_maps8(src, ph, pw)
            z = np.load(C.map_path(C.V2 / "gt16", src))
            G16, w16 = torch.from_numpy(z["G"].astype(np.float32)), torch.from_numpy(z["w"].astype(np.float32))
            assert G16.shape == w16.shape == (2 * ph, 2 * pw), (src, tuple(G16.shape), ph, pw)
        else:
            if self.U is None:
                u = C.unlabeled()
                self.U = dict(zip(u.pos.tolist(), u.path.tolist()))
            path, full, maps = C.PLACES / self.U[src], (0.0, 0.0, 1.0, 1.0), D.unlabeled_maps8(src, ph, pw)
            G16 = w16 = torch.zeros(2 * ph, 2 * pw)
        img = D._open(path, (32 * pw, 32 * ph), D.view_box(full, ph, pw, 0, 0, ph, pw))      # 사진 전체 (자르기 없음)
        if flip:
            img, maps, G16, w16 = img.transpose(Image.FLIP_LEFT_RIGHT), [m.flip(-1) for m in maps], G16.flip(-1), w16.flip(-1)
        out = D.coarse_targets(r.kind, maps, 4 * ph, 4 * pw)
        out.update(k=k, nh=ph, nw=pw, inp=D.vlm_inputs(img), G16=G16.contiguous(), w16=w16.contiguous())
        return out


def check_data(n_show):
    """GPU 없이: 뒤집기가 없는 줄은 S2Set(augment=False) 와 같은 값이어야 하고, 뒤집기가 있는 줄은 그것을 좌우로 뒤집은 값이어야 한다."""
    stream = pd.read_parquet(C.V2 / "stream_s2.parquet")
    pick = []
    for kind in ("L", "U"):
        for fl in (False, True):
            pick += stream.index[(stream.kind == kind) & (stream.flip == fl)][: max(1, n_show // 4)].tolist()
    js, ref = JointSet(stream), D.S2Set(stream, augment=False)
    for n in pick:
        a, b = js[n], ref[n]
        fl = bool(stream.flip.iloc[n])
        f = (lambda t: t.flip(-1)) if fl else (lambda t: t)
        eq = (lambda x, y: bool(torch.allclose(x, y, rtol=1e-5, atol=1e-5))) if fl else (lambda x, y: bool(torch.equal(x, y)))   # 뒤집으면 더하는 순서만 달라짐
        same = {key: eq(a[key], f(b[key])) for key in ("Gc", "wg", "Tc", "qc", "skyc")}
        same.update({key: a[key] == b[key] for key in ("has", "gate", "unl", "nh", "nw")})
        pv_same = bool(torch.equal(a["inp"]["pixel_values"], b["inp"]["pixel_values"])) if not fl else None
        g16 = (tuple(a["G16"].shape), float((a["w16"] > 0).float().mean()))
        print(f"[data] 자리 {n} · {stream.kind.iloc[n]} · 뒤집기 {fl} · 격자 {a['nh']}×{a['nw']} · 목표 같음 {all(same.values())} {'' if all(same.values()) else same} · 입력 같음 {pv_same} · G16 {g16}", flush=True)
        assert all(same.values()), same
        assert pv_same in (None, True)
    print("[data] 통과", flush=True)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "data":
        n = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 8
        return check_data(n)
    ap = argparse.ArgumentParser()
    ap.add_argument("--read", required=True)
    ap.add_argument("--tag", default="sch_joint")
    ap.add_argument("--stream", default="s2")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--val_limit", type=int, default=0)
    ap.add_argument("--sets", nargs="*", default=["val", "hyper"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--resume", action="store_true")
    a, rest = ap.parse_known_args()
    sys.argv = sys.argv[:1] + rest                                    # 남은 인자 (--inline · --n_geo · --detail) 는 cb3_stage2 가 읽는다
    import cb3_stage2 as W
    import cb4_scale_token as T
    S2 = W.S2
    assert not S2.ARGV, ("모르는 인자", S2.ARGV)
    assert W.INLINE and W.DETAIL == "conv" and W.N_GEO == 600, "abl_LU 와 같은 구성 (--inline --n_geo 600 --detail conv) 이어야 한다"
    HP, DEV, F, S1 = S2.HP, S2.DEV, S2.F, S2.S1
    import resource                                                  # 작업자가 넘기는 텐서마다 파일 번호를 하나씩 쓴다 (cb2_stage2.main 과 같게)
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (65536 if hard == resource.RLIM_INFINITY else min(hard, 65536), hard))

    torch.manual_seed(S1.HP["seed"])                                  # cb2_stage2.train 과 같은 순서 (씨앗 → 모델 → heads()) — 제안 팔 · S 의 초기값이 abl_LU 와 같다
    out, ck = S2.RUNS / a.tag, S2.CKPT / a.tag
    out.mkdir(parents=True, exist_ok=True)
    ck.mkdir(parents=True, exist_ok=True)
    stream = pd.read_parquet(C.V2 / f"stream_{a.stream}.parquet")
    if a.limit:
        stream = stream.iloc[: a.limit]
    net = S2.Net(a.read)
    Rs, Sh = net.heads()
    R = Rs["prop"]
    del Rs
    T.install(net)                                                    # 본 통과가 KV 캐시를 남기게 (값은 같음 — cb4 check) · 토큰 전용 LoRA 훅
    T.CAP["on"] = True
    H = dict(dptv=S3.build_heads(S2, net.base, ["dptv"])["dptv"], tok=T.ScaleToken(net, 0), tokl=T.ScaleToken(net, T.RANK), pool=T.PoolHead())
    H = {k: v.to(DEV) for k, v in H.items()}
    cfg = dict(read=str(a.read), stream=a.stream, n=len(stream), flags=rest, cands=list(CANDS), rank=T.RANK, aug="flip_only", z_for_scale="current_detached")

    opt = dict(prop=W.S2D.optimizers({"prop": R}, HP, torch)["prop"], S=torch.optim.AdamW([dict(params=list(Sh.parameters()), lr=HP["lr_scale"])], weight_decay=0.0))
    for k in CANDS:                                                   # cb4_scale_token 과 같은 묶음 · 학습률
        if k == "dptv":
            new = {id(q) for q in H[k].new_params()}
            opt[k] = torch.optim.AdamW([dict(params=[q for q in H[k].parameters() if id(q) not in new], lr=HP[S3.SPEC[k][2]]), dict(params=H[k].new_params(), lr=HP["lr_scale"])], weight_decay=0.0)
        else:
            opt[k] = torch.optim.AdamW(H[k].groups(HP), weight_decay=0.0)
    params = dict(prop=list(R.parameters()), S=list(Sh.parameters()), **{k: list(H[k].parameters()) for k in CANDS})
    base_lr = {k: [g["lr"] for g in o.param_groups] for k, o in opt.items()}
    acc = HP["accum"]
    total = len(stream) // acc
    warm = min(HP["warmup"], max(1, total // 10))
    sched = lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, total))))

    def base3(z, feats, ph, pw, ln0, sky_logit):
        """배율 후보가 보는 값 (cb4_scale_token.base 와 같은 식) — z 는 기울기를 끊은 지금 상대 깊이."""
        lz = z.detach().float().clamp_min(1e-4).log()
        clear = sky_logit <= 0
        if not bool(clear.any()):
            clear = torch.ones_like(clear)
        m0 = F.avg_pool2d(ln0[None, None], 4)[0, 0]
        zc = F.avg_pool2d(lz[None, None], 32)[0, 0]
        return dict(feats=[f.detach() for f in feats], ph=ph, pw=pw, lz=lz, zc=zc, ln0=ln0, m0=m0, sky=sky_logit, clear=clear,
                    s0=S2.compose(lz, m0, sky_logit), zbar=zc[clear].mean())

    def scale_of(k, b):
        """cb4_scale_token.scale_of 와 같은 식."""
        if k == "dptv":
            m = H[k](b["feats"], b["ph"], b["pw"])
            return m, S2.compose(b["lz"], m.detach(), b["sky"])
        mu = T.token_pass(net, H[k]) if k in ("tok", "tokl") else H[k].mlp(b["feats"][3].flatten(0, -2).mean(0))
        return mu, mu - b["zbar"]

    def losses(it):
        p0, feats, ph, pw = net.main_pass(it["inp"])                  # 고정 (no_grad) · KV 캐시는 T.CAP 에 남는다
        assert (ph, pw) == (int(it["nh"]), int(it["nw"])), ("토큰 격자가 다름", ph, pw, it["nh"], it["nw"])
        geo, sky_logit = net.geo_feats(ph, pw)
        ln0 = S2.cell_log(p0, ph, pw)
        # 상대 깊이 헤드 — cb2_stage2.losses 의 제안 팔 그대로
        tgt = {k: (it[k][None] if torch.is_tensor(it[k]) and it[k].dim() == 2 else torch.tensor([float(it[k])], device=DEV)) for k in ("Gc", "wg", "Tc", "qc", "skyc", "has", "gate", "unl")}
        q = (1.0 - tgt["skyc"]).clamp(0, 1)
        if float(q.sum()) <= 0:
            q = torch.ones_like(q)
        z = net.predict(R, feats, geo, ph, pw)
        r8 = S2.cell_log(z, ph, pw)[None]
        l_shape, p = S1.stage1_loss(r8, None, tgt, HP["shape"])
        l_anchor = HP["w_anchor"] * (B.wmean(r8, q) - B.wmean(ln0[None], q)).pow(2).mean()
        parts = {f"rel_{k}": v for k, v in p.items() if k in ("loss", "gt", "fill", "gm")}
        parts["rel_anchor"] = (l_anchor.item(), 1.0)
        L = dict(prop=l_shape + l_anchor)
        # 예전 작은 배율 헤드 — cb2_stage2.losses 그대로
        m = Sh(feats, ph, pw)
        tm, clr = F.avg_pool2d(ln0[None, None], 4)[0, 0], F.avg_pool2d(q[:, None], 4)[0, 0] > 0.5
        if not bool(clr.any()):
            clr = torch.ones_like(clr)
        L["S"] = (m - tm).abs()[clr].mean()
        # 배율 후보 넷 — cb4_scale_token.losses 와 같은 식, z 는 기울기 끊음
        b = base3(z, feats, ph, pw, ln0, sky_logit)
        G16, w16 = it["G16"], it["w16"]
        has = float((w16 > 0).float().mean()) >= S3.MIN_GT
        t3 = ((w16 * (G16 - F.avg_pool2d(b["lz"][None, None], 16)[0, 0])).sum() / w16.sum()) if has else b["s0"]
        for k in CANDS:
            mk, s = scale_of(k, b)
            L[k] = (mk - b["zc"] - t3).abs()[b["clear"]].mean() if k == "dptv" else (s - t3).abs()
        return L, parts, has

    @torch.no_grad()
    def validate(name, limit=0):
        mods = [R, Sh] + list(H.values())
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
            row["mu_old"] = mu(S2.compose(b["lz"], Sh(feats, ph, pw), sky_logit))
            for k in CANDS:
                torch.cuda.synchronize()
                t1 = time.time()
                _, s = scale_of(k, b)
                torch.cuda.synchronize()
                row["ms_" + k] = 1000 * (time.time() - t1)
                row["mu_" + k] = mu(s)
            rows.append(row)
        for h in mods:
            h.train()
        df = pd.DataFrame(rows).sort_values("i").reset_index(drop=True)
        ab = lambda c: float(df.groupby("ds")[c].apply(lambda x: x.abs().mean()).mean())
        sl = lambda c: float(df.groupby("ds")[c].mean().mean())
        return df, (f"{name} {len(df)} 장 SILog (세트 평균): 원래 {sl('silog_orig'):.2f} · 상대 깊이 헤드 {sl('silog_prop'):.2f} | 배율 오차: "
                    + " · ".join(f"{c} {ab('mu_' + c):.2f}" for c in ["orig", "head0", "old"] + list(CANDS)))

    def save(path, with_opt, step, log):
        tmp = Path(str(path) + ".tmp")
        torch.save(dict(R={"prop": R.state_dict()}, S=Sh.state_dict(), H={k: H[k].state_dict() for k in CANDS},
                        opt={k: o.state_dict() for k, o in opt.items()} if with_opt else None, step=step, log=log, n=len(stream), cfg=cfg, hp=HP), tmp)
        tmp.replace(path)

    step, log = 0, []
    if a.resume and (ck / "last.pt").exists():
        st = torch.load(ck / "last.pt", map_location="cpu", weights_only=False)
        assert st["n"] == len(stream) and st["cfg"] == cfg, (st["n"], st["cfg"])
        R.load_state_dict(st["R"]["prop"])
        Sh.load_state_dict(st["S"])
        for k in CANDS:
            H[k].load_state_dict(st["H"][k])
        for k, o in opt.items():
            o.load_state_dict(st["opt"][k])
        step, log = st["step"], st["log"]
        print(f"[{a.tag}] 이어 하기: 걸음 {step}/{total}", flush=True)
    print(f"[{a.tag}] 사진 {len(stream)} 장 (stream {a.stream} · 뒤집기만) · 걸음 {total} · 학습하는 매개변수 (M) 상대 깊이 헤드 {sum(q.numel() for q in params['prop']) / 1e6:.1f} · S {sum(q.numel() for q in params['S']) / 1e6:.2f} · "
          + " · ".join(f"{k} {sum(q.numel() for q in H[k].parameters() if q.requires_grad) / 1e6:.2f}" for k in CANDS), flush=True)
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
                       gate=[round(float(x), 4) for x in R.gate.detach()], **{k: sum(x for x, _ in v) / max(1.0, sum(c for _, c in v)) for k, v in run.items()})
            log.append(row)
            run = {}
            print(f"[{a.tag}] {step}/{total} 상대 깊이 {row['prop']:.4f} (정답 {row['rel_gt']:.4f} · 채움 {row['rel_fill']:.4f} · 기울기 {row['rel_gm']:.4f}) · S {row['S']:.4f} · 배율 "
                  + " · ".join(f"{k} {row[k]:.4f}" for k in CANDS) + f" · 게이트 {row['gate']} | 정답 사진 몫 {row['gt_frac']:.2f} · {row['sec_per_img']:.2f} 초/장 · GPU {row['gpu_gb']:.1f} GB"
                  f" · 남은 {(total - step) * acc * row['sec_per_img'] / 60:.0f} 분", flush=True)
            pd.DataFrame(log).to_csv(out / "train_log.csv", index=False)
        if step % 1000 == 0 and step < total:
            save(ck / "last.pt", True, step, log)
    save(ck / "final.pt", False, step, log)
    for name in a.sets:
        df, line = validate(name, a.val_limit)
        df.to_csv(out / f"scale_{name}.csv", index=False)
        print(f"[{a.tag}] 끝 " + line, flush=True)
    print(f"[{a.tag}] 끝 · {(time.time() - t0) / 60:.1f} 분 · EXIT 0", flush=True)


if __name__ == "__main__":
    main()
