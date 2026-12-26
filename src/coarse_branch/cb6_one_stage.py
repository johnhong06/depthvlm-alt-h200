"""(11-23 사용자 'ㅇㅇ 일단 걸어둬') 표 5 의 '한 번에' 줄 — 기하 토큰 + 상대 깊이 헤드 + 배율 헤드를 한 단계에서 처음부터 같이 학습.
비교 상대 = '토큰 먼저 → 두 헤드 같이' (heads8: 기하 토큰 abl_LU_s1 을 1 단계 사진 323,997 장으로 따로 학습해 고정 → 2 단계 사진 49,902 장으로 두 헤드). 여기서는 같은 사진을 한 줄로 섞어 한 번에.
판정 (11-21 에 결과 전 고정한 규칙 (가)): 나눈 쪽의 평가 6 세트 평균 SILog 가 더 낮고 짝 차의 95 % 구간이 0 아래일 때만 두 단계 유지, 아니면 한 번에 학습 (cb6_cmp_one.py).

cb5_sch_joint3ft.py (2 단계에서 토큰도 같이 학습) 와 같은 손실 · 상대 깊이 헤드 (같은 씨앗 → 같은 초기값) · 배율 후보 여덟 · 사진 전체 · 뒤집기만. 다른 것 (모두 결과 전 고정):
  · 기하 토큰과 하늘 탐침을 처음부터: LoRA A 는 새 난수 · B 와 시작 벡터 0 · 하늘 탐침 0 / −2 (1 단계의 시작 상태). --read 는 구조를 붙이는 데만 쓰고 값은 버린다.
  · 토큰 학습률 = 1 단계의 것 (LoRA 1e-4 · 시작 벡터와 하늘 탐침 5e-4 · wd 0.01).
  · 하늘 탐침의 하늘 손실 (0.2 × BCE · 1 단계와 같은 식 — 토큰으로도 기울기가 감) 을 상대 깊이 손실에 더한다. 1 단계의 굵은 읽어내기 머리 (GridHead) 는 쓰지 않는다 — 토큰은 최종 헤드의 손실로만 배운다.
  · 사진 = 1 단계 사진과 2 단계 사진을 고르게 섞은 한 줄 (stream one). 모두 8 화소 칸 목표: 1 단계 정답 = h200_abl/gt8_l1 · 1 단계 무라벨 = cb5_m8_s1 로 만든 teacher/m8 (m8 을 못 낸 사진은 빠짐).
  · 걸음 = 사진 4 장마다 (2 단계와 같음) · warmup 1,000 걸음 (1 단계의 4,000 장과 같은 사진 수) · cosine.
저장 ~/checkpoints/dvsilog/coarse_branch/v2/<tag>/final.pt = R (prop) · H · geo · sky · cfg. 채점은 cb6_eval_one.py.
    ~/venv/main/bin/python -I -B cb6_one_stage.py build [--dry]                       (GPU 없이: stream_one.parquet · --dry 는 m8 유무를 안 따지고 장 수만)
    ~/venv/main/bin/python -I -B cb6_one_stage.py check                               (GPU 없이: 자료 몇 줄을 읽어 본다 — 2 단계 사진은 JointSet 과 같은 값인지)
    ~/venv/depthvlm/bin/python -I -B -u cb6_one_stage.py train --read <1 단계 final.pt> --tag <꼬리표> --inline --n_geo 600 --detail conv [--limit N] [--val_limit N] [--resume]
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
MODE = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] in ("build", "check", "train") else ""
if MODE:
    del sys.argv[1]
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
import cb_common as B  # noqa: E402
import cb2_common as C  # noqa: E402
import cb2_data as D  # noqa: E402

GT8_L1 = Path.home() / "data/dvsilog/coarse_branch/h200_abl/gt8_l1"   # 1 단계 정답 사진의 8 화소 칸 정답 (11-19 · cb5_gt8_l1.py)
WARM = 1000


def gt8_path(i):
    p = C.map_path(C.V2 / "gt8", i)                                   # 2 단계 사진
    return p if p.exists() else C.map_path(GT8_L1, i)                 # 1 단계 사진


def labeled_maps8(i, ph, pw):
    """cb2_data.labeled_maps8 과 같은 식 — 정답 8 화소 지도만 두 폴더 (2 단계 · 1 단계 사진) 에서 찾는다."""
    z = np.load(gt8_path(i))
    sub = f"{i // 1000:03d}/{i}.npy"
    G, w = torch.from_numpy(z["G"].astype(np.float32)), torch.from_numpy(z["w"].astype(np.float32))
    E, sky = D._npy(D.D113 / "expert/maps/train" / sub), D._npy(D.D113 / "sky/maps/train" / sub) / 255.0
    assert G.shape == E.shape == sky.shape == (4 * ph, 4 * pw), (i, G.shape, E.shape, sky.shape, ph, pw)
    return G, w, E, sky


class OneSet(torch.utils.data.Dataset):
    """cb5_sch_joint.JointSet 과 같은 값 (사진 전체 · 뒤집기만 · 8 화소 칸 목표 + 16 화소 칸 정답) — 1 단계 사진도 읽을 수 있게 정답 8 화소 지도의 자리만 넓힌 것."""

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
            path, full, maps = D.DATA / rec["image"].lstrip("/"), D.canon_frac(rec), labeled_maps8(src, ph, pw)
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


def build(dry):
    """1 단계 사진 (stream s1) 과 2 단계 사진 (stream s2) 을 고르게 섞은 한 줄. 뒤집기는 원래 줄의 값 그대로 (자르기 상자는 안 씀). → v2data/stream_one.parquet"""
    s1, s2 = pd.read_parquet(C.V2 / "stream_s1.parquet"), pd.read_parquet(C.V2 / "stream_s2.parquet")
    assert not (set(zip(s1.kind, s1.src)) & set(zip(s2.kind, s2.src))), "1 · 2 단계 사진이 겹침"
    s1["part"], s2["part"] = 1, 2
    lab = s1[s1.kind == "L"]
    miss_gt = int(sum(not C.map_path(GT8_L1, int(i)).exists() for i in lab.src))
    assert miss_gt == 0, f"1 단계 정답 사진의 8 화소 정답이 {miss_gt} 장 없음"
    has8 = np.array([(k == "L") or C.map_path(C.V2 / "teacher/m8", int(s)).exists() for k, s in zip(s1.kind, s1.src)])
    print(f"[one build] 1 단계 사진 {len(s1)} 장 (정답 {len(lab)} · 무라벨 {(s1.kind == 'U').sum()}) 중 8 화소 선생 지도가 없는 무라벨 {int((~has8).sum())} 장" + (" (--dry: 빼지 않음)" if dry else " → 뺌"), flush=True)
    if not dry:
        s1 = s1[has8]
    key = np.concatenate([(np.arange(len(s1)) + 0.5) / len(s1), (np.arange(len(s2)) + 0.5) / len(s2)])
    t = pd.concat([s1, s2], ignore_index=True).iloc[np.argsort(key, kind="stable")][["kind", "src", "ph", "pw", "flip", "part"]].reset_index(drop=True)
    t.insert(0, "k", 30_000_000 + np.arange(len(t)))
    print(f"[one build] 한 줄 {len(t)} 장 · 정답 {(t.kind == 'L').sum()} · 무라벨 {(t.kind == 'U').sum()} · 2 단계 사진 {(t.part == 2).sum()} · 앞 12 줄의 몫 {t.part.iloc[:12].tolist()}", flush=True)
    if not dry:
        t.to_parquet(C.V2 / "stream_one.parquet", index=False)
        print(f"[one build] 저장 {C.V2 / 'stream_one.parquet'}", flush=True)
    return t


def check():
    """GPU 없이: 2 단계 사진 줄은 JointSet 과 같은 값이어야 하고, 1 단계 정답 사진 줄은 모양이 맞게 읽혀야 한다."""
    from cb5_sch_joint import JointSet
    s2 = pd.read_parquet(C.V2 / "stream_s2.parquet")
    ref, new = JointSet(s2), OneSet(s2)
    for n in (0, 1, 2, 5, 7):
        a_, b_ = ref[n], new[n]
        same = all((torch.equal(a_[k], b_[k]) if torch.is_tensor(a_[k]) else a_[k] == b_[k]) for k in a_ if k != "inp") and all(torch.equal(a_["inp"][k], b_["inp"][k]) for k in a_["inp"])
        print(f"[one check] 2 단계 줄 {n} ({s2.kind.iloc[n]}) JointSet 과 같음: {same}", flush=True)
        assert same
    s1 = pd.read_parquet(C.V2 / "stream_s1.parquet")
    L1 = s1[s1.kind == "L"].iloc[[0, 1000, 50000]]
    for it in (OneSet(L1)[j] for j in range(len(L1))):
        print(f"[one check] 1 단계 정답 줄: 토큰 {it['nh']}×{it['nw']} · Gc {tuple(it['Gc'].shape)} · 정답 몫 {float((it['wg'] > 0).float().mean()):.3f} · G16 {tuple(it['G16'].shape)}", flush=True)
        assert it["Gc"].shape == (4 * it["nh"], 4 * it["nw"])
    print("[one check] 통과", flush=True)


def train():
    import cb3_scale2 as S3
    from cb5_sch_joint3 import CANDS, build_cands
    ap = argparse.ArgumentParser()
    ap.add_argument("--read", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--stream", default="one")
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

    torch.manual_seed(S1.HP["seed"])                                  # heads8 과 같은 순서 (씨앗 → 모델 → heads()) — 상대 깊이 헤드 · 배율 후보의 초기값이 같다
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
    # 기하 토큰 · 하늘 탐침을 1 단계의 시작 상태로 되돌린다 (값은 --read 것을 버림)
    tok_ab = list(net.geo.A) + list(net.geo.B)
    with torch.no_grad():
        for q in net.geo.A:
            torch.nn.init.kaiming_uniform_(q, a=math.sqrt(5))
        for q in net.geo.B:
            q.zero_()
        net.geo.e.zero_()
        net.sky[0].weight.fill_(1.0)
        net.sky[0].bias.zero_()
        net.sky[1].weight.zero_()
        net.sky[1].bias.fill_(-2.0)
    tok_new = [net.geo.e] + list(net.sky.parameters())
    for q in tok_ab + tok_new:
        q.requires_grad_(True)
    cfg = dict(read="처음부터 (구조만 " + str(a.read) + ")", stream=a.stream, n=len(stream), flags=rest, cands=list(CANDS), aug="flip_only", z_for_scale="current_detached",
               tok="scratch", tok_lr=[S1.HP["lr_lora"], S1.HP["lr_new"]], w_sky=S1.HP["w_sky"], warm=WARM)

    opt = dict(prop=W.S2D.optimizers({"prop": R}, HP, torch)["prop"])
    for k in CANDS:                                                   # cb3_scale2 · heads8 과 같은 묶음 · 학습률
        if k.startswith("fp"):
            new = {id(q) for q in H[k].new_params()}
            opt[k] = torch.optim.AdamW([dict(params=[q for q in H[k].parameters() if id(q) not in new], lr=HP["lr_proj"]), dict(params=H[k].new_params(), lr=HP["lr_scale"])], weight_decay=0.0)
        else:
            opt[k] = torch.optim.AdamW(H[k].parameters(), lr=HP["lr_scale"], weight_decay=0.0)
    opt["tok"] = torch.optim.AdamW([dict(params=tok_ab, lr=S1.HP["lr_lora"], weight_decay=0.0), dict(params=tok_new, lr=S1.HP["lr_new"], weight_decay=S1.HP["wd"])])
    params = dict(prop=list(R.parameters()), tok=tok_ab + tok_new, **{k: list(H[k].parameters()) for k in CANDS})
    base_lr = {k: [g["lr"] for g in o.param_groups] for k, o in opt.items()}
    acc = HP["accum"]
    total = len(stream) // acc
    warm = min(WARM, max(1, total // 10))
    sched = lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, total))))

    def base3(z, feats, ph, pw, ln0, sky_logit):
        """배율 후보가 보는 값 — z 는 기울기를 끊은 지금 상대 깊이 (cb5_sch_joint3.base3 과 같은 식)."""
        lz = z.detach().float().clamp_min(1e-4).log()
        clear = sky_logit <= 0
        if not bool(clear.any()):
            clear = torch.ones_like(clear)
        m0 = F.avg_pool2d(ln0[None, None], 4)[0, 0]
        zc = F.avg_pool2d(lz[None, None], 32)[0, 0]
        return dict(feats=[f.detach() for f in feats], ph=ph, pw=pw, lz=lz, zc=zc, m0=m0, sky=sky_logit, clear=clear, s0=S2.compose(lz, m0, sky_logit))

    cells = lambda k, b: H[k](b["feats"], b["ph"], b["pw"])
    scale = lambda k, b: S2.compose(b["lz"], cells(k, b), b["sky"])

    def main_pass_tr(inp):
        """본 통과는 no_grad 그대로, 토큰은 기울기를 남기게 켠다 (cb5_sch_joint3ft.main_pass_ft 와 같음)."""
        _, Hp, Wp = (int(v) for v in inp["image_grid_thw"][0])
        assert torch.is_grad_enabled()
        net.geo.arm(Hp, Wp, *D.geo_grid(Hp // 2, Wp // 2))
        return W._main_pass(net, inp)

    def geo_feats_tr(ph, pw):
        """토큰 특징 (기울기 있음) · 헤드가 쓰는 하늘 logit (기울기 끊음) · 하늘 손실용 토큰 격자 하늘 logit (기울기 있음)."""
        gh, gw = D.geo_grid(ph, pw)
        Gt = net.geo.take()
        assert Gt[0].shape[0] == gh * gw and Gt[0].requires_grad, (tuple(Gt[0].shape), gh, gw, Gt[0].requires_grad)
        up = lambda t: F.interpolate(t.T.reshape(1, -1, gh, gw), size=(ph, pw), mode="bilinear", align_corners=False)[0]
        sk = net.sky(Gt[-1])                                           # (토큰 수, 1)
        with torch.no_grad():
            sky = up(sk.detach())[0]
        return [up(g).flatten(1).T.contiguous() for g in Gt], sky, sk[:, 0].reshape(1, gh, gw)

    def losses(it):
        p0, feats, ph, pw = main_pass_tr(it["inp"])
        assert (ph, pw) == (int(it["nh"]), int(it["nw"])), ("토큰 격자가 다름", ph, pw, it["nh"], it["nw"])
        geo, sky_logit, sky_tok = geo_feats_tr(ph, pw)
        ln0 = S2.cell_log(p0, ph, pw)
        tgt = {k: (it[k][None] if torch.is_tensor(it[k]) and it[k].dim() == 2 else torch.tensor([float(it[k])], device=DEV)) for k in ("Gc", "wg", "Tc", "qc", "skyc", "has", "gate", "unl")}
        q = (1.0 - tgt["skyc"]).clamp(0, 1)
        if float(q.sum()) <= 0:
            q = torch.ones_like(q)
        z = net.predict(R, feats, geo, ph, pw)
        r8 = S2.cell_log(z, ph, pw)[None]
        l_shape, p = S1.stage1_loss(r8, None, tgt, HP["shape"])
        l_anchor = HP["w_anchor"] * (B.wmean(r8, q) - B.wmean(ln0[None], q)).pow(2).mean()
        l_sky = S1.HP["w_sky"] * F.binary_cross_entropy_with_logits(sky_tok, F.interpolate(tgt["skyc"][:, None], size=sky_tok.shape[-2:], mode="area")[:, 0])   # 1 단계와 같은 식
        parts = {f"rel_{k}": v for k, v in p.items() if k in ("loss", "gt", "fill", "gm")}
        parts["sky"] = (l_sky.item() / S1.HP["w_sky"], 1.0)
        L = dict(prop=l_shape + l_anchor + l_sky)                      # 상대 깊이 헤드와 토큰이 같이 받는 손실 (한 그래프 — 한 번에 뒤로)
        b = base3(z, feats, ph, pw, ln0, sky_logit)
        G16, w16, cl = it["G16"], it["w16"], b["clear"]
        has = float((w16 > 0).float().mean()) >= S3.MIN_GT
        if has:
            Gt, wt = (x[0] for x in B.mpool(G16[None], w16[None], ph, pw))
            s_star = (w16 * (G16 - F.avg_pool2d(b["lz"][None, None], 16)[0, 0])).sum() / w16.sum()
        for k in CANDS:
            _, tg, un = k.split("_")
            if not has and un == "l":
                continue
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
        torch.save(dict(R={"prop": R.state_dict()}, H={k: H[k].state_dict() for k in CANDS}, geo=net.geo.state(), sky=net.sky.state_dict(),
                        opt={k: o.state_dict() for k, o in opt.items()} if with_opt else None, step=step, log=log, n=len(stream), cfg=cfg, hp=HP), tmp)
        tmp.replace(path)

    step, log = 0, []
    if a.resume and (ck / "last.pt").exists():
        st = torch.load(ck / "last.pt", map_location="cpu", weights_only=False)
        assert st["n"] == len(stream) and st["cfg"] == cfg, (st["n"], st["cfg"])
        R.load_state_dict(st["R"]["prop"])
        for k in CANDS:
            H[k].load_state_dict(st["H"][k])
        net.geo.load_state(st["geo"])
        net.sky.load_state_dict(st["sky"])
        for k, o in opt.items():
            o.load_state_dict(st["opt"][k])
        step, log = st["step"], st["log"]
        print(f"[{a.tag}] 이어 하기: 걸음 {step}/{total}", flush=True)
    print(f"[{a.tag}] 한 번에 학습 — 사진 {len(stream)} 장 (stream {a.stream} · 정답 {(stream.kind == 'L').sum()} · 뒤집기만) · 걸음 {total} · warmup {warm} · 학습하는 매개변수 (M) 기하 토큰 + 하늘 탐침 "
          f"{sum(q.numel() for q in params['tok']) / 1e6:.2f} · 상대 깊이 헤드 {sum(q.numel() for q in params['prop']) / 1e6:.1f} · " + " · ".join(f"{k} {sum(q.numel() for q in H[k].parameters()) / 1e6:.2f}" for k in CANDS), flush=True)
    dl = torch.utils.data.DataLoader(OneSet(stream), batch_size=None, sampler=range(step * acc, total * acc), collate_fn=S2.one_item, prefetch_factor=4, **D.mp(a.workers))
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
            print(f"[{a.tag}] {step}/{total} 상대 깊이 {row['rel_loss']:.4f} (정답 {row['rel_gt']:.4f} · 채움 {row['rel_fill']:.4f} · 기울기 {row['rel_gm']:.4f}) · 하늘 {row['sky']:.4f} · 배율 "
                  + " · ".join(f"{k} {row.get(k, float('nan')):.4f}" for k in CANDS) + f" | 정답 사진 몫 {row['gt_frac']:.2f} · {row['sec_per_img']:.2f} 초/장 · GPU {row['gpu_gb']:.1f} GB"
                  f" · 남은 {(total - step) * acc * row['sec_per_img'] / 60:.0f} 분", flush=True)
            pd.DataFrame(log).to_csv(out / "train_log.csv", index=False)
        if step % 1000 == 0 and step < total:
            save(ck / "last.pt", True, step, log)
    save(ck / "final.pt", False, step, log)
    for name in a.sets:
        validate(name, a.val_limit).to_csv(out / f"scale_{name}.csv", index=False)
        print(f"[{a.tag}] {name} 채점 끝 (숫자는 cb6_eval_one report 에서)", flush=True)
    print(f"[{a.tag}] 끝 · {(time.time() - t0) / 60:.1f} 분 · EXIT 0", flush=True)


if __name__ == "__main__":
    if MODE == "build":
        build("--dry" in sys.argv)
    elif MODE == "check":
        check()
    elif MODE == "train":
        train()
    else:
        raise SystemExit("build [--dry] | check | train …")
