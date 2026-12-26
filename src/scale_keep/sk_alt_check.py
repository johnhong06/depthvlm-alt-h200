"""대안 비교 (sk_alt) 의 학습 전 점검 — 하나라도 어긋나면 예외로 멈춘다.
  same   한 모델에 세 갈래를 모두 달아 놓고 (꺼진 상태) 값을 비교한다:
     ① 다 꺼져 있으면 원래 DepthVLM 과 비트까지 같다 (깊이 예측 · 헤드 입력 넷 · 답을 만드는 로짓)
     ② 인코더 직접 학습: LoRA 가 0 이면 켜도 원래와 비트까지 같고, 지도 넷 = 원래 패치 값의 2 × 2 평균
     ③ 마스크 없는 토큰: 마스크를 켜면 패치 쪽은 원래와 비트까지 같고 토큰은 우리 방식 (GeoTokensInline) 의 것과 같다 → 마스크를 끄면 패치 쪽이 달라진다
     ④ 기울기: 켠 두 갈래에서 F4 (LLM 마지막 층) 만으로 만든 손실이 24 블록의 LoRA 모두에 닿는다 · F1 (블록 5) 만의 손실은 블록 0 – 5 에만 닿는다
     ⑤ 기울기 값: 임의 방향으로 조금 움직였을 때 손실의 변화 (수치 미분) 와 맞는다 (fp32 에서만 본다)
     ⑥ --compare_ckpt: 중간값을 다시 계산하는 판 (DV_CKPT=1) 의 기울기가 그냥 낸 것과 같다 (두 번 돌려 저장한 기울기를 비교)
  report H200 짧은 시험 (run.sh smoke) 의 표: 우리 줄 = 로컬 기록 · 시작 값 · 이어 하기 · 메모리 · 속도
    DV_DEVICE=cpu DV_FP32=1 ~/venv/depthvlm/bin/python -I -B -u sk_alt_check.py same --geo <final.pt> --cells 9 12 [--save <파일>] [--ref <파일>]
"""
import argparse
import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sk_alt as SA  # noqa: E402


def small_input(ph, pw, seed=0):
    """실제 사진 하나를 (ph × pw 칸) 으로 줄인 모델 입력 (무늬가 있는 사진이면 무엇이든 된다)."""
    import numpy as np
    from PIL import Image
    import cb2_data as D
    r = np.random.default_rng(seed)
    y, x = np.mgrid[0:32 * ph, 0:32 * pw]
    im = 128 + 60 * np.sin(x / 37.0 + 1.3 * np.sin(y / 53.0)) + 40 * np.cos(y / 29.0) + r.normal(0, 12, (32 * ph, 32 * pw))
    im = np.stack([im, np.roll(im, 40, 1) * 0.9, 255 - im], -1).clip(0, 255).astype("uint8")
    return D.vlm_inputs(Image.fromarray(im))


def same(a):
    W = SA.stage2("tok")
    import torch
    import torch.nn.functional as F
    import cb2_data as D
    import cb3_tokens as T3
    import geo_mix as G
    import sk_alt_model as A
    S2 = W.S2
    torch.manual_seed(0)
    if os.environ.get("DV_THREADS"):
        torch.set_num_threads(int(os.environ["DV_THREADS"]))
    _, base, features = G.load_models([], vlm=True)
    vlm = features.model
    vis = vlm.model.visual
    ph, pw = a.cells
    inp = {k: v.to(S2.DEV) for k, v in small_input(ph, pw).items()}
    fp32 = next(vis.parameters()).dtype == torch.float32
    print(f"[점검] 사진 {ph} × {pw} 칸 · 장치 {S2.DEV} · {'fp32' if fp32 else 'bf16'} · 중간값 다시 계산 {A.CKPT}", flush=True)
    grab, hk = {}, [vis.blocks[l].register_forward_hook(lambda m, i, o, l=l: grab.__setitem__(l, o.detach().clone())) for l in (5, 11, 17, 23)]

    def ref_pass():
        with torch.no_grad():
            o = vlm(**inp, logits_to_keep=4)
        p, f, _, _ = features(inp, None)
        return o.depth_pred[0].clone(), [x.clone() for x in f], o.logits.clone(), p.clone()

    r0 = ref_pass()
    patches0 = {k: v.clone() for k, v in grab.items()}
    for h in hk:
        h.remove()
    st = torch.load(a.geo, map_location="cpu", weights_only=False)["geo"] if a.geo else None
    tok, enc, opn = T3.GeoTokensInline(vis).to(S2.DEV), A.EncLoRA(vis).to(S2.DEV), A.OpenTokens(vis).to(S2.DEV)
    eq = lambda x, y: all(torch.equal(p, q) for p, q in zip(x, y))
    cos = lambda x, y: min(float(F.cosine_similarity(p.float(), q.float(), dim=-1).min()) for p, q in zip(x, y))
    rel = lambda x, y: max(float((p.float() - q.float()).norm() / q.float().norm()) for p, q in zip(x, y))
    # ① 모두 꺼짐
    r1 = ref_pass()
    ok1 = torch.equal(r0[0], r1[0]) and eq(r0[1], r1[1]) and torch.equal(r0[2], r1[2]) and torch.equal(r0[3], r1[3])
    print(f"[점검 ①] 세 갈래를 달아 놓고 꺼 두면 원래와 비트까지 같음: {ok1}", flush=True)
    assert ok1
    gh, gw = D.geo_grid(ph, pw)
    # ② enc · LoRA 0
    with torch.no_grad():
        enc.arm(2 * ph, 2 * pw, ph, pw)
        f = enc.run_vlm(vlm, inp)
        maps, det = enc.take(), enc.detail()
    want = [patches0[l].float().reshape(-1, 4, 1024).mean(1) for l in (5, 11, 17, 23)]
    ok2 = eq(f, r0[1]) and eq(maps, want) and eq(det, [patches0[l] for l in (5, 11, 17)])
    print(f"[점검 ②] 인코더 직접 학습: LoRA 0 이면 켜도 헤드 입력 · 지도 넷 · 합치기 전 특징이 원래와 비트까지 같음: {ok2}", flush=True)
    assert ok2
    with torch.no_grad():                                              # 학습 전 (LoRA 0 · 시작 벡터 0) 인데 마스크만 없앴을 때 — 이 대안의 본래 성질을 숫자로 남긴다 (통과 · 실패 아님)
        opn.arm(2 * ph, 2 * pw, gh, gw)
        f_z = opn.run_vlm(vlm, inp)
        opn.take()
    print("[점검 ③] 학습 전에 마스크만 없애면 헤드 입력의 상대 변화 F1 – F4 " + " · ".join(f"{rel([x], [y]):.3f}" for x, y in zip(f_z, r0[1])) + f" (패치 {4 * ph * pw} · 토큰 {gh * gw})", flush=True)
    # ③ open · masked = 우리
    if st is None:                                                     # 학습한 가중치가 없으면 (H200) 작은 임의 값 — A · B 모두 셋이 같아야 견줄 수 있다
        g = torch.Generator().manual_seed(1)
        with torch.no_grad():
            for b in tok.B:
                b.copy_(0.002 * torch.randn(b.shape, generator=g))
        st = tok.state()
    for m in (tok, enc, opn):
        m.load_state(st)
    with torch.no_grad():
        tok.arm(2 * ph, 2 * pw, gh, gw)
        f_t = features(inp, None)[1]
        T0 = tok.take()
        opn.masked = True
        opn.arm(2 * ph, 2 * pw, gh, gw)
        f_m = opn.run_vlm(vlm, inp)
        T1 = opn.take()
        opn.masked = False
        opn.arm(2 * ph, 2 * pw, gh, gw)
        f_o = opn.run_vlm(vlm, inp)
        T2 = opn.take()
        enc.arm(2 * ph, 2 * pw, ph, pw)
        f_e = enc.run_vlm(vlm, inp)
        enc.take()
    tol = 1e-5 if fp32 else 0.05                                        # bf16 은 어텐션 커널이 다르면 끝자리가 달라져 층을 지나며 커진다 (우리 방식의 통과는 원래 코드라 늘 비트까지 같아야 한다)
    ok3 = eq(f_t, r0[1]) and rel(f_m, r0[1]) < tol and rel(T1, T0) < tol and not eq(f_o, r0[1])
    print(f"[점검 ③] 우리 방식의 통과가 원래와 비트까지 같음 {eq(f_t, r0[1])} · 마스크를 켠 새 코드: 패치 쪽이 원래와 같음 (비트 {eq(f_m, r0[1])} · 상대 차 최대 {rel(f_m, r0[1]):.2e}) · 토큰이 우리 것과 같음 (비트 {eq(T1, T0)} · 상대 차 최대 {rel(T1, T0):.2e} · 코사인 최소 {cos(T1, T0):.6f})", flush=True)
    print(f"[점검 ③] 마스크를 끄면: 헤드 입력의 상대 변화 F1 – F4 " + " · ".join(f"{rel([x], [y]):.3f}" for x, y in zip(f_o, r0[1])) + f" · 토큰 {rel(T2, T0):.3f}"
          + " / 인코더 직접 학습 (같은 LoRA 값을 패치에): " + " · ".join(f"{rel([x], [y]):.3f}" for x, y in zip(f_e, r0[1])), flush=True)
    assert ok3
    # ④ 기울기가 닿는 곳
    grads = {}
    for name, m, grid in (("enc", enc, (ph, pw)), ("open", opn, (gh, gw))):
        ps = list(m.A) + list(m.B) + [m.e]
        for q in ps:
            q.requires_grad_(True)
        for which in ("F1", "F4"):
            for q in ps:
                q.grad = None
            m.arm(2 * ph, 2 * pw, *grid)
            f = m.run_vlm(vlm, inp)
            m.take()
            t = f[0 if which == "F1" else 3]
            (t * r0[1][0 if which == "F1" else 3].roll(1, 1)).mean().backward()
            hit = [l for l in range(24) if any(m.B[4 * l + j].grad is not None and float(m.B[4 * l + j].grad.abs().max()) > 0 for j in range(4))]
            full = [l for l in range(24) if all(q.grad is not None and float(q.grad.abs().max()) > 0 for j in range(4) for q in (m.A[4 * l + j], m.B[4 * l + j]))]
            # F1 = 블록 5 뒤 패치 → 0 – 5 블록. 마스크 없는 토큰은 토큰의 마지막 두 LoRA (블록 5 의 fc1 · fc2 · proj) 가 그 블록의 패치에 아직 안 닿는다
            want_hit = list(range(24)) if which == "F4" else list(range(6))
            ok = hit == want_hit if name == "enc" else (hit == want_hit)
            print(f"[점검 ④] {name} · {which} 만의 손실이 닿는 블록 {hit[0]} – {hit[-1]} ({len(hit)} 개) · 네 LoRA 가 모두 닿는 블록 {len(full)} 개" + (f" · 토큰 시작 벡터 {m.e.grad is not None and float(m.e.grad.abs().max()) > 0}" if name == "open" else ""), flush=True)
            assert ok, (name, which, hit)
            if name == "open":
                assert m.e.grad is not None and float(m.e.grad.abs().max()) > 0
            if which == "F4":
                grads[name] = [None if q.grad is None else q.grad.detach().float().cpu().clone() for q in ps]
        # ⑤ 수치 미분 (fp32 일 때만): LoRA 하나씩 자기 기울기 방향으로 조금 움직여 손실이 역전파가 말한 만큼 변하는지. 경로 하나라도 빠진 기울기면 비가 1 에서 벗어난다
        #    (걸음은 손실이 δ 만큼 변하게 정한다 — 무작위 방향은 기울기와 거의 직각이라 fp32 반올림에 묻힌다)
        if fp32 and a.numeric:
            tgt, worst = r0[1][3].roll(1, 1), 0.0

            def L():
                with torch.no_grad():
                    m.arm(2 * ph, 2 * pw, *grid)
                    v = float((m.run_vlm(vlm, inp)[3].double() * tgt.double()).mean())
                    m.take()
                return v
            for l in a.blocks:
                rs = []
                for j in range(4):
                    for which, P, off in (("A", m.A, 0), ("B", m.B, len(m.A))):
                        if (which == "A") != (j % 2 == 0):             # 네 LoRA 를 번갈아 A · B 로 (시간 절약)
                            continue
                        i_ = 4 * l + j
                        gi = grads[name][off + i_]
                        if gi is None:
                            continue
                        gi = gi.to(P[i_].device)
                        an, keep = float(gi.double().pow(2).sum()), P[i_].detach().clone()
                        s_ = a.delta / an
                        with torch.no_grad():
                            P[i_].copy_(keep + s_ * gi)
                            up = L()
                            P[i_].copy_(keep - s_ * gi)
                            dn = L()
                            P[i_].copy_(keep)
                        r_ = (up - dn) / (2 * a.delta)
                        rs.append(f"{('qkv', 'proj', 'fc1', 'fc2')[j]}.{which} {r_:.4f}")
                        worst = max(worst, abs(r_ - 1))
                print(f"[점검 ⑤] {name} · 블록 {l} · 수치 미분 ÷ 역전파 " + " · ".join(rs), flush=True)
            assert worst < 0.03, (name, worst)
        for q in ps:
            q.requires_grad_(False)
    if a.save:
        torch.save(grads, a.save)
        print(f"[점검 ⑥] 기울기 저장 {a.save}", flush=True)
    if a.ref:
        ref = torch.load(a.ref)
        for name in grads:
            x = torch.cat([g.flatten().double() for g in grads[name] if g is not None])
            y = torch.cat([g.flatten().double() for g in ref[name] if g is not None])
            c, r = float(F.cosine_similarity(x, y, dim=0)), float((x - y).norm() / y.norm())
            print(f"[점검 ⑥] {name} · 중간값 다시 계산 {A.CKPT} 의 기울기 대 저장한 것: 코사인 {c:.7f} · 상대 차 {r:.2e}", flush=True)
            assert c > (0.99999 if fp32 else 0.995)
    print("[점검] same 통과", flush=True)


# 로컬에서 학습한 최종 모델 (one374) 의 첫 두 기록 — 같은 코드 · 같은 사진 · 같은 시작 값이면 H200 의 우리 줄도 이 값을 내야 한다
REF = {100: dict(rel_loss=0.210783, rel_gt=0.161645, rel_fill=0.162512, rel_gm=0.062727, sky=0.305324),
       200: dict(rel_loss=0.206638, rel_gt=0.158009, rel_fill=0.159212, rel_gm=0.060419, sky=0.194479)}
N_ROWS = 373_899


def report(a):
    """H200 짧은 시험의 표: 우리 줄이 로컬 기록을 다시 내는가 · 세 줄의 시작 값 · 이어 하기 · 메모리 · 속도 → 본 실행 어림. 하나라도 어긋나면 1."""
    import json
    import pandas as pd
    import sk_alt_model as A
    ok = [True]

    def say(good, s):
        ok[0] &= bool(good)
        print(f"[표] {'통과' if good else '!!! 실패'}  {s}", flush=True)

    def rd(t):
        f = SA.RUNS / t / "train_log.csv"
        return pd.read_csv(f).set_index("step") if f.exists() else None

    arms = ("tok", "enc", "open")
    T = {x: rd(f"sm_{x}") for x in arms}
    init = [json.load(open(SA.RUNS / f"sm_{x}" / "init.json")) for x in arms]
    say(all(i == init[0] for i in init), f"세 줄의 시작 값이 같음 (헤드 {init[0]['head']} · LoRA {init[0]['lora']}) · 학습하는 매개변수 헤드 {init[0]['n_head'] / 1e6:.2f} M · LoRA {init[0]['n_lora'] / 1e6:.2f} M · 원래 VLM {init[0]['trainable_vlm']}")
    n = max([0] + [int(t.index.max()) for t in T.values() if t is not None])
    keys = ("rel_loss", "rel_gt", "rel_fill", "rel_gm", "sky")
    if n < 100:
        print(f"[표] 걸음 {a.steps} — 100 걸음보다 짧은 시험이라 로컬 기록과의 대조 · 속도는 없음", flush=True)
    else:
        for st, ref in REF.items():
            if st in T["tok"].index:
                r = T["tok"].loc[st]
                d = max(abs(r[k] / ref[k] - 1) for k in keys)
                say(d < 0.01, f"우리 줄의 걸음 {st} 이 로컬 기록과 같음: 손실 {r.rel_loss:.4f} (기록 {ref['rel_loss']:.4f}) · 정답 {r.rel_gt:.4f} ({ref['rel_gt']:.4f}) · 채움 {r.rel_fill:.4f} ({ref['rel_fill']:.4f}) · 하늘 {r.sky:.4f} ({ref['sky']:.4f}) · 가장 큰 차 {100 * d:.2f} %")
        res = rd("sm_res")
        if res is not None and n in res.index:
            d = max(abs(res.loc[n][k] / T["enc"].loc[n][k] - 1) for k in keys)
            say(d < 0.01, f"끊었다 이어 한 학습 (인코더 직접) 이 끊지 않은 것과 같음: 걸음 {n} 손실 {res.loc[n].rel_loss:.4f} 대 {T['enc'].loc[n].rel_loss:.4f} · 가장 큰 차 {100 * d:.2f} %")
    big = {x: rd(f"sm_big_{x}") for x in arms}
    print("[표] 가장 큰 사진 (3,136 칸) 의 최대 메모리: " + " · ".join(f"{A.NAME[x]} {t.gpu_gb.max():.1f} GB" for x, t in big.items() if t is not None), flush=True)
    for x in arms:
        f = SA.RUNS / f"sm_big_{x}" / "scale_val.csv"
        say(f.exists() and pd.read_csv(f).silog_prop.notna().all(), f"{A.NAME[x]}: 저장 · 검증 채점까지 끝남")
    speed = lambda t: float((t.sec_per_img.loc[n] * n - t.sec_per_img.loc[100] * 100) / (n - 100)) if n > 100 else float(t.sec_per_img.loc[n])    # 앞 100 걸음 (일꾼 준비) 을 뺀 값
    if n >= 100:
        s1 = {x: speed(T[x]) for x in arms}
        for x in arms:
            print(f"[표] {A.NAME[x]}: 하나씩 {s1[x]:.3f} 초/장 → 본 실행 {N_ROWS * s1[x] / 3600:.1f} 시간 · 학습률 고르기 한 개 {20000 * s1[x] / 3600:.1f} 시간 · 메모리 {T[x].gpu_gb.max():.1f} GB", flush=True)
        t3 = {x: rd(f"sm3_{x}") for x in arms}
        if all(t is not None and n in t.index for t in t3.values()):
            s3 = {x: speed(t) for x, t in t3.items()}
            print("[표] 셋을 같이: " + " · ".join(f"{A.NAME[x]} {v:.3f} 초/장 ({N_ROWS * v / 3600:.1f} 시간)" for x, v in s3.items())
                  + f" → 차례로 {N_ROWS * sum(s1.values()) / 3600:.1f} 시간 대 같이 {N_ROWS * max(s3.values()) / 3600:.1f} 시간 ({sum(s1.values()) / max(s3.values()):.2f} 배)", flush=True)
    print("[표] " + ("모두 통과" if ok[0] else "!!! 어긋난 것이 있음"), flush=True)
    return 0 if ok[0] else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("same", "report"))
    ap.add_argument("--geo", default="", help="학습한 LoRA 값을 읽을 final.pt (없으면 작은 임의 값)")
    ap.add_argument("--cells", type=int, nargs=2, default=(9, 12))
    ap.add_argument("--numeric", action="store_true")
    ap.add_argument("--blocks", type=int, nargs="*", default=(0, 9, 22))
    ap.add_argument("--delta", type=float, default=1e-3, help="수치 미분: 손실이 이만큼 변하는 걸음")
    ap.add_argument("--save", default="")
    ap.add_argument("--ref", default="")
    ap.add_argument("--steps", type=int, default=200)
    a = ap.parse_args()
    sys.argv = sys.argv[:1]
    sys.exit(report(a) if a.mode == "report" else same(a) or 0)
