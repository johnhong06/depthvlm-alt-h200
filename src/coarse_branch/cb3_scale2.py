"""배율 헤드 새 설계 — 3 단계 (11-13 사용자: 토큰 → 상대 깊이 헤드 → 배율 헤드. 원래 헤드는 추론 때 쓰지 않는다. 따라 하기가 아니라 정답으로 배워 고점이 원래 모델에 묶이지 않게).

지금 배율 헤드 (cb2_stage2.ScaleHead) 의 한계: ① 목표가 원래 헤드의 칸 값이라 잘 배워도 원래 수준 ② 우리 상대 깊이 z 를 보지 않고, 합칠 때만 중앙값 규칙으로 맞춤
  (검증 700 장, s2b: 배율 오차 원래 모델 4.76 · z 에 원래 헤드 칸 값을 중앙값으로 맞추면 5.25 · 지금 배율 헤드 6.60).
될 만하다는 근거: DepthVLM 의 학습 손실은 SILog λ 0.5 (전체 배율 항이 절반 무게) → 배율 전담 헤드가 같은 feature 에서 더 뽑을 여지 · KITTI 에서는 지금의 작은 헤드가 이미 원래보다 좋았음.
여기서는 상대 깊이 헤드 R (과 기하 토큰) 을 고정하고 배율 헤드만 학습한다. 같은 사진 · 같은 본 통과 · 같은 z 위에서 후보 다섯을 한 번에 학습 (optimizer 는 각자 — 서로 영향 없음). 모두 추론 때 원래 헤드가 필요 없다:
  copy   지금 방식 그대로 (원래 헤드 칸 값을 따라 함 · z 안 봄 · 중앙값 규칙) — 견줄 기준 (따라 하기만 하면 어디까지인가)
  gt     같은 작은 구조 · 정답 사진의 목표 = 정답의 칸 값 · 정답 없는 사진은 원래 헤드 칸 값 (잊지 않게 붙잡는 용도)
  gt0    gt 와 같되 정답 없는 사진은 아예 안 씀 — '붙잡기' 가 필요한가
  fit    z 를 입력으로 같이 보고, 칸마다 '믿을 만한 정도' 를 내어 가중 평균으로 배율을 정함. 정답 사진의 목표 = 'z 에 딱 맞는 배율' (채점 식과 같은 값) + 칸 값. 정답 없는 사진은 gt 처럼
  dpt    원래 깊이 헤드의 굵은 해상도 앞부분 (LN · F3 · F4 투영 · 융합 블록 4 · 3 — 16 화소 칸까지) 을 가중치째 가져와 시작 + 새 출력층. 목표는 gt 와 같음 — 시작 가중치를 쓰는 효과
         (원래 헤드를 통째로 복사하면 추론 시간이 원래 헤드를 돌리는 것과 같아져서 안 함. 원래 헤드에서 F1 · F2 는 세밀한 단계 (8 · 4 화소 칸) 에서만 들어가므로 굵은 앞부분은 F3 · F4 만 쓴다.)
하늘 칸은 추론 때와 같은 것 (기하 토큰의 하늘 탐침) 을 쓴다 → 무라벨 사진은 canonical 크기만 있으면 된다.
사진 (3 단계): 정답 사진 전체 (12.5 만 — 배율은 장면이 다양해야 한다) + 무라벨은 2 단계 몫 (cb3_data 의 keep2). --n 을 주면 그 가운데 고르게 n 장 (미리 시험).
배율 오차 = 사진별 |평균 로그 오차| × 100 을 데이터셋마다 평균 → 데이터셋 평균 (cb2_stage2 의 검증 줄과 같은 식). 검증 = 학습 분포 700 장 + HyperSim 500 장 (학습에 없는 종류 — 보고용 안전 확인).
판정 (11-13, 결과 전에 RECORD 에 고정): 같은 실행의 head0 (z + 원래 헤드 칸 값) 이하 = '원래 헤드 배율과 비슷' · orig (원래 모델 자체) 이하 = '원래보다 좋음'. HyperSim 에서 head0 보다 나빠지는 후보는 뺀다.

첫 시험 sf1 (11-13, 사진 6 만 장): dpt 가 가장 좋음 (검증 5.51 — 옛 배율 헤드 6.60 · z + 원래 헤드 칸 값 5.26 · 원래 모델 4.76), fit 은 효과 없음, 무라벨은 쓰는 쪽이 좋음.
자르기 확인 (cb3_crop_check, 11-13): 학습 때처럼 자른 사진을 넣으면 고정된 원래 모델의 배율 오차가 같은 정답 칸에서 6.77 → 8.67 (+1.90 [+1.44, +2.38]), 색 흔들기는 +0.51
  → 배율 헤드는 사진 전체로 학습하는 판을 본다: --no_crop (자르지 않음 · 뒤집기만) · --no_jitter (색 흔들기 · 흐림 없음).
--heads 로 후보를 고른다 (기본 copy gt gt0 fit dpt — 첫 시험과 같음). 더 있는 후보:
  dptlo · dpthi  dpt 와 같되 가져온 부분의 학습률이 2e-5 · 5e-4 (dpt 는 1e-4)
  dpt2           원래 헤드에서 한 단계 더 가져옴 (F2 투영 · 융합 블록 2 — 8 화소 칸까지)
  dpt0           dpt 와 같되 정답 없는 사진은 안 씀
둘째 시험 sf2 (11-14, 같은 6 만 장 · 사진 전체): dpt 5.37 · dptlo 5.22 (HyperSim 에서 나빠져 뺌) · dpt2 5.31 (이득 없음) — 자르기를 뺀 효과는 작음 (−0.04 – −0.30). 남은 차이는 주행 (3.99 대 원래 2.67).
칸 확인 (cb3_scale_cells_check, 11-14): 주행의 차이 +1.32 = 헤드의 칸 값 자체 +0.80 · 채점 (정답 점의 평균) 과 배율 규칙 (칸마다 한 표의 중앙값) 이 어긋남 +0.37 · 정답 없는 칸 +0.15.
  → 목표를 바꾼 후보 (11-14 사용자: 본 3 단계에서 후보로): 칸마다 '그 칸의 깊이' 대신 **'우리 z 를 정답에 맞추는 배율' 을 가리키게** 한다 (목표 vote):
     정답 사진: 하늘 아닌 모든 칸에서 (칸 값 − 칸 평균 ln z) → s* (z 에 딱 맞는 배율 — 이 값이면 배율 오차 0). 정답 없는 칸도 같은 목표를 받는다.
     정답 없는 사진: 같은 꼴로 → s0 (원래 헤드 칸 값을 지금 규칙으로 합친 배율 — 붙잡기).
  gtv            작은 구조 + 목표 vote
  dptv           dpt 구조 + 목표 vote
  dptvz          dptv 와 같되 우리 상대 깊이의 모양 (칸 평균 ln z − 사진 평균) 을 입력으로 같이 본다 (작은 conv 가지, 0 에서 시작 — 처음에는 dptv 와 같다)
--passes N  같은 사진을 N 번 (바퀴마다 순서 · 뒤집기를 다시 뽑음, 학습률은 전체에 걸쳐 한 번만 내려감 — 1 · 2 단계와 같은 방식). 첫 바퀴는 --passes 1 과 같은 순서.

  train  --read <1 단계 final.pt> --r <2 단계 final.pt (R['prop'] · 옛 배율 헤드)> --tag sf1 [--n 장수] [--passes N] [--val_at …] [--heads …] [--no_crop] [--no_jitter] + 토큰 · 헤드 구성 (cb3_stage2 와 같은 --inline --n_geo N --detail conv)
  val    같은 인자 (+ --ckpt) → v2runs/<tag>/scale2_{val,hyper}.csv
  rows   [--n 장수]  GPU 없이: 어떤 사진이 뽑히는지만
    ~/venv/depthvlm/bin/python -I -B -u cb3_scale2.py train --read $CK/read_s1b/final.pt --r $CK/t_s2d_conv/final.pt --tag sf1 --n 60000 --inline --detail conv --val_at 7500 --resume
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

DEFAULT_HEADS = ("copy", "gt", "gt0", "fit", "dpt")   # 기본 (첫 시험 sf1 과 같음) — --heads 로 바꾼다
# 이름 → (구조, 목표, 가져온 부분의 학습률 키). 구조: small = cb2_stage2.ScaleHead · fit = z 를 보는 헤드 · dpt1 / dpt2 = 원래 헤드의 굵은 앞부분 (16 / 8 화소 칸까지)
# 목표: copy = 늘 원래 헤드 칸 값 · gt = 정답 사진은 정답, 없는 사진은 원래 헤드 칸 값 · gt0 = 정답 사진만
#       vote = 하늘 아닌 모든 칸에서 (칸 값 − 칸 평균 ln z) 가 그 사진의 배율을 가리키게 (정답 사진 s* · 정답 없는 사진 s0)
SPEC = dict(copy=("small", "copy", None), gt=("small", "gt", None), gt0=("small", "gt0", None), fit=("fit", "gt", None),
            dpt=("dpt1", "gt", "lr_proj"), dptlo=("dpt1", "gt", "lr_head"), dpthi=("dpt1", "gt", "lr_scale"), dpt2=("dpt2", "gt", "lr_proj"), dpt0=("dpt1", "gt0", "lr_proj"),
            gtv=("small", "vote", None), dptv=("dpt1", "vote", "lr_proj"), dptvz=("dpt1z", "vote", "lr_proj"))
K0_STAGE3 = 7_000_000  # 3 단계 자리 번호 (증강 씨앗) 가 시작하는 값 — 앞선 실행들과 안 겹침
MIN_GT = 0.02          # 정답이 조금이라도 있는 16 화소 칸이 2 % 이상이어야 정답 사진으로 친다 (그보다 적으면 정답 없는 사진처럼). 주행 사진의 정답은 칸 안에서 듬성하므로 w 의 합이 아니라 칸 수로 센다
SEED3 = 43


def rows_stage3(n=0, passes=1):
    """3 단계 사진: 정답 사진 전체 + 무라벨의 2 단계 몫 (거르기 통과). n 을 주면 같은 비율로 n 장 (씨앗 고정). 정답 사진을 무라벨 사이에 고르게 끼운다.
    passes 바퀴: 같은 사진을 바퀴마다 다른 순서 · 다른 자리 번호 (뒤집기 · 자르기 씨앗) 로 이어 붙인다 — 첫 바퀴는 passes = 1 일 때와 똑같다.
    → 표: k · kind · src · path · ph · pw."""
    import cb3_data as F3
    L = D.labeled_table()
    U = pd.concat([F3.table(w) for w in F3.LISTS if F3.parts_done(w)], ignore_index=True)
    U = U[U.keep2].reset_index(drop=True)
    if n:
        n_l = min(len(L), round(n * len(L) / (len(L) + len(U))))
        L = L.iloc[np.sort(np.random.default_rng([D.SEED, SEED3, 0]).permutation(len(L))[:n_l])].reset_index(drop=True)
        U = U.iloc[np.sort(np.random.default_rng([D.SEED, SEED3, 1]).permutation(len(U))[: n - n_l])].reset_index(drop=True)
    key = np.concatenate([(np.arange(len(L)) + 0.5) / max(1, len(L)), (np.arange(len(U)) + 0.5) / max(1, len(U))])
    parts = []
    for p in range(passes):
        sd = lambda j: [D.SEED, SEED3, j] + ([p] if p else [])        # 첫 바퀴의 씨앗은 예전 (바퀴 없음) 과 같게
        Up = U.iloc[np.random.default_rng(sd(2)).permutation(len(U))].reset_index(drop=True)
        Lp = L.iloc[np.random.default_rng(sd(3)).permutation(len(L))].reset_index(drop=True)
        t = pd.concat([pd.DataFrame(dict(kind="L", src=Lp.i.astype(int), path="", ph=Lp.ph.astype(int), pw=Lp.pw.astype(int))),
                       pd.DataFrame(dict(kind="U", src=Up.pos.astype(int), path=Up.path, ph=Up.ph.astype(int), pw=Up.pw.astype(int)))], ignore_index=True)
        parts.append(t.iloc[np.argsort(key, kind="stable")].reset_index(drop=True))
    t = pd.concat(parts, ignore_index=True)
    t.insert(0, "k", K0_STAGE3 + np.arange(len(t)))
    return t, dict(L=len(L), **U["list"].value_counts().to_dict())


# 자료 클래스는 모듈 맨 위에 둔다 — 작업자 (forkserver) 가 이 파일을 다시 읽어 찾을 수 있어야 한다 (함수 안에 두면 작업자로 못 넘긴다).
class TrainSet(torch.utils.data.Dataset):
    """자리 → 본 통과 입력 (자르기 · 뒤집기 · 색 흔들기는 2 단계와 같은 규칙) + 정답 사진이면 16 화소 칸 정답 (G · w)."""

    def __init__(self, rows, crop=True, jitter=True):
        self.s, self.crop, self.jitter = rows.reset_index(drop=True), crop, jitter

    def __len__(self):
        return len(self.s)

    def __getitem__(self, n):
        torch.set_num_threads(1)
        r = self.s.iloc[n]
        k, ph, pw, i = int(r.k), int(r.ph), int(r.pw), int(r.src)
        flip, y, x, h, w = D.sample_aug(k, ph, pw)
        if not self.crop:                                             # 사진 전체 (뒤집기는 그대로)
            y, x, h, w = 0, 0, ph, pw
        if r.kind == "L":
            rec = D.recs("train")[i]
            path, full = D.DATA / rec["image"].lstrip("/"), D.canon_frac(rec)
            z = np.load(C.map_path(C.V2 / "gt16", i))
            G, wg = torch.from_numpy(z["G"].astype(np.float32)), torch.from_numpy(z["w"].astype(np.float32))
            assert G.shape == wg.shape == (2 * ph, 2 * pw), (i, tuple(G.shape), ph, pw)
            G, wg = (m[2 * y: 2 * (y + h), 2 * x: 2 * (x + w)] for m in (G, wg))
        else:
            path, full = r.path, (0.0, 0.0, 1.0, 1.0)
            G = wg = torch.zeros(2 * h, 2 * w)
        img = D._open(path, (32 * w, 32 * h), D.view_box(full, ph, pw, y, x, h, w))
        if self.jitter:
            img = D.jitter(img, np.random.default_rng([D.SEED, k, 7]), 1.0)
        if flip:
            img, G, wg = img.transpose(Image.FLIP_LEFT_RIGHT), G.flip(-1), wg.flip(-1)
        return dict(k=k, nh=h, nw=w, inp=D.vlm_inputs(img), G16=G.contiguous(), w16=wg.contiguous())


class HyperSet(torch.utils.data.Dataset):
    """HyperSim 500 장 (1 단계 검증과 같은 사진 · 같은 칸 지도) → 본 통과 입력 + 8 화소 칸 지도."""

    def __init__(self, limit=0):
        t = pd.read_parquet(C.V2 / "hyper/index.parquet")
        t["ds"], t["grp"], t["i"] = "hypersim", t.scene.astype(str), np.arange(len(t))
        self.t = (t.head(limit) if limit else t).reset_index(drop=True)

    def __len__(self):
        return len(self.t)

    def __getitem__(self, n):
        torch.set_num_threads(1)
        r = self.t.iloc[n]
        img = D._open(r.img, (32 * int(r.pw), 32 * int(r.ph)), (0.0, 0.0, 1.0, 1.0))
        return dict(n=n, inp=D.vlm_inputs(img), **B.load_maps(r.maps))


def build_heads(S2, base, names):
    import copy
    torch, nn, F = S2.torch, S2.nn, S2.F
    d = base.norm.normalized_shape[0]
    lnf = lambda x, ph, pw: F.layer_norm(x.float(), (x.shape[-1],))[0].T.reshape(1, -1, ph, pw)   # cb2_stage2.ScaleHead 와 같은 입력 처리

    class FitHead(nn.Module):
        """F4 · F3 (ScaleHead 와 같은 줄기) + 칸 평균 ln z 의 모양 → 칸마다 절대 로그 깊이 m 과 믿을 만한 정도 c.
        a = m − 칸평균 ln z (칸마다의 배율 후보), s = 하늘 아닌 칸에서 softmax(c) 가중 평균 (c 는 0 에서 시작 → 처음엔 단순 평균)."""

        def __init__(self):
            super().__init__()
            self.p4, self.p3, self.pz = nn.Conv2d(d, 256, 1), nn.Conv2d(d, 256, 1), nn.Conv2d(1, 32, 3, padding=1)
            self.net = nn.Sequential(nn.Conv2d(544, 256, 3, padding=1), nn.ReLU(), nn.Conv2d(256, 128, 3, padding=1), nn.ReLU())
            self.m = nn.Conv2d(128, 1, 1)
            self.c = nn.Sequential(nn.Conv2d(129, 64, 3, padding=1), nn.ReLU(), nn.Conv2d(64, 1, 1))
            nn.init.constant_(self.m.bias, 1.0)
            nn.init.zeros_(self.c[-1].weight)
            nn.init.zeros_(self.c[-1].bias)

        def forward(self, feats, zc, clear):
            ph, pw = zc.shape
            zs = (zc - zc[clear].mean())[None, None]
            h = self.net(torch.cat((self.p4(lnf(feats[3], ph, pw)), self.p3(lnf(feats[2], ph, pw)), self.pz(zs)), 1))
            m = self.m(h)[0, 0]
            a = m - zc
            dev = (a - a[clear].median()).detach()[None, None]          # 이 칸의 후보가 다른 칸들과 얼마나 다른가 (믿을 만한 정도를 정할 때 본다)
            c = self.c(torch.cat((h, dev), 1))[0, 0]
            return m, (torch.softmax(c[clear], 0) * a[clear]).sum()

    class CoarseDPT(nn.Module):
        """원래 깊이 헤드의 굵은 해상도 앞부분을 가중치째 복사해 시작: LN → 1×1 투영 (F3 · F4) → F3 는 2 배 키움 → 3×3 (256 채널) → 융합 블록 4 · 3 (16 화소 칸에서 멈춤)
        + 새 출력층 (3×3 128 → 1×1) → 2 × 2 평균 → 토큰 칸마다 절대 로그 깊이. 세밀한 단계 (융합 블록 2 · 1 · 출력 conv) 는 가져오지 않는다."""

        def __init__(self, base, depth=1, zin=False):
            super().__init__()
            h = copy.deepcopy(base).float()
            self.depth, self.zin = depth, zin
            self.norm, self.p3, self.p4, self.up3 = h.norm, h.projects[2], h.projects[3], h.resize_layers[2]
            self.rn3, self.rn4, self.f4, self.f3 = h.scratch.layer3_rn, h.scratch.layer4_rn, h.scratch.refinenet4, h.scratch.refinenet3
            if depth == 2:                                            # 한 단계 더: F2 투영 · 4 배 키움 · 융합 블록 2 (8 화소 칸)
                self.p2, self.up2, self.rn2, self.f2 = h.projects[1], h.resize_layers[1], h.scratch.layer2_rn, h.scratch.refinenet2
            self.out = nn.Sequential(nn.Conv2d(h.scratch.output_conv1.in_channels, 128, 3, padding=1), nn.ReLU(), nn.Conv2d(128, 1, 1))
            nn.init.constant_(self.out[-1].bias, 1.0)
            if zin:                                                   # 우리 상대 깊이의 모양 (칸 평균 ln z − 사진 평균) 을 같이 본다. 마지막 conv 가 0 에서 시작 → 처음에는 안 보는 것과 같다
                assert depth == 1
                self.pz = nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.Conv2d(32, h.scratch.output_conv1.in_channels, 3, padding=1))
                nn.init.zeros_(self.pz[-1].weight)
                nn.init.zeros_(self.pz[-1].bias)
            for q in self.parameters():
                q.requires_grad_(True)

        def new_params(self):
            return list(self.out.parameters()) + (list(self.pz.parameters()) if self.zin else [])

        def forward(self, feats, ph, pw, zs=None):
            g = lambda x: self.norm(x.float()).permute(0, 2, 1).reshape(1, -1, ph, pw)
            l3 = self.rn3(self.up3(self.p3(g(feats[2]))))
            l4 = self.rn4(self.p4(g(feats[3])))
            x = self.f4(l4, size=l3.shape[2:])
            if self.depth == 1:
                x = self.f3(x, l3, size=l3.shape[2:])
                if self.zin:
                    x = x + self.pz(F.interpolate(zs[None, None], size=x.shape[2:], mode="bilinear", align_corners=False))
                return F.avg_pool2d(self.out(x), 2)[0, 0]
            l2 = self.rn2(self.up2(self.p2(g(feats[1]))))
            x = self.f3(x, l3, size=l2.shape[2:])                      # 원래 헤드처럼 8 화소 칸으로 키우며 넘김
            x = self.f2(x, l2, size=l2.shape[2:])
            return F.avg_pool2d(self.out(x), 4)[0, 0]

    make = dict(small=lambda: S2.ScaleHead(d), fit=FitHead, dpt1=lambda: CoarseDPT(base, 1), dpt2=lambda: CoarseDPT(base, 2), dpt1z=lambda: CoarseDPT(base, 1, zin=True))
    return {k: make[SPEC[k][0]]() for k in names}


def val_set(S2, limit=0):
    ds = S2.ValSet(limit)
    ds.t["grp"] = [D.scene_of(D.recs("val")[int(i)]) for i in ds.t.i]
    return ds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("train", "val", "rows"))
    ap.add_argument("--read", default="", help="1 단계 읽기 전용 토큰 팔 final.pt")
    ap.add_argument("--r", default="", help="2 단계 final.pt — R['prop'] (상대 깊이 헤드) 와 옛 배율 헤드 S 를 읽는다")
    ap.add_argument("--tag", default="sf1")
    ap.add_argument("--n", type=int, default=0, help="0 = 3 단계 사진 전부")
    ap.add_argument("--passes", type=int, default=1, help="같은 사진을 몇 바퀴 (학습률은 전체에 걸쳐 한 번만 내려감)")
    ap.add_argument("--val_at", type=int, nargs="*", default=[])
    ap.add_argument("--stop_at", type=int, default=0, help="이 걸음에서 저장하고 멈춤 (학습률 일정은 그대로 — 같은 명령에서 이 인자만 빼고 --resume 하면 끊지 않은 것과 같은 학습)")
    ap.add_argument("--val_limit", type=int, default=0)
    ap.add_argument("--sets", nargs="*", default=["val", "hyper"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--mem_gb", type=float, default=0.0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--heads", nargs="*", default=list(DEFAULT_HEADS))
    ap.add_argument("--no_crop", action="store_true")
    ap.add_argument("--no_jitter", action="store_true")
    a, rest = ap.parse_known_args()
    HEADS = tuple(a.heads)                                            # 이 함수 안에서는 고른 후보만 (모듈의 HEADS 는 기본값)
    assert HEADS and all(k in SPEC for k in HEADS), (HEADS, sorted(SPEC))
    if a.stage == "rows":                                             # GPU 없이: 어떤 사진이 뽑히는지만
        sys.argv = sys.argv[:1]
        t, info = rows_stage3(a.n, a.passes)
        print(len(t), info, t.kind.value_counts().to_dict())
        return
    assert a.read and a.r, "--read · --r 필요"
    sys.argv = sys.argv[:1] + rest                                    # 남은 인자 (--inline · --n_geo · --detail) 는 cb3_stage2 가 읽는다
    import cb3_stage2 as W
    S2 = W.S2
    assert not S2.ARGV, ("모르는 인자", S2.ARGV)
    F, HP, DEV = S2.F, S2.HP, S2.DEV
    if a.mem_gb:
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.mem_gb * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory))
    out, ck = S2.RUNS / a.tag, S2.CKPT / a.tag
    net = S2.Net(a.read)
    Rs, S_old = net.heads()
    st = torch.load(a.r, map_location="cpu", weights_only=False)
    R = Rs["prop"]
    R.load_state_dict(st["R"]["prop"])
    S_old.load_state_dict(st["S"])
    del Rs, st
    for q in list(R.parameters()) + list(S_old.parameters()):
        q.requires_grad_(False)
    R.eval(), S_old.eval()
    H = {k: v.to(DEV) for k, v in build_heads(S2, net.base, HEADS).items()}
    cfg = dict(read=str(a.read), r=str(a.r), flags=rest, n=a.n, heads=list(HEADS), crop=not a.no_crop, jitter=not a.no_jitter)
    if a.passes != 1:
        cfg["passes"] = a.passes                                      # 1 바퀴일 때는 예전 체크포인트의 cfg 와 같게 (이어 하기 검사)
    is_fit = lambda k: SPEC[k][0] == "fit"
    is_z = lambda k: SPEC[k][0] == "dpt1z"
    run_head = lambda k, b: H[k](b["feats"], b["ph"], b["pw"], b["zs"]) if is_z(k) else H[k](b["feats"], b["ph"], b["pw"])

    @torch.no_grad()
    def base(inp):
        """고정된 부분: 본 통과 → 기하 토큰 → R 의 z. 배율 헤드들이 쓰는 값만 돌려준다."""
        p0, feats, ph, pw = net.main_pass(inp)
        geo, sky_logit = net.geo_feats(ph, pw)
        z = net.predict(R, feats, geo, ph, pw)
        lz = z.float().clamp_min(1e-4).log()
        ln0 = S2.cell_log(p0, ph, pw)
        clear = sky_logit <= 0
        if not bool(clear.any()):
            clear = torch.ones_like(clear)
        m0 = F.avg_pool2d(ln0[None, None], 4)[0, 0]
        zc = F.avg_pool2d(lz[None, None], 32)[0, 0]
        return dict(feats=[f.detach() for f in feats], ph=ph, pw=pw, lz=lz, zc=zc, zs=zc - zc[clear].mean(), ln0=ln0, m0=m0, sky=sky_logit, clear=clear,
                    s0=S2.compose(lz, m0, sky_logit))

    def scales(b):
        """후보마다 → (토큰 칸 절대 로그 깊이 m, 배율 s). fit 만 자기 가중 평균, 나머지는 추론 규칙 (하늘 아닌 칸의 중앙값) 그대로."""
        o = {}
        for k in HEADS:
            if is_fit(k):
                o[k] = H[k](b["feats"], b["zc"], b["clear"])
            else:
                m = run_head(k, b)
                o[k] = (m, S2.compose(b["lz"], m.detach(), b["sky"]))
        return o

    def losses(b, it):
        """→ 후보별 손실 (없으면 None — 그 사진을 안 쓰는 후보) · 정답 사진인가."""
        G16, w16 = it["G16"], it["w16"]
        has = float((w16 > 0).float().mean()) >= MIN_GT
        o, cl = scales(b), b["clear"]
        keep = lambda m: (m - b["m0"]).abs()[cl].mean()                # 정답 없는 사진: 원래 헤드 칸 값을 붙잡음
        if has:
            Gt, wt = (x[0] for x in B.mpool(G16[None], w16[None], b["ph"], b["pw"]))        # 토큰 칸의 정답 평균 · 정답 몫
            s_star = (w16 * (G16 - F.avg_pool2d(b["lz"][None, None], 16)[0, 0])).sum() / w16.sum()   # z 에 딱 맞는 배율 (이 값이면 배율 오차 0)
            cell = lambda m: (wt * (m - Gt).abs()).sum() / wt.sum()
        vote = lambda m, s: (m - b["zc"] - s).abs()[cl].mean()         # 하늘 아닌 모든 칸의 (칸 값 − 칸 평균 ln z) 가 배율 s 를 가리키게
        L = {}
        for k in HEADS:
            tgt = SPEC[k][1]
            if tgt == "vote":
                L[k] = vote(o[k][0], s_star if has else b["s0"])
            elif tgt == "copy" or (tgt == "gt" and not has):
                L[k] = keep(o[k][0]) + ((o[k][1] - b["s0"]).abs() if is_fit(k) else 0.0)
            elif not has:                                             # gt0: 정답 없는 사진은 안 씀
                L[k] = None
            else:
                L[k] = cell(o[k][0]) + ((o[k][1] - s_star).abs() if is_fit(k) else 0.0)
        return L, has

    @torch.no_grad()
    def validate(name, limit=0):
        for h in H.values():
            h.eval()
        ds = val_set(S2, limit) if name == "val" else HyperSet(limit)
        rows = []
        for it in torch.utils.data.DataLoader(ds, batch_size=None, collate_fn=S2.one_item, **D.mp(a.workers)):
            it = S2.to_dev(it)
            b = base(it["inp"])
            G_, w_ = it["G"][None], it["w"][None]
            t = ds.t.iloc[int(it["n"])]
            r8 = S2.cell_log(b["lz"].exp(), b["ph"], b["pw"])
            mu = lambda s: B.score((r8 + s)[None], G_, w_)[1].item()
            row = dict(i=int(t.i), ds=t.ds, grp=str(t.grp))
            row["silog_orig"], row["mu_orig"] = (x.item() for x in B.score(b["ln0"][None], G_, w_))    # 원래 모델 자체
            row["silog_z"] = B.score(r8[None], G_, w_)[0].item()
            row["mu_head0"] = mu(b["s0"])                                                         # z + 원래 헤드 칸 값 (중앙값 규칙)
            row["mu_old"] = mu(S2.compose(b["lz"], S_old(b["feats"], b["ph"], b["pw"]), b["sky"]))  # z + 2 단계에서 같이 배운 옛 배율 헤드
            o = scales(b)
            for k in HEADS:
                row["mu_" + k] = mu(o[k][1])
            for k in HEADS:                                              # 헤드 계산 시간 (GPU 를 같이 쓰면 대략값)
                torch.cuda.synchronize()
                t1 = time.time()
                H[k](b["feats"], b["zc"], b["clear"]) if is_fit(k) else run_head(k, b)
                torch.cuda.synchronize()
                row["ms_" + k] = 1000 * (time.time() - t1)
                if is_fit(k):
                    row["mu_" + k + "_med"] = mu(S2.compose(b["lz"], o[k][0], b["sky"]))               # fit 의 칸 지도를 중앙값 규칙으로 합친 것 (가중 평균의 몫을 가름)
            rows.append(row)
        for h in H.values():
            h.train()
        df = pd.DataFrame(rows).sort_values("i").reset_index(drop=True)
        ab = lambda c: float(df.groupby("ds")[c].apply(lambda x: x.abs().mean()).mean())
        cols = ["orig", "head0", "old"] + list(HEADS) + [k + "_med" for k in HEADS if is_fit(k)]
        return df, (f"{name} {len(df)} 장 배율 오차: " + " · ".join(f"{c} {ab('mu_' + c):.2f}" for c in cols)
                    + " | 헤드 시간 (ms, 중앙값) " + " · ".join(f"{k} {df['ms_' + k].median():.1f}" for k in HEADS))

    def report(tag_step=""):
        for name in a.sets:
            df, line = validate(name, a.val_limit)
            df.to_csv(out / f"scale2_{name}{tag_step}.csv", index=False)
            print(f"[{a.tag}]{' 걸음 ' + tag_step[5:] + ' (보고만)' if tag_step else ' 끝'} " + line, flush=True)

    out.mkdir(parents=True, exist_ok=True)
    if a.stage == "val":
        st = torch.load(a.ckpt or ck / "final.pt", map_location="cpu", weights_only=False)
        for k in HEADS:
            H[k].load_state_dict(st["H"][k])
        return report()

    ck.mkdir(parents=True, exist_ok=True)
    rows, info = rows_stage3(a.n, a.passes)
    rows.to_parquet(out / "rows.parquet", index=False)
    opt = {}
    for k in HEADS:                                                   # 가져온 부분이 있는 후보 (dpt…): 가져온 부분은 SPEC 의 학습률 (dpt = 2 단계의 새 투영층과 같은 1e-4), 새 출력층은 배율 헤드 값 (5e-4)
        if SPEC[k][2] is None:
            opt[k] = torch.optim.AdamW(H[k].parameters(), lr=HP["lr_scale"], weight_decay=0.0)
        else:
            new = {id(q) for q in H[k].new_params()}
            opt[k] = torch.optim.AdamW([dict(params=[q for q in H[k].parameters() if id(q) not in new], lr=HP[SPEC[k][2]]), dict(params=H[k].new_params(), lr=HP["lr_scale"])], weight_decay=0.0)
    base_lr = {k: [g["lr"] for g in opt[k].param_groups] for k in HEADS}
    total = len(rows) // HP["accum"]
    warm = min(HP["warmup"], max(1, total // 10))
    sched = lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, total))))
    step, log = 0, []
    if a.resume and (ck / "last.pt").exists():
        st = torch.load(ck / "last.pt", map_location="cpu", weights_only=False)
        assert st["n"] == len(rows) and st["cfg"] == cfg, (st["n"], st["cfg"])
        for k in HEADS:
            H[k].load_state_dict(st["H"][k])
            opt[k].load_state_dict(st["opt"][k])
        step, log = st["step"], st["log"]
        print(f"[{a.tag}] 이어 하기: 걸음 {step}/{total}", flush=True)
    print(f"[{a.tag}] 사진 {len(rows)} 장 {info} · 걸음 {total} · 매개변수 (M) " + " · ".join(f"{k} {sum(q.numel() for q in H[k].parameters()) / 1e6:.2f}" for k in HEADS), flush=True)
    print(f"[{a.tag}] 후보 {list(HEADS)} · 자르기 {not a.no_crop} · 색 흔들기 {not a.no_jitter} · 바퀴 {a.passes}", flush=True)
    dl = torch.utils.data.DataLoader(TrainSet(rows, crop=not a.no_crop, jitter=not a.no_jitter), batch_size=None, sampler=range(step * HP["accum"], total * HP["accum"]), collate_fn=S2.one_item, prefetch_factor=4, **D.mp(a.workers))
    t0, run, n0, n_in, n_gt = time.time(), {k: [] for k in HEADS}, step, 0, 0
    for it in dl:
        it = S2.to_dev(it)
        if n_in == 0:
            for k in HEADS:
                for g, lr0 in zip(opt[k].param_groups, base_lr[k]):
                    g["lr"] = lr0 * sched(step)
                opt[k].zero_grad(set_to_none=True)
        b = base(it["inp"])
        assert (b["ph"], b["pw"]) == (int(it["nh"]), int(it["nw"])), ("토큰 격자가 다름", b["ph"], b["pw"], it["nh"], it["nw"])
        L, has = losses(b, it)
        n_gt += has
        for k in HEADS:
            if L[k] is not None:
                (L[k] / HP["accum"]).backward()
                run[k].append(L[k].item())
        n_in += 1
        if n_in < HP["accum"]:
            continue
        n_in = 0
        for k in HEADS:
            torch.nn.utils.clip_grad_norm_(H[k].parameters(), HP["clip"])
            opt[k].step()
        step += 1
        if step % 200 == 0 or step == total:
            row = dict(step=step, sec_per_img=(time.time() - t0) / ((step - n0) * HP["accum"]), gpu_gb=torch.cuda.max_memory_allocated() / 2 ** 30, gt_frac=n_gt / ((step - n0) * HP["accum"]),
                       **{k: sum(v) / max(1, len(v)) for k, v in run.items()})
            log.append(row)
            run = {k: [] for k in HEADS}
            print(f"[{a.tag}] {step}/{total} 손실 " + " · ".join(f"{k} {row[k]:.4f}" for k in HEADS) + f" | 정답 사진 몫 {row['gt_frac']:.2f} · {row['sec_per_img']:.2f} 초/장 · GPU {row['gpu_gb']:.1f} GB"
                  f" · 남은 {(total - step) * HP['accum'] * row['sec_per_img'] / 60:.0f} 분", flush=True)
            pd.DataFrame(log).to_csv(out / "train_log.csv", index=False)
        if step % 1000 == 0 and step < total:
            tmp = ck / "last.tmp.pt"
            torch.save(dict(H={k: H[k].state_dict() for k in HEADS}, opt={k: opt[k].state_dict() for k in HEADS}, step=step, log=log, n=len(rows), cfg=cfg), tmp)
            tmp.replace(ck / "last.pt")
        if a.val_at and step in a.val_at and step < total:
            report(f"_step{step}")
        if a.stop_at and step == a.stop_at and step < total:          # (사용자 11-16) 한 바퀴 시점에서 잠시 멈춤 — 학습률을 다시 올리지 않고 같은 일정을 이어 간다
            tmp = ck / "last.tmp.pt"
            torch.save(dict(H={k: H[k].state_dict() for k in HEADS}, opt={k: opt[k].state_dict() for k in HEADS}, step=step, log=log, n=len(rows), cfg=cfg), tmp)
            tmp.replace(ck / "last.pt")
            print(f"[{a.tag}] 걸음 {step}/{total} 에서 멈춤 (--stop_at) · 학습률 배수 {sched(step):.3f} · {(time.time() - t0) / 60:.1f} 분 · PAUSED", flush=True)
            return
    torch.save(dict(H={k: H[k].state_dict() for k in HEADS}, step=step, log=log, n=len(rows), cfg=cfg, info=info, hp=HP), ck / "final.pt")
    report()
    print(f"[{a.tag}] 끝 · {(time.time() - t0) / 60:.1f} 분 · EXIT 0", flush=True)


if __name__ == "__main__":
    main()
