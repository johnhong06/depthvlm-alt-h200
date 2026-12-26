"""(12-24 · RECORD '대안 비교') DepthVLM 에 기하 정보를 더하는 '자리' 만 바꾼 세 갈래 — 학습 · 평가 · VQA 가 같이 쓰는 모듈.
  tok   우리: 읽기 전용 기하 토큰 600 개 (cb3_tokens.GeoTokensInline 그대로 — 여기서는 만들지 않는다)
  enc   인코더 직접 학습: 같은 LoRA (rank 64 · 24 블록 · qkv · proj · fc1 · fc2) 를 토큰이 아니라 패치 토큰 (= 인코더 자신) 에. 토큰 없음.
        헤드에 넣는 지도 넷 = 바뀐 패치 값 (블록 5 · 11 · 17 · 23 뒤, 2 × 2 평균 → 32 화소 칸)
  open  마스크 없는 토큰: 우리와 같은 토큰 · 같은 LoRA (토큰에만) · 같은 식인데, 패치도 토큰을 본다 (우리 = 패치는 패치만 봄)
enc · open 은 헤드 입력 F1 – F4 와 합치기 전 특징도 바뀐 통과의 것이고, 기울기가 DeepStack · LLM 을 지나 LoRA 까지 간다.
'원래 DepthVLM 예측' (배율 붙잡기 항 · 배율 후보의 목표) 은 세 갈래 모두 LoRA · 토큰을 끈 원래 통과의 값이다.

매개변수의 이름 · 모양 · 만드는 순서는 GeoTokensInline 과 같다 → 같은 씨앗이면 세 갈래의 LoRA · 헤드 초기값이 모두 같다.
DV_CKPT=1 이면 켠 통과의 ViT · LLM 층마다 중간값을 버리고 뒤로 갈 때 다시 계산한다 (메모리 작은 GPU 용 — 값은 같다).
"""
import math
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
import cb2_models as M2
import cb3_tokens as T3
import cb_models as M

DTAPS = (5, 11, 17)                                                    # 합치기 전 특징을 읽는 블록 (cb2_stage2d.DTAPS)
ARMS = ("tok", "enc", "open")
NAME = dict(tok="읽기 전용 토큰 (우리)", enc="인코더 직접 학습", open="마스크 없는 토큰")
CKPT = os.environ.get("DV_CKPT", "0") == "1"


class _Alt(M2.GeoTokens):
    """enc · open 이 같이 쓰는 것: 매개변수 (GeoTokensInline 과 같은 순서) · 켜고 끄기 · 꺼내기. state · load_state · lora 는 cb2_models.GeoTokens 그대로."""
    changes_vlm = True

    def __init__(self, vis, rank=M2.RANK, taps=M2.TAPS):
        nn.Module.__init__(self)
        for q in vis.parameters():
            q.requires_grad_(False)
        self.vis, self.taps = vis.eval(), tuple(taps)
        d, inner, L = vis.config.hidden_size, vis.config.intermediate_size, len(vis.blocks)
        dims = ((d, 3 * d), (d, d), (d, inner), (inner, d))            # attn.qkv · attn.proj · mlp.linear_fc1 · mlp.linear_fc2
        self.A = nn.ParameterList([nn.Parameter(torch.empty(rank, i)) for _ in range(L) for i, _ in dims])
        self.B = nn.ParameterList([nn.Parameter(torch.zeros(o, rank)) for _ in range(L) for _, o in dims])
        for a in self.A:
            nn.init.kaiming_uniform_(a, a=math.sqrt(5))
        self.e = nn.Parameter(torch.zeros(d))                          # 토큰의 시작 벡터 (enc 는 토큰이 없어 안 쓴다 — 기울기가 없어 0 그대로)
        self.on = False
        self._outs, self._det = None, None
        self._llm_wrapped = False

    def tokens(self, *a, **k):
        raise RuntimeError("run_vlm → take() 로 쓴다")

    def arm(self, Hp, Wp, gh, gw):                                     # cb6_one_stage.main_pass_tr · cb3_stage2.main_pass 가 부른다
        self._grid = (int(Hp), int(Wp), int(gh), int(gw))
        self._outs, self._det = None, None

    def take(self):
        o, self._outs = self._outs, None
        assert o is not None and len(o) == len(self.taps), "켠 통과가 돌지 않음"
        return o

    def detail(self):
        """합치기 전 특징 (블록 5 · 11 · 17 뒤의 바뀐 패치 값 · 기울기 있음)."""
        assert self._det is not None and all(x is not None for x in self._det), "켠 통과가 돌지 않음"
        return self._det

    def run_vlm(self, model, inp):
        """LoRA (또는 토큰) 를 켠 통과: ViT → DeepStack · LLM → 헤드 입력 넷 (1, 칸, 2560) fp32. 기울기를 낼지는 지금 설정 (torch.is_grad_enabled) 을 따른다.
        depth 헤드에 넣는 값은 modeling_qwen3_vl 의 forward 가 만드는 것과 같다: DeepStack 셋 + LLM 마지막 층의 사진 자리."""
        self._outs, self._det = [], [None] * len(DTAPS)
        self._wrap_llm(model)
        self.on = True
        try:
            o = model.model(**inp, use_cache=False)
        finally:
            self.on = False
        hid, mask = o.last_hidden_state, inp["input_ids"] == model.config.image_token_id
        assert hid.shape[0] == 1
        return [f[None].float() for f in o.deepstack_features] + [hid[0][mask[0]][None].float()]

    def _wrap_llm(self, model):
        if not CKPT or self._llm_wrapped:
            return
        from torch.utils.checkpoint import checkpoint

        def wrap(fn):
            def run(*a, **k):
                if self.on and torch.is_grad_enabled():                # LLM 층에는 LoRA 가 없어 다시 계산할 때 켜고 끌 것이 없다
                    return checkpoint(fn, *a, use_reentrant=False, **k)
                return fn(*a, **k)
            return run
        self._llm_wrapped = True
        for layer in model.model.language_model.layers:
            layer.forward = wrap(layer.forward)


class EncLoRA(_Alt):
    """인코더 직접 학습: 원래 선형층의 출력에 LoRA 를 더하는 훅 (블록 계산은 원래 코드 그대로) — LoRA 가 0 이거나 꺼져 있으면 원래 계산과 비트까지 같다."""

    def __init__(self, vis, **k):
        super().__init__(vis, **k)
        for l, blk in enumerate(vis.blocks):
            for j, m in enumerate((blk.attn.qkv, blk.attn.proj, blk.mlp.linear_fc1, blk.mlp.linear_fc2)):
                m.register_forward_hook(lambda m_, i, o, l=l, j=j: (o + self.lora(l, j, i[0])) if self.on else None)
            if CKPT:
                blk.forward = self._wrap_blk(blk.forward)
            blk.register_forward_hook(lambda m_, i, o, l=l: self._tap(l, o))

    def _wrap_blk(self, fn):
        from torch.utils.checkpoint import checkpoint

        def body(*a, **k):                                             # 뒤로 갈 때 다시 계산하는 시점에는 on 이 꺼져 있다 → 여기서 켠다 (안 켜면 조용히 틀린 기울기가 나온다)
            keep, self.on = self.on, True
            try:
                return fn(*a, **k)
            finally:
                self.on = keep

        def run(*a, **k):
            if self.on and torch.is_grad_enabled():
                return checkpoint(body, *a, use_reentrant=False, **k)
            return fn(*a, **k)
        return run

    def _tap(self, l, o):
        if not self.on or self._outs is None:
            return
        if l in self.taps:                                             # 패치는 합칠 네 칸이 이어진 순서 → 넷씩 평균 = 2 × 2 평균, 결과는 칸의 행 우선
            self._outs.append(o.float().reshape(-1, 4, o.shape[-1]).mean(1))
        if l in DTAPS:
            self._det[DTAPS.index(l)] = o


class OpenTokens(_Alt):
    """마스크 없는 토큰: 패치와 토큰을 같이 한 층씩 계산한다. masked=True 면 패치가 토큰을 못 본다 (= 우리 방식 — 점검용).
    토큰 쪽 식 (시작값 · 위치 회전 · LoRA) 은 GeoTokensInline 과 같다. VQA 처럼 사진이 여러 장이면 장마다 자기 토큰을 가진다 (원래 모델도 사진끼리는 안 섞인다)."""

    def __init__(self, vis, **k):
        super().__init__(vis, **k)
        self.masked = False
        self.free_grid = None                                          # VQA: 사진 크기마다 토큰 격자를 정하는 함수 (h 칸, w 칸) → (gh, gw)
        self._orig = vis.forward
        self._mod = sys.modules[type(vis).__module__]
        vis.forward = self._forward

    def _forward(self, hidden_states, grid_thw=None, **k):
        if not self.on:
            return self._orig(hidden_states, grid_thw=grid_thw, **k)
        outs, a = [], 0
        for g in grid_thw:
            t, h, w = (int(v) for v in g)
            assert t == 1, "동영상은 다루지 않는다"
            outs.append(self._one(hidden_states[a:a + h * w], g[None], h, w))
            a += h * w
        assert a == hidden_states.shape[0]
        cat = lambda xs: xs[0] if len(xs) == 1 else torch.cat(xs)
        return self._mod.BaseModelOutputWithDeepstackFeatures(last_hidden_state=cat([o[0] for o in outs]), pooler_output=cat([o[1] for o in outs]),
                                                             deepstack_features=[cat([o[2][j] for o in outs]) for j in range(len(outs[0][2]))])

    def _one(self, pv, grid, Hp, Wp):
        vis = self.vis
        if self.free_grid is not None:
            gh, gw = self.free_grid(Hp // 2, Wp // 2)
        else:
            assert self._grid[:2] == (Hp, Wp), (self._grid, Hp, Wp)
            gh, gw = self._grid[2:]
        # ---- 패치: Qwen3VLVisionModel.forward 의 앞부분과 같은 계산
        x = vis.patch_embed(pv)
        x = x + vis.fast_pos_embed_interpolate(grid)
        N = x.shape[0]
        rp = vis.rot_pos_emb(grid).reshape(N, -1)
        emb = torch.cat((rp, rp), dim=-1)
        cp, sp = emb.cos(), emb.sin()
        # ---- 토큰: cb3_tokens.GeoTokensInline._start 와 같은 식
        dev = x.device
        ras = M.unshuffle(x.detach(), 1, Hp, Wp)[0].reshape(Hp, Wp, -1).permute(2, 0, 1).float()
        g = F.adaptive_avg_pool2d(ras[None], (gh, gw))[0].flatten(1).T
        g = (g + self.e).to(x.dtype)
        rows = (torch.arange(gh, device=dev, dtype=torch.float32) + 0.5) * Hp / gh - 0.5
        cols = (torch.arange(gw, device=dev, dtype=torch.float32) + 0.5) * Wp / gw - 0.5
        pos = torch.stack(torch.meshgrid(rows, cols, indexing="ij"), -1).reshape(gh * gw, 2)
        inv = vis.rotary_pos_emb.inv_freq
        fr = (pos.to(inv.dtype)[:, :, None] * inv[None, None, :]).flatten(1)
        eg = torch.cat((fr, fr), -1)
        cg, sg = eg.cos().float(), eg.sin().float()
        ds, step = [], self._layer
        if CKPT and torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint
            step = lambda *a: checkpoint(self._layer, *a, use_reentrant=False)
        for l, blk in enumerate(vis.blocks):
            x, g = step(l, x, g, cp, sp, cg, sg)
            if l in vis.deepstack_visual_indexes:
                ds.append(vis.deepstack_merger_list[vis.deepstack_visual_indexes.index(l)](x))
            if self._outs is not None and l in self.taps:
                self._outs.append(g.float())
            if self._det is not None and l in DTAPS:
                self._det[DTAPS.index(l)] = x
        return x, vis.merger(x), ds

    def _layer(self, l, x, g, cp, sp, cg, sg):
        blk = self.vis.blocks[l]
        at, nh, N, Mg = blk.attn, blk.attn.num_heads, x.shape[0], g.shape[0]
        # 패치의 q · k · v (LoRA 없음)
        q, k, v = at.qkv(blk.norm1(x)).reshape(N, 3, nh, -1).permute(1, 0, 2, 3).unbind(0)
        q, k = self._mod.apply_rotary_pos_emb_vision(q, k, cp, sp)
        # 토큰의 q · k · v (LoRA) — GeoTokensInline._step 과 같은 식
        h = blk.norm1(g)
        qkv = (F.linear(h, at.qkv.weight, at.qkv.bias) + self.lora(l, 0, h)).reshape(Mg, 3, nh, -1)
        qk = T3.rope_qk(qkv[:, :2], cg, sg)
        K, V = torch.cat((k, qk[:, 1])), torch.cat((v, qkv[:, 2]))
        att = lambda q_, k_, v_: F.scaled_dot_product_attention(q_.transpose(0, 1)[None], k_.transpose(0, 1)[None], v_.transpose(0, 1)[None])[0].transpose(0, 1).reshape(q_.shape[0], -1)
        x = x + at.proj(att(q, k, v) if self.masked else att(q, K, V))    # 마스크가 하는 일은 이 한 줄이다: 패치의 열쇠 · 값에 토큰을 넣느냐
        x = x + blk.mlp(blk.norm2(x))
        o = att(qk[:, 0], K, V)
        g = g + at.proj(o) + self.lora(l, 1, o)
        h2 = blk.norm2(g)
        m = blk.mlp.act_fn(blk.mlp.linear_fc1(h2) + self.lora(l, 2, h2))
        return x, g + blk.mlp.linear_fc2(m) + self.lora(l, 3, m)


CLS = dict(enc=EncLoRA, open=OpenTokens)


def patch_stage2(W, arm):
    """cb3_stage2 (W) 의 세 곳만 바꿔 낀다: 토큰을 붙이는 곳 (attach) · 본 통과 (_main_pass) · 토큰 격자 (enc 만 = 32 화소 칸 그대로). 그 밖의 코드 (손실 · 헤드 · 학습 · 저장) 는 그대로다."""
    assert arm in ARMS
    if arm == "tok":
        return
    S2, D = W.S2, W.D
    DEV = lambda: S2.DEV

    def attach(self):
        vis = self.vlm.model.visual
        self.geo = CLS[arm](vis).to(DEV())
        d = vis.config.hidden_size
        self.sky = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1)).to(DEV())    # 하늘 탐침 (만드는 순서도 cb3_stage2.attach 와 같게 → 헤드 초기값이 같다)
        if self.read_ckpt and os.path.exists(str(self.read_ckpt)):
            st = torch.load(self.read_ckpt, map_location="cpu", weights_only=False)["state"]
            self.geo.load_state(st["geo"])
            self.sky.load_state_dict(st["sky"])
        for q in list(self.geo.parameters()) + list(self.sky.parameters()):
            q.requires_grad_(False)
        self.det = W.Detail.__new__(W.Detail)                          # maps() (모양 바꾸기 · 채널 LN) 는 그대로 쓰고, 값만 켠 통과의 것 (기울기 있음) 을 넣는다
        self.det.h = [None] * len(DTAPS)

    def main_pass(self, inp):
        with torch.no_grad():
            p0, _, _, (ph, pw) = self.features(inp, None, need_p0=True)    # LoRA · 토큰을 끈 원래 통과 → 원래 예측 (목표로만 쓴다)
        feats = self.geo.run_vlm(self.vlm, {k: v.to(DEV()) for k, v in inp.items()})
        self.det.h = list(self.geo.detail())
        return p0, feats, ph, pw

    S2.Net.attach, W._main_pass = attach, main_pass
    if arm == "enc":
        D.geo_grid = lambda h, w: (int(h), int(w))
