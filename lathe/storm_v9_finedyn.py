"""StormNetV9FineDyn: Dual-Timescale Fine-Grained Dynamic Policy Architecture (Fast GRU + Slow Style GRU + Per-Head FiLM).
Fits cleanly within the 262,144-char / 1MB C++17 budget while upgrading dynamic capacity ~10x over StormNetV8Dyn:
  - Fast Tactical GRU h_fast[32]: short-horizon combo, feint, cancel, dash-slash rhythm (0.2-1.5s)
  - Slow Opponent-Style GRU h_slow[48]: consumes [h_fast[32], opp_prof[16]] continuously across 0..800 ticks
    to track opponent archetype (iron parry / Amakira recall-kill / speed sniper / pit-kicker / low-dash turtle)
    and mid-match rhythm shifts.
  - Per-Head Fine-Grained FiLM + Action Bias (zero-init for lossless V8 warm-start):
      * Direct action logit bias: style_act(h_slow -> 5) * tanh(style_act_gate[5])
      * Low-rank FiLM gamma & beta on ALL 4 candidate direction heads (mv, th, ml, da; 128-dim)
  - Training-only auxiliary style classifier aux_style_cls(h_slow -> 16) forces rapid in-game opponent identification."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from storm_model import (
    D_DASH, D_MELEE, D_MOVE, D_THROW, GLOBAL_DIM,
    N_ACT, N_DASH, N_MELEE, N_MOVE, N_THROW, PRIV_DIM, TRUNK_H,
    ortho_init,
)
from storm_v8_dyn import DYN_H, StormNetV8Dyn, serialize_v8_dyn_weights

OPP_PROF_DIM = 16
STYLE_IN = DYN_H + OPP_PROF_DIM  # 48
STYLE_H = 56
FILM_RANK = 24
NUM_STYLE_CLASSES = 16


class StormNetV9FineDyn(StormNetV8Dyn):
    def __init__(self):
        super().__init__()
        # 慢时尺度对手画像 GRU：持续整合快 GRU 与 16 维整局行为统计，捕捉流派与节奏切换
        # Slow opponent-style GRU: integrates fast GRU + 16-dim online behavioral profiler across the full match
        self.style_in = nn.Linear(STYLE_IN, STYLE_H)
        self.style_gru = nn.GRU(STYLE_H, STYLE_H, batch_first=False)
        self.style_ln = nn.LayerNorm(STYLE_H)

        # 全主干低秩动态残差 + 逐头细粒度 FiLM + 神经刀状态自适应温度（全部零门控初始化，无损热启）
        # Full-trunk low-rank style residual + per-head FiLM + state-conditioned neuro-knife temperature (zero-gated)
        self.style_act = nn.Linear(STYLE_H, N_ACT)
        self.style_film_mid = nn.Linear(STYLE_H, FILM_RANK)
        self.style_z_out = nn.Linear(FILM_RANK, TRUNK_H)
        self.style_film_g = nn.Linear(FILM_RANK, 128)
        self.style_film_b = nn.Linear(FILM_RANK, 128)
        self.style_temp = nn.Linear(STYLE_H, 2)

        self.style_z_gate = nn.Parameter(torch.zeros(8))  # 8 groups x 30 dims = 240
        self.style_act_gate = nn.Parameter(torch.zeros(N_ACT))
        self.style_fg_gate = nn.Parameter(torch.zeros(4))
        self.style_fb_gate = nn.Parameter(torch.zeros(4))
        self.style_temp_gate = nn.Parameter(torch.zeros(2))

        ortho_init(self.style_in, gain=1.0)
        for name, p in self.style_gru.named_parameters():
            if "weight" in name:
                nn.init.orthogonal_(p, gain=1.0)
            elif "bias" in name:
                nn.init.zeros_(p)
        ortho_init(self.style_act, gain=0.18)
        ortho_init(self.style_film_mid, gain=1.0)
        ortho_init(self.style_z_out, gain=0.15)
        ortho_init(self.style_film_g, gain=0.18)
        ortho_init(self.style_film_b, gain=0.18)
        ortho_init(self.style_temp, gain=0.15)

        # 纯训练期流派分类辅助头（不导出至 C++）
        self.aux_style_cls = nn.Linear(STYLE_H, NUM_STYLE_CLASSES)
        ortho_init(self.aux_style_cls, gain=0.5)

    def load_from_v8(self, v8_sd: dict[str, torch.Tensor]):
        missing, unexpected = self.load_state_dict(v8_sd, strict=False)
        bad = [k for k in missing if not (k.startswith("style_") or k.startswith("aux_style_"))]
        assert not bad, f"Unexpected missing keys: {bad}"
        assert not unexpected, f"Unexpected extra keys: {unexpected}"
        return missing

    def step_slow_style(self, h_fast: torch.Tensor, opp_prof: torch.Tensor, s_prev: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([h_fast.to(self.style_in.weight.dtype), opp_prof.to(self.style_in.weight.dtype)], dim=-1)
        u = F.silu(self.style_in(x)).unsqueeze(0)
        _, s_n = self.style_gru(u, s_prev.to(u.dtype).unsqueeze(0))
        s_next = s_n.squeeze(0)
        s_norm = self.style_ln(s_next)
        return s_norm, s_next

    def heads_from_z_fine(self, z_dyn, s_norm, e_mv, e_th, e_ml, e_da, act_mask=None):
        fm = F.silu(self.style_film_mid(s_norm))
        # 全主干细粒度残差：同步调节移动基底、瞄准基底、主动作与候选调制
        gz = torch.tanh(self.style_z_gate).repeat_interleave(TRUNK_H // 8).unsqueeze(0).to(z_dyn.dtype)
        z_fine = z_dyn + gz * self.style_z_out(fm).to(z_dyn.dtype)

        mods = self.head_mod(z_fine)
        fg = torch.tanh(self.style_film_g(fm))
        fb = self.style_film_b(fm)

        gg = torch.tanh(self.style_fg_gate).repeat_interleave(32).unsqueeze(0).to(mods.dtype)
        gb = torch.tanh(self.style_fb_gate).repeat_interleave(32).unsqueeze(0).to(mods.dtype)
        mods = mods * (1.0 + gg * fg.to(mods.dtype)) + gb * fb.to(mods.dtype)

        # 状态与对手自适应神经刀温度：面对静态模型中距游走自动拓宽变招，临危/击杀窗口自动锐化
        dt = (torch.tanh(self.style_temp_gate).float() * self.style_temp(s_norm).float()).clamp(-0.55, 0.55)
        tau_act = torch.exp(dt[:, 0:1])
        tau_dir = torch.exp(dt[:, 1:2])

        u_mv, u_th, u_ml, u_da = mods[:, 0:32], mods[:, 32:64], mods[:, 64:96], mods[:, 96:128]
        l_act = (self.head_act(z_fine).float() + (torch.tanh(self.style_act_gate).float() * self.style_act(s_norm).float())) * tau_act
        if act_mask is not None:
            l_act = l_act.masked_fill(act_mask <= 0, -1e9)

        mv_base = self.head_mv_base(z_fine).float().view(-1, N_ACT, N_MOVE)
        l_mv = (mv_base + self.cand_mv.score_with_mod(e_mv, u_mv).float().transpose(1, 2)) * tau_dir.unsqueeze(-1)

        aim_base = self.head_aim_base(z_fine).float()
        l_th = (aim_base[:, 0:64] + self.cand_th.score_with_mod(e_th, u_th).float().squeeze(-1)) * tau_dir
        l_ml = (aim_base[:, 64:96] + self.cand_ml.score_with_mod(e_ml, u_ml).float().squeeze(-1)) * tau_dir
        l_da = (aim_base[:, 96:128] + self.cand_da.score_with_mod(e_da, u_da).float().squeeze(-1)) * tau_dir
        return l_act, l_mv, l_th, l_ml, l_da

    def sample_and_value_v9(self, global_f, map_ctx, mv_f, th_f, ml_f, da_f, opp_prof, act_mask, move_allowed, h_prev, s_prev, priv=None, deterministic=False):
        z, e_mv, e_th, e_ml, e_da = self.encode_trunk(global_f, map_ctx, mv_f, th_f, ml_f, da_f)
        z_dyn, h_next = self.step_gru(z, h_prev)
        s_norm, s_next = self.step_slow_style(h_next, opp_prof, s_prev)
        l_act, l_mv, l_th, l_ml, l_da = self.heads_from_z_fine(z_dyn, s_norm, e_mv, e_th, e_ml, e_da, act_mask)

        idx_b = torch.arange(l_act.shape[0], device=l_act.device)
        if deterministic:
            a_act = l_act.argmax(dim=-1)
            a_mv = l_mv[idx_b, a_act].argmax(dim=-1)
            a_th = l_th.argmax(dim=-1); a_ml = l_ml.argmax(dim=-1); a_da = l_da.argmax(dim=-1)
            logp = torch.zeros_like(a_act, dtype=torch.float32)
        else:
            d_act = torch.distributions.Categorical(logits=l_act); a_act = d_act.sample()
            d_mv = torch.distributions.Categorical(logits=l_mv[idx_b, a_act])
            d_th = torch.distributions.Categorical(logits=l_th)
            d_ml = torch.distributions.Categorical(logits=l_ml)
            d_da = torch.distributions.Categorical(logits=l_da)
            a_mv = d_mv.sample(); a_th = d_th.sample(); a_ml = d_ml.sample(); a_da = d_da.sample()
            mv_ok = move_allowed[idx_b, a_act].float()
            logp = (
                d_act.log_prob(a_act)
                + mv_ok * d_mv.log_prob(a_mv)
                + (a_act == 1).float() * d_th.log_prob(a_th)
                + (a_act == 2).float() * d_ml.log_prob(a_ml)
                + (a_act == 3).float() * d_da.log_prob(a_da)
            )
        a_aim = torch.where(a_act == 1, a_th, torch.where(a_act == 2, a_ml, torch.where(a_act == 3, a_da, torch.zeros_like(a_act))))
        val = self.forward_critic(z_dyn, priv) if priv is not None else torch.zeros_like(logp)
        return a_act, a_mv, a_aim, logp, val, h_next, s_next

    def evaluate_sequence_v9(self, gf_s, mctx_s, mv_s, th_s, ml_s, da_s, prof_s, am_s, ma_s, pr_s, ac_s, amv_s, aim_s, h0, s0, done_prev_s):
        L, B = gf_s.shape[0], gf_s.shape[1]
        N = L * B
        z_f, e_mv, e_th, e_ml, e_da = self.encode_trunk(
            gf_s.reshape(N, GLOBAL_DIM), mctx_s.reshape(N, -1),
            mv_s.reshape(N, N_MOVE, D_MOVE), th_s.reshape(N, N_THROW, D_THROW),
            ml_s.reshape(N, N_MELEE, D_MELEE), da_s.reshape(N, N_DASH, D_DASH),
        )
        z_seq = z_f.view(L, B, TRUNK_H)
        u_seq = F.silu(self.dyn_in(z_seq))
        h = h0.to(u_seq.dtype)
        s = s0.to(u_seq.dtype)
        h_outs, s_outs = [], []
        for t in range(L):
            if t > 0:
                mk = (1.0 - done_prev_s[t]).unsqueeze(-1).to(h.dtype)
                h = h * mk
                s = s * mk
            _, h_n = self.dyn_gru(u_seq[t:t+1], h.unsqueeze(0))
            h = h_n.squeeze(0)
            sx = torch.cat([h, prof_s[t].to(h.dtype)], dim=-1)
            su = F.silu(self.style_in(sx)).unsqueeze(0)
            _, s_n = self.style_gru(su, s.unsqueeze(0))
            s = s_n.squeeze(0)
            h_outs.append(h); s_outs.append(s)
        h_seq = torch.stack(h_outs, dim=0)
        s_seq = torch.stack(s_outs, dim=0)
        z_dyn = (z_seq + torch.tanh(self.dyn_gate) * self.dyn_out(h_seq)).reshape(N, TRUNK_H)
        h_flat = h_seq.reshape(N, DYN_H)
        s_norm = self.style_ln(s_seq.reshape(N, STYLE_H))

        l_act, l_mv, l_th, l_ml, l_da = self.heads_from_z_fine(z_dyn, s_norm, e_mv, e_th, e_ml, e_da, am_s.reshape(N, N_ACT))
        ac = ac_s.reshape(N); amv = amv_s.reshape(N); aim = aim_s.reshape(N); ma = ma_s.reshape(N, N_ACT)
        idx_b = torch.arange(N, device=ac.device)
        d_act = torch.distributions.Categorical(logits=l_act)
        d_mv = torch.distributions.Categorical(logits=l_mv[idx_b, ac])
        d_th = torch.distributions.Categorical(logits=l_th)
        d_ml = torch.distributions.Categorical(logits=l_ml)
        d_da = torch.distributions.Categorical(logits=l_da)
        mv_ok = ma[idx_b, ac].float()
        logp = (
            d_act.log_prob(ac)
            + mv_ok * d_mv.log_prob(amv)
            + (ac == 1).float() * d_th.log_prob(aim.clamp(0, N_THROW - 1))
            + (ac == 2).float() * d_ml.log_prob(aim.clamp(0, N_MELEE - 1))
            + (ac == 3).float() * d_da.log_prob(aim.clamp(0, N_DASH - 1))
        )
        ent = (
            d_act.entropy()
            + mv_ok * d_mv.entropy()
            + (ac == 1).float() * d_th.entropy()
            + (ac == 2).float() * d_ml.entropy()
            + (ac == 3).float() * d_da.entropy()
        )
        val = self.forward_critic(z_dyn, pr_s.reshape(N, PRIV_DIM))
        obs_val = self.obs_v2(F.silu(self.obs_v1(z_dyn.detach()))).squeeze(-1)
        opp_pred = self.aux_opp2(F.silu(self.aux_opp1(h_flat)))
        style_logits = self.aux_style_cls(s_norm.float())
        return logp, ent, val, obs_val, opp_pred, style_logits, (l_act, l_mv, l_th, l_ml, l_da)


def serialize_v9_finedyn_weights(model: StormNetV9FineDyn) -> bytes:
    """Serialize V8 actor+GRU payload (WITHOUT dead obs_v1/obs_v2!) + quantized V9 Dual-GRU, Trunk Residual, FiLM & Temp."""
    buf = bytearray()

    def pack_f32(t: torch.Tensor):
        buf.extend(t.detach().cpu().float().numpy().astype("<f4").tobytes())

    def pack_q8_mat(w_t: torch.Tensor, b_t: torch.Tensor):
        w = w_t.detach().cpu().float().numpy()
        b = b_t.detach().cpu().float().numpy()
        if w.ndim > 2:
            w = w.reshape(w.shape[0], -1)
        sc = np.maximum(np.max(np.abs(w), axis=1), 1e-8) / 127.0
        q = np.clip(np.round(w / sc[:, None]), -127, 127).astype(np.int8)
        buf.extend(sc.astype("<f4").tobytes())
        buf.extend(b.astype("<f4").tobytes())
        buf.extend(q.tobytes())

    def pack_ln(ln: nn.LayerNorm):
        pack_f32(ln.weight); pack_f32(ln.bias)

    # Base StormNet trunk & heads
    for conv in (model.map_cnn.c1, model.map_cnn.c2, model.map_cnn.c3):
        pack_q8_mat(conv.weight, conv.bias)
    for ce in (model.cand_mv, model.cand_th, model.cand_ml, model.cand_da):
        pack_q8_mat(ce.fc1.weight, ce.fc1.bias)
        pack_q8_mat(ce.fc2.weight, ce.fc2.bias)
        pack_q8_mat(ce.score.weight, ce.score.bias)
    pack_q8_mat(model.in_fc.weight, model.in_fc.bias); pack_ln(model.in_ln)
    for rb in (model.res1, model.res2):
        pack_q8_mat(rb.fc1.weight, rb.fc1.bias); pack_ln(rb.ln1)
        pack_q8_mat(rb.fc2.weight, rb.fc2.bias); pack_ln(rb.ln2)
    pack_q8_mat(model.head_act.weight, model.head_act.bias)
    pack_q8_mat(model.head_mv_base.weight, model.head_mv_base.bias)
    pack_q8_mat(model.head_aim_base.weight, model.head_aim_base.bias)
    pack_q8_mat(model.head_mod.weight, model.head_mod.bias)

    # Fast GRU (fuse tanh(dyn_gate) into dyn_out; omit dead obs_v1/obs_v2 to save 31.8 KB / 12.7K chars)
    pack_q8_mat(model.dyn_in.weight, model.dyn_in.bias)
    pack_q8_mat(model.dyn_gru.weight_ih_l0, model.dyn_gru.bias_ih_l0)
    pack_q8_mat(model.dyn_gru.weight_hh_l0, model.dyn_gru.bias_hh_l0)
    g = torch.tanh(model.dyn_gate.detach().cpu().float())
    pack_q8_mat(model.dyn_out.weight.detach().cpu().float() * g[:, None],
                model.dyn_out.bias.detach().cpu().float() * g)

    # Slow Opponent-Style GRU + Full-Trunk Residual + Per-Head FiLM + Neuro-Knife Adaptive Temp
    pack_q8_mat(model.style_in.weight, model.style_in.bias)
    pack_q8_mat(model.style_gru.weight_ih_l0, model.style_gru.bias_ih_l0)
    pack_q8_mat(model.style_gru.weight_hh_l0, model.style_gru.bias_hh_l0)
    pack_ln(model.style_ln)
    ga = torch.tanh(model.style_act_gate.detach().cpu().float())
    pack_q8_mat(model.style_act.weight.detach().cpu().float() * ga[:, None],
                model.style_act.bias.detach().cpu().float() * ga)
    pack_q8_mat(model.style_film_mid.weight, model.style_film_mid.bias)
    gz = torch.tanh(model.style_z_gate.detach().cpu().float()).repeat_interleave(TRUNK_H // 8)
    pack_q8_mat(model.style_z_out.weight.detach().cpu().float() * gz[:, None],
                model.style_z_out.bias.detach().cpu().float() * gz)
    pack_q8_mat(model.style_film_g.weight, model.style_film_g.bias)
    pack_q8_mat(model.style_film_b.weight, model.style_film_b.bias)
    gt = torch.tanh(model.style_temp_gate.detach().cpu().float())
    pack_q8_mat(model.style_temp.weight.detach().cpu().float() * gt[:, None],
                model.style_temp.bias.detach().cpu().float() * gt)
    pack_f32(model.style_fg_gate)
    pack_f32(model.style_fb_gate)
    return bytes(buf)


if __name__ == "__main__":
    m = StormNetV9FineDyn()
    v8 = StormNetV8Dyn()
    m.load_from_v8(v8.state_dict())
    raw8 = serialize_v8_dyn_weights(v8)
    raw9 = serialize_v9_finedyn_weights(m)
    print(f"V8={len(raw8):,}B | V9_DualGRU={len(raw9):,}B (+{len(raw9)-len(raw8):,}B ≈ +{(len(raw9)-len(raw8))*8//20:,} chars)")
