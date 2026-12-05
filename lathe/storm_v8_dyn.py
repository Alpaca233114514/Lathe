"""StormNet-v8-Dyn: Dynamic-Policy In-Context RL² Architecture (Residual-Gated GRU + Aux Opponent Modeling + Deployable Obs Value Head)
plus exact 8-bit per-channel 19-bit Unicode C++17 exporter with persistent in-game GRU state h[48] (< 262,144 chars, < 1.5ms CPU)."""
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from storm_model import (
    CAND_H, D_DASH, D_MELEE, D_MOVE, D_THROW, GLOBAL_DIM, MAP_CH, MAP_CNN_C,
    MAP_H, MAP_W, N_ACT, N_DASH, N_MELEE, N_MOVE, N_THROW, PRIV_DIM, TRUNK_H,
    StormNet, ortho_init, pack_bytes_19bit,
)

DYN_IN = 24
DYN_H = 32
OBS_V_H = 16
AUX_OPP_DIM = 12


class StormNetWithObsVal(StormNet):
    """StormNet + lightweight deployable Observation Value Head (detached from trunk during training)."""
    def __init__(self, obs_v_h: int = 32):
        super().__init__()
        self.obs_v_h = obs_v_h
        self.obs_v1 = nn.Linear(TRUNK_H, obs_v_h)
        self.obs_v2 = nn.Linear(obs_v_h, 1)
        ortho_init(self.obs_v1)
        ortho_init(self.obs_v2, gain=1.0)

    def forward_obs_value(self, z):
        return self.obs_v2(F.silu(self.obs_v1(z.detach()))).squeeze(-1)

    def evaluate_actions_obsval(self, global_f, map_ctx, mv_f, th_f, ml_f, da_f, act_mask, move_allowed, priv, a_act, a_mv, a_aim):
        l_act, l_mv, l_th, l_ml, l_da, z = self.forward_actor(global_f, map_ctx, mv_f, th_f, ml_f, da_f, act_mask)
        idx_b = torch.arange(l_act.shape[0], device=l_act.device)
        d_act = torch.distributions.Categorical(logits=l_act)
        l_mv_sel = l_mv[idx_b, a_act]
        d_mv = torch.distributions.Categorical(logits=l_mv_sel)
        d_th = torch.distributions.Categorical(logits=l_th)
        d_ml = torch.distributions.Categorical(logits=l_ml)
        d_da = torch.distributions.Categorical(logits=l_da)
        mv_ok = move_allowed[idx_b, a_act].float()
        is_th = (a_act == 1).float()
        is_ml = (a_act == 2).float()
        is_da = (a_act == 3).float()
        logp = (
            d_act.log_prob(a_act)
            + mv_ok * d_mv.log_prob(a_mv)
            + is_th * d_th.log_prob(a_aim.clamp(0, N_THROW - 1))
            + is_ml * d_ml.log_prob(a_aim.clamp(0, N_MELEE - 1))
            + is_da * d_da.log_prob(a_aim.clamp(0, N_DASH - 1))
        )
        ent = (
            d_act.entropy()
            + mv_ok * d_mv.entropy()
            + is_th * d_th.entropy()
            + is_ml * d_ml.entropy()
            + is_da * d_da.entropy()
        )
        val = self.forward_critic(z, priv)
        obs_v = self.forward_obs_value(z)
        return logp, ent, val, obs_v


class StormNetV8Dyn(StormNet):
    """Exp-3 Dynamic Policy Network:
    - 100% warm-startable from pretrained StormNet weights.
    - Zero-initialized residual-gated GRU(32 -> 48) updates persistent belief state h_t across ticks.
    - Auxiliary opponent-modeling head predicts privileged opponent state (first 12 dims of priv) from h_t.
    - Lightweight Observation Value Head exported to C++ for Exp-1 KxK Nash Matrix leaf evaluation.
    """
    def __init__(self):
        super().__init__()
        self.dyn_in = nn.Linear(TRUNK_H, DYN_IN)
        self.dyn_gru = nn.GRU(DYN_IN, DYN_H, batch_first=False)
        self.dyn_out = nn.Linear(DYN_H, TRUNK_H)
        # 零初始化门控保证 Step 0 等价于预训练 600+ Elo 基座 / Zero-init gate guarantees Step 0 == pretrained base
        self.dyn_gate = nn.Parameter(torch.zeros(TRUNK_H))

        ortho_init(self.dyn_in, gain=1.0)
        for name, p in self.dyn_gru.named_parameters():
            if "weight" in name:
                nn.init.orthogonal_(p, gain=1.0)
            elif "bias" in name:
                nn.init.zeros_(p)
        ortho_init(self.dyn_out, gain=0.2)

        # Training-only auxiliary opponent behavior prediction head
        self.aux_opp1 = nn.Linear(DYN_H, 64)
        self.aux_opp2 = nn.Linear(64, AUX_OPP_DIM)
        ortho_init(self.aux_opp1)
        ortho_init(self.aux_opp2, gain=0.5)

        # Deployable Observation Value Head (exported in C++ for Exp-1 Matrix Search)
        self.obs_v1 = nn.Linear(TRUNK_H, OBS_V_H)
        self.obs_v2 = nn.Linear(OBS_V_H, 1)
        ortho_init(self.obs_v1)
        ortho_init(self.obs_v2, gain=1.0)

    def encode_trunk(self, global_f, map_ctx, mv_f, th_f, ml_f, da_f):
        e_mv, p_mv = self.cand_mv.encode(mv_f)
        e_th, p_th = self.cand_th.encode(th_f)
        e_ml, p_ml = self.cand_ml.encode(ml_f)
        e_da, p_da = self.cand_da.encode(da_f)
        x = torch.cat([global_f, map_ctx, p_mv, p_th, p_ml, p_da], dim=-1)
        z = F.silu(self.in_ln(self.in_fc(x)))
        z = self.res1(z)
        z = self.res2(z)
        return z, e_mv, e_th, e_ml, e_da

    def heads_from_z(self, z_dyn, e_mv, e_th, e_ml, e_da, act_mask=None):
        mods = self.head_mod(z_dyn)
        u_mv = mods[:, 0:32]
        u_th = mods[:, 32:64]
        u_ml = mods[:, 64:96]
        u_da = mods[:, 96:128]

        l_act = self.head_act(z_dyn).float()
        if act_mask is not None:
            l_act = l_act.masked_fill(act_mask <= 0, -1e9)

        mv_base = self.head_mv_base(z_dyn).float().view(-1, N_ACT, N_MOVE)
        mv_cand = self.cand_mv.score_with_mod(e_mv, u_mv).float().transpose(1, 2)
        l_mv = mv_base + mv_cand

        aim_base = self.head_aim_base(z_dyn).float()
        l_th = aim_base[:, 0:64] + self.cand_th.score_with_mod(e_th, u_th).float().squeeze(-1)
        l_ml = aim_base[:, 64:96] + self.cand_ml.score_with_mod(e_ml, u_ml).float().squeeze(-1)
        l_da = aim_base[:, 96:128] + self.cand_da.score_with_mod(e_da, u_da).float().squeeze(-1)
        return l_act, l_mv, l_th, l_ml, l_da

    def step_gru(self, z, h_prev):
        """Single-tick recurrent update: z [B, 240], h_prev [B, 48] -> z_dyn [B, 240], h_next [B, 48]."""
        u = F.silu(self.dyn_in(z)).unsqueeze(0)  # [1, B, 32]
        out, h_n = self.dyn_gru(u, h_prev.unsqueeze(0).to(u.dtype))
        h_next = h_n.squeeze(0)
        delta = self.dyn_out(h_next)
        z_dyn = z + torch.tanh(self.dyn_gate) * delta
        return z_dyn, h_next

    def sample_and_value_dyn(self, global_f, map_ctx, mv_f, th_f, ml_f, da_f, act_mask, move_allowed, h_prev, priv=None, deterministic=False):
        z, e_mv, e_th, e_ml, e_da = self.encode_trunk(global_f, map_ctx, mv_f, th_f, ml_f, da_f)
        z_dyn, h_next = self.step_gru(z, h_prev)
        l_act, l_mv, l_th, l_ml, l_da = self.heads_from_z(z_dyn, e_mv, e_th, e_ml, e_da, act_mask)

        idx_b = torch.arange(l_act.shape[0], device=l_act.device)
        if deterministic:
            a_act = l_act.argmax(dim=-1)
            a_mv = l_mv[idx_b, a_act].argmax(dim=-1)
            a_th = l_th.argmax(dim=-1)
            a_ml = l_ml.argmax(dim=-1)
            a_da = l_da.argmax(dim=-1)
            logp = torch.zeros_like(a_act, dtype=torch.float32)
        else:
            d_act = torch.distributions.Categorical(logits=l_act)
            a_act = d_act.sample()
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
        return a_act, a_mv, a_aim, logp, val, h_next

    def evaluate_sequence(self, gf_s, mctx_s, mv_s, th_s, ml_s, da_s, am_s, ma_s, pr_s, ac_s, amv_s, aim_s, h0, done_prev_s):
        """Truncated BPTT over [L, B, ...] chunks with exact mid-chunk episode hidden-state resets."""
        L, B = gf_s.shape[0], gf_s.shape[1]
        N = L * B
        z_f, e_mv, e_th, e_ml, e_da = self.encode_trunk(
            gf_s.reshape(N, GLOBAL_DIM), mctx_s.reshape(N, -1),
            mv_s.reshape(N, N_MOVE, D_MOVE), th_s.reshape(N, N_THROW, D_THROW),
            ml_s.reshape(N, N_MELEE, D_MELEE), da_s.reshape(N, N_DASH, D_DASH),
        )
        z_seq = z_f.view(L, B, TRUNK_H)
        u_seq = F.silu(self.dyn_in(z_seq))  # [L, B, 32]

        # Step-by-step GRU with exact done_prev reset (L=16 -> ~0.3ms on RTX 4080S)
        h = h0.to(u_seq.dtype)
        h_outs = []
        for t in range(L):
            if t > 0:
                mask = (1.0 - done_prev_s[t]).unsqueeze(-1).to(h.dtype)
                h = h * mask
            _, h_n = self.dyn_gru(u_seq[t:t+1], h.unsqueeze(0))
            h = h_n.squeeze(0)
            h_outs.append(h)
        h_seq = torch.stack(h_outs, dim=0)  # [L, B, 48]
        z_dyn_seq = z_seq + torch.tanh(self.dyn_gate) * self.dyn_out(h_seq)
        z_dyn = z_dyn_seq.reshape(N, TRUNK_H)
        h_flat = h_seq.reshape(N, DYN_H)

        l_act, l_mv, l_th, l_ml, l_da = self.heads_from_z(z_dyn, e_mv, e_th, e_ml, e_da, am_s.reshape(N, N_ACT))
        ac = ac_s.reshape(N); amv = amv_s.reshape(N); aim = aim_s.reshape(N); ma = ma_s.reshape(N, N_ACT)
        idx_b = torch.arange(N, device=ac.device)
        d_act = torch.distributions.Categorical(logits=l_act)
        d_mv = torch.distributions.Categorical(logits=l_mv[idx_b, ac])
        d_th = torch.distributions.Categorical(logits=l_th)
        d_ml = torch.distributions.Categorical(logits=l_ml)
        d_da = torch.distributions.Categorical(logits=l_da)

        mv_ok = ma[idx_b, ac].float()
        is_th = (ac == 1).float(); is_ml = (ac == 2).float(); is_da = (ac == 3).float()
        logp = (
            d_act.log_prob(ac)
            + mv_ok * d_mv.log_prob(amv)
            + is_th * d_th.log_prob(aim.clamp(0, N_THROW - 1))
            + is_ml * d_ml.log_prob(aim.clamp(0, N_MELEE - 1))
            + is_da * d_da.log_prob(aim.clamp(0, N_DASH - 1))
        )
        ent = (
            d_act.entropy()
            + mv_ok * d_mv.entropy()
            + is_th * d_th.entropy()
            + is_ml * d_ml.entropy()
            + is_da * d_da.entropy()
        )
        val = self.forward_critic(z_dyn, pr_s.reshape(N, PRIV_DIM))
        obs_val = self.obs_v2(F.silu(self.obs_v1(z_dyn.detach()))).squeeze(-1)
        opp_pred = self.aux_opp2(F.silu(self.aux_opp1(h_flat)))
        return logp, ent, val, obs_val, opp_pred


def serialize_v8_dyn_weights(model: StormNetV8Dyn) -> bytes:
    """Serialize StormNetV8Dyn actor + GRU + obs_val weights in 8-bit per-row quantized format."""
    buf = bytearray()

    def write_f32(arr: np.ndarray):
        buf.extend(np.asarray(arr, dtype="<f4").tobytes())

    def write_q8_matrix(w: torch.Tensor, b: torch.Tensor):
        wn = w.detach().cpu().float().numpy()
        bn = b.detach().cpu().float().numpy()
        if wn.ndim > 2:
            wn = wn.reshape(wn.shape[0], -1)
        scale = np.maximum(np.abs(wn).max(axis=1), 1e-8) / 127.0
        q = np.clip(np.round(wn / scale[:, None]), -127, 127).astype(np.int8)
        write_f32(scale)
        write_f32(bn)
        buf.extend(q.tobytes())

    def write_ln(ln: nn.LayerNorm):
        write_f32(ln.weight.detach().cpu().float().numpy())
        write_f32(ln.bias.detach().cpu().float().numpy())

    # Base StormNet weights (identical order)
    for conv in (model.map_cnn.c1, model.map_cnn.c2, model.map_cnn.c3):
        write_q8_matrix(conv.weight, conv.bias)
    for ce in (model.cand_mv, model.cand_th, model.cand_ml, model.cand_da):
        write_q8_matrix(ce.fc1.weight, ce.fc1.bias)
        write_q8_matrix(ce.fc2.weight, ce.fc2.bias)
        write_q8_matrix(ce.score.weight, ce.score.bias)
    write_q8_matrix(model.in_fc.weight, model.in_fc.bias)
    write_ln(model.in_ln)
    for rb in (model.res1, model.res2):
        write_q8_matrix(rb.fc1.weight, rb.fc1.bias); write_ln(rb.ln1)
        write_q8_matrix(rb.fc2.weight, rb.fc2.bias); write_ln(rb.ln2)
    write_q8_matrix(model.head_act.weight, model.head_act.bias)
    write_q8_matrix(model.head_mv_base.weight, model.head_mv_base.bias)
    write_q8_matrix(model.head_aim_base.weight, model.head_aim_base.bias)
    write_q8_matrix(model.head_mod.weight, model.head_mod.bias)

    # Dynamic GRU module + Obs Value Head
    write_q8_matrix(model.dyn_in.weight, model.dyn_in.bias)
    write_q8_matrix(model.dyn_gru.weight_ih_l0, model.dyn_gru.bias_ih_l0)
    write_q8_matrix(model.dyn_gru.weight_hh_l0, model.dyn_gru.bias_hh_l0)
    # Fuse tanh(dyn_gate) directly into dyn_out weight & bias at export time (zero runtime cost!)
    g = torch.tanh(model.dyn_gate.detach().cpu().float())
    write_q8_matrix(model.dyn_out.weight.detach().cpu().float() * g[:, None],
                    model.dyn_out.bias.detach().cpu().float() * g)
    write_q8_matrix(model.obs_v1.weight, model.obs_v1.bias)
    write_q8_matrix(model.obs_v2.weight, model.obs_v2.bias)
    return bytes(buf)


def serialize_obsval_weights(model: StormNetWithObsVal) -> bytes:
    """Serialize StormNet + deployable Observation Value Head."""
    from storm_model import serialize_storm_weights
    buf = bytearray(serialize_storm_weights(model))
    for w, b in ((model.obs_v1.weight, model.obs_v1.bias), (model.obs_v2.weight, model.obs_v2.bias)):
        wn = w.detach().cpu().float().numpy()
        bn = b.detach().cpu().float().numpy()
        scale = np.maximum(np.abs(wn).max(axis=1), 1e-8) / 127.0
        q = np.clip(np.round(wn / scale[:, None]), -127, 127).astype(np.int8)
        buf.extend(scale.astype("<f4").tobytes())
        buf.extend(bn.astype("<f4").tobytes())
        buf.extend(q.tobytes())
    return bytes(buf)
