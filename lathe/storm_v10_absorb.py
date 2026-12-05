"""StormNetV10Absorb: V10 Dynamic Policy Absorption & Continuous Opponent-Fingerprint Architecture.
Inherits from StormNetV9FineDyn with zero C++ export character overhead:
  1. Training-only continuous 8-dim opponent behavior fingerprint head aux_opp_fp(s_enh -> 8),
     supervised via Smooth-L1 loss to force slow GRU s_norm to generalize to OOD online opponents.
  2. Zero-initialized residual self-gated style context enhancement (RepVGG-style affine fold),
     guaranteeing lossless warm-start from any V9.6 checkpoint (max_abs_diff == 0.0) and exact
     zero-overhead folding into export_v9_finedyn.py (<= 262,144 chars / 1MB).
  3. evaluate_sequence_v10(...) & imitation_loss(...) for Offline-to-Online policy absorption
     and Shadow v3 sequential cloning.
"""
from __future__ import annotations

import math
from typing import Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

from storm_model import (
    D_DASH, D_MELEE, D_MOVE, D_THROW, GLOBAL_DIM,
    N_ACT, N_DASH, N_MELEE, N_MOVE, N_THROW, PRIV_DIM, TRUNK_H,
    ortho_init,
)
from storm_v8_dyn import DYN_H
from storm_v9_finedyn import (
    OPP_PROF_DIM, STYLE_H,
    StormNetV9FineDyn, serialize_v9_finedyn_weights,
)

OPP_FP_DIM = 8
OPP_FP_NAMES = (
    "throw_per_100t",
    "slash_per_100t",
    "blk_per_slash",
    "cancel_per_recall",
    "dash_per_100t",
    "kick_per_100t",
    "close_dist_ratio",
    "avg_steps_norm",
)

# 5 类 Top-15 制胜高光帧位掩码 + 空挥降权标记 / Highlight bitmask + whiffed-slash diagnostic flag
FLAG_BLOCK = 1
FLAG_KICKHIT = 2
FLAG_CANCEL = 4
FLAG_CUT = 8
FLAG_RECALL_KO = 16
FLAG_WHIFF_SLASH = 32
HIGHLIGHT_MASK = FLAG_BLOCK | FLAG_KICKHIT | FLAG_CANCEL | FLAG_CUT | FLAG_RECALL_KO

DEFAULT_HIGHLIGHT_BOOST = {
    FLAG_BLOCK: 6.0,
    FLAG_KICKHIT: 5.0,
    FLAG_CANCEL: 4.0,
    FLAG_CUT: 5.0,
    FLAG_RECALL_KO: 5.0,
}


def compute_opp_fp_loss(
    opp_fp_pred: torch.Tensor,
    opp_fp_target: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    beta: float = 0.25,
) -> torch.Tensor:
    """Smooth-L1 loss on 8-dim continuous opponent behavior fingerprint.
    8 维连续对手行为指纹 Smooth-L1 监督损失（支持有效样本掩码）。
    """
    per_elem = F.smooth_l1_loss(opp_fp_pred.float(), opp_fp_target.float(), beta=beta, reduction="none")
    per_step = per_elem.mean(dim=-1)
    if valid_mask is not None:
        m = valid_mask.float()
        return (per_step * m).sum() / m.sum().clamp_min(1.0)
    return per_step.mean()


class StormNetV10Absorb(StormNetV9FineDyn):
    """V10 architecture extending StormNetV9FineDyn with continuous opponent fingerprinting
    and lossless RepVGG-foldable residual self-gated style context enhancement.
    """

    def __init__(self):
        super().__init__()
        # 纯训练期连续 8 维对手行为指纹预测头（0 导出开销），迫使慢 GRU 在陌生 OOD 强敌上可连续外推
        # Training-only continuous 8-dim opponent fingerprint head (zero C++ export cost) for OOD generalization
        self.aux_opp_fp = nn.Sequential(
            nn.Linear(STYLE_H, 32),
            nn.SiLU(),
            nn.Linear(32, OPP_FP_DIM),
        )
        ortho_init(self.aux_opp_fp[0], gain=math.sqrt(2.0))
        ortho_init(self.aux_opp_fp[2], gain=0.5)

        # 残差自门控风格上下文增强（零门控初始化保证 V9.6 无损热启，导出期可精确代数折叠进 V9 线性层）
        # Residual self-gated style context enhancement (zero-init for lossless V9 warm-start; folds cleanly into V9 export)
        self.style_ctx_proj = nn.Linear(STYLE_H, STYLE_H)
        self.style_ctx_gate = nn.Parameter(torch.zeros(STYLE_H))
        ortho_init(self.style_ctx_proj, gain=0.5)

    def enhance_style_ctx(self, s_norm: torch.Tensor) -> torch.Tensor:
        """Apply zero-initialized residual self-gated context mixing on slow-GRU LayerNorm output."""
        g = torch.tanh(self.style_ctx_gate).to(s_norm.dtype)
        return s_norm + g * self.style_ctx_proj(s_norm)

    def load_from_v9(self, v9_sd: Mapping[str, torch.Tensor]) -> list[str]:
        """Losslessly warm-start V10 from any V9.6 checkpoint (guarantees Step-0 max_abs_diff == 0.0).
        从任意 V9.6 权重无损热启 V10，并确保零门控归零使前向与导出 logits 逐位一致。
        """
        sd = v9_sd["model"] if isinstance(v9_sd, Mapping) and "model" in v9_sd else v9_sd
        missing, unexpected = self.load_state_dict(sd, strict=False)
        allowed_missing_prefixes = ("aux_opp_fp.", "style_ctx_")
        bad_missing = [k for k in missing if not k.startswith(allowed_missing_prefixes)]
        assert not bad_missing, f"Unexpected missing keys when loading V9 -> V10: {bad_missing}"
        assert not unexpected, f"Unexpected extra keys when loading V9 -> V10: {unexpected}"
        # 若来源是 V9.6（不含 style_ctx_gate），强制清零门控以确保无损等价
        if "style_ctx_gate" in missing:
            with torch.no_grad():
                self.style_ctx_gate.zero_()
        return missing

    def load_from_v9_or_v8(self, ckpt_sd: Mapping[str, torch.Tensor]) -> list[str]:
        """Load from V10, V9.6, or V8 checkpoint seamlessly, zeroing new gates for lossless warm-start."""
        sd = ckpt_sd["model"] if isinstance(ckpt_sd, Mapping) and "model" in ckpt_sd else ckpt_sd
        has_v9 = any(k.startswith("style_in.") for k in sd.keys())
        if has_v9:
            return self.load_from_v9(sd)
        missing, unexpected = self.load_state_dict(sd, strict=False)
        allowed_prefixes = ("style_", "aux_style_", "aux_opp_fp.")
        bad_missing = [k for k in missing if not k.startswith(allowed_prefixes)]
        assert not bad_missing, f"Unexpected missing keys when loading V8 -> V10: {bad_missing}"
        assert not unexpected, f"Unexpected extra keys when loading V8 -> V10: {unexpected}"
        with torch.no_grad():
            for gate_name in ("style_z_gate", "style_act_gate", "style_fg_gate", "style_fb_gate", "style_temp_gate", "style_ctx_gate"):
                getattr(self, gate_name).zero_()
        return missing

    def to_v9_export_model(self) -> StormNetV9FineDyn:
        """Fold residual self-gated style context algebraically into a pure StormNetV9FineDyn for zero-overhead C++ export.
        将残差自门控 s_enh = s_norm + tanh(g) * (W_c s_norm + b_c) 精确代数折叠进下游线性层，零字节开销兼容 export_v9_finedyn.py。
        """
        v9 = StormNetV9FineDyn()
        v9_keys = set(v9.state_dict().keys())
        src_sd = {k: v.detach().cpu().float().clone() for k, v in self.state_dict().items() if k in v9_keys}
        v9.load_state_dict(src_sd, strict=True)

        g = torch.tanh(self.style_ctx_gate.detach().cpu().float())
        if float(g.abs().max().item()) > 0.0:
            # s_enh = A @ s_norm + c, where A = I + diag(g) @ W_c, c = g * b_c
            wc = self.style_ctx_proj.weight.detach().cpu().float()
            bc = self.style_ctx_proj.bias.detach().cpu().float()
            a_mat = torch.eye(STYLE_H, dtype=torch.float32) + g[:, None] * wc
            c_vec = g * bc
            with torch.no_grad():
                for layer in (v9.style_film_mid, v9.style_temp, v9.style_act):
                    # 必须 clone 旧权重，避免原地 copy_ 改写视图导致 bias 错算为 b + (w@A)@c
                    # Must clone w_old/b_old before in-place copy_ so bias uses original w_old
                    w_old = layer.weight.detach().float().clone()
                    b_old = layer.bias.detach().float().clone()
                    layer.weight.copy_(w_old @ a_mat)
                    layer.bias.copy_(b_old + w_old @ c_vec)
        v9.eval()
        return v9

    def sample_and_value_v10(
        self,
        global_f, map_ctx, mv_f, th_f, ml_f, da_f, opp_prof,
        act_mask, move_allowed, h_prev, s_prev, priv=None, deterministic=False,
    ):
        z, e_mv, e_th, e_ml, e_da = self.encode_trunk(global_f, map_ctx, mv_f, th_f, ml_f, da_f)
        z_dyn, h_next = self.step_gru(z, h_prev)
        s_norm, s_next = self.step_slow_style(h_next, opp_prof, s_prev)
        s_enh = self.enhance_style_ctx(s_norm)
        l_act, l_mv, l_th, l_ml, l_da = self.heads_from_z_fine(z_dyn, s_enh, e_mv, e_th, e_ml, e_da, act_mask)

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
        a_aim = torch.where(
            a_act == 1, a_th,
            torch.where(a_act == 2, a_ml, torch.where(a_act == 3, a_da, torch.zeros_like(a_act))),
        )
        val = self.forward_critic(z_dyn, priv) if priv is not None else torch.zeros_like(logp)
        return a_act, a_mv, a_aim, logp, val, h_next, s_next

    def sample_and_value_v9(
        self,
        global_f, map_ctx, mv_f, th_f, ml_f, da_f, opp_prof,
        act_mask, move_allowed, h_prev, s_prev, priv=None, deterministic=False,
    ):
        # 保持与 sample_and_value_v10 100% 同构（V9 热启零门控时逐位等价）
        return self.sample_and_value_v10(
            global_f, map_ctx, mv_f, th_f, ml_f, da_f, opp_prof,
            act_mask, move_allowed, h_prev, s_prev, priv=priv, deterministic=deterministic,
        )

    def forward_sequence_v10(
        self,
        gf_s: torch.Tensor,
        mctx_s: torch.Tensor,
        mv_s: torch.Tensor,
        th_s: torch.Tensor,
        ml_s: torch.Tensor,
        da_s: torch.Tensor,
        prof_s: torch.Tensor,
        am_s: torch.Tensor,
        h0: torch.Tensor | None = None,
        s0: torch.Tensor | None = None,
        done_prev_s: torch.Tensor | None = None,
    ):
        """Sequential Dual-GRU forward pass over [L, B, ...] chunks with exact mid-chunk episode resets.
        返回前向 logits、z_dyn、h_flat、s_enh、style_logits、opp_fp_pred 与末步隐态。
        """
        L, B = gf_s.shape[0], gf_s.shape[1]
        N = L * B
        z_f, e_mv, e_th, e_ml, e_da = self.encode_trunk(
            gf_s.reshape(N, GLOBAL_DIM),
            mctx_s.reshape(N, -1),
            mv_s.reshape(N, N_MOVE, D_MOVE),
            th_s.reshape(N, N_THROW, D_THROW),
            ml_s.reshape(N, N_MELEE, D_MELEE),
            da_s.reshape(N, N_DASH, D_DASH),
        )
        z_seq = z_f.view(L, B, TRUNK_H)
        u_seq = F.silu(self.dyn_in(z_seq))
        h = torch.zeros((B, DYN_H), device=u_seq.device, dtype=u_seq.dtype) if h0 is None else h0.to(u_seq.dtype)
        s = torch.zeros((B, STYLE_H), device=u_seq.device, dtype=u_seq.dtype) if s0 is None else s0.to(u_seq.dtype)

        h_outs, s_outs = [], []
        for t in range(L):
            if t > 0 and done_prev_s is not None:
                mk = (1.0 - done_prev_s[t]).unsqueeze(-1).to(h.dtype)
                h = h * mk
                s = s * mk
            _, h_n = self.dyn_gru(u_seq[t:t + 1], h.unsqueeze(0))
            h = h_n.squeeze(0)
            sx = torch.cat([h, prof_s[t].to(h.dtype)], dim=-1)
            su = F.silu(self.style_in(sx)).unsqueeze(0)
            _, s_n = self.style_gru(su, s.unsqueeze(0))
            s = s_n.squeeze(0)
            h_outs.append(h)
            s_outs.append(s)

        h_seq = torch.stack(h_outs, dim=0)
        s_seq = torch.stack(s_outs, dim=0)
        z_dyn = (z_seq + torch.tanh(self.dyn_gate) * self.dyn_out(h_seq)).reshape(N, TRUNK_H)
        h_flat = h_seq.reshape(N, DYN_H)
        s_norm = self.style_ln(s_seq.reshape(N, STYLE_H))
        s_enh = self.enhance_style_ctx(s_norm)

        logits = self.heads_from_z_fine(z_dyn, s_enh, e_mv, e_th, e_ml, e_da, am_s.reshape(N, N_ACT))
        style_logits = self.aux_style_cls(s_enh.float())
        opp_fp_pred = self.aux_opp_fp(s_enh.float())
        return z_dyn, h_flat, s_enh, logits, style_logits, opp_fp_pred, h, s

    def evaluate_sequence_v10(
        self,
        gf_s, mctx_s, mv_s, th_s, ml_s, da_s, prof_s,
        am_s, ma_s, pr_s, ac_s, amv_s, aim_s, h0, s0, done_prev_s,
    ):
        """Full PPO + continuous opponent-fingerprint evaluation over [L, B, ...] rollout chunks."""
        L, B = gf_s.shape[0], gf_s.shape[1]
        N = L * B
        z_dyn, h_flat, _, logits, style_logits, opp_fp_pred, _, _ = self.forward_sequence_v10(
            gf_s, mctx_s, mv_s, th_s, ml_s, da_s, prof_s, am_s, h0, s0, done_prev_s,
        )
        l_act, l_mv, l_th, l_ml, l_da = logits
        ac = ac_s.reshape(N)
        amv = amv_s.reshape(N)
        aim = aim_s.reshape(N)
        ma = ma_s.reshape(N, N_ACT)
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
        return logp, ent, val, obs_val, opp_pred, style_logits, opp_fp_pred, logits

    def imitation_loss(
        self,
        logits: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        target_act: torch.Tensor,
        target_mv: torch.Tensor,
        target_aim: torch.Tensor,
        move_allowed: torch.Tensor,
        weights: torch.Tensor | None = None,
        highlight_flags: torch.Tensor | None = None,
        highlight_boost: Mapping[int, float] | None = None,
        temp: float = 1.0,
        ent_coef: float = 0.005,
        label_smoothing: float = 0.0,
        opp_fp_pred: torch.Tensor | None = None,
        opp_fp_target: torch.Tensor | None = None,
        fp_coef: float = 0.0,
        mv_coef: float = 0.65,
        aim_coef: float = 0.90,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Masked Multi-Head Cross-Entropy + highlight boosting + temperature/entropy regularization
        + optional Smooth-L1 continuous opponent-fingerprint supervision.
        高光微操帧加权多头掩码交叉熵 + 温度/熵正则 + 连续指纹辅助损失。
        """
        l_act, l_mv, l_th, l_ml, l_da = logits
        N = l_act.shape[0]
        device = l_act.device

        ac = target_act.reshape(N).long()
        amv = target_mv.reshape(N).long().clamp(0, N_MOVE - 1)
        aim = target_aim.reshape(N).long()
        ma = move_allowed.reshape(N, N_ACT)
        idx_n = torch.arange(N, device=device)

        inv_t = 1.0 / max(1e-3, float(temp))
        # 对非法动作保持 -1e9 掩码，避免温度缩放引入下溢或激活非法类
        la_s = torch.where(l_act > -1e8, l_act.float() * inv_t, l_act.float())
        lmv_s = l_mv[idx_n, ac].float() * inv_t
        lth_s = l_th.float() * inv_t
        lml_s = l_ml.float() * inv_t
        lda_s = l_da.float() * inv_t

        ce_act = F.cross_entropy(la_s, ac, reduction="none", label_smoothing=label_smoothing)
        mv_ok = ma[idx_n, ac].float()
        ce_mv = F.cross_entropy(lmv_s, amv, reduction="none", label_smoothing=label_smoothing) * mv_ok
        is_th = (ac == 1).float()
        is_ml = (ac == 2).float()
        is_da = (ac == 3).float()
        ce_th = F.cross_entropy(lth_s, aim.clamp(0, N_THROW - 1), reduction="none", label_smoothing=label_smoothing) * is_th
        ce_ml = F.cross_entropy(lml_s, aim.clamp(0, N_MELEE - 1), reduction="none", label_smoothing=label_smoothing) * is_ml
        ce_da = F.cross_entropy(lda_s, aim.clamp(0, N_DASH - 1), reduction="none", label_smoothing=label_smoothing) * is_da
        per_step_ce = ce_act + mv_coef * ce_mv + aim_coef * (ce_th + ce_ml + ce_da)

        w = torch.ones(N, device=device, dtype=torch.float32) if weights is None else weights.reshape(N).float()
        if highlight_flags is not None and highlight_boost:
            hf = highlight_flags.reshape(N).long()
            boost = torch.ones(N, device=device, dtype=torch.float32)
            for flag_bit, mult in highlight_boost.items():
                hit = (hf & int(flag_bit)) != 0
                boost = torch.where(hit, torch.maximum(boost, torch.full_like(boost, float(mult))), boost)
            w = w * boost

        w_sum = w.sum().clamp_min(1e-6)
        bc_loss = (per_step_ce * w).sum() / w_sum

        # Masked multi-head entropy regularization to preserve exploration / avoid logit over-sharpening
        d_act = torch.distributions.Categorical(logits=la_s)
        d_mv = torch.distributions.Categorical(logits=lmv_s)
        d_th = torch.distributions.Categorical(logits=lth_s)
        d_ml = torch.distributions.Categorical(logits=lml_s)
        d_da = torch.distributions.Categorical(logits=lda_s)
        per_step_ent = (
            d_act.entropy()
            + mv_ok * d_mv.entropy()
            + is_th * d_th.entropy()
            + is_ml * d_ml.entropy()
            + is_da * d_da.entropy()
        )
        valid_f = (w > 0).float()
        ent_mean = (per_step_ent * valid_f).sum() / valid_f.sum().clamp_min(1.0)
        total_loss = bc_loss - float(ent_coef) * ent_mean

        fp_loss = torch.zeros((), device=device, dtype=torch.float32)
        if fp_coef > 0.0 and opp_fp_pred is not None and opp_fp_target is not None:
            fp_loss = compute_opp_fp_loss(opp_fp_pred.reshape(N, OPP_FP_DIM), opp_fp_target.reshape(N, OPP_FP_DIM), valid_mask=valid_f)
            total_loss = total_loss + float(fp_coef) * fp_loss

        with torch.no_grad():
            pred_act = l_act.argmax(dim=-1)
            act_acc = ((pred_act == ac).float() * valid_f).sum() / valid_f.sum().clamp_min(1.0)
            if highlight_flags is not None:
                hi_m = ((highlight_flags.reshape(N).long() & HIGHLIGHT_MASK) != 0) & (w > 0)
                hi_cnt = hi_m.float().sum()
                hi_acc = ((pred_act == ac).float() * hi_m.float()).sum() / hi_cnt.clamp_min(1.0)
            else:
                hi_cnt = torch.zeros((), device=device)
                hi_acc = torch.zeros((), device=device)

        metrics = {
            "bc_loss": bc_loss.detach(),
            "ent_mean": ent_mean.detach(),
            "fp_loss": fp_loss.detach(),
            "act_acc": act_acc.detach(),
            "hi_acc": hi_acc.detach(),
            "hi_cnt": hi_cnt.detach(),
        }
        return total_loss, metrics


def serialize_v10_weights(model: StormNetV10Absorb) -> bytes:
    """Fold V10 style context into pure V9 weights and serialize with exact V9 binary format (0 extra bytes)."""
    return serialize_v9_finedyn_weights(model.to_v9_export_model())
