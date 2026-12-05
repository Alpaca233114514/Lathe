"""ApexVortex Eclogite (MET-02) — StormNetV9FineDyn Fine-Grained Dynamic + Neuro-Knife PPO Trainer.
Upgrades over train_limitless_ppo.py:
  - Hero: StormNetV9FineDyn (Fast GRU h_fast[32] + Slow Opponent-Style GRU h_slow[56] + 16-dim opp_prof
    + Full-Trunk Style Residual + Per-Head FiLM on all 4 direction heads + State-Conditioned Neuro-Knife Temp).
  - Lossless bit-exact warm-start from any StormNetV8Dyn checkpoint (e.g. Round-2 Anti-Fall champion).
  - Separate 3-group AdamW (base / fast_dyn / high-LR style_*) with ZERO dyn_l2_anchor on style_* so
    fine-grained dynamic gates genuinely open up instead of freezing near 0.09 like V8.
  - 16-class supervised opponent-archetype auxiliary loss (aux_style_cls) + live gate/acc/RKO/SF/KF telemetry.
  - Designed to digest ALL 5 Top-15 Shadow v2 live-meta opponents + 30+ C++ plugins + 7 scripted archetypes."""
from __future__ import annotations

import argparse
import ctypes
import glob
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

WD = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WD / "lathe"))

from storm_model import (
    D_DASH, D_MELEE, D_MOVE, D_THROW, GLOBAL_DIM, MAP_CH, MAP_H, MAP_W,
    N_ACT, N_DASH, N_MELEE, N_MOVE, N_THROW, PRIV_DIM,
)
from storm_v8_dyn import AUX_OPP_DIM, DYN_H
from storm_v9_finedyn import NUM_STYLE_CLASSES, OPP_PROF_DIM, STYLE_H, StormNetV9FineDyn
from export_v9_finedyn import export_v9_finedyn_cpp
from train_ppo_v2 import MAX_WAVES
from eval_elo import compile_candidate
from accel_backend import create_backend, pad_indices_to_multiple, state_dict_to_cpu

CHUNK_LEN = 16

UNSEEN_LOW_MID_NAMES = [
    "u_kimi12", "u_ds12", "u_grok12", "u_hydro11",
    "u_sol11", "u_opus11", "u_mimo11", "u_sword",
]
UNSEEN_COMM_NAMES = [
    "u_xiaobai", "u_retarc_n", "u_astrasolo", "u_riptide", "u_glmboom",
]
HI_ANCHOR_NAMES = ["duet793", "live_v6", "astra507", "ref487", "astra_t"]


def atomic_torch_save(obj, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, dst)


def atomic_write_text(dst: Path, text: str):
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, dst)


def atomic_copy(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def clone_sd(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().float().clone() for k, v in sd.items()}


def load_model_sd(path: str | Path, key: str = "model") -> dict[str, torch.Tensor]:
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(obj, dict) and key in obj and isinstance(obj[key], dict):
        return clone_sd(obj[key])
    if isinstance(obj, dict) and "model" in obj and isinstance(obj["model"], dict):
        return clone_sd(obj["model"])
    return clone_sd(obj)


def load_v9_compatible_sd(net: StormNetV9FineDyn, sd: dict[str, torch.Tensor]) -> bool:
    """加载完整 V9 权重或无损加载 V8 权重（加载 V8 前清零 style_* 门控，防止切回 V8 时残留旧门控）。
    Load a full V9 state dict or losslessly load V8 weights (zeroing style_* gates first so V9->V8 swaps leave no residue)."""
    if any(k.startswith("style_") for k in sd.keys()):
        net.load_state_dict(sd, strict=True)
        return True
    with torch.no_grad():
        net.style_z_gate.zero_()
        net.style_act_gate.zero_()
        net.style_fg_gate.zero_()
        net.style_fb_gate.zero_()
        net.style_temp_gate.zero_()
    net.load_from_v8(sd)
    return False


def anchor_name_to_style_class(name: str) -> int:
    # 按岩石名与 Shadow/Anchor 标签精确分流（先匹配 midparry/sh4 防止被 parry 误吞）
    # Map rock names and shadow/anchor tags to distinct style classes (check midparry/sh4 before parry)
    nl = name.lower()
    if "gneiss" in nl or "sh4" in nl or "midparry" in nl or "tempo" in nl or "killer" in nl:
        return 4
    if "marble" in nl or "sh1" in nl or "parry" in nl or "limitless" in nl:
        return 1
    if "obsidian" in nl or "sh2" in nl or "fake" in nl or "amakira" in nl:
        return 2
    if "diorite" in nl or "sh3" in nl or "sniper" in nl or bool(re.search(r"(?:^|[_\-])rl(?:$|[_\-])", nl)):
        return 3
    if "shadow5" in nl or "sh5" in nl or "cheese" in nl or "lowdash" in nl or "kick" in nl:
        return 5
    if any(k in nl for k in ("eclogite", "gabbro", "storm_best", "init_v9", "basalt", "hornfels")):
        return 7
    if "quartzite" in nl or "granite" in nl:
        return 6
    return 6


def compute_stream_allocation(
    n_envs: int, sp_frac: float, pfsp_frac: float, eff_anc_frac: float, max_self_frac: float
) -> dict:
    """按真实训练流数（SP 每局产出 2 条流）校验 max_self_frac，并返回各对手池数量与真实流占比。
    Validate max_self_frac against true training streams (2*n_sp + (n_envs - n_sp)) and return allocation shares."""
    n_sp = int(n_envs * sp_frac)
    n_pfsp_cnt = int(n_envs * pfsp_frac)
    n_pfsp = n_sp + n_pfsp_cnt
    n_anc_cnt = int(n_envs * eff_anc_frac)
    n_anc_end = n_pfsp + n_anc_cnt
    assert n_anc_end <= n_envs, f"Env allocation overflow: n_anc_end={n_anc_end} > n_envs={n_envs}"
    n_opp_cnt = n_envs - n_anc_end
    n_streams = 2 * n_sp + (n_envs - n_sp)
    sp_streams = 2 * n_sp
    real_self_frac = (sp_streams + n_pfsp_cnt) / max(1, n_streams)
    assert real_self_frac <= max_self_frac + 1e-6, (
        f"True self-play stream share {real_self_frac:.4f} (SP={sp_streams} + PFSP={n_pfsp_cnt} / {n_streams} streams) "
        f"exceeds --max-self-frac={max_self_frac:.4f}"
    )
    return {
        "n_sp": n_sp,
        "n_pfsp": n_pfsp,
        "n_pfsp_cnt": n_pfsp_cnt,
        "n_anc_end": n_anc_end,
        "n_anc_cnt": n_anc_cnt,
        "n_opp_cnt": n_opp_cnt,
        "n_streams": n_streams,
        "sp_stream_pct": 100.0 * sp_streams / max(1, n_streams),
        "pfsp_stream_pct": 100.0 * n_pfsp_cnt / max(1, n_streams),
        "anc_stream_pct": 100.0 * n_anc_cnt / max(1, n_streams),
        "opp_stream_pct": 100.0 * n_opp_cnt / max(1, n_streams),
        "real_self_frac": real_self_frac,
    }


def plugin_slot_cap(ms: float, budget: int) -> int:
    # 收紧超慢插件并发上限（>3000ms 封顶<=2，>700ms 封顶<=8），消除 16 vCPU 下 OpenMP 步长长尾
    # Cap slow-plugin concurrency (>3000ms <=2, >700ms <=8) to eliminate 16-vCPU OpenMP straggler tails
    if ms > 3000.0:
        return min(2, budget)
    if ms > 700.0:
        return min(8, budget)
    return budget


def build_mb_slices(n_total: int, mb_size: int) -> list[tuple[int, int]]:
    # 尾批小于半批 (< mb_size // 2) 时并入前一批，避免同学习率下极小残批的高方差梯度抖动
    # Merge residual tail batch (< mb_size // 2) into the preceding batch to avoid high-variance tiny-batch steps
    if n_total <= 0:
        return []
    if mb_size <= 0 or n_total <= mb_size:
        return [(0, n_total)]
    slices = [(i, min(i + mb_size, n_total)) for i in range(0, n_total, mb_size)]
    if len(slices) >= 2 and (slices[-1][1] - slices[-1][0]) < (mb_size // 2):
        prev_start, _ = slices[-2]
        slices[-2] = (prev_start, slices[-1][1])
        slices.pop()
    return slices


def update_reg_peak(reg_peak: dict[str, float], res: dict) -> dict[str, float]:
    # 多维退化峰值跟踪：胜率/格挡取最大值，被格挡率与掉坑率取历史最优最小值
    # Update regression peak metrics: max for higher-is-better stats, min for opp_blk_per_game and falls_pct
    for pk in ("duet793_wr", "unseen_lm_wr", "unseen_cm_wr", "hi_wr", "blk_per_game"):
        if pk in res:
            val = float(res[pk])
            reg_peak[pk] = max(reg_peak[pk], val) if pk in reg_peak else val
    for pk in ("opp_blk_per_game", "falls_pct"):
        if pk in res:
            val = float(res[pk])
            reg_peak[pk] = min(reg_peak[pk], val) if pk in reg_peak else val
    return reg_peak


def build_resume_payload(
    model_sd: dict[str, torch.Tensor],
    ema_sd: dict[str, torch.Tensor],
    opt_sd: dict,
    steps: int,
    upd: int,
    best_score: float,
    eval_history: list[dict],
    top_ckpts: list[tuple[float, float, str, dict[str, torch.Tensor]]],
    cw: dict[int, float],
    cg: dict[int, float],
    hi_drop_streak: int,
    reg_peak: dict[str, float],
    reg_baseline: dict | None,
    snap_pool: list[dict] | None = None,
    cur_snap: int = 0,
    anchor_pool: list[dict] | None = None,
) -> dict:
    # 完整持久化断点续训状态（含 top_ckpts/cw/cg/hi_drop_streak/reg_peak/reg_baseline 与轻量 PFSP 快照池）
    # Persist full resume state (top_ckpts, cw/cg, hi_drop_streak, reg_peak, reg_baseline, lightweight snap_pool)
    payload = {
        "model": clone_sd(model_sd),
        "ema": clone_sd(ema_sd),
        "opt": opt_sd,
        "steps": int(steps),
        "upd": int(upd),
        "best_score": float(best_score),
        "eval_history": list(eval_history),
        "top_ckpts": [
            {"guarded_comp": float(sc), "hi_wr": float(hi), "tag": str(tg), "sd": clone_sd(sd)}
            for sc, hi, tg, sd in top_ckpts[:4]
        ],
        "cw": {int(k): float(v) for k, v in cw.items()},
        "cg": {int(k): float(v) for k, v in cg.items()},
        "hi_drop_streak": int(hi_drop_streak),
        "reg_peak": {str(k): float(v) for k, v in reg_peak.items()},
        "reg_baseline": reg_baseline,
        "cur_snap": int(cur_snap),
    }
    if snap_pool:
        payload["snap_pool"] = [
            {
                "sd": {k: v.detach().cpu().to(torch.float16) for k, v in s["sd"].items()},
                "w": float(s["w"]),
                "g": float(s["g"]),
            }
            for s in snap_pool
        ]
    if anchor_pool:
        payload["anchor_stats"] = [
            {"name": str(a["name"]), "w": float(a["w"]), "g": float(a["g"])}
            for a in anchor_pool
        ]
    return payload


def opp_mode_to_style_class(mode: int, mode_meta: dict) -> int:
    if mode == 0:
        return 0
    if 1 <= mode <= 7:
        if mode in (1, 7):
            return 7
        if mode == 2:
            return 8
        if mode == 3:
            return 9
        if mode == 4:
            return 10
        return 11
    meta = mode_meta.get(mode)
    if meta is not None:
        t = int(meta.get("tier", 0))
        return min(15, max(12, 12 + t))
    return 12


# 保神经刀细粒度动态调度：更高探索熵下限 (0.0044->0.0028) + 独立高学习率 style_* 组，让动态门控充分打开
# Fine-grained neuro-knife schedule: higher entropy floor + dedicated high-LR style group so dynamic gates open up
def compute_stage_hparams(cur_steps: int, target_steps: int, stage2_step: int,
                          lr_base: float, lr_dyn: float, lr_style: float, kl_anchor: float):
    if cur_steps < stage2_step:
        stg = "F1"
        f1 = cur_steps / max(1.0, float(stage2_step))
        sh = max(0.24, 0.52 * (1.0 - 0.50 * f1))
        lr_b = lr_base * (1.0 - 0.40 * f1)
        lr_d = lr_dyn * (1.0 - 0.45 * f1)
        lr_s = lr_style * (1.0 - 0.40 * f1)
        ent_coef = 0.0044 - 0.0010 * f1
        kl_anc = kl_anchor * (1.0 - 0.25 * f1)
        clip_eps = 0.12 - 0.02 * f1
    else:
        stg = "F2"
        f2 = min(1.0, (cur_steps - stage2_step) / max(1.0, float(target_steps - stage2_step)))
        cos_m = 0.5 * (1.0 + math.cos(math.pi * f2))
        sh = 0.14 + 0.10 * cos_m
        lr_b = 0.9e-5 + (lr_base * 0.60 - 0.9e-5) * cos_m
        lr_d = 1.2e-5 + (lr_dyn * 0.55 - 1.2e-5) * cos_m
        lr_s = 2.5e-5 + (lr_style * 0.60 - 2.5e-5) * cos_m
        ent_coef = 0.0028 + (0.0034 - 0.0028) * cos_m
        kl_anc = kl_anchor * (0.55 + 0.20 * cos_m)
        clip_eps = 0.10 - 0.02 * f2
    return stg, sh, lr_b, lr_d, lr_s, ent_coef, kl_anc, clip_eps


@torch.no_grad()
def step_ref_hidden(
    ref_model: StormNetV9FineDyn,
    gf, mctx, mv, th, ml, da, opp_prof,
    h_ref: torch.Tensor, s_ref: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # 同步推进 V9 参考模型的快/慢双 GRU 隐藏态，保证 V9->V9 续训首步 kl_ref 精确趋零
    # Advance both fast and slow GRU states of the V9 reference model so V9->V9 step-0 kl_ref is ~0
    z_f, _, _, _, _ = ref_model.encode_trunk(gf, mctx, mv, th, ml, da)
    u = F.silu(ref_model.dyn_in(z_f))
    _, h_next_t = ref_model.dyn_gru(u.unsqueeze(0), h_ref.to(u.dtype).unsqueeze(0))
    h_next = h_next_t.squeeze(0)
    _, s_next = ref_model.step_slow_style(h_next, opp_prof, s_ref)
    return h_next.float(), s_next.float()


def forward_ref_logits_seq(
    ref_model: StormNetV9FineDyn,
    gf_s, mctx_s, mv_s, th_s, ml_s, da_s, prof_s, am_s,
    h0, s0, done_prev_s,
):
    # 使用完整 V9 参考网络计算目标 logits（含慢风格 GRU、主干残差、FiLM 与自适应温度），避免反向扼杀 style_*
    # Compute full V9 reference logits (slow style GRU + trunk residual + FiLM + adaptive temp) so KL does not crush style_*
    L, B = gf_s.shape[0], gf_s.shape[1]
    N = L * B
    z_f, e_mv, e_th, e_ml, e_da = ref_model.encode_trunk(
        gf_s.reshape(N, GLOBAL_DIM), mctx_s.reshape(N, -1),
        mv_s.reshape(N, N_MOVE, D_MOVE), th_s.reshape(N, N_THROW, D_THROW),
        ml_s.reshape(N, N_MELEE, D_MELEE), da_s.reshape(N, N_DASH, D_DASH),
    )
    z_seq = z_f.view(L, B, -1)
    u_seq = F.silu(ref_model.dyn_in(z_seq))
    h = h0.to(u_seq.dtype)
    s = s0.to(u_seq.dtype)
    h_outs, s_outs = [], []
    for t in range(L):
        if t > 0:
            mk = (1.0 - done_prev_s[t]).unsqueeze(-1).to(h.dtype)
            h = h * mk
            s = s * mk
        _, h_n = ref_model.dyn_gru(u_seq[t:t+1], h.unsqueeze(0))
        h = h_n.squeeze(0)
        sx = torch.cat([h, prof_s[t].to(h.dtype)], dim=-1)
        su = F.silu(ref_model.style_in(sx)).unsqueeze(0)
        _, s_n = ref_model.style_gru(su, s.unsqueeze(0))
        s = s_n.squeeze(0)
        h_outs.append(h)
        s_outs.append(s)
    h_seq = torch.stack(h_outs, dim=0)
    s_seq = torch.stack(s_outs, dim=0)
    z_dyn = (z_seq + torch.tanh(ref_model.dyn_gate) * ref_model.dyn_out(h_seq)).reshape(N, -1)
    s_norm = ref_model.style_ln(s_seq.reshape(N, STYLE_H))
    return ref_model.heads_from_z_fine(z_dyn, s_norm, e_mv, e_th, e_ml, e_da, am_s.reshape(N, N_ACT))


def cat_kl(ref_logits: torch.Tensor, new_logits: torch.Tensor) -> torch.Tensor:
    r_lp = F.log_softmax(ref_logits.float(), dim=-1)
    n_lp = F.log_softmax(new_logits.float(), dim=-1)
    r_p = r_lp.exp()
    return (r_p * (r_lp - n_lp).clamp(-20.0, 20.0)).sum(dim=-1)


def sync_out_dir(out_dir: Path, exp_name: str, folder_id: str, enable_rclone: bool):
    if not enable_rclone:
        return
    remote = f"gdrive:{exp_name}"
    cmd = [
        "rclone", "copy", str(out_dir), remote,
        "--drive-root-folder-id", folder_id,
        "--exclude", "*.tmp", "--no-traverse",
        "--transfers", "4", "--retries", "5",
        "--low-level-retries", "10", "--drive-pacer-min-sleep", "200ms",
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if r.returncode == 0:
        print(f"[sync] rclone push OK -> {remote}", flush=True)
    else:
        print(f"[sync][WARN] rclone failed (rc={r.returncode}): {(r.stderr or '')[:200]}", flush=True)


def eval_fulltier_gate(label: str, cpp_path: Path, wd: Path, held_bins: dict,
                       seeds_unseen=(921,), seeds_hi=(901, 902), workers: int = 8,
                       max_ms_limit: float = 7.5):
    exe = compile_candidate(cpp_path, wd)
    arena = str(wd / "bin/arena")
    maps = sorted(glob.glob(str(wd / "kit/maps/*.txt")))

    tasks = []
    for name in UNSEEN_LOW_MID_NAMES + UNSEEN_COMM_NAMES:
        ob = held_bins.get(name)
        if not ob or not Path(ob).exists():
            continue
        for mp in maps:
            for sd in seeds_unseen:
                tasks.append((name, Path(mp).stem, mp, sd, 0, str(exe), ob))
                tasks.append((name, Path(mp).stem, mp, sd, 1, ob, str(exe)))
    for name in HI_ANCHOR_NAMES:
        ob = str(wd / f"bin/bot_{name}")
        if not Path(ob).exists():
            continue
        for mp in maps:
            for sd in seeds_hi:
                tasks.append((f"hi_{name}", Path(mp).stem, mp, sd, 0, str(exe), ob))
                tasks.append((f"hi_{name}", Path(mp).stem, mp, sd, 1, ob, str(exe)))

    def _run(t):
        opp, mname, mp, sd, seat, b0, b1 = t
        td = tempfile.mkdtemp(prefix="v9_ev_")
        rp = os.path.join(td, "r.json")
        rep = os.path.join(td, "rep.txt")
        try:
            subprocess.run([
                arena, "--mode", "0", "--map", mp, "--seed", str(sd),
                "--step-ms", "10", "--first-ms", "1000", "--match-cpu-ms", "10000", "--match-wall-ms", "35000",
                "--mem-mb", "512", "--stack-mb", "64", "--replay", rep, "--result", rp,
                "--bot", b0, "--name", "p0", "--bot", b1, "--name", "p1",
            ], capture_output=True, text=True, timeout=60, check=True)
            d = json.loads(Path(rp).read_text())
            w = int(d.get("winner", -1))
            sc = 1.0 if w == seat else (0.5 if w == -1 else 0.0)
            s = d["seats"][seat]
            opp_seat = 1 - seat
            blk = 0; cut = 0; opp_blk = 0; fall = 0; dart_d = 0; slash_d = 0
            with open(rep, "r", errors="ignore") as fh:
                for ln in fh:
                    if ln.startswith("E "):
                        ps = ln.split()
                        if len(ps) >= 4:
                            et = ps[2]; a0 = int(ps[3])
                            if a0 == seat:
                                if et == "BLOCK":
                                    blk += 1
                                elif et == "CUT":
                                    cut += 1
                            elif a0 == opp_seat and et == "BLOCK":
                                opp_blk += 1
                    elif ln.startswith("RESULT "):
                        ps = ln.split()
                        if len(ps) >= 5 and int(ps[1]) == seat and w != seat and w != -1:
                            c_id = int(ps[4])
                            if c_id == 3:
                                fall = 1
                            elif c_id == 1:
                                dart_d = 1
                            elif c_id == 2:
                                slash_d = 1
            return opp, mname, sc, len(s.get("faults", [])), float(s.get("max_step_ms", 0.0)), blk, cut, opp_blk, fall, dart_d, slash_d
        finally:
            shutil.rmtree(td, ignore_errors=True)

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(_run, tasks))
    dt = time.time() - t0

    by_opp, by_map = {}, {}
    flts = 0; mms = 0.0; blks = 0; cuts = 0; opp_blks = 0; falls = 0; dart_ds = 0; slash_ds = 0; losses = 0
    for opp, mname, sc, flt, ms, blk, cut, oblk, fall, dd, sd_d in rows:
        flts += flt; mms = max(mms, ms); blks += blk; cuts += cut; opp_blks += oblk
        falls += fall; dart_ds += dd; slash_ds += sd_d
        if sc == 0.0:
            losses += 1
        d = by_opp.setdefault(opp, [0.0, 0]); d[0] += sc; d[1] += 1
        dm = by_map.setdefault(mname, [0.0, 0]); dm[0] += sc; dm[1] += 1

    def grp(names):
        s = sum(by_opp[k][0] for k in names if k in by_opp)
        n = sum(by_opp[k][1] for k in names if k in by_opp)
        return s, n, (100.0 * s / max(1, n))

    n_games = max(1, len(rows))
    lm_s, lm_n, lm_wr = grp(UNSEEN_LOW_MID_NAMES)
    cm_s, cm_n, cm_wr = grp(UNSEEN_COMM_NAMES)
    hi_s, hi_n, hi_wr = grp([f"hi_{x}" for x in HI_ANCHOR_NAMES])
    u_wr = 100.0 * (lm_s + cm_s) / max(1, lm_n + cm_n)
    _, _, duet_wr = grp(["hi_duet793"])
    _, _, cheese_wr = grp(["u_sword", "u_astrasolo"])
    by_map_pct = {k: round(100.0 * v[0] / max(1, v[1]), 1) for k, v in by_map.items()}
    weak_maps = [by_map_pct[k] for k in ("stonecircle", "yinyang", "icefloes") if k in by_map_pct]
    weak_map_min = min(weak_maps) if weak_maps else 0.0
    blk_pg = blks / n_games
    cut_pg = cuts / n_games
    opp_blk_pg = opp_blks / n_games
    falls_pct = 100.0 * falls / n_games
    slash_d_pct = 100.0 * slash_ds / max(1, losses)

    hi_pen = max(0.0, 62.0 - hi_wr) * 2.5
    comp = 0.50 * lm_wr + 0.25 * cm_wr + 0.25 * hi_wr - hi_pen
    # 统一门控阈值：单测默认 <7.5ms，训练期共享 CPU 显式传 8.5ms
    # Unified latency gate: standalone defaults to <7.5ms; shared-CPU training passes max_ms_limit=8.5
    gate_pass = (flts == 0 and mms < max_ms_limit and lm_wr >= 90.0 and hi_wr >= 62.0)

    hi_str = " ".join(f"{x}:{100*by_opp['hi_'+x][0]/by_opp['hi_'+x][1]:.0f}%" for x in HI_ANCHOR_NAMES if f"hi_{x}" in by_opp)
    mp_str = " ".join(f"{m[:4]}:{by_map_pct[m]:.0f}%" for m in sorted(by_map_pct))
    print(f"[eval:{label}] comp={comp:5.1f} | LM={lm_wr:5.1f}% CM={cm_wr:5.1f}% HI={hi_wr:5.1f}% duet={duet_wr:4.1f}% chz={cheese_wr:4.1f}% "
          f"| BLK={blk_pg:.2f}/g CUT={cut_pg:.2f}/g OPP_BLK={opp_blk_pg:.2f}/g | dartD={dart_ds} slD={slash_ds}({slash_d_pct:.0f}%) falls={falls}({falls_pct:.1f}%) flt={flts} max={mms:.1f}ms ({dt:.1f}s)", flush=True)
    print(f"  HI: {hi_str} | MAPS: {mp_str}", flush=True)

    return {
        "label": label, "comp": round(comp, 2), "n_games": len(rows),
        "unseen_lm_wr": round(lm_wr, 2), "unseen_cm_wr": round(cm_wr, 2), "unseen_all_wr": round(u_wr, 2),
        "hi_wr": round(hi_wr, 2), "duet793_wr": round(duet_wr, 2), "cheese_wr": round(cheese_wr, 2),
        "weak_map_min": round(weak_map_min, 1),
        "blk": blks, "blk_per_game": round(blk_pg, 3),
        "cut": cuts, "cut_per_game": round(cut_pg, 3),
        "opp_blk": opp_blks, "opp_blk_per_game": round(opp_blk_pg, 3),
        "dart_deaths": dart_ds, "slash_deaths": slash_ds, "slash_death_pct": round(slash_d_pct, 1),
        "falls": falls, "falls_pct": round(falls_pct, 2),
        "faults": flts, "max_ms": round(mms, 2), "max_ms_limit": float(max_ms_limit), "gate_pass": gate_pass,
        "by_opp": {k: {"score": v[0], "n": v[1]} for k, v in by_opp.items()},
        "by_map": by_map_pct,
    }


def check_regression_alerts(res: dict, baseline: dict | None = None, peak: dict | None = None) -> tuple[list[str], float]:
    """Check absolute floors and relative drops vs 0M baseline / run peak across all strength dimensions.
    多维退化预警器：同时卡死硬底线（duet793/OPP_BLK/CUT/近战死/LM/cheese/弱图/掉坑）与相对基线/峰值的回退幅度。
    """
    alerts: list[str] = []
    pen = 0.0
    du = float(res.get("duet793_wr", 0.0))
    oblk = float(res.get("opp_blk_per_game", 0.0))
    cut = float(res.get("cut_per_game", 0.0))
    sld = float(res.get("slash_death_pct", 0.0))
    lm = float(res.get("unseen_lm_wr", 0.0))
    cm = float(res.get("unseen_cm_wr", 0.0))
    hi = float(res.get("hi_wr", 0.0))
    chz = float(res.get("cheese_wr", 0.0))
    wmin = float(res.get("weak_map_min", 0.0))
    fpct = float(res.get("falls_pct", 0.0))
    blk = float(res.get("blk_per_game", 0.0))

    # 1. Absolute regression floors (guard against silent policy rot)
    if du < 33.0:
        alerts.append(f"DUET_LOW({du:.1f}%<33%)"); pen += 2.5
    if oblk > 0.45:
        alerts.append(f"OPP_BLK_CRIT({oblk:.2f}>0.45/g)"); pen += 2.0
    elif oblk > 0.38:
        alerts.append(f"OPP_BLK_HIGH({oblk:.2f}>0.38/g)"); pen += 1.0
    if cut < 0.025:
        alerts.append(f"LOW_CUT({cut:.2f}<0.025/g)"); pen += 0.5
    if sld > 25.0:
        alerts.append(f"SLASH_DEATH({sld:.0f}%>25%)"); pen += 1.0
    if lm < 78.0:
        alerts.append(f"LM_FLOOR({lm:.1f}%<78%)"); pen += 2.5
    if chz < 50.0:
        alerts.append(f"CHEESE_LOW({chz:.1f}%<50%)"); pen += 1.5
    if wmin < 56.0:
        alerts.append(f"WEAK_MAP({wmin:.1f}%<56%)"); pen += 1.0
    if fpct > 8.5:
        alerts.append(f"FALLS_HIGH({fpct:.1f}%>8.5%)"); pen += 1.5

    # 2. Relative regression vs 0M baseline or historical peak (guard against trading away existing strengths)
    for tag, ref in (("BASE", baseline), ("PEAK", peak)):
        if not ref:
            continue
        r_du = float(ref.get("duet793_wr", 0.0))
        if r_du >= 35.0 and du < r_du - 8.5:
            alerts.append(f"DUET_DROP_{tag}({du:.1f}% vs {r_du:.1f}%)"); pen += 1.5
        r_lm = float(ref.get("unseen_lm_wr", 0.0))
        if r_lm >= 75.0 and lm < r_lm - 4.5:
            alerts.append(f"LM_DROP_{tag}({lm:.1f}% vs {r_lm:.1f}%)"); pen += 1.5
        r_cm = float(ref.get("unseen_cm_wr", 0.0))
        if r_cm >= 65.0 and cm < r_cm - 6.0:
            alerts.append(f"CM_DROP_{tag}({cm:.1f}% vs {r_cm:.1f}%)"); pen += 1.0
        r_hi = float(ref.get("hi_wr", 0.0))
        if r_hi >= 60.0 and hi < r_hi - 5.0:
            alerts.append(f"HI_DROP_{tag}({hi:.1f}% vs {r_hi:.1f}%)"); pen += 1.5
        if "opp_blk_per_game" in ref:
            r_oblk = float(ref["opp_blk_per_game"])
            if oblk > r_oblk + 0.14:
                alerts.append(f"OPP_BLK_SPIKE_{tag}({oblk:.2f} vs {r_oblk:.2f})"); pen += 1.0
        r_blk = float(ref.get("blk_per_game", 0.0))
        if r_blk >= 0.30 and blk < r_blk * 0.55:
            alerts.append(f"BLK_DROP_{tag}({blk:.2f} vs {r_blk:.2f})"); pen += 1.0
        if "falls_pct" in ref:
            r_fp = float(ref["falls_pct"])
            if fpct > r_fp + 3.0:
                alerts.append(f"FALLS_SPIKE_{tag}({fpct:.1f}% vs {r_fp:.1f}%)"); pen += 1.0

    # Deduplicate while preserving order
    uniq = list(dict.fromkeys(alerts))
    return uniq, round(pen, 2)


def main():
    ap = argparse.ArgumentParser(description="ApexVortex Eclogite — StormNetV9FineDyn PPO Trainer")
    ap.add_argument("--work-dir", default=str(WD))
    ap.add_argument("--run-name", default="eclogite")
    ap.add_argument("--tag-name", default="ApexVortex Eclogite")
    ap.add_argument("--exp-name", default="av_eclogite_finedyn")
    ap.add_argument("--init-ckpt", required=True)
    ap.add_argument("--ref-ckpt", default="")
    ap.add_argument("--resume-ckpt", default="")
    ap.add_argument("--fixed-anchors", default="")
    ap.add_argument("--anchor-frac", type=float, default=0.42)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--done-flag", default="")
    ap.add_argument("--target-steps", type=int, default=16_000_000)
    ap.add_argument("--n-envs", type=int, default=384)
    ap.add_argument("--sp-frac", type=float, default=0.04)
    ap.add_argument("--pfsp-frac", type=float, default=0.06)
    ap.add_argument("--max-self-frac", type=float, default=0.15)
    ap.add_argument("--rollout-len", type=int, default=96)
    ap.add_argument("--mb-chunks", type=int, default=384)
    ap.add_argument("--ppo-epochs", type=int, default=4)
    ap.add_argument("--lr-base", type=float, default=3.5e-5)
    ap.add_argument("--lr-dyn", type=float, default=7.0e-5)
    ap.add_argument("--lr-style", type=float, default=1.8e-4)
    ap.add_argument("--kl-anchor", type=float, default=0.011)
    ap.add_argument("--style-cls-coef", type=float, default=0.18)
    ap.add_argument("--target-kl", type=float, default=0.015)
    ap.add_argument("--inv-temp", type=float, default=0.0)
    ap.add_argument("--milestones", type=str, default="4,8,12,16")
    ap.add_argument("--roll-save-m", type=float, default=2.0)
    ap.add_argument("--eval-workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261203)
    ap.add_argument("--smoke-updates", type=int, default=0)
    ap.add_argument("--enable-rclone", action="store_true")
    ap.add_argument("--drive-root-folder-id", default="1fpY6ZNaG7tCRlU8nLv1WAEJsy3qzsNp1")
    ap.add_argument("--env-so", default="bin/libstorm_env_v9_finedyn.so")
    ap.add_argument("--map-weight-mode", default="antifall", choices=["default", "antifall"])
    ap.add_argument("--backend", default="auto", choices=["auto", "cuda", "tpu", "tpu_hybrid", "tpu_full", "cpu"])
    ap.add_argument("--tpu-autocast", action="store_true")
    ap.add_argument("--keep-stderr", action="store_true")
    args, _ = ap.parse_known_args()

    wd = Path(args.work_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    done_flag = Path(args.done_flag) if args.done_flag else (out_dir / "V9FINEDYN.done")
    feat_hpp = wd / "cpp/storm_feat_v9_finedyn.hpp"

    assert Path(args.init_ckpt).exists(), f"Missing --init-ckpt: {args.init_ckpt}"
    assert args.rollout_len % CHUNK_LEN == 0
    # 提前按真实流数校核自博弈占比上限（SP 每局产出 2 条训练流）
    # Early sanity check of max_self_frac against true stream count (SP yields 2 streams/env)
    compute_stream_allocation(args.n_envs, args.sp_frac, args.pfsp_frac, 0.0, args.max_self_frac)

    # 先初始化加速器后端（避免重定向 fd 2 吞掉 PJRT/XLA 启动日志）
    # Initialize accelerator backend BEFORE redirecting fd 2 so PJRT/TPU diagnostics stay visible
    accel = create_backend(args.backend, default_tpu_mode="tpu_hybrid", tpu_autocast=args.tpu_autocast)
    train_dev = accel.train_device
    roll_dev = accel.rollout_device
    nb_roll = (roll_dev.type == "cuda")

    try:
        np.random.seed(args.seed & 0xFFFFFFFF)
        torch.manual_seed(args.seed & 0xFFFFFFFF)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed & 0xFFFFFFFF)

        manifest_p = wd / "bin/plugins_v6/plugin_manifest_v6.json"
        assert manifest_p.exists(), f"Missing {manifest_p}"
        manifest = json.loads(manifest_p.read_text())
        clean_plugins = manifest["clean"]
        held_bins = manifest["held_out"]

        so_path = Path(args.env_so) if Path(args.env_so).is_absolute() else (wd / args.env_so)
        assert so_path.exists(), f"Missing {so_path}"

        if not args.keep_stderr:
            _devnull_fd = os.open(os.devnull, os.O_WRONLY)
            os.dup2(_devnull_fd, 2)
            os.close(_devnull_fd)
            sys.stderr = sys.stdout

        grid_p = wd / "bc_data/map_grids.bin"
        if not grid_p.exists():
            grid_p = wd / "cache/map_grids.bin"
        raw_grids = np.fromfile(grid_p, dtype=np.float32).reshape(6, 4, MAX_WAVES, MAP_CH, MAP_H, MAP_W)
        grids_sym0 = np.ascontiguousarray(raw_grids[:, 0]).reshape(6 * MAX_WAVES, MAP_CH, MAP_H, MAP_W)
        map_grids_train = torch.from_numpy(grids_sym0).to(train_dev)
        map_grids_roll = torch.from_numpy(grids_sym0).to(roll_dev) if accel.is_hybrid else map_grids_train

        maps = sorted(glob.glob(str(wd / "kit/maps/*.txt")))
        if args.map_weight_mode == "antifall":
            weighted_maps = maps + [m for m in maps if ("icefloes" in m or "twinlakes" in m or "yinyang" in m or "stonecircle" in m)]
        else:
            weighted_maps = maps + [m for m in maps if ("stonecircle" in m or "icefloes" in m or "yinyang" in m)]

        lib = ctypes.CDLL(str(so_path))
        lib.storm_init.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_uint64]
        lib.storm_init.restype = ctypes.c_int
        lib.storm_register_plugin.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
        lib.storm_register_plugin.restype = ctypes.c_int
        lib.storm_set_shaping.argtypes = [ctypes.c_float]
        pf = ctypes.POINTER(ctypes.c_float); pi = ctypes.POINTER(ctypes.c_int32); pu = ctypes.POINTER(ctypes.c_uint8)
        lib.storm_reset_all.argtypes = [pi, pi, pf, pf, pf, pf, pf, pf, pi, pu, pu, pf]
        lib.storm_step.argtypes = [pi, pi, pi, pi, pi, pf, pf, pf, pf, pf, pf, pi, pu, pu, pf, pf, pu, pi]

        n_envs = args.n_envs
        rc = lib.storm_init(n_envs, ";".join(weighted_maps).encode("utf-8"), int(args.seed))
        assert rc > 0

        mode_meta = {}
        tier_modes = {0: [], 1: [], 2: [], 3: []}
        for pl in clean_plugins:
            pidx = lib.storm_register_plugin(pl["name"].encode("utf-8"), pl["so"].encode("utf-8"))
            assert pidx >= 0, f"Failed to register clean plugin {pl['name']}"
            mid = 10 + pidx
            mode_meta[mid] = {"name": pl["name"], "tier": pl["tier"], "ms": pl["ms"]}
            tier_modes[pl["tier"]].append(mid)
        for sid, sname in (
            (1, "scr_aggro"), (2, "scr_kick"), (3, "scr_parry"),
            (4, "scr_melee"), (5, "scr_recall"), (6, "scr_zerodash"), (7, "scr_barrage"),
        ):
            mode_meta[sid] = {"name": sname, "tier": -1, "ms": 5.0}
        ALL_MODES = list(mode_meta.keys())

        anchor_paths = [Path(x.strip()) for x in args.fixed_anchors.split(",") if x.strip() and Path(x.strip()).exists()]
        anchor_pool = [
            {"name": p.stem, "style_cls": anchor_name_to_style_class(p.stem), "sd": load_model_sd(p), "w": 1.0, "g": 2.0}
            for p in anchor_paths
        ]
        eff_anc_frac = args.anchor_frac if anchor_pool else 0.0

        stream_alloc = compute_stream_allocation(n_envs, args.sp_frac, args.pfsp_frac, eff_anc_frac, args.max_self_frac)
        n_sp = stream_alloc["n_sp"]
        n_pfsp = stream_alloc["n_pfsp"]
        n_pfsp_cnt = stream_alloc["n_pfsp_cnt"]
        n_anc_end = stream_alloc["n_anc_end"]
        n_anc_cnt = stream_alloc["n_anc_cnt"]
        n_streams = stream_alloc["n_streams"]

        opp_modes = np.zeros(n_envs, dtype=np.int32)
        hero_seats = np.array([i & 1 for i in range(n_envs)], dtype=np.int32)

        def apply_fulltier_pfsp(w_map, g_map):
            n_opp = n_envs - n_anc_end
            if n_opp <= 0:
                return
            # 拉高 Tier-3 锐利外敌占比 (25% -> 34%)，防过度内卷影子池导致 duet791/快攻流退化
            # Boost Tier-3 sharp external opponent share (25% -> 34%) to prevent shadow-pool overfitting
            n_scr = max(18, int(round(n_opp * 0.14)))
            n_t0 = max(14, int(round(n_opp * 0.13)))
            n_t1 = max(18, int(round(n_opp * 0.16)))
            n_t2 = max(24, int(round(n_opp * 0.23)))
            n_t3 = max(24, n_opp - n_scr - n_t0 - n_t1 - n_t2)

            slots = []
            # Balance pit-kick(2), wall-recall(5), barrage(7), active-parry(3), pure-melee(4), zerodash(6)
            scr_pat = [5, 2, 7, 3, 5, 2, 4, 6, 7, 1]
            slots.extend(scr_pat[j % len(scr_pat)] for j in range(n_scr))

            def alloc_tier(m_list, budget, min_each=1, default_wr=0.55):
                if not m_list or budget <= 0:
                    return []
                caps = {m: plugin_slot_cap(float(mode_meta[m]["ms"]), budget) for m in m_list}
                wts = [(((1.0 - ((w_map[m] / g_map[m]) if g_map[m] >= 10 else default_wr)) ** 1.5) + 0.14) for m in m_list]
                counts = {m: min(min_each, caps[m]) for m in m_list}
                rem = budget - sum(counts.values())
                while rem > 0:
                    elig = [(m, w) for m, w in zip(m_list, wts) if counts[m] < caps[m]]
                    if not elig:
                        break
                    sw = sum(w for _, w in elig)
                    progressed = False
                    for m, w in elig:
                        add = min(caps[m] - counts[m], max(1, int(round(rem * w / sw))))
                        if rem <= 0:
                            break
                        add = min(add, rem)
                        counts[m] += add
                        rem -= add
                        progressed = True
                    if not progressed:
                        break
                out = []
                for m in m_list:
                    out.extend([m] * counts[m])
                return out

            slots.extend(alloc_tier(tier_modes[0], n_t0, min_each=2, default_wr=0.65))
            slots.extend(alloc_tier(tier_modes[1], n_t1, min_each=2, default_wr=0.55))
            slots.extend(alloc_tier(tier_modes[2], n_t2, min_each=2, default_wr=0.50))
            slots.extend(alloc_tier(tier_modes[3], n_t3, min_each=3, default_wr=0.45))

            for idx_o, env_i in enumerate(range(n_anc_end, n_envs)):
                opp_modes[env_i] = slots[idx_o % len(slots)]

        apply_fulltier_pfsp({m: 0.0 for m in ALL_MODES}, {m: 0.0 for m in ALL_MODES})
        # active_opp_modes 仅在 done_np[i] 发生且 C++ 重置槽位时同步，杜绝半局重排污染标签与 cw/cg
        # Sync active_opp_modes only when done_np[i] resets the C++ slot so mid-episode reassignments never taint labels/cw/cg
        active_opp_modes = opp_modes.copy()

        gf_np = np.zeros((n_envs, 2, GLOBAL_DIM), dtype=np.float32)
        mv_np = np.zeros((n_envs, 2, N_MOVE, D_MOVE), dtype=np.float32)
        th_np = np.zeros((n_envs, 2, N_THROW, D_THROW), dtype=np.float32)
        ml_np = np.zeros((n_envs, 2, N_MELEE, D_MELEE), dtype=np.float32)
        da_np = np.zeros((n_envs, 2, N_DASH, D_DASH), dtype=np.float32)
        prof_np = np.zeros((n_envs, 2, OPP_PROF_DIM), dtype=np.float32)
        meta_np = np.zeros((n_envs, 2, 6), dtype=np.int32)
        am_np = np.zeros((n_envs, 2, N_ACT), dtype=np.uint8)
        ma_np = np.zeros((n_envs, 2, N_ACT), dtype=np.uint8)
        priv_np = np.zeros((n_envs, 2, PRIV_DIM), dtype=np.float32)
        rew_np = np.zeros((n_envs, 2), dtype=np.float32)
        done_np = np.zeros((n_envs,), dtype=np.uint8)
        info_np = np.zeros((n_envs, 8), dtype=np.int32)

        lib.storm_reset_all(
            opp_modes.ctypes.data_as(pi), hero_seats.ctypes.data_as(pi),
            gf_np.ctypes.data_as(pf), mv_np.ctypes.data_as(pf), th_np.ctypes.data_as(pf),
            ml_np.ctypes.data_as(pf), da_np.ctypes.data_as(pf), prof_np.ctypes.data_as(pf),
            meta_np.ctypes.data_as(pi), am_np.ctypes.data_as(pu), ma_np.ctypes.data_as(pu),
            priv_np.ctypes.data_as(pf),
        )

        init_sd = load_model_sd(args.init_ckpt)
        ref_path = args.ref_ckpt if args.ref_ckpt else args.init_ckpt
        ref_sd = load_model_sd(ref_path)

        # ref_model 统一使用 StormNetV9FineDyn，V9 权重完整加载 style_*，V8 权重无损热启，防止 kl_ref 截断扼杀 style_*
        # Use full StormNetV9FineDyn for ref_model (full V9 load or lossless V8 load) so kl_ref never strips/crushes style_*
        ref_model = StormNetV9FineDyn().to(train_dev)
        ref_is_v9 = load_v9_compatible_sd(ref_model, ref_sd)
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)
        if accel.is_hybrid:
            roll_ref_model = StormNetV9FineDyn().to(roll_dev)
            load_v9_compatible_sd(roll_ref_model, ref_sd)
            roll_ref_model.eval()
            for p in roll_ref_model.parameters():
                p.requires_grad_(False)
        else:
            roll_ref_model = ref_model

        model = StormNetV9FineDyn().to(train_dev)
        resume_p = Path(args.resume_ckpt) if args.resume_ckpt else (out_dir / "ckpt_latest.pt")
        resumed = None
        if resume_p.exists() and args.smoke_updates == 0:
            resumed = torch.load(resume_p, map_location="cpu", weights_only=False)
            model.load_state_dict(resumed["model"], strict=True)
            print(f"[{args.run_name}] Auto-resumed V9 from {resume_p} (steps={resumed.get('steps', 0):,})", flush=True)
        elif load_v9_compatible_sd(model, init_sd):
            print(f"[{args.run_name}] Loaded V9 init {args.init_ckpt} | KL-ref={ref_path} (ref_v9={ref_is_v9})", flush=True)
        else:
            print(f"[{args.run_name}] Losslessly warm-started V9FineDyn from V8 {args.init_ckpt} | KL-ref={ref_path} (ref_v9={ref_is_v9})", flush=True)

        if accel.is_hybrid:
            roll_model = StormNetV9FineDyn().to(roll_dev)
            accel.sync_model_to_rollout(model, roll_model)
        else:
            roll_model = model

        ema_sd = clone_sd(resumed["ema"] if (resumed and "ema" in resumed) else model.state_dict())
        opp_net = StormNetV9FineDyn().to(roll_dev)
        snap_pool = [{"sd": clone_sd(model.state_dict()), "w": 1.0, "g": 2.0}]
        cur_snap = 0
        if resumed and isinstance(resumed.get("snap_pool"), list) and len(resumed["snap_pool"]) > 0:
            restored_snaps = [
                {"sd": clone_sd(s["sd"]), "w": float(s.get("w", 1.0)), "g": float(s.get("g", 2.0))}
                for s in resumed["snap_pool"]
                if isinstance(s, dict) and "sd" in s
            ]
            if restored_snaps:
                snap_pool = restored_snaps
                cur_snap = min(max(0, int(resumed.get("cur_snap", 0))), len(snap_pool) - 1)
        opp_net.load_state_dict(snap_pool[cur_snap]["sd"]); opp_net.eval()

        # anc_net 统一使用 StormNetV9FineDyn，完整保留 V9 Anchor 的 style_* 慢风格能力，同时兼容 V8 Anchor
        # Use full StormNetV9FineDyn for anc_net so V9 anchors retain their style_* dynamics while V8 anchors load losslessly
        anc_net = StormNetV9FineDyn().to(roll_dev) if anchor_pool else None
        cur_anc = 0
        if resumed and isinstance(resumed.get("anchor_stats"), list) and anchor_pool:
            ast_map = {str(x["name"]): x for x in resumed["anchor_stats"] if isinstance(x, dict) and "name" in x}
            for a in anchor_pool:
                if a["name"] in ast_map:
                    a["w"] = float(ast_map[a["name"]].get("w", a["w"]))
                    a["g"] = float(ast_map[a["name"]].get("g", a["g"]))
        if anc_net is not None:
            load_v9_compatible_sd(anc_net, anchor_pool[0]["sd"]); anc_net.eval()

        base_params = [p for n, p in model.named_parameters() if not any(n.startswith(px) for px in ("dyn_", "style_", "aux_", "obs_v", "c_"))]
        dyn_params = [p for n, p in model.named_parameters() if any(n.startswith(px) for px in ("dyn_", "aux_opp", "obs_v", "c_"))]
        style_params = [p for n, p in model.named_parameters() if n.startswith("style_") or n.startswith("aux_style_")]
        opt = accel.make_adamw([
            {"params": base_params, "lr": args.lr_base, "weight_decay": 1e-4},
            {"params": dyn_params, "lr": args.lr_dyn, "weight_decay": 1e-4},
            {"params": style_params, "lr": args.lr_style, "weight_decay": 1e-4},
        ])
        if resumed and "opt" in resumed:
            try:
                opt.load_state_dict(resumed["opt"])
            except Exception as oe:
                print(f"[{args.run_name}][warn] opt restore skipped: {oe}", flush=True)

        s_env = np.empty(n_streams, dtype=np.int64); s_seat = np.empty(n_streams, dtype=np.int64)
        k = 0
        for i in range(n_sp):
            s_env[k], s_seat[k] = i, 0; k += 1
            s_env[k], s_seat[k] = i, 1; k += 1
        for i in range(n_sp, n_envs):
            s_env[k], s_seat[k] = i, hero_seats[i]; k += 1

        # 追踪 PFSP/Anchor 槽位是否处于“干净整局”（换对手后在途半局置 False，不污染账本与流派分类监督）
        # Track clean full episodes for PFSP/Anchor slots (mid-episode swaps set False so stats/style loss stay untainted)
        pfsp_ep_clean = np.ones(max(1, n_pfsp_cnt), dtype=bool)
        anc_ep_clean = np.ones(max(1, n_anc_cnt), dtype=bool)

        def compute_stream_style_ids(cur_anc_idx: int) -> np.ndarray:
            out = np.zeros(n_streams, dtype=np.int64)
            anc_cls = anchor_pool[cur_anc_idx]["style_cls"] if anchor_pool else 6
            for idx_s in range(n_streams):
                ei = int(s_env[idx_s])
                if ei < n_pfsp:
                    out[idx_s] = 0
                elif ei < n_anc_end:
                    # 换 Anchor 后的在途半局标 -100（ignore_index），避免旧对手轨迹错贴新流派标签
                    # Mask mid-episode swapped anchor steps as -100 (ignore_index) to avoid mislabeled style supervision
                    out[idx_s] = anc_cls if anc_ep_clean[ei - n_pfsp] else -100
                else:
                    out[idx_s] = opp_mode_to_style_class(int(active_opp_modes[ei]), mode_meta)
            return out

        T = args.rollout_len
        n_chunks_per_stream = T // CHUNK_LEN
        frames_per_upd = T * n_streams
        start_steps = int(resumed.get("steps", 0)) if resumed else 0
        start_upd = int(start_steps // frames_per_upd) if start_steps > 0 else 0
        total_updates = args.smoke_updates if args.smoke_updates > 0 else int(math.ceil(args.target_steps / frames_per_upd))
        stage2_step = int(args.target_steps * 0.65)

        milestones_m = sorted({int(x.strip()) for x in args.milestones.split(",") if x.strip()})
        milestones = [m * 1_000_000 for m in milestones_m if m * 1_000_000 <= args.target_steps]
        if not milestones or milestones[-1] < args.target_steps:
            milestones.append(args.target_steps)
        next_ms_idx = 0
        while next_ms_idx < len(milestones) and milestones[next_ms_idx] <= start_steps:
            next_ms_idx += 1
        roll_save_steps = max(500_000, int(round(args.roll_save_m * 1_000_000)))
        next_save_step = ((start_steps // roll_save_steps) + 1) * roll_save_steps

        feat_dtype = accel.feat_dtype
        roll_feat_dtype = torch.float32 if accel.is_hybrid else feat_dtype
        scaler = accel.make_scaler()

        g_gf_b = torch.empty((T, n_streams, GLOBAL_DIM), device=roll_dev, dtype=roll_feat_dtype)
        g_mv_b = torch.empty((T, n_streams, N_MOVE, D_MOVE), device=roll_dev, dtype=roll_feat_dtype)
        g_th_b = torch.empty((T, n_streams, N_THROW, D_THROW), device=roll_dev, dtype=roll_feat_dtype)
        g_ml_b = torch.empty((T, n_streams, N_MELEE, D_MELEE), device=roll_dev, dtype=roll_feat_dtype)
        g_da_b = torch.empty((T, n_streams, N_DASH, D_DASH), device=roll_dev, dtype=roll_feat_dtype)
        g_prof_b = torch.empty((T, n_streams, OPP_PROF_DIM), device=roll_dev, dtype=roll_feat_dtype)
        g_mt_b = torch.empty((T, n_streams, 6), device=roll_dev, dtype=torch.long)
        g_am_b = torch.empty((T, n_streams, N_ACT), device=roll_dev, dtype=torch.uint8)
        g_ma_b = torch.empty((T, n_streams, N_ACT), device=roll_dev, dtype=torch.uint8)
        g_pr_b = torch.empty((T, n_streams, PRIV_DIM), device=roll_dev, dtype=roll_feat_dtype)
        g_sty_b = torch.empty((T, n_streams), device=roll_dev, dtype=torch.long)
        g_ac_b = torch.empty((T, n_streams), device=roll_dev, dtype=torch.long)
        g_amv_b = torch.empty((T, n_streams), device=roll_dev, dtype=torch.long)
        g_aim_b = torch.empty((T, n_streams), device=roll_dev, dtype=torch.long)
        g_lp_b = torch.empty((T, n_streams), device=roll_dev, dtype=torch.float32)
        g_val_b = torch.empty((T, n_streams), device=roll_dev, dtype=torch.float32)
        g_rew_b = torch.empty((T, n_streams), device=roll_dev, dtype=torch.float32)
        g_done_b = torch.empty((T, n_streams), device=roll_dev, dtype=torch.float32)
        g_done_prev_b = torch.empty((T, n_streams), device=roll_dev, dtype=torch.float32)
        g_h0_b = torch.empty((n_chunks_per_stream, n_streams, DYN_H), device=roll_dev, dtype=torch.float32)
        g_s0_b = torch.empty((n_chunks_per_stream, n_streams, STYLE_H), device=roll_dev, dtype=torch.float32)
        g_href0_b = torch.empty((n_chunks_per_stream, n_streams, DYN_H), device=roll_dev, dtype=torch.float32)
        g_sref0_b = torch.empty((n_chunks_per_stream, n_streams, STYLE_H), device=roll_dev, dtype=torch.float32)

        h_cur = torch.zeros((n_streams, DYN_H), device=roll_dev, dtype=torch.float32)
        s_cur = torch.zeros((n_streams, STYLE_H), device=roll_dev, dtype=torch.float32)
        h_ref = torch.zeros((n_streams, DYN_H), device=roll_dev, dtype=torch.float32)
        s_ref = torch.zeros((n_streams, STYLE_H), device=roll_dev, dtype=torch.float32)
        prev_done_cur = torch.ones((n_streams,), device=roll_dev, dtype=torch.float32)
        h_opp = torch.zeros((max(1, n_pfsp_cnt), DYN_H), device=roll_dev, dtype=torch.float32)
        s_opp = torch.zeros((max(1, n_pfsp_cnt), STYLE_H), device=roll_dev, dtype=torch.float32)
        h_anc = torch.zeros((max(1, n_anc_cnt), DYN_H), device=roll_dev, dtype=torch.float32)
        s_anc = torch.zeros((max(1, n_anc_cnt), STYLE_H), device=roll_dev, dtype=torch.float32)

        in_a = np.zeros((n_envs, 2), dtype=np.int32); in_m = np.zeros((n_envs, 2), dtype=np.int32); in_ai = np.zeros((n_envs, 2), dtype=np.int32)
        pe = np.arange(n_sp, n_pfsp); ps = 1 - hero_seats[pe]
        ae = np.arange(n_pfsp, n_anc_end); a_s = 1 - hero_seats[ae]

        cw = {m: 0.0 for m in ALL_MODES}; cg = {m: 0.0 for m in ALL_MODES}
        if resumed and isinstance(resumed.get("cw"), dict) and isinstance(resumed.get("cg"), dict):
            for m in ALL_MODES:
                if m in resumed["cw"] or str(m) in resumed["cw"]:
                    cw[m] = float(resumed["cw"].get(m, resumed["cw"].get(str(m), 0.0)))
                if m in resumed["cg"] or str(m) in resumed["cg"]:
                    cg[m] = float(resumed["cg"].get(m, resumed["cg"].get(str(m), 0.0)))
        ep_blk_sum = ep_pko_sum = ep_rko_sum = ep_sf_sum = ep_kf_sum = ep_cnt_sum = 0
        best_score = float(resumed.get("best_score", -999.0)) if resumed else -999.0
        best_ckpt_path = out_dir / "storm_best.pt"
        top_ckpts: list[tuple[float, float, str, dict[str, torch.Tensor]]] = []
        if resumed and isinstance(resumed.get("top_ckpts"), list):
            for item in resumed["top_ckpts"]:
                if isinstance(item, dict) and "sd" in item:
                    top_ckpts.append((float(item["guarded_comp"]), float(item["hi_wr"]), str(item["tag"]), clone_sd(item["sd"])))
                elif isinstance(item, (list, tuple)) and len(item) == 4:
                    top_ckpts.append((float(item[0]), float(item[1]), str(item[2]), clone_sd(item[3])))
            top_ckpts.sort(key=lambda x: -x[0])
            top_ckpts = top_ckpts[:4]
        eval_history = list(resumed.get("eval_history", [])) if resumed else []
        hi_drop_streak = int(resumed.get("hi_drop_streak", 0)) if resumed else 0
        next_snap_step = start_steps + 2_000_000
        t0 = time.time()

        with torch.no_grad(), accel.autocast_train():
            ref_mf_bank, ref_mm_bank = ref_model.compute_map_bank(map_grids_train)
        if accel.is_hybrid:
            with torch.no_grad():
                roll_ref_mf_bank, roll_ref_mm_bank = roll_ref_model.compute_map_bank(map_grids_roll)
        else:
            roll_ref_mf_bank, roll_ref_mm_bank = ref_mf_bank, ref_mm_bank
        accel.sync()

        print(
            f"[{args.run_name}] START V9FineDyn [{accel.device_label}] target={args.target_steps/1e6:.1f}M (upd {start_upd+1}..{total_updates} x {frames_per_upd:,}) "
            f"| envs={n_envs} (SP={n_sp}, PFSP={n_pfsp_cnt}, ANC={n_anc_cnt}[{len(anchor_pool)}], OPP={n_envs-n_anc_end}, plugins={len(clean_plugins)}) "
            f"| streams={n_streams} (SP={stream_alloc['sp_stream_pct']:.1f}% / PFSP={stream_alloc['pfsp_stream_pct']:.1f}% / ANC={stream_alloc['anc_stream_pct']:.1f}% / OPP={stream_alloc['opp_stream_pct']:.1f}%, self={100.0*stream_alloc['real_self_frac']:.1f}%<={100.0*args.max_self_frac:.1f}%) "
            f"| lr=({args.lr_base:.1e}/{args.lr_dyn:.1e}/{args.lr_style:.1e}) kl={args.kl_anchor} style_cls={args.style_cls_coef} inv_temp={args.inv_temp}",
            flush=True,
        )
        if anchor_pool:
            print(f"  Anchors: {[(a['name'], a['style_cls']) for a in anchor_pool]}", flush=True)

        # 自动测 0M 基线并作为退化比对锚点（仅非烟测且全新启动时跑一次，约 25s）
        # Auto-measure 0M baseline on fresh runs so every milestone checks relative regression against init
        reg_baseline = resumed.get("reg_baseline") if (resumed and isinstance(resumed.get("reg_baseline"), dict)) else None
        reg_peak: dict[str, float] = {}
        if resumed and isinstance(resumed.get("reg_peak"), dict):
            for pk, pv in resumed["reg_peak"].items():
                reg_peak[str(pk)] = float(pv)
        for prev_r in eval_history:
            if reg_baseline is None and prev_r.get("tag") == "0M_baseline":
                reg_baseline = prev_r
            update_reg_peak(reg_peak, prev_r)
        if args.smoke_updates == 0 and start_steps == 0 and reg_baseline is None:
            b_cpp = out_dir / "av_eclogite_0M_baseline.cpp"
            bm = StormNetV9FineDyn(); bm.load_state_dict(clone_sd(model.state_dict())); bm.eval()
            export_v9_finedyn_cpp(bm, feat_hpp, b_cpp, inv_temp=args.inv_temp, tag=args.tag_name)
            reg_baseline = eval_fulltier_gate(
                f"{args.run_name}_0M_base", b_cpp, wd, held_bins,
                seeds_unseen=(921,), seeds_hi=(901, 902), workers=args.eval_workers, max_ms_limit=8.5,
            )
            reg_baseline["tag"] = "0M_baseline"; reg_baseline["steps"] = 0
            b_al, b_pen = check_regression_alerts(reg_baseline)
            reg_baseline["reg_alerts"] = b_al; reg_baseline["reg_penalty"] = b_pen
            reg_baseline["guarded_comp"] = round(reg_baseline["comp"] - b_pen, 2)
            eval_history.append(reg_baseline)
            update_reg_peak(reg_peak, reg_baseline)
            print(f"[{args.run_name}][BASE-0M] comp={reg_baseline['comp']:.2f} guarded={reg_baseline['guarded_comp']:.2f} duet={reg_baseline['duet793_wr']:.1f}% OPP_BLK={reg_baseline['opp_blk_per_game']:.2f}/g CUT={reg_baseline['cut_per_game']:.2f}/g falls={reg_baseline['falls_pct']:.1f}% alerts={b_al}", flush=True)

        stream_sty_np = compute_stream_style_ids(cur_anc)
        stream_sty_roll = torch.from_numpy(stream_sty_np).to(roll_dev, non_blocking=nb_roll)

        for upd in range(start_upd + 1, total_updates + 1):
            cur_steps = upd * frames_per_upd
            if cur_steps >= stage2_step and cur_steps - frames_per_upd < stage2_step:
                print(f"\n[{args.run_name}] >>> ENTER STAGE F2 at {cur_steps/1e6:.2f}M <<<", flush=True)

            stg, sh, lr_b, lr_d, lr_s, ent_coef, kl_anc, clip_eps = compute_stage_hparams(
                cur_steps, args.target_steps, stage2_step, args.lr_base, args.lr_dyn, args.lr_style, args.kl_anchor
            )
            lib.storm_set_shaping(ctypes.c_float(sh))
            opt.param_groups[0]["lr"] = lr_b
            opt.param_groups[1]["lr"] = lr_d
            opt.param_groups[2]["lr"] = lr_s

            if upd % 5 == 1 and n_pfsp_cnt > 0 and snap_pool:
                probs = np.array([(1.0 - s["w"] / s["g"]) ** 2.0 + 0.08 for s in snap_pool])
                probs /= probs.sum()
                new_snap = int(np.random.choice(len(snap_pool), p=probs))
                if new_snap != cur_snap:
                    cur_snap = new_snap
                    opp_net.load_state_dict(snap_pool[cur_snap]["sd"]); opp_net.eval()
                    h_opp.zero_(); s_opp.zero_()
                    # 仅在新开整局才记入新快照战绩，过滤切换时在途半局
                    # Mark in-flight PFSP episodes dirty so only clean full games update the new snapshot's stats
                    pfsp_ep_clean[:] = False

            if upd % 3 == 1 and n_anc_cnt > 0 and anchor_pool and anc_net is not None:
                aprobs = np.array([(1.0 - a["w"] / a["g"]) ** 1.5 + 0.14 for a in anchor_pool])
                aprobs /= aprobs.sum()
                new_anc = int(np.random.choice(len(anchor_pool), p=aprobs))
                if new_anc != cur_anc:
                    cur_anc = new_anc
                    load_v9_compatible_sd(anc_net, anchor_pool[cur_anc]["sd"]); anc_net.eval()
                    h_anc.zero_(); s_anc.zero_()
                    # 切 Anchor 后标记在途半局为非干净，屏蔽其流派标签并跳过半局记账
                    # Mark in-flight anchor episodes dirty to mask style labels (-100) and skip partial-game accounting
                    anc_ep_clean[:] = False
                    stream_sty_np = compute_stream_style_ids(cur_anc)
                    stream_sty_roll.copy_(torch.from_numpy(stream_sty_np), non_blocking=nb_roll)

            t_roll_0 = time.time()
            roll_model.eval()
            with torch.inference_mode():
                with accel.autocast_rollout():
                    map_flat, map_mean = roll_model.compute_map_bank(map_grids_roll)
                    opp_flat, opp_mean = opp_net.compute_map_bank(map_grids_roll)
                    anc_flat, anc_mean = anc_net.compute_map_bank(map_grids_roll) if anc_net is not None else (None, None)
                for t in range(T):
                    mask_keep = (1.0 - prev_done_cur).unsqueeze(-1)
                    h_cur.mul_(mask_keep)
                    s_cur.mul_(mask_keep)
                    h_ref.mul_(mask_keep)
                    s_ref.mul_(mask_keep)
                    if t % CHUNK_LEN == 0:
                        g_h0_b[t // CHUNK_LEN].copy_(h_cur)
                        g_s0_b[t // CHUNK_LEN].copy_(s_cur)
                        g_href0_b[t // CHUNK_LEN].copy_(h_ref)
                        g_sref0_b[t // CHUNK_LEN].copy_(s_ref)
                    g_done_prev_b[t].copy_(prev_done_cur)
                    g_sty_b[t].copy_(stream_sty_roll)

                    gf_t = torch.from_numpy(gf_np[s_env, s_seat]).to(roll_dev, dtype=roll_feat_dtype, non_blocking=nb_roll)
                    mv_t = torch.from_numpy(mv_np[s_env, s_seat]).to(roll_dev, dtype=roll_feat_dtype, non_blocking=nb_roll)
                    th_t = torch.from_numpy(th_np[s_env, s_seat]).to(roll_dev, dtype=roll_feat_dtype, non_blocking=nb_roll)
                    ml_t = torch.from_numpy(ml_np[s_env, s_seat]).to(roll_dev, dtype=roll_feat_dtype, non_blocking=nb_roll)
                    da_t = torch.from_numpy(da_np[s_env, s_seat]).to(roll_dev, dtype=roll_feat_dtype, non_blocking=nb_roll)
                    prof_t = torch.from_numpy(prof_np[s_env, s_seat]).to(roll_dev, dtype=roll_feat_dtype, non_blocking=nb_roll)
                    mt_t = torch.from_numpy(meta_np[s_env, s_seat]).to(roll_dev, dtype=torch.long, non_blocking=nb_roll)
                    am_t = torch.from_numpy(am_np[s_env, s_seat]).to(roll_dev, non_blocking=nb_roll)
                    ma_t = torch.from_numpy(ma_np[s_env, s_seat]).to(roll_dev, non_blocking=nb_roll)
                    pr_t = torch.from_numpy(priv_np[s_env, s_seat]).to(roll_dev, dtype=roll_feat_dtype, non_blocking=nb_roll)
                    g_gf_b[t] = gf_t; g_mv_b[t] = mv_t; g_th_b[t] = th_t; g_ml_b[t] = ml_t; g_da_b[t] = da_t
                    g_prof_b[t] = prof_t; g_mt_b[t] = mt_t; g_am_b[t] = am_t; g_ma_b[t] = ma_t; g_pr_b[t] = pr_t

                    gids = mt_t[:, 4] * MAX_WAVES + mt_t[:, 5].clamp(0, MAX_WAVES - 1)
                    with accel.autocast_rollout():
                        mctx = roll_model.extract_map_ctx(map_flat, map_mean, gids, mt_t[:, 0:4])
                        sa, smv, saim, slp, sval, h_next, s_next = roll_model.sample_and_value_v9(
                            gf_t, mctx, mv_t, th_t, ml_t, da_t, prof_t, am_t, ma_t, h_cur, s_cur, pr_t, deterministic=False
                        )
                        rmctx = roll_ref_model.extract_map_ctx(roll_ref_mf_bank, roll_ref_mm_bank, gids, mt_t[:, 0:4])
                        h_ref_next, s_ref_next = step_ref_hidden(
                            roll_ref_model, gf_t, rmctx, mv_t, th_t, ml_t, da_t, prof_t, h_ref, s_ref
                        )
                    h_cur.copy_(h_next.float())
                    s_cur.copy_(s_next.float())
                    h_ref.copy_(h_ref_next)
                    s_ref.copy_(s_ref_next)
                    g_ac_b[t] = sa; g_amv_b[t] = smv; g_aim_b[t] = saim; g_lp_b[t] = slp.float(); g_val_b[t] = sval.float()
                    act3_t = torch.stack((sa, smv, saim), dim=1).to(torch.int32)

                    oact3_t = None
                    if n_pfsp_cnt > 0:
                        pmt = torch.from_numpy(meta_np[pe, ps]).to(roll_dev, dtype=torch.long, non_blocking=nb_roll)
                        pgids = pmt[:, 4] * MAX_WAVES + pmt[:, 5].clamp(0, MAX_WAVES - 1)
                        with accel.autocast_rollout():
                            pmctx = opp_net.extract_map_ctx(opp_flat, opp_mean, pgids, pmt[:, 0:4])
                            oa, omv, oaim, _, _, h_opp_n, s_opp_n = opp_net.sample_and_value_v9(
                                torch.from_numpy(gf_np[pe, ps]).to(roll_dev, dtype=roll_feat_dtype, non_blocking=nb_roll), pmctx,
                                torch.from_numpy(mv_np[pe, ps]).to(roll_dev, dtype=roll_feat_dtype, non_blocking=nb_roll),
                                torch.from_numpy(th_np[pe, ps]).to(roll_dev, dtype=roll_feat_dtype, non_blocking=nb_roll),
                                torch.from_numpy(ml_np[pe, ps]).to(roll_dev, dtype=roll_feat_dtype, non_blocking=nb_roll),
                                torch.from_numpy(da_np[pe, ps]).to(roll_dev, dtype=roll_feat_dtype, non_blocking=nb_roll),
                                torch.from_numpy(prof_np[pe, ps]).to(roll_dev, dtype=roll_feat_dtype, non_blocking=nb_roll),
                                torch.from_numpy(am_np[pe, ps]).to(roll_dev, non_blocking=nb_roll),
                                torch.from_numpy(ma_np[pe, ps]).to(roll_dev, non_blocking=nb_roll),
                                h_opp, s_opp, None, deterministic=False,
                            )
                        h_opp.copy_(h_opp_n.float()); s_opp.copy_(s_opp_n.float())
                        oact3_t = torch.stack((oa, omv, oaim), dim=1).to(torch.int32)

                    aact3_t = None
                    if n_anc_cnt > 0 and anc_net is not None:
                        amt = torch.from_numpy(meta_np[ae, a_s]).to(roll_dev, dtype=torch.long, non_blocking=nb_roll)
                        agids = amt[:, 4] * MAX_WAVES + amt[:, 5].clamp(0, MAX_WAVES - 1)
                        with accel.autocast_rollout():
                            amctx = anc_net.extract_map_ctx(anc_flat, anc_mean, agids, amt[:, 0:4])
                            aa, amv, aaim, _, _, h_anc_n, s_anc_n = anc_net.sample_and_value_v9(
                                torch.from_numpy(gf_np[ae, a_s]).to(roll_dev, dtype=roll_feat_dtype, non_blocking=nb_roll), amctx,
                                torch.from_numpy(mv_np[ae, a_s]).to(roll_dev, dtype=roll_feat_dtype, non_blocking=nb_roll),
                                torch.from_numpy(th_np[ae, a_s]).to(roll_dev, dtype=roll_feat_dtype, non_blocking=nb_roll),
                                torch.from_numpy(ml_np[ae, a_s]).to(roll_dev, dtype=roll_feat_dtype, non_blocking=nb_roll),
                                torch.from_numpy(da_np[ae, a_s]).to(roll_dev, dtype=roll_feat_dtype, non_blocking=nb_roll),
                                torch.from_numpy(prof_np[ae, a_s]).to(roll_dev, dtype=roll_feat_dtype, non_blocking=nb_roll),
                                torch.from_numpy(am_np[ae, a_s]).to(roll_dev, non_blocking=nb_roll),
                                torch.from_numpy(ma_np[ae, a_s]).to(roll_dev, non_blocking=nb_roll),
                                h_anc, s_anc, None, deterministic=False,
                            )
                        h_anc.copy_(h_anc_n.float()); s_anc.copy_(s_anc_n.float())
                        aact3_t = torch.stack((aa, amv, aaim), dim=1).to(torch.int32)

                    # 合并 hero/PFSP/anchor 动作后统一同步拉回 CPU，把 tpu_full 每步同步压至 1 次
                    # Batch all three action pullbacks together so tpu_full does 1 Host-TPU sync per tick instead of 3
                    accel.sync_rollout()
                    act3 = act3_t.cpu().numpy()
                    in_a[s_env, s_seat] = act3[:, 0]; in_m[s_env, s_seat] = act3[:, 1]; in_ai[s_env, s_seat] = act3[:, 2]
                    if oact3_t is not None:
                        oact3 = oact3_t.cpu().numpy()
                        in_a[pe, ps] = oact3[:, 0]; in_m[pe, ps] = oact3[:, 1]; in_ai[pe, ps] = oact3[:, 2]
                    if aact3_t is not None:
                        aact3 = aact3_t.cpu().numpy()
                        in_a[ae, a_s] = aact3[:, 0]; in_m[ae, a_s] = aact3[:, 1]; in_ai[ae, a_s] = aact3[:, 2]

                    lib.storm_step(
                        in_a.ctypes.data_as(pi), in_m.ctypes.data_as(pi), in_ai.ctypes.data_as(pi),
                        opp_modes.ctypes.data_as(pi), hero_seats.ctypes.data_as(pi),
                        gf_np.ctypes.data_as(pf), mv_np.ctypes.data_as(pf), th_np.ctypes.data_as(pf),
                        ml_np.ctypes.data_as(pf), da_np.ctypes.data_as(pf), prof_np.ctypes.data_as(pf),
                        meta_np.ctypes.data_as(pi), am_np.ctypes.data_as(pu), ma_np.ctypes.data_as(pu),
                        priv_np.ctypes.data_as(pf), rew_np.ctypes.data_as(pf),
                        done_np.ctypes.data_as(pu), info_np.ctypes.data_as(pi),
                    )
                    g_rew_b[t].copy_(torch.from_numpy(rew_np[s_env, s_seat]), non_blocking=nb_roll)
                    dn_s = torch.from_numpy(done_np[s_env].astype(np.float32)).to(roll_dev, non_blocking=nb_roll)
                    g_done_b[t].copy_(dn_s)
                    prev_done_cur.copy_(dn_s)
                    if n_pfsp_cnt > 0:
                        dn_o = torch.from_numpy(done_np[pe].astype(np.float32)).to(roll_dev, non_blocking=nb_roll)
                        h_opp.mul_((1.0 - dn_o).unsqueeze(-1))
                        s_opp.mul_((1.0 - dn_o).unsqueeze(-1))
                    if n_anc_cnt > 0:
                        dn_a = torch.from_numpy(done_np[ae].astype(np.float32)).to(roll_dev, non_blocking=nb_roll)
                        h_anc.mul_((1.0 - dn_a).unsqueeze(-1))
                        s_anc.mul_((1.0 - dn_a).unsqueeze(-1))

                    sty_changed = False
                    for idx in np.nonzero(done_np)[0]:
                        w_out = int(info_np[idx, 0]); hs = int(hero_seats[idx])
                        sc = 1.0 if w_out == hs else (0.5 if w_out == -1 else 0.0)
                        ep_blk_sum += int(info_np[idx, 4])
                        ep_pko_sum += int(info_np[idx, 5])
                        ep_rko_sum += int(info_np[idx, 6])
                        ft = int(info_np[idx, 7])
                        if ft == 1:
                            ep_sf_sum += 1
                        elif ft == 2:
                            ep_kf_sum += 1
                        ep_cnt_sum += 1
                        if n_sp <= idx < n_pfsp:
                            p_i = int(idx - n_sp)
                            if pfsp_ep_clean[p_i]:
                                snap_pool[cur_snap]["w"] += sc; snap_pool[cur_snap]["g"] += 1.0
                            pfsp_ep_clean[p_i] = True
                        elif n_pfsp <= idx < n_anc_end:
                            a_i = int(idx - n_pfsp)
                            if anc_ep_clean[a_i]:
                                anchor_pool[cur_anc]["w"] += sc; anchor_pool[cur_anc]["g"] += 1.0
                            if not anc_ep_clean[a_i]:
                                anc_ep_clean[a_i] = True
                                stream_sty_np[n_sp + int(idx)] = anchor_pool[cur_anc]["style_cls"]
                                sty_changed = True
                        elif idx >= n_anc_end:
                            # 先按本局真实对手 active_opp_modes 记账，再同步 C++ reset_slot 启用的新 opp_modes
                            # Credit the completed episode to active_opp_modes, then sync to the newly reset opp_modes
                            cm = int(active_opp_modes[idx]); cw[cm] += sc; cg[cm] += 1.0
                            if active_opp_modes[idx] != opp_modes[idx]:
                                active_opp_modes[idx] = opp_modes[idx]
                                stream_sty_np[n_sp + int(idx)] = opp_mode_to_style_class(int(active_opp_modes[idx]), mode_meta)
                                sty_changed = True
                    if sty_changed:
                        stream_sty_roll.copy_(torch.from_numpy(stream_sty_np), non_blocking=nb_roll)

                h_boot = h_cur * (1.0 - prev_done_cur).unsqueeze(-1)
                s_boot = s_cur * (1.0 - prev_done_cur).unsqueeze(-1)
                mt_l = torch.from_numpy(meta_np[s_env, s_seat]).to(roll_dev, dtype=torch.long, non_blocking=nb_roll)
                gids_l = mt_l[:, 4] * MAX_WAVES + mt_l[:, 5].clamp(0, MAX_WAVES - 1)
                with accel.autocast_rollout():
                    mctx_l = roll_model.extract_map_ctx(map_flat, map_mean, gids_l, mt_l[:, 0:4])
                    _, _, _, _, nv_t, _, _ = roll_model.sample_and_value_v9(
                        torch.from_numpy(gf_np[s_env, s_seat]).to(roll_dev, dtype=roll_feat_dtype, non_blocking=nb_roll), mctx_l,
                        torch.from_numpy(mv_np[s_env, s_seat]).to(roll_dev, dtype=roll_feat_dtype, non_blocking=nb_roll),
                        torch.from_numpy(th_np[s_env, s_seat]).to(roll_dev, dtype=roll_feat_dtype, non_blocking=nb_roll),
                        torch.from_numpy(ml_np[s_env, s_seat]).to(roll_dev, dtype=roll_feat_dtype, non_blocking=nb_roll),
                        torch.from_numpy(da_np[s_env, s_seat]).to(roll_dev, dtype=roll_feat_dtype, non_blocking=nb_roll),
                        torch.from_numpy(prof_np[s_env, s_seat]).to(roll_dev, dtype=roll_feat_dtype, non_blocking=nb_roll),
                        torch.from_numpy(am_np[s_env, s_seat]).to(roll_dev, non_blocking=nb_roll),
                        torch.from_numpy(ma_np[s_env, s_seat]).to(roll_dev, non_blocking=nb_roll),
                        h_boot, s_boot, torch.from_numpy(priv_np[s_env, s_seat]).to(roll_dev, dtype=roll_feat_dtype, non_blocking=nb_roll),
                        deterministic=True,
                    )
                nv = nv_t.float()

            g_adv_b = torch.empty_like(g_rew_b)
            lg = torch.zeros(n_streams, device=roll_dev, dtype=torch.float32)
            for t in reversed(range(T)):
                nt = 1.0 - g_done_b[t]
                v_next = nv if t == T - 1 else g_val_b[t + 1]
                lg = (g_rew_b[t] + 0.995 * v_next * nt - g_val_b[t]) + 0.995 * 0.95 * nt * lg
                g_adv_b[t] = lg
            g_ret_b = g_adv_b + g_val_b
            g_adv_b = (g_adv_b - g_adv_b.mean()) / (g_adv_b.std() + 1e-8)

            C_TOT = n_chunks_per_stream * n_streams
            def to_chunks(x, cast_dtype=None):
                sh_tail = x.shape[2:]
                y = x.view(n_chunks_per_stream, CHUNK_LEN, n_streams, *sh_tail).permute(1, 0, 2, *range(3, 3 + len(sh_tail))).reshape(CHUNK_LEN, C_TOT, *sh_tail)
                if accel.is_hybrid:
                    return y.to(train_dev, dtype=cast_dtype) if cast_dtype is not None else y.to(train_dev)
                return y

            c_gf = to_chunks(g_gf_b, feat_dtype); c_mv = to_chunks(g_mv_b, feat_dtype); c_th = to_chunks(g_th_b, feat_dtype)
            c_ml = to_chunks(g_ml_b, feat_dtype); c_da = to_chunks(g_da_b, feat_dtype); c_prof = to_chunks(g_prof_b, feat_dtype)
            c_mt = to_chunks(g_mt_b); c_am = to_chunks(g_am_b); c_ma = to_chunks(g_ma_b)
            c_pr = to_chunks(g_pr_b, feat_dtype); c_sty = to_chunks(g_sty_b)
            c_ac = to_chunks(g_ac_b); c_amv = to_chunks(g_amv_b); c_aim = to_chunks(g_aim_b)
            c_olp = to_chunks(g_lp_b); c_oval = to_chunks(g_val_b); c_adv = to_chunks(g_adv_b)
            c_ret = to_chunks(g_ret_b); c_dp = to_chunks(g_done_prev_b)
            c_h0 = g_h0_b.reshape(C_TOT, DYN_H).to(train_dev) if accel.is_hybrid else g_h0_b.reshape(C_TOT, DYN_H)
            c_s0 = g_s0_b.reshape(C_TOT, STYLE_H).to(train_dev) if accel.is_hybrid else g_s0_b.reshape(C_TOT, STYLE_H)
            c_href0 = g_href0_b.reshape(C_TOT, DYN_H).to(train_dev) if accel.is_hybrid else g_href0_b.reshape(C_TOT, DYN_H)
            c_sref0 = g_sref0_b.reshape(C_TOT, STYLE_H).to(train_dev) if accel.is_hybrid else g_sref0_b.reshape(C_TOT, STYLE_H)
            roll_dt = time.time() - t_roll_0

            t_upd_0 = time.time()
            model.train()
            last_ent = last_kl = last_kl_ref = last_sacc = 0.0
            kl_stop = False
            for _ in range(args.ppo_epochs):
                if accel.is_xla:
                    perm = torch.from_numpy(np.random.permutation(C_TOT)).to(train_dev, dtype=torch.long)
                    perm = pad_indices_to_multiple(perm, args.mb_chunks)
                else:
                    perm = torch.randperm(C_TOT, device=train_dev)
                n_mb_total = int(perm.shape[0])
                mb_slices = build_mb_slices(n_mb_total, args.mb_chunks)
                ep_kl_sum_t = torch.zeros((), device=train_dev, dtype=torch.float32)
                last_ent_t = torch.zeros((), device=train_dev, dtype=torch.float32)
                last_kl_t = torch.zeros((), device=train_dev, dtype=torch.float32)
                last_kl_ref_t = torch.zeros((), device=train_dev, dtype=torch.float32)
                last_sacc_t = torch.zeros((), device=train_dev, dtype=torch.float32)
                n_mb_cnt = 0
                for mb_s, mb_e in mb_slices:
                    mb = perm[mb_s:mb_e]
                    B_mb = mb.shape[0]; L_mb = CHUNK_LEN; N_mb = L_mb * B_mb
                    mt_mb = c_mt[:, mb].reshape(N_mb, 6)
                    gids_mb = mt_mb[:, 4] * MAX_WAVES + mt_mb[:, 5].clamp(0, MAX_WAVES - 1)
                    ac4_mb = mt_mb[:, 0:4]

                    with torch.no_grad(), accel.autocast_train():
                        rmctx_mb = ref_model.extract_map_ctx(ref_mf_bank, ref_mm_bank, gids_mb, ac4_mb).view(L_mb, B_mb, -1)
                        rl_act, rl_mv, rl_th, rl_ml, rl_da = forward_ref_logits_seq(
                            ref_model, c_gf[:, mb], rmctx_mb, c_mv[:, mb], c_th[:, mb], c_ml[:, mb], c_da[:, mb],
                            c_prof[:, mb], c_am[:, mb], c_href0[mb], c_sref0[mb], c_dp[:, mb],
                        )

                    with accel.autocast_train():
                        mf_b, mm_b = model.compute_map_bank(map_grids_train)
                        mctx_mb = model.extract_map_ctx(mf_b, mm_b, gids_mb, ac4_mb).view(L_mb, B_mb, -1)
                        nlp, ent, val, obs_v, opp_pred, sty_logits, (nl_act, nl_mv, nl_th, nl_ml, nl_da) = model.evaluate_sequence_v9(
                            c_gf[:, mb], mctx_mb, c_mv[:, mb], c_th[:, mb], c_ml[:, mb], c_da[:, mb], c_prof[:, mb],
                            c_am[:, mb], c_ma[:, mb], c_pr[:, mb], c_ac[:, mb], c_amv[:, mb], c_aim[:, mb],
                            c_h0[mb], c_s0[mb], c_dp[:, mb],
                        )
                        t_oval = c_oval[:, mb].reshape(N_mb); t_ret = c_ret[:, mb].reshape(N_mb)
                        t_olp = c_olp[:, mb].reshape(N_mb); t_adv = c_adv[:, mb].reshape(N_mb)
                        t_ac = c_ac[:, mb].reshape(N_mb); t_ma = c_ma[:, mb].reshape(N_mb, N_ACT)
                        t_aux_tgt = c_pr[:, mb, :AUX_OPP_DIM].reshape(N_mb, AUX_OPP_DIM).float()
                        t_sty_tgt = c_sty[:, mb].reshape(N_mb)

                        idx_n = torch.arange(N_mb, device=train_dev)
                        mv_ok = t_ma[idx_n, t_ac].float()
                        kl_ref = (
                            cat_kl(rl_act, nl_act)
                            + mv_ok * cat_kl(rl_mv[idx_n, t_ac], nl_mv[idx_n, t_ac])
                            + (t_ac == 1).float() * cat_kl(rl_th, nl_th)
                            + (t_ac == 2).float() * cat_kl(rl_ml, nl_ml)
                            + (t_ac == 3).float() * cat_kl(rl_da, nl_da)
                        ).mean()

                        val_f = val.float()
                        obs_v_f = obs_v.float()
                        v_pred_clip = t_oval + (val_f - t_oval).clamp(-0.2, 0.2)
                        vf = 0.5 * torch.max((val_f - t_ret) ** 2, (v_pred_clip - t_ret) ** 2).mean()
                        ovf = 0.5 * ((obs_v_f - t_ret) ** 2).mean()
                        aux_l = F.smooth_l1_loss(opp_pred.float(), t_aux_tgt)
                        sty_l = F.cross_entropy(sty_logits, t_sty_tgt, ignore_index=-100)

                        log_ratio = (nlp - t_olp).clamp(-6.0, 6.0)
                        ratio = log_ratio.exp()
                        approx_kl_t = ((ratio - 1.0) - log_ratio).mean()
                        pg = -torch.min(ratio * t_adv, torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * t_adv).mean()
                        loss = (
                            pg + 0.5 * vf + 0.25 * ovf + 0.12 * aux_l + args.style_cls_coef * sty_l
                            - ent_coef * ent.mean()
                            + kl_anc * kl_ref
                        )

                    accel.backward_and_step(loss, opt, scaler, model, max_grad_norm=0.5)
                    # Minibatch 内仅累计设备标量，杜绝 XLA 每步 .item() 同步卡顿
                    # Accumulate scalar metrics on-device; fetch once at epoch end to keep XLA pipelined
                    with torch.no_grad():
                        ep_kl_sum_t = ep_kl_sum_t + approx_kl_t.detach().float()
                        last_ent_t = ent.detach().mean().float()
                        last_kl_t = approx_kl_t.detach().float()
                        last_kl_ref_t = kl_ref.detach().float()
                        valid_sty_f = (t_sty_tgt >= 0).float()
                        last_sacc_t = ((sty_logits.detach().argmax(dim=-1) == t_sty_tgt).float() * valid_sty_f).sum() / valid_sty_f.sum().clamp_min(1.0) * 100.0
                    n_mb_cnt += 1

                accel.sync()
                mean_ep_kl = float(ep_kl_sum_t.item()) / max(1, n_mb_cnt)
                last_ent = float(last_ent_t.item())
                last_kl = float(last_kl_t.item())
                last_kl_ref = float(last_kl_ref_t.item())
                last_sacc = float(last_sacc_t.item())
                if mean_ep_kl > args.target_kl:
                    kl_stop = True
                    break

            accel.sync_model_to_rollout(model, roll_model)
            upd_dt = time.time() - t_upd_0

            # F1/F2 均采用 0.975 衰减（~40 upd 窗口），避免 0.992 过慢滞后拖死 F2 后期收益
            # Keep EMA decay at 0.975 across F1 and F2 (~40-upd window) so F2 EMA responds promptly
            ema_d = 0.975
            ema_src_sd = roll_model.state_dict() if accel.is_hybrid else model.state_dict()
            with torch.no_grad():
                for k_sd, v_sd in ema_src_sd.items():
                    ema_sd[k_sd].mul_(ema_d).add_(v_sd.detach().cpu().float(), alpha=1.0 - ema_d)

            if cur_steps >= next_snap_step:
                next_snap_step += 2_000_000
                snap_pool.append({"sd": clone_sd(ema_src_sd), "w": 1.0, "g": 2.0})
                if len(snap_pool) > 24:
                    easiest = max(range(1, len(snap_pool) - 6), key=lambda idx_s: snap_pool[idx_s]["w"] / snap_pool[idx_s]["g"])
                    snap_pool.pop(easiest)
                    # 淘汰旧快照后同步修正 cur_snap 索引，防越界与错账
                    # Re-index cur_snap after evicting easiest snapshot to prevent IndexError / misattribution
                    if cur_snap == easiest:
                        cur_snap = len(snap_pool) - 1
                        opp_net.load_state_dict(snap_pool[cur_snap]["sd"]); opp_net.eval()
                        h_opp.zero_(); s_opp.zero_()
                        pfsp_ep_clean[:] = False
                    elif cur_snap > easiest:
                        cur_snap -= 1

            if upd in (1, 3, 5, 10) or upd % 15 == 0 or upd == total_updates:
                def tier_wr(tid):
                    ms = [m for m in ALL_MODES if mode_meta[m]["tier"] == tid]
                    w_s = sum(cw[m] for m in ms); g_s = sum(cg[m] for m in ms)
                    return f"{100*w_s/max(1,g_s):.0f}%({int(g_s)})" if g_s > 0 else "-"
                anc_wr = "-"
                if anchor_pool:
                    aw = sum(a["w"] - 1.0 for a in anchor_pool); ag = sum(a["g"] - 2.0 for a in anchor_pool)
                    if ag > 0:
                        anc_wr = f"{100*aw/ag:.0f}%({int(ag)})"
                fps = (cur_steps - start_steps) / max(1.0, time.time() - t0)
                blk_ep = ep_blk_sum / max(1, ep_cnt_sum)
                g_src = roll_model if accel.is_hybrid else model
                gz = float(torch.tanh(g_src.style_z_gate).abs().mean().item())
                ga = float(torch.tanh(g_src.style_act_gate).abs().mean().item())
                gf_g = float(0.5 * (torch.tanh(g_src.style_fg_gate).abs().mean().item() + torch.tanh(g_src.style_fb_gate).abs().mean().item()))
                gt_g = float(torch.tanh(g_src.style_temp_gate).abs().mean().item())
                print(
                    f"[{args.run_name}] {cur_steps/1e6:5.2f}M/{args.target_steps/1e6:.0f}M (u={upd}/{total_updates} {stg}) "
                    f"{fps:.0f}fps (r={roll_dt:.2f}s/u={upd_dt:.2f}s) sh={sh:.2f} kl={last_kl:.4f}{'*' if kl_stop else ''} klR={last_kl_ref:.3f} ent={last_ent:.2f} "
                    f"| sAcc={last_sacc:4.1f}% gZ={gz:.2f} gA={ga:.2f} gF={gf_g:.2f} gT={gt_g:.2f} "
                    f"| BLK/g={blk_ep:.2f} PKO={ep_pko_sum} RKO={ep_rko_sum} SF/KF={ep_sf_sum}/{ep_kf_sum} "
                    f"| ANC={anc_wr} T0={tier_wr(0)} T1={tier_wr(1)} T2={tier_wr(2)} T3={tier_wr(3)} SCR={tier_wr(-1)} | t={(time.time()-t0)/60:.1f}m",
                    flush=True,
                )
                if upd >= 15 and upd % 15 == 0:
                    apply_fulltier_pfsp(cw, cg)
                if upd % 30 == 0:
                    cw = {m: 0.0 for m in ALL_MODES}; cg = {m: 0.0 for m in ALL_MODES}
                    ep_blk_sum = ep_pko_sum = ep_rko_sum = ep_sf_sum = ep_kf_sum = ep_cnt_sum = 0

            if args.smoke_updates > 0:
                continue

            if cur_steps >= next_save_step:
                next_save_step += roll_save_steps
                atomic_torch_save(
                    build_resume_payload(
                        ema_src_sd, ema_sd, state_dict_to_cpu(opt.state_dict()),
                        cur_steps, upd, best_score, eval_history, top_ckpts, cw, cg,
                        hi_drop_streak, reg_peak, reg_baseline, snap_pool, cur_snap, anchor_pool,
                    ),
                    out_dir / "ckpt_latest.pt",
                )
                sync_out_dir(out_dir, args.exp_name, args.drive_root_folder_id, args.enable_rclone)

            if next_ms_idx < len(milestones) and cur_steps >= milestones[next_ms_idx]:
                ms_m = int(round(milestones[next_ms_idx] / 1_000_000))
                next_ms_idx += 1
                sd_cpu = clone_sd(ema_src_sd)
                ema_snap = clone_sd(ema_sd)
                opt_cpu = state_dict_to_cpu(opt.state_dict())
                atomic_torch_save({
                    "model": sd_cpu, "ema": ema_snap, "opt": opt_cpu,
                    "steps": cur_steps, "upd": upd, "best_score": best_score, "eval_history": eval_history,
                }, out_dir / f"ckpt_{ms_m}M.pt")
                atomic_torch_save(
                    build_resume_payload(
                        sd_cpu, ema_snap, opt_cpu,
                        cur_steps, upd, best_score, eval_history, top_ckpts, cw, cg,
                        hi_drop_streak, reg_peak, reg_baseline, snap_pool, cur_snap, anchor_pool,
                    ),
                    out_dir / "ckpt_latest.pt",
                )

                ms_hi_best = 0.0
                train_max_ms_limit = 8.5
                for etag, esd in [(f"{ms_m}M", sd_cpu), (f"{ms_m}M_ema", ema_snap)]:
                    em = StormNetV9FineDyn(); em.load_state_dict(esd); em.eval()
                    cand_cpp = out_dir / f"av_eclogite_{etag}.cpp"
                    export_v9_finedyn_cpp(em, feat_hpp, cand_cpp, inv_temp=args.inv_temp, tag=args.tag_name)
                    res = eval_fulltier_gate(
                        f"{args.run_name}_{etag}", cand_cpp, wd, held_bins,
                        seeds_unseen=(921,), seeds_hi=(901, 902), workers=args.eval_workers, max_ms_limit=train_max_ms_limit,
                    )
                    reg_alerts, reg_pen = check_regression_alerts(res, baseline=reg_baseline, peak=reg_peak)
                    guarded_comp = round(res["comp"] - reg_pen, 2)
                    res["tag"] = etag; res["steps"] = cur_steps
                    res["reg_alerts"] = reg_alerts; res["reg_penalty"] = reg_pen; res["guarded_comp"] = guarded_comp
                    if reg_alerts:
                        alert_line = f"[{args.run_name}][REG-ALERT:{etag}] n={len(reg_alerts)} pen=-{reg_pen:.1f} guarded={guarded_comp:.2f} (raw={res['comp']:.2f}) | {', '.join(reg_alerts)}"
                        print(alert_line, flush=True)
                        with open(out_dir / "REG_ALERTS.log", "a", encoding="utf-8") as afh:
                            afh.write(f"{time.strftime('%F %T')} {alert_line}\n")
                    else:
                        print(f"[{args.run_name}][REG-OK:{etag}] ZERO regression alerts! guarded={guarded_comp:.2f}", flush=True)
                    update_reg_peak(reg_peak, res)
                    eval_history.append(res)
                    ms_hi_best = max(ms_hi_best, res["hi_wr"])
                    # 训练期共享 CPU 统一门控 <8.5ms；首次保存 best 也强要求 hi_wr>=55% 且 0 故障，杜绝崩盘版锁定 best
                    # Shared-CPU training gate uses unified <8.5ms; initial best save also requires hi_wr>=55% and 0 faults
                    if res["faults"] == 0 and res["max_ms"] < train_max_ms_limit:
                        top_ckpts.append((guarded_comp, res["hi_wr"], etag, clone_sd(esd)))
                        top_ckpts.sort(key=lambda x: -x[0])
                        top_ckpts = top_ckpts[:4]
                        is_first_best = (best_score <= -900.0)
                        hi_ok = (res["hi_wr"] >= 55.0) if is_first_best else (res["hi_wr"] >= 60.0)
                        if guarded_comp > best_score and hi_ok:
                            best_score = guarded_comp
                            atomic_torch_save({"model": clone_sd(esd), "steps": cur_steps, "tag": etag, "eval": res}, best_ckpt_path)
                            atomic_copy(cand_cpp, out_dir / "bot_best_so_far.cpp")
                            print(f"[{args.run_name}] *** NEW BEST guarded={guarded_comp:.2f} (raw={res['comp']:.2f}, alerts={len(reg_alerts)}) HI={res['hi_wr']:.1f}% duet={res['duet793_wr']:.1f}% OPP_BLK={res['opp_blk_per_game']:.2f} CUT={res['cut_per_game']:.2f} at {etag} ***", flush=True)

                if ms_hi_best < 55.0:
                    hi_drop_streak += 1
                else:
                    hi_drop_streak = 0

                # 里程碑评测结束后回写完整断点，确保 top_ckpts/best_score/reg_peak/hi_drop_streak 全部落盘
                # Refresh ckpt_latest.pt after milestone eval so top_ckpts, best_score, reg_peak, and hi_drop_streak persist
                atomic_torch_save(
                    build_resume_payload(
                        sd_cpu, ema_snap, opt_cpu,
                        cur_steps, upd, best_score, eval_history, top_ckpts, cw, cg,
                        hi_drop_streak, reg_peak, reg_baseline, snap_pool, cur_snap, anchor_pool,
                    ),
                    out_dir / "ckpt_latest.pt",
                )
                atomic_write_text(out_dir / "eval_history.json", json.dumps(eval_history, indent=2))
                sync_out_dir(out_dir, args.exp_name, args.drive_root_folder_id, args.enable_rclone)

                if hi_drop_streak >= 2:
                    print(f"[{args.run_name}][EARLY-STOP] HI_5 dropped twice; stopping to protect ceiling!", flush=True)
                    break

        lib.storm_close()

        if args.smoke_updates > 0:
            avg_fps = (total_updates * frames_per_upd) / max(1.0, time.time() - t0)
            print(f"[{args.run_name}] V9 SMOKE TEST PASSED! updates={total_updates} avg_fps={avg_fps:.0f} sAcc={last_sacc:.1f}%", flush=True)
            return

        chosen = [x for x in top_ckpts[: min(3, len(top_ckpts))] if x[1] >= 60.0]
        if not chosen:
            chosen = top_ckpts[: min(2, len(top_ckpts))]
        soup_sds = [x[3] for x in chosen] if chosen else [clone_sd(model.state_dict())]
        soup_tags = [x[2] for x in chosen] if chosen else ["final_raw"]
        soup_sd = {k_sd: sum(sd[k_sd].float() for sd in soup_sds) / len(soup_sds) for k_sd in soup_sds[0].keys()}
        atomic_torch_save({"model": soup_sd, "sources": soup_tags}, out_dir / "av-eclogite-soup.pt")

        sm = StormNetV9FineDyn(); sm.load_state_dict(soup_sd); sm.eval()
        soup_cpp = out_dir / "av-eclogite-soup.cpp"
        export_v9_finedyn_cpp(sm, feat_hpp, soup_cpp, inv_temp=args.inv_temp, tag=args.tag_name)
        res_soup = eval_fulltier_gate(
            f"FINAL_{args.run_name}_SOUP", soup_cpp, wd, held_bins,
            seeds_unseen=(921, 922), seeds_hi=(901, 902, 903, 904), workers=args.eval_workers, max_ms_limit=7.5,
        )
        sa, sp = check_regression_alerts(res_soup, baseline=reg_baseline, peak=reg_peak)
        res_soup["reg_alerts"] = sa; res_soup["reg_penalty"] = sp; res_soup["guarded_comp"] = round(res_soup["comp"] - sp, 2)
        if sa:
            print(f"[{args.run_name}][REG-ALERT:FINAL_SOUP] n={len(sa)} pen=-{sp:.1f} | {', '.join(sa)}", flush=True)

        best_cpp = out_dir / "bot_best_so_far.cpp"
        res_best = (
            eval_fulltier_gate(
                f"FINAL_{args.run_name}_BEST", best_cpp, wd, held_bins,
                seeds_unseen=(921, 922), seeds_hi=(901, 902, 903, 904), workers=args.eval_workers, max_ms_limit=7.5,
            )
            if best_cpp.exists() else None
        )
        if res_best is not None:
            ba, bp = check_regression_alerts(res_best, baseline=reg_baseline, peak=reg_peak)
            res_best["reg_alerts"] = ba; res_best["reg_penalty"] = bp; res_best["guarded_comp"] = round(res_best["comp"] - bp, 2)
            if ba:
                print(f"[{args.run_name}][REG-ALERT:FINAL_BEST] n={len(ba)} pen=-{bp:.1f} | {', '.join(ba)}", flush=True)

        def _final_pass(r: dict | None) -> bool:
            return r is not None and int(r.get("faults", 1)) == 0 and float(r.get("max_ms", 99.0)) < 7.5

        if res_best is None:
            winner_cpp = soup_cpp
        elif _final_pass(res_soup) and not _final_pass(res_best):
            winner_cpp = soup_cpp
        elif _final_pass(res_best) and not _final_pass(res_soup):
            winner_cpp = best_cpp
        else:
            winner_cpp = soup_cpp if res_soup["guarded_comp"] >= res_best["guarded_comp"] else best_cpp
        winner_res = res_soup if winner_cpp == soup_cpp else res_best
        atomic_copy(winner_cpp, out_dir / "AV_ECLOGITE_CHAMPION.cpp")
        atomic_write_text(
            out_dir / "FINAL_ECLOGITE_SUMMARY.json",
            json.dumps({"winner_name": winner_cpp.name, "soup_sources": soup_tags, "soup": res_soup, "best": res_best, "winner": winner_res}, indent=2),
        )
        atomic_write_text(done_flag, "DONE\n")
        sync_out_dir(out_dir, args.exp_name, args.drive_root_folder_id, args.enable_rclone)
        print(f"[{args.run_name}] COMPLETED! WINNER={winner_cpp.name} guarded={winner_res['guarded_comp']} (raw={winner_res['comp']}, alerts={len(winner_res['reg_alerts'])}) HI={winner_res['hi_wr']}% duet={winner_res['duet793_wr']}% BLK={winner_res['blk_per_game']}/g CUT={winner_res['cut_per_game']}/g OPP_BLK={winner_res['opp_blk_per_game']}/g GATE={winner_res['gate_pass']}", flush=True)
    except Exception:
        tb = traceback.format_exc()
        print(f"[{args.run_name}][FATAL]\n{tb}", flush=True)
        atomic_write_text(out_dir / "FATAL_TRACEBACK.txt", tb)
        sync_out_dir(out_dir, args.exp_name, args.drive_root_folder_id, args.enable_rclone)
        sys.exit(1)


if __name__ == "__main__":
    main()
