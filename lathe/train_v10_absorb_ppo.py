"""ApexVortex V10 Dynamic Policy Absorption PPO Trainer (StormNetV10Absorb).

Upgrades over train_v9_finedyn_ppo.py while reusing all verified V9.6 fixes:
  1) Lossless V9/V8 warm-start via StormNetV10Absorb.load_from_v9_or_v8() + zero-byte
     RepVGG algebraic folding export (to_v9_export_model -> export_v9_finedyn_cpp).
  2) Unified OpponentLibraryRegistry driving BOTH discrete aux_style_cls (16-way) AND
     continuous 8-dim behavioral fingerprint aux_opp_fp Smooth-L1 supervision across
     all clean anchor & external plugin streams (zero-shot OOD adaptation).
  3) Optional Offline-to-Online Selective AWR Policy Absorption from Top-18 highlight
     binary chunks (replay_to_absorption_v10.cpp -> AbsorptionBuffer) with smooth cosine
     annealing and KL anchor protection.
"""
from __future__ import annotations

import argparse
import ctypes
import gzip
import json
import math
import os
import signal
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

WD = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WD / "lathe"))

from storm_model import (  # noqa: E402
    D_DASH, D_MELEE, D_MOVE, D_THROW, GLOBAL_DIM,
    MAP_CH, MAP_H, MAP_W, N_ACT, N_DASH, N_MELEE, N_MOVE, N_THROW, PRIV_DIM,
    ortho_init,
)
from storm_v8_dyn import AUX_OPP_DIM, DYN_H  # noqa: E402
from storm_v9_finedyn import OPP_PROF_DIM, STYLE_H, StormNetV9FineDyn  # noqa: E402
from storm_v10_absorb import OPP_FP_DIM, StormNetV10Absorb  # noqa: E402
from export_v9_finedyn import export_v9_finedyn_cpp  # noqa: E402
from policy_absorption import (  # noqa: E402
    AbsorptionBuffer, OpponentLibraryRegistry, anneal_abs_coef, compute_absorption_loss,
)
from accel_backend import create_backend, pad_indices_to_multiple, state_dict_to_cpu  # noqa: E402
from train_v9_finedyn_ppo import (  # noqa: E402
    CHUNK_LEN, MAX_WAVES, atomic_copy, atomic_torch_save, atomic_write_text,
    build_mb_slices, build_resume_payload, cat_kl, check_regression_alerts,
    clone_sd, compute_stage_hparams, compute_stream_allocation,
    eval_fulltier_gate, forward_ref_logits_seq, load_model_sd,
    load_v9_compatible_sd, plugin_slot_cap, step_ref_hidden, sync_out_dir,
    update_reg_peak,
)


def resolve_absorption_bins(spec: str, wd: Path) -> list[Path]:
    """Expand comma-separated .bin file or directory paths into a sorted list of existing files."""
    if not spec or not spec.strip():
        return []
    out: list[Path] = []
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        p = Path(tok) if Path(tok).is_absolute() else (wd / tok)
        if p.is_file():
            out.append(p)
        elif p.is_dir():
            out.extend(sorted(p.glob("*.bin")))
    return out


def load_v10_compatible_sd(net: StormNetV10Absorb, sd: dict[str, torch.Tensor]) -> str:
    """Load V10, V9, or V8 checkpoint seamlessly; returns detected tier tag ('v10'|'v9'|'v8')."""
    if any(k.startswith("aux_opp_fp.") or k.startswith("style_ctx_") for k in sd.keys()):
        net.load_state_dict(sd, strict=True)
        return "v10"
    if any(k.startswith("style_") for k in sd.keys()):
        net.load_from_v9(sd)
        return "v9"
    net.load_from_v9_or_v8(sd)
    return "v8"


def export_v10_as_v9_cpp(
    sd: dict[str, torch.Tensor],
    feat_hpp: Path,
    out_cpp: Path,
    inv_temp: float = 0.0,
    tag: str = "ApexVortex V10",
) -> tuple[int, int]:
    """Fold V10 style_ctx residual algebraically into V9 weights and export under 262K chars.
    将 V10 风格上下文残差做零字节代数折叠后导出为标准 V9 C++17，严格保持 262K 字符内。
    """
    m10 = StormNetV10Absorb()
    load_v10_compatible_sd(m10, sd)
    m10.eval()
    m9 = m10.to_v9_export_model()
    return export_v9_finedyn_cpp(m9, feat_hpp, out_cpp, inv_temp=inv_temp, tag=tag)


_SELF_FAMILY_TOKENS = (
    "syenite", "slate", "gabbro", "eclogite", "hornfels", "basalt",
    "quartzite", "granite", "marble", "obsidian", "diorite", "gneiss",
    "andesite", "phyllite", "storm_best", "av_", "av-", "v15_", "v16_",
)


def is_self_family_anchor(name: str) -> bool:
    nl = str(name).lower()
    return any(tok in nl for tok in _SELF_FAMILY_TOKENS)


def compute_v10_stream_allocation(
    n_envs: int,
    sp_frac: float,
    pfsp_frac: float,
    eff_anc_frac: float,
    max_self_frac: float,
    anchor_pool: list[dict],
) -> dict:
    """Count self-family fixed anchors inside real_self_frac so self-play budget cannot be silently bypassed.
    将自家同源固定锚点计入真实自博弈流占比 real_self_frac，防止出现‘名义 15%、实际 34% 刷自家’的策略内卷。
    """
    n_sp = int(n_envs * sp_frac)
    n_pfsp_cnt = int(n_envs * pfsp_frac)
    n_pfsp = n_sp + n_pfsp_cnt
    n_anc_cnt = int(n_envs * eff_anc_frac)
    n_anc_end = n_pfsp + n_anc_cnt
    assert n_anc_end <= n_envs, f"Env allocation overflow: n_anc_end={n_anc_end} > n_envs={n_envs}"
    n_opp_cnt = n_envs - n_anc_end
    n_streams = 2 * n_sp + (n_envs - n_sp)
    sp_streams = 2 * n_sp
    self_anc_ratio = (
        sum(1 for a in anchor_pool if is_self_family_anchor(a.get("name", ""))) / len(anchor_pool)
        if anchor_pool else 0.0
    )
    self_anc_streams = n_anc_cnt * self_anc_ratio
    real_self_frac = (sp_streams + n_pfsp_cnt + self_anc_streams) / max(1, n_streams)
    assert real_self_frac <= max_self_frac + 1e-6, (
        f"True self-family stream share {real_self_frac:.4f} "
        f"(SP={sp_streams} + PFSP={n_pfsp_cnt} + SelfAnc={self_anc_streams:.1f} / {n_streams} streams) "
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
        "self_anc_stream_pct": 100.0 * self_anc_streams / max(1, n_streams),
        "opp_stream_pct": 100.0 * n_opp_cnt / max(1, n_streams),
        "real_self_frac": real_self_frac,
    }


_FLOOR_GUARD_TOKENS = ("astra12", "astra11", "opus12", "sol12", "strong", "doubao11")
_TIER_FLOOR_WR = {0: 0.92, 1: 0.88, 2: 0.86}


def compute_balanced_opp_slots(
    n_opp: int,
    tier_modes: dict[int, list[int]],
    mode_meta: dict[int, dict],
    w_map: dict[int, float],
    g_map: dict[int, float],
    scr_frac: float = 0.06,
    t0_frac: float = 0.12,
    t1_frac: float = 0.21,
    t2_frac: float = 0.29,
    style_cap_frac: float = 0.32,
) -> tuple[list[int], dict[str, int]]:
    """Build exact-length balanced opponent slot schedule with low/mid floor-guard boost & archetype cap.
    全分段均衡对手调度：精确保证 len(slots)==n_opp（根治 min_each 溢出截断），低分段 SCR+T0≈15% 全流，
    中低分段跌破 86%–92% 目标胜率自动触发 2.5x–4.0x 地板补课，T2/T3 按流派封顶 <=32% 强制多样应对。
    """
    if n_opp <= 0:
        return [], {"scr": 0, "t0": 0, "t1": 0, "t2": 0, "t3": 0}

    n_scr = max(4, int(round(n_opp * scr_frac)))
    n_t0 = max(len(tier_modes.get(0, [])), int(round(n_opp * t0_frac)))
    n_t1 = max(len(tier_modes.get(1, [])), int(round(n_opp * t1_frac)))
    n_t2 = max(len(tier_modes.get(2, [])), int(round(n_opp * t2_frac)))
    n_t3 = max(len(tier_modes.get(3, [])), n_opp - n_scr - n_t0 - n_t1 - n_t2)

    budgets = [n_scr, n_t0, n_t1, n_t2, n_t3]
    mins = [
        min(4, n_opp),
        len(tier_modes.get(0, [])),
        len(tier_modes.get(1, [])),
        len(tier_modes.get(2, [])),
        len(tier_modes.get(3, [])),
    ]
    # Reconcile exact sum == n_opp cleanly without truncating tail tiers
    while sum(budgets) > n_opp:
        idx_max = max(range(5), key=lambda k: budgets[k] - mins[k])
        if budgets[idx_max] > mins[idx_max]:
            budgets[idx_max] -= 1
        else:
            idx_any = max(range(5), key=lambda k: budgets[k])
            budgets[idx_any] -= 1
    while sum(budgets) < n_opp:
        budgets[4] += 1
    n_scr, n_t0, n_t1, n_t2, n_t3 = budgets

    slots: list[int] = []
    scr_pat = [5, 2, 7, 3, 5, 2, 4, 6, 7, 1]
    slots.extend(scr_pat[j % len(scr_pat)] for j in range(n_scr))

    def alloc_tier(
        tier_id: int,
        m_list: list[int],
        budget: int,
        default_wr: float,
        enforce_style_cap: bool,
    ) -> list[int]:
        if not m_list or budget <= 0:
            return []
        caps = {m: max(1, plugin_slot_cap(float(mode_meta[m]["ms"]), budget)) for m in m_list}
        floor_wr = _TIER_FLOOR_WR.get(tier_id)
        wts_map: dict[int, float] = {}
        priority_extra: set[int] = set()
        for m in m_list:
            g_cnt = float(g_map.get(m, 0.0))
            wr = (float(w_map.get(m, 0.0)) / g_cnt) if g_cnt >= 12.0 else default_wr
            base_w = ((1.0 - wr) ** 1.5) + 0.14
            if floor_wr is not None and g_cnt >= 12.0 and wr < floor_wr:
                deficit = floor_wr - wr
                base_w *= 1.0 + min(3.0, 12.0 * deficit)
                nm_l = str(mode_meta[m].get("name", "")).lower()
                if any(tok in nm_l for tok in _FLOOR_GUARD_TOKENS):
                    priority_extra.add(m)
            wts_map[m] = base_w

        # Guarantee safe min_each that never exceeds budget
        min_each = 2 if (budget >= 2 * len(m_list)) else (1 if budget >= len(m_list) else 0)
        counts = {m: min(min_each, caps[m]) for m in m_list}
        rem = budget - sum(counts.values())

        # Extra floor slot for key low/mid gatekeepers currently below target WR
        if rem > 0 and priority_extra:
            for m in sorted(priority_extra, key=lambda x: wts_map[x], reverse=True):
                if rem <= 0:
                    break
                if counts[m] < caps[m]:
                    counts[m] += 1
                    rem -= 1

        distinct_styles = {int(mode_meta[m].get("style_cls", -100)) for m in m_list}
        use_sc = enforce_style_cap and len(distinct_styles) >= 3
        style_cap = max(2, int(math.ceil(budget * style_cap_frac))) if use_sc else budget
        style_counts: dict[int, int] = {}
        for m in m_list:
            sc = int(mode_meta[m].get("style_cls", -100))
            style_counts[sc] = style_counts.get(sc, 0) + counts[m]

        def fill_loop(respect_style: bool) -> None:
            nonlocal rem
            while rem > 0:
                elig = [
                    m for m in m_list
                    if counts[m] < caps[m]
                    and (not respect_style or style_counts[int(mode_meta[m].get("style_cls", -100))] < style_cap)
                ]
                if not elig:
                    break
                # Allocate 1 slot per step by highest weight-to-current-share ratio for smooth exact budgeting
                best_m = max(elig, key=lambda x: wts_map[x] / (counts[x] + 0.5))
                counts[best_m] += 1
                sc_b = int(mode_meta[best_m].get("style_cls", -100))
                style_counts[sc_b] = style_counts.get(sc_b, 0) + 1
                rem -= 1

        fill_loop(respect_style=use_sc)
        if rem > 0:
            fill_loop(respect_style=False)
        # If individual caps still leave remainder, distribute round-robin across fastest plugins
        while rem > 0:
            for m in sorted(m_list, key=lambda x: float(mode_meta[x].get("ms", 100.0))):
                if rem <= 0:
                    break
                counts[m] += 1
                rem -= 1

        out_m: list[int] = []
        for m in m_list:
            out_m.extend([m] * counts[m])
        return out_m

    slots.extend(alloc_tier(0, tier_modes.get(0, []), n_t0, default_wr=0.68, enforce_style_cap=False))
    slots.extend(alloc_tier(1, tier_modes.get(1, []), n_t1, default_wr=0.58, enforce_style_cap=False))
    slots.extend(alloc_tier(2, tier_modes.get(2, []), n_t2, default_wr=0.50, enforce_style_cap=True))
    slots.extend(alloc_tier(3, tier_modes.get(3, []), n_t3, default_wr=0.45, enforce_style_cap=True))

    assert len(slots) == n_opp, f"Balanced slot length mismatch: {len(slots)} != {n_opp}"
    return slots, {"scr": n_scr, "t0": n_t0, "t1": n_t1, "t2": n_t2, "t3": n_t3}


def build_stream_supervision(
    n_streams: int,
    s_env: np.ndarray,
    n_pfsp: int,
    n_anc_end: int,
    cur_anc_idx: int,
    anchor_pool: list[dict],
    anc_ep_clean: np.ndarray,
    active_opp_modes: np.ndarray,
    mode_meta: dict[int, dict],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build per-stream (style_cls[int64], opp_fp_target[float32, 8], opp_fp_mask[float32]).
    为每条训练流生成离散流派标签与 8 维连续行为指纹目标：脏半局及 source=='default' 未知对手一律置 -100/0 屏蔽污染。
    """
    sty = np.full(n_streams, -100, dtype=np.int64)
    fp = np.zeros((n_streams, OPP_FP_DIM), dtype=np.float32)
    fp_m = np.zeros(n_streams, dtype=np.float32)

    anc_item = anchor_pool[cur_anc_idx] if anchor_pool else None
    anc_is_default = (anc_item is None) or (anc_item.get("fp_src") == "default")
    anc_cls = -100 if anc_is_default else int(anc_item.get("style_cls", -100))
    anc_fp = None if anc_is_default else anc_item.get("opp_fp")

    for idx_s in range(n_streams):
        ei = int(s_env[idx_s])
        if ei < n_pfsp:
            sty[idx_s] = 0
            continue
        if ei < n_anc_end:
            if anc_ep_clean[ei - n_pfsp]:
                if anc_cls >= 0:
                    sty[idx_s] = anc_cls
                if anc_fp is not None:
                    fp[idx_s] = anc_fp
                    fp_m[idx_s] = 1.0
            continue
        m_id = int(active_opp_modes[ei])
        meta = mode_meta.get(m_id)
        if meta is not None and meta.get("fp_src") != "default":
            sc = int(meta.get("style_cls", -100))
            if sc >= 0:
                sty[idx_s] = sc
            if meta.get("opp_fp") is not None:
                fp[idx_s] = meta["opp_fp"]
                fp_m[idx_s] = 1.0
    return sty, fp, fp_m


def main() -> None:
    ap = argparse.ArgumentParser(description="ApexVortex V10 Dynamic Policy Absorption PPO Trainer")
    ap.add_argument("--work-dir", default=str(WD))
    ap.add_argument("--run-name", default="v10_absorb")
    ap.add_argument("--tag-name", default="ApexVortex V10")
    ap.add_argument("--exp-name", default="av_v10_absorb")
    ap.add_argument("--init-ckpt", required=True)
    ap.add_argument("--ref-ckpt", default="")
    ap.add_argument("--resume-ckpt", default="")
    ap.add_argument("--fixed-anchors", default="")
    ap.add_argument("--anchor-frac", type=float, default=0.09)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--done-flag", default="")
    ap.add_argument("--target-steps", type=int, default=24_000_000)
    ap.add_argument("--n-envs", type=int, default=384)
    ap.add_argument("--rollout-len", type=int, default=96)
    ap.add_argument("--mb-chunks", type=int, default=384)
    ap.add_argument("--ppo-epochs", type=int, default=4)
    ap.add_argument("--sp-frac", type=float, default=0.03)
    ap.add_argument("--pfsp-frac", type=float, default=0.03)
    ap.add_argument("--max-self-frac", type=float, default=0.18)
    ap.add_argument("--lr-base", type=float, default=3.0e-5)
    ap.add_argument("--lr-dyn", type=float, default=6.0e-5)
    ap.add_argument("--lr-style", type=float, default=8.0e-5)
    ap.add_argument("--kl-anchor", type=float, default=0.009)
    ap.add_argument("--ent-floor", type=float, default=0.0040, help="Minimum entropy coef floor to preserve multi-opponent adaptability")
    ap.add_argument("--target-kl", type=float, default=0.015)
    ap.add_argument("--style-cls-coef", type=float, default=0.10)
    ap.add_argument("--opp-fp-coef", type=float, default=0.14)
    ap.add_argument("--style-aux-warmup-frac", type=float, default=0.10)
    ap.add_argument("--inv-temp", type=float, default=0.0)
    ap.add_argument("--milestones", default="6,12,18,24")
    ap.add_argument("--roll-save-m", type=float, default=3.0)
    ap.add_argument("--eval-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261401)
    ap.add_argument("--env-so", default="")
    ap.add_argument("--map-weight-mode", default="antifall", choices=["uniform", "antifall"])
    # V10 opponent library & offline-to-online selective absorption knobs
    ap.add_argument("--library-json", default="benchmarks/opponent_library/opponent_library.json")
    ap.add_argument("--top18-json", default="benchmarks/opponent_library/top18_fingerprints_v3.json")
    ap.add_argument("--absorption-bins", default="", help="Comma-separated .bin paths or dirs from replay_to_absorption_v10")
    ap.add_argument("--disable-offline-bc", action="store_true", help="Disable offline BC absorption (pure online V10 control)")
    ap.add_argument("--abs-coef-start", type=float, default=0.025)
    ap.add_argument("--abs-coef-end", type=float, default=0.005)
    ap.add_argument("--abs-grad-cap", type=float, default=0.15, help="Independent grad norm cap for offline absorption (<=0 disables)")
    ap.add_argument("--abs-warmup-len", type=int, default=CHUNK_LEN, help="GRU warmup frames prepended to mid-episode absorption chunks")
    ap.add_argument("--abs-batch-seqs", type=int, default=16)
    ap.add_argument("--abs-every-mb", type=int, default=2)
    ap.add_argument("--abs-kl-coef", type=float, default=0.02)
    ap.add_argument("--abs-fp-coef", type=float, default=0.12)
    ap.add_argument("--enable-rclone", action="store_true")
    ap.add_argument("--drive-root-folder-id", default="1fpY6ZNaG7tCRlU8nLv1WAEJsy3qzsNp1")
    ap.add_argument("--backend", default="auto", choices=["auto", "cuda", "tpu_hybrid", "tpu_full", "cpu"])
    ap.add_argument("--rollout-device", default="auto", choices=["auto", "cuda", "cpu", "xla"])
    ap.add_argument("--smoke-updates", type=int, default=0)
    ap.add_argument("--keep-stderr", action="store_true")
    args = ap.parse_args()

    wd = Path(args.work_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    done_flag = Path(args.done_flag) if args.done_flag else (out_dir / "V10ABSORB.done")

    accel = create_backend(args.backend, default_tpu_mode="tpu_hybrid")
    train_dev = accel.train_device
    roll_dev = accel.rollout_device
    nb_roll = (roll_dev.type == "cuda")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if not args.keep_stderr:
        # 屏蔽第三方 C++ 对手插件的 fprintf(stderr) 刷屏，Python 报错统一走 stdout
        # Silence noisy third-party C++ plugin stderr spam while keeping Python tracebacks on stdout
        _devnull_fd = os.open(os.devnull, os.O_WRONLY)
        os.dup2(_devnull_fd, 2)
        os.close(_devnull_fd)
        sys.stderr = sys.stdout

    abs_buf: AbsorptionBuffer | None = None
    # 捕获 SIGTERM 定时软截断信号：在当前 update 末尾原子落盘 ckpt_latest.pt 并正常走 finally 释放资源，避免丢 2M 步
    # Trap SIGTERM for graceful timer cutoff: atomically save ckpt_latest.pt after current update and run finally cleanup
    sigterm_hit = [False]

    def _on_sigterm(signum, _frame):
        if not sigterm_hit[0]:
            sigterm_hit[0] = True
            print(f"[{args.run_name}][SIGTERM] Caught signal {signum}; will save ckpt_latest.pt and exit cleanly after current update.", flush=True)

    signal.signal(signal.SIGTERM, _on_sigterm)
    try:
        # 1. Unified opponent library registry (zero hardcoded filename rules)
        lib_p = Path(args.library_json) if Path(args.library_json).is_absolute() else (wd / args.library_json)
        top18_p = Path(args.top18_json) if Path(args.top18_json).is_absolute() else (wd / args.top18_json)
        registry = OpponentLibraryRegistry(library_json=lib_p, top18_json=top18_p)

        # Optional Offline-to-Online Top-18 highlight absorption buffer (disabled cleanly by --disable-offline-bc)
        abs_paths = [] if args.disable_offline_bc else resolve_absorption_bins(args.absorption_bins, wd)
        if abs_paths:
            abs_buf = AbsorptionBuffer(abs_paths, chunk_len=CHUNK_LEN, stride=8, val_ratio=0.05, warmup_len=args.abs_warmup_len)

        feat_hpp = wd / "cpp/storm_feat_v9_finedyn.hpp"
        manifest_p = wd / "bin/plugins_v6/plugin_manifest_v6.json"
        assert manifest_p.exists(), f"Missing {manifest_p}"
        manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
        clean_plugins = manifest["clean"]
        held_bins = manifest["held_out"]

        raw_gz = wd / "cache/map_grids.bin.gz"
        raw_bin = wd / "cache/map_grids.bin"
        if not raw_gz.exists() and not raw_bin.exists():
            raw_bin = wd / "bc_data/map_grids.bin"
        raw = gzip.open(raw_gz, "rb").read() if raw_gz.exists() else raw_bin.read_bytes()
        raw_arr = np.frombuffer(raw, dtype=np.float32).copy()
        n_sym0 = 6 * MAX_WAVES * MAP_CH * MAP_H * MAP_W
        if raw_arr.size == 4 * n_sym0:
            # 4-fold symmetry bank: sym0 for online PPO rollouts, full 4x for symmetry-augmented absorption
            # 4 折对称地图网格：在线 PPO 使用 0 折原图，离线 4 倍增强策略吸收使用完整 4 折索引
            grids_4x = raw_arr.reshape(6, 4, MAX_WAVES, MAP_CH, MAP_H, MAP_W)
            map_grids_cpu = torch.from_numpy(np.ascontiguousarray(grids_4x[:, 0].reshape(6 * MAX_WAVES, MAP_CH, MAP_H, MAP_W)))
            map_grids_abs = torch.from_numpy(np.ascontiguousarray(grids_4x.reshape(6 * 4 * MAX_WAVES, MAP_CH, MAP_H, MAP_W))).to(train_dev, dtype=accel.feat_dtype)
        else:
            map_grids_cpu = torch.from_numpy(raw_arr.reshape(6 * MAX_WAVES, MAP_CH, MAP_H, MAP_W))
            map_grids_abs = map_grids_cpu.to(train_dev, dtype=accel.feat_dtype)
        map_grids_train = map_grids_cpu.to(train_dev, dtype=accel.feat_dtype)
        map_grids_roll = map_grids_cpu.to(roll_dev, dtype=torch.float32 if accel.is_hybrid else accel.feat_dtype)

        map_files = sorted(str(p) for p in (wd / "kit/maps").glob("*.txt"))
        if args.map_weight_mode == "antifall":
            w_map = {"icefloes": 3, "skybridge": 3, "yinyang": 2, "twinlakes": 2, "ruins": 1, "stonecircle": 2}
            weighted_maps = []
            for mf in map_files:
                weighted_maps.extend([mf] * w_map.get(Path(mf).stem, 1))
        else:
            weighted_maps = map_files

        env_so = Path(args.env_so) if args.env_so else (wd / "bin/libstorm_env_v95_break600.so")
        assert env_so.exists(), f"Missing {env_so}"
        lib = ctypes.CDLL(str(env_so))
        pf = ctypes.POINTER(ctypes.c_float)
        pi = ctypes.POINTER(ctypes.c_int32)
        pu = ctypes.POINTER(ctypes.c_uint8)
        lib.storm_init.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_uint64]
        lib.storm_init.restype = ctypes.c_int
        lib.storm_register_plugin.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
        lib.storm_register_plugin.restype = ctypes.c_int
        lib.storm_set_shaping.argtypes = [ctypes.c_float]
        lib.storm_reset_all.argtypes = [pi, pi, pf, pf, pf, pf, pf, pf, pi, pu, pu, pf]
        lib.storm_step.argtypes = [pi, pi, pi, pi, pi, pf, pf, pf, pf, pf, pf, pi, pu, pu, pf, pf, pu, pi]
        lib.storm_close.argtypes = []

        n_envs = args.n_envs
        assert lib.storm_init(n_envs, ";".join(weighted_maps).encode("utf-8"), int(args.seed)) > 0

        # Register external plugins & resolve (style_cls, opp_fp) via OpponentLibraryRegistry
        mode_meta: dict[int, dict] = {}
        tier_modes: dict[int, list[int]] = {0: [], 1: [], 2: [], 3: []}
        for pl in clean_plugins:
            pidx = lib.storm_register_plugin(pl["name"].encode("utf-8"), pl["so"].encode("utf-8"))
            assert pidx >= 0, f"Failed to register plugin {pl['name']}"
            mid = 10 + pidx
            om = registry.lookup(pl["name"])
            is_def = (om.source == "default")
            sc = -100 if is_def else int(om.style_class)
            mode_meta[mid] = {
                "name": pl["name"], "tier": int(pl["tier"]), "ms": float(pl["ms"]),
                "style_cls": sc, "opp_fp": None if is_def else om.opp_fp.copy(), "fp_src": om.source,
            }
            tier_modes[int(pl["tier"])].append(mid)

        for sid, sname in (
            (1, "scr_aggro"), (2, "scr_kick"), (3, "scr_parry"),
            (4, "scr_melee"), (5, "scr_recall"), (6, "scr_zerodash"), (7, "scr_barrage"),
        ):
            om = registry.lookup(sname)
            is_def = (om.source == "default")
            mode_meta[sid] = {
                "name": sname, "tier": -1, "ms": 5.0,
                "style_cls": -100 if is_def else int(om.style_class),
                "opp_fp": None if is_def else om.opp_fp.copy(), "fp_src": om.source,
            }
        ALL_MODES = list(mode_meta.keys())

        anchor_paths = [Path(x.strip()) for x in args.fixed_anchors.split(",") if x.strip() and Path(x.strip()).exists()]
        anchor_pool = []
        for p in anchor_paths:
            om = registry.lookup(p.stem)
            is_def = (om.source == "default")
            anchor_pool.append({
                "name": p.stem,
                "style_cls": -100 if is_def else int(om.style_class),
                "opp_fp": None if is_def else om.opp_fp.copy(),
                "fp_src": om.source,
                "sd": load_model_sd(p),
                "w": 1.0,
                "g": 2.0,
            })
        eff_anc_frac = args.anchor_frac if anchor_pool else 0.0

        alloc = compute_v10_stream_allocation(n_envs, args.sp_frac, args.pfsp_frac, eff_anc_frac, args.max_self_frac, anchor_pool)
        n_sp = alloc["n_sp"]
        n_pfsp = alloc["n_pfsp"]
        n_anc_end = alloc["n_anc_end"]
        n_streams = alloc["n_streams"]

        opp_modes = np.zeros(n_envs, dtype=np.int32)
        hero_seats = np.array([i & 1 for i in range(n_envs)], dtype=np.int32)

        pfsp_parity = [0]

        def apply_fulltier_pfsp(w_map: dict[int, float], g_map: dict[int, float]) -> None:
            n_opp = n_envs - n_anc_end
            if n_opp <= 0:
                return
            slots, _ = compute_balanced_opp_slots(n_opp, tier_modes, mode_meta, w_map, g_map)

            # 每次 PFSP 刷新翻转 1 位奇偶偏移，消除奇数槽位导致的 0/1 号位对手分布不对称
            # Alternate 1-slot parity shift on each PFSP refresh so Seat 0 & Seat 1 get balanced opponent exposure
            shift = pfsp_parity[0] & 1
            pfsp_parity[0] += 1
            n_sl = len(slots)
            for idx_o, env_i in enumerate(range(n_anc_end, n_envs)):
                opp_modes[env_i] = slots[(idx_o + shift) % n_sl]

        apply_fulltier_pfsp({m: 0.0 for m in ALL_MODES}, {m: 0.0 for m in ALL_MODES})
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

        # 2. Load V10 policy + full V9-compatible KL ref & anchor networks
        init_sd = load_model_sd(args.init_ckpt)
        ref_path = args.ref_ckpt if args.ref_ckpt else args.init_ckpt
        ref_sd = load_model_sd(ref_path)

        ref_model = StormNetV9FineDyn().to(train_dev)
        ref_is_v9 = load_v9_compatible_sd(ref_model, ref_sd)
        for p in ref_model.parameters():
            p.requires_grad_(False)
        roll_ref_model = ref_model if not accel.is_hybrid else StormNetV9FineDyn().to(roll_dev)
        if accel.is_hybrid:
            load_v9_compatible_sd(roll_ref_model, ref_sd)
            for p in roll_ref_model.parameters():
                p.requires_grad_(False)

        model = StormNetV10Absorb().to(train_dev)
        resume_p = Path(args.resume_ckpt) if args.resume_ckpt else (out_dir / "ckpt_latest.pt")
        resumed = None
        if resume_p.exists() and args.smoke_updates == 0:
            resumed = torch.load(resume_p, map_location="cpu", weights_only=False)
            src_tier = load_v10_compatible_sd(model, resumed["model"])
            print(f"[{args.run_name}] Auto-resumed V10({src_tier}) from {resume_p} (steps={resumed.get('steps', 0):,})", flush=True)
        else:
            src_tier = load_v10_compatible_sd(model, init_sd)
            if src_tier == "v9":
                # V9.6 的 aux_style_cls 类 ID 映射与 V10 OpponentLibraryRegistry 不同，热启时重置线性分类头防止首步巨梯度洗烂 style_gru
                # Reset aux_style_cls head on V9->V10 warm-start because class IDs differ, protecting pretrained style_gru
                ortho_init(model.aux_style_cls, gain=0.5)
            print(f"[{args.run_name}] Warm-started V10Absorb from {src_tier} {args.init_ckpt} | KL-ref={ref_path} (ref_v9={ref_is_v9})", flush=True)

        roll_model = model if not accel.is_hybrid else StormNetV10Absorb().to(roll_dev)
        if accel.is_hybrid:
            accel.sync_model_to_rollout(model, roll_model)

        ema_sd = clone_sd(resumed["ema"] if (resumed and "ema" in resumed) else model.state_dict())
        opp_net = StormNetV10Absorb().to(roll_dev)
        snap_pool = [{"sd": clone_sd(model.state_dict()), "w": 1.0, "g": 2.0}]
        cur_snap = 0
        if resumed and resumed.get("snap_pool"):
            snap_pool = [
                {"sd": {k: v.float().clone() for k, v in sp["sd"].items()}, "w": float(sp["w"]), "g": float(sp["g"])}
                for sp in resumed["snap_pool"]
            ]
            cur_snap = min(int(resumed.get("cur_snap", 0)), len(snap_pool) - 1)
        load_v10_compatible_sd(opp_net, snap_pool[cur_snap]["sd"])
        opp_net.eval()

        anc_net = StormNetV9FineDyn().to(roll_dev) if anchor_pool else None
        cur_anc = 0
        if anc_net is not None:
            load_v9_compatible_sd(anc_net, anchor_pool[0]["sd"])
            if resumed and resumed.get("anchor_stats"):
                ast_raw = resumed["anchor_stats"]
                ast_map = {x["name"]: x for x in ast_raw if isinstance(x, dict) and "name" in x} if isinstance(ast_raw, list) else ast_raw
                for a_item in anchor_pool:
                    st = ast_map.get(a_item["name"]) if isinstance(ast_map, dict) else None
                    if st:
                        a_item["w"] = float(st["w"]); a_item["g"] = float(st["g"])

        base_params = [p for n, p in model.named_parameters() if not any(n.startswith(px) for px in ("dyn_", "style_", "aux_", "obs_v", "c_"))]
        dyn_params = [p for n, p in model.named_parameters() if any(n.startswith(px) for px in ("dyn_", "aux_opp1", "aux_opp2", "obs_v", "c_"))]
        style_params = [p for n, p in model.named_parameters() if n.startswith("style_") or n.startswith("aux_style_") or n.startswith("aux_opp_fp")]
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

        s_env = np.empty(n_streams, dtype=np.int64)
        s_seat = np.empty(n_streams, dtype=np.int64)
        k = 0
        for i in range(n_sp):
            s_env[k], s_seat[k] = i, 0; k += 1
            s_env[k], s_seat[k] = i, 1; k += 1
        for i in range(n_sp, n_envs):
            s_env[k], s_seat[k] = i, hero_seats[i]; k += 1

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
        g_fp_b = torch.empty((T, n_streams, OPP_FP_DIM), device=roll_dev, dtype=torch.float32)
        g_fpm_b = torch.empty((T, n_streams), device=roll_dev, dtype=torch.float32)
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

        n_pfsp_cnt = n_pfsp - n_sp
        n_anc_cnt = n_anc_end - n_pfsp
        h_opp = torch.zeros((max(1, n_pfsp_cnt), DYN_H), device=roll_dev, dtype=torch.float32)
        s_opp = torch.zeros((max(1, n_pfsp_cnt), STYLE_H), device=roll_dev, dtype=torch.float32)
        h_anc = torch.zeros((max(1, n_anc_cnt), DYN_H), device=roll_dev, dtype=torch.float32)
        s_anc = torch.zeros((max(1, n_anc_cnt), STYLE_H), device=roll_dev, dtype=torch.float32)
        pfsp_ep_clean = np.ones(max(1, n_pfsp_cnt), dtype=bool)
        anc_ep_clean = np.ones(max(1, n_anc_cnt), dtype=bool)

        in_a = np.zeros((n_envs, 2), dtype=np.int32)
        in_m = np.zeros((n_envs, 2), dtype=np.int32)
        in_ai = np.zeros((n_envs, 2), dtype=np.int32)
        pe = np.arange(n_sp, n_pfsp); ps = 1 - hero_seats[pe]
        ae = np.arange(n_pfsp, n_anc_end); a_s = 1 - hero_seats[ae]

        cw = {m: 0.0 for m in ALL_MODES}
        cg = {m: 0.0 for m in ALL_MODES}
        if resumed and resumed.get("cw") and resumed.get("cg"):
            for m in ALL_MODES:
                cw[m] = float(resumed["cw"].get(str(m), resumed["cw"].get(m, 0.0)))
                cg[m] = float(resumed["cg"].get(str(m), resumed["cg"].get(m, 0.0)))

        ep_blk_sum = ep_pko_sum = ep_rko_sum = ep_sf_sum = ep_kf_sum = ep_cnt_sum = 0
        best_score = float(resumed.get("best_score", -999.0)) if resumed else -999.0
        best_ckpt_path = out_dir / "storm_best.pt"
        top_ckpts: list[tuple[float, float, str, dict[str, torch.Tensor]]] = []
        if resumed and resumed.get("top_ckpts"):
            for tc in resumed["top_ckpts"]:
                top_ckpts.append((float(tc["guarded_comp"]), float(tc["hi_wr"]), str(tc["tag"]), {k_t: v_t.float().clone() for k_t, v_t in tc["sd"].items()}))
            top_ckpts.sort(key=lambda x: -x[0])

        eval_history = list(resumed.get("eval_history", [])) if resumed else []
        hi_drop_streak = int(resumed.get("hi_drop_streak", 0)) if resumed else 0
        next_snap_step = start_steps + 2_000_000
        t0 = time.time()

        with torch.no_grad(), accel.autocast_train():
            ref_mf_bank, ref_mm_bank = ref_model.compute_map_bank(map_grids_train)
            roll_ref_mf_bank, roll_ref_mm_bank = (
                roll_ref_model.compute_map_bank(map_grids_roll) if accel.is_hybrid else (ref_mf_bank, ref_mm_bank)
            )

        exact_fp_plugins = sum(1 for m in mode_meta.values() if m["tier"] >= 0 and m["fp_src"] != "default")
        print(
            f"[{args.run_name}] START V10Absorb [{accel.device_label}] target={args.target_steps/1e6:.1f}M "
            f"(upd {start_upd+1}..{total_updates} x {frames_per_upd:,}) | envs={n_envs} "
            f"(SP={n_sp}, PFSP={n_pfsp_cnt}, ANC={n_anc_cnt}[{len(anchor_pool)}], OPP={n_envs-n_anc_end}, plugins={len(clean_plugins)}[{exact_fp_plugins} fp-exact]) "
            f"| streams={n_streams} (SP={alloc['sp_stream_pct']:.1f}% / PFSP={alloc['pfsp_stream_pct']:.1f}% / "
            f"ANC={alloc['anc_stream_pct']:.1f}% / OPP={alloc['opp_stream_pct']:.1f}%, self={100*alloc['real_self_frac']:.1f}%<={100*args.max_self_frac:.1f}%) "
            f"| abs_bins={len(abs_paths)} opp_fp_coef={args.opp_fp_coef} inv_temp={args.inv_temp}",
            flush=True,
        )
        print(f"  Anchors: {[(a['name'], a['style_cls']) for a in anchor_pool]}", flush=True)

        reg_baseline = resumed.get("reg_baseline") if (resumed and resumed.get("reg_baseline")) else None
        reg_peak: dict[str, float] = dict(resumed.get("reg_peak", {})) if (resumed and resumed.get("reg_peak")) else {}
        if reg_baseline is None and eval_history:
            reg_baseline = eval_history[0]
        for eh in eval_history:
            update_reg_peak(reg_peak, eh)

        if reg_baseline is None and args.smoke_updates == 0:
            b_cpp = out_dir / "av_v10_0M_baseline.cpp"
            export_v10_as_v9_cpp(clone_sd(model.state_dict()), feat_hpp, b_cpp, inv_temp=args.inv_temp, tag=args.tag_name)
            reg_baseline = eval_fulltier_gate(
                f"{args.run_name}_0M_base", b_cpp, wd, held_bins,
                seeds_unseen=(921,), seeds_hi=(901, 902), workers=args.eval_workers, max_ms_limit=8.5,
            )
            ba, bp = check_regression_alerts(reg_baseline)
            reg_baseline["tag"] = "0M_base"; reg_baseline["steps"] = start_steps
            reg_baseline["reg_alerts"] = ba; reg_baseline["reg_penalty"] = bp
            reg_baseline["guarded_comp"] = round(reg_baseline["comp"] - bp, 2)
            update_reg_peak(reg_peak, reg_baseline)
            eval_history.append(reg_baseline)
            print(
                f"[{args.run_name}][BASE-0M] comp={reg_baseline['comp']:.2f} guarded={reg_baseline['guarded_comp']:.2f} "
                f"duet={reg_baseline['duet793_wr']:.1f}% OPP_BLK={reg_baseline['opp_blk_per_game']:.2f}/g "
                f"CUT={reg_baseline['cut_per_game']:.2f}/g falls={reg_baseline['falls_pct']:.1f}% alerts={ba}",
                flush=True,
            )

        for upd in range(start_upd + 1, total_updates + 1):
            if sigterm_hit[0]:
                break
            cur_steps = upd * frames_per_upd
            stg, sh, lr_b, lr_d, lr_s, ent_coef, kl_anc, clip_eps = compute_stage_hparams(
                cur_steps, args.target_steps, stage2_step, args.lr_base, args.lr_dyn, args.lr_style, args.kl_anchor,
            )
            ent_coef = max(float(args.ent_floor), ent_coef)
            # F2 阶段将塑形系数平滑退火至 0.0，确保终盘由纯胜负主导而非局部塑形
            # Anneal shaping smoothly all the way to 0.0 during F2 so endgame policy optimizes pure win/loss
            if stg == "F2":
                f2_p = min(1.0, (cur_steps - stage2_step) / max(1.0, float(args.target_steps - stage2_step)))
                sh = 0.24 * 0.5 * (1.0 + math.cos(math.pi * f2_p))
            aux_warm = min(1.0, cur_steps / max(1.0, float(args.target_steps) * max(1e-4, args.style_aux_warmup_frac))) if (resumed is None) else 1.0
            eff_style_cls_coef = args.style_cls_coef * aux_warm
            eff_opp_fp_coef = args.opp_fp_coef * aux_warm
            abs_coef_now = (
                anneal_abs_coef(cur_steps, args.target_steps, args.abs_coef_start, args.abs_coef_end)
                if (abs_buf is not None and not args.disable_offline_bc) else 0.0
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
                    load_v10_compatible_sd(opp_net, snap_pool[cur_snap]["sd"])
                    opp_net.eval()
                    h_opp.zero_(); s_opp.zero_()
                    pfsp_ep_clean[:] = False

            if upd % 3 == 1 and n_anc_cnt > 0 and anchor_pool and anc_net is not None:
                aprobs = np.array([(1.0 - a["w"] / a["g"]) ** 1.5 + 0.14 for a in anchor_pool])
                aprobs /= aprobs.sum()
                new_anc = int(np.random.choice(len(anchor_pool), p=aprobs))
                if new_anc != cur_anc:
                    cur_anc = new_anc
                    load_v9_compatible_sd(anc_net, anchor_pool[cur_anc]["sd"])
                    h_anc.zero_(); s_anc.zero_()
                    anc_ep_clean[:] = False

            t_roll_0 = time.time()
            roll_model.eval()
            with torch.inference_mode():
                with accel.autocast_rollout():
                    map_flat, map_mean = roll_model.compute_map_bank(map_grids_roll)
                    opp_flat, opp_mean = opp_net.compute_map_bank(map_grids_roll)
                    anc_flat, anc_mean = anc_net.compute_map_bank(map_grids_roll) if anc_net is not None else (None, None)

                for t in range(T):
                    mask_keep = (1.0 - prev_done_cur).unsqueeze(-1)
                    h_cur.mul_(mask_keep); s_cur.mul_(mask_keep)
                    h_ref.mul_(mask_keep); s_ref.mul_(mask_keep)
                    if t % CHUNK_LEN == 0:
                        ci = t // CHUNK_LEN
                        g_h0_b[ci].copy_(h_cur); g_s0_b[ci].copy_(s_cur)
                        g_href0_b[ci].copy_(h_ref); g_sref0_b[ci].copy_(s_ref)
                    g_done_prev_b[t].copy_(prev_done_cur)

                    sty_np, fp_np, fpm_np = build_stream_supervision(
                        n_streams, s_env, n_pfsp, n_anc_end, cur_anc, anchor_pool, anc_ep_clean, active_opp_modes, mode_meta,
                    )
                    g_sty_b[t].copy_(torch.from_numpy(sty_np).to(roll_dev, non_blocking=nb_roll))
                    g_fp_b[t].copy_(torch.from_numpy(fp_np).to(roll_dev, non_blocking=nb_roll))
                    g_fpm_b[t].copy_(torch.from_numpy(fpm_np).to(roll_dev, non_blocking=nb_roll))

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
                        sa, smv, saim, slp, sval, h_next, s_next = roll_model.sample_and_value_v10(
                            gf_t, mctx, mv_t, th_t, ml_t, da_t, prof_t, am_t, ma_t, h_cur, s_cur, pr_t, deterministic=False,
                        )
                        rmctx = roll_ref_model.extract_map_ctx(roll_ref_mf_bank, roll_ref_mm_bank, gids, mt_t[:, 0:4])
                        h_ref_next, s_ref_next = step_ref_hidden(
                            roll_ref_model, gf_t, rmctx, mv_t, th_t, ml_t, da_t, prof_t, h_ref, s_ref,
                        )
                    h_cur.copy_(h_next.float()); s_cur.copy_(s_next.float())
                    h_ref.copy_(h_ref_next); s_ref.copy_(s_ref_next)
                    g_ac_b[t] = sa; g_amv_b[t] = smv; g_aim_b[t] = saim; g_lp_b[t] = slp.float(); g_val_b[t] = sval.float()
                    act3_t = torch.stack((sa, smv, saim), dim=1).to(torch.int32)

                    oact3_t = None
                    if n_pfsp_cnt > 0:
                        pmt = torch.from_numpy(meta_np[pe, ps]).to(roll_dev, dtype=torch.long, non_blocking=nb_roll)
                        pgids = pmt[:, 4] * MAX_WAVES + pmt[:, 5].clamp(0, MAX_WAVES - 1)
                        with accel.autocast_rollout():
                            pmctx = opp_net.extract_map_ctx(opp_flat, opp_mean, pgids, pmt[:, 0:4])
                            oa, omv, oaim, _, _, h_opp_n, s_opp_n = opp_net.sample_and_value_v10(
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
                        h_opp.mul_((1.0 - dn_o).unsqueeze(-1)); s_opp.mul_((1.0 - dn_o).unsqueeze(-1))
                    if n_anc_cnt > 0:
                        dn_a = torch.from_numpy(done_np[ae].astype(np.float32)).to(roll_dev, non_blocking=nb_roll)
                        h_anc.mul_((1.0 - dn_a).unsqueeze(-1)); s_anc.mul_((1.0 - dn_a).unsqueeze(-1))

                    for idx in np.nonzero(done_np)[0]:
                        w_out = int(info_np[idx, 0]); hs = int(hero_seats[idx])
                        sc = 1.0 if w_out == hs else (0.5 if w_out == -1 else 0.0)
                        ep_blk_sum += int(info_np[idx, 4]); ep_pko_sum += int(info_np[idx, 5]); ep_rko_sum += int(info_np[idx, 6])
                        ft = int(info_np[idx, 7])
                        if ft == 1: ep_sf_sum += 1
                        elif ft == 2: ep_kf_sum += 1
                        ep_cnt_sum += 1
                        if n_sp <= idx < n_pfsp:
                            p_i = int(idx - n_sp)
                            if pfsp_ep_clean[p_i]:
                                snap_pool[cur_snap]["w"] += sc; snap_pool[cur_snap]["g"] += 1.0
                            else:
                                pfsp_ep_clean[p_i] = True
                        elif n_pfsp <= idx < n_anc_end:
                            a_i = int(idx - n_pfsp)
                            if anc_ep_clean[a_i]:
                                anchor_pool[cur_anc]["w"] += sc; anchor_pool[cur_anc]["g"] += 1.0
                            else:
                                anc_ep_clean[a_i] = True
                        elif idx >= n_anc_end:
                            cm = int(active_opp_modes[idx])
                            cw[cm] += sc; cg[cm] += 1.0
                            active_opp_modes[idx] = opp_modes[idx]

                h_boot = h_cur * (1.0 - prev_done_cur).unsqueeze(-1)
                s_boot = s_cur * (1.0 - prev_done_cur).unsqueeze(-1)
                mt_l = torch.from_numpy(meta_np[s_env, s_seat]).to(roll_dev, dtype=torch.long, non_blocking=nb_roll)
                gids_l = mt_l[:, 4] * MAX_WAVES + mt_l[:, 5].clamp(0, MAX_WAVES - 1)
                with accel.autocast_rollout():
                    mctx_l = roll_model.extract_map_ctx(map_flat, map_mean, gids_l, mt_l[:, 0:4])
                    _, _, _, _, nv_t, _, _ = roll_model.sample_and_value_v10(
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

            # GAE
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

            def to_chunks(x: torch.Tensor, cast_dtype=None) -> torch.Tensor:
                sh_tail = x.shape[2:]
                y = x.view(n_chunks_per_stream, CHUNK_LEN, n_streams, *sh_tail).permute(
                    1, 0, 2, *range(3, 3 + len(sh_tail))
                ).reshape(CHUNK_LEN, C_TOT, *sh_tail)
                if accel.is_hybrid:
                    return y.to(train_dev, dtype=cast_dtype) if cast_dtype is not None else y.to(train_dev)
                return y

            c_gf = to_chunks(g_gf_b, feat_dtype); c_mv = to_chunks(g_mv_b, feat_dtype); c_th = to_chunks(g_th_b, feat_dtype)
            c_ml = to_chunks(g_ml_b, feat_dtype); c_da = to_chunks(g_da_b, feat_dtype); c_prof = to_chunks(g_prof_b, feat_dtype)
            c_mt = to_chunks(g_mt_b); c_am = to_chunks(g_am_b); c_ma = to_chunks(g_ma_b)
            c_pr = to_chunks(g_pr_b, feat_dtype); c_sty = to_chunks(g_sty_b)
            c_fp = to_chunks(g_fp_b); c_fpm = to_chunks(g_fpm_b)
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
            last_ent = last_kl = last_kl_ref = last_sacc = last_fp_l = last_abs_l = 0.0
            kl_stop = False
            for _ in range(args.ppo_epochs):
                if accel.is_xla:
                    perm = pad_indices_to_multiple(torch.from_numpy(np.random.permutation(C_TOT)).to(train_dev, dtype=torch.long), args.mb_chunks)
                    mb_slices = [(i, i + args.mb_chunks) for i in range(0, int(perm.shape[0]), args.mb_chunks)]
                else:
                    perm = torch.randperm(C_TOT, device=train_dev)
                    mb_slices = build_mb_slices(int(perm.shape[0]), args.mb_chunks)

                ep_kl_sum_t = torch.zeros((), device=train_dev, dtype=torch.float32)
                last_ent_t = torch.zeros((), device=train_dev, dtype=torch.float32)
                last_kl_t = torch.zeros((), device=train_dev, dtype=torch.float32)
                last_kl_ref_t = torch.zeros((), device=train_dev, dtype=torch.float32)
                last_sacc_t = torch.zeros((), device=train_dev, dtype=torch.float32)
                last_fpl_t = torch.zeros((), device=train_dev, dtype=torch.float32)
                last_absl_t = torch.zeros((), device=train_dev, dtype=torch.float32)
                n_mb_cnt = 0

                for mb_i, (s_i, e_i) in enumerate(mb_slices):
                    mb = perm[s_i:e_i]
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
                        nlp, ent, val, obs_v, opp_pred, sty_logits, opp_fp_pred, (nl_act, nl_mv, nl_th, nl_ml, nl_da) = model.evaluate_sequence_v10(
                            c_gf[:, mb], mctx_mb, c_mv[:, mb], c_th[:, mb], c_ml[:, mb], c_da[:, mb], c_prof[:, mb],
                            c_am[:, mb], c_ma[:, mb], c_pr[:, mb], c_ac[:, mb], c_amv[:, mb], c_aim[:, mb],
                            c_h0[mb], c_s0[mb], c_dp[:, mb],
                        )
                        t_oval = c_oval[:, mb].reshape(N_mb); t_ret = c_ret[:, mb].reshape(N_mb)
                        t_olp = c_olp[:, mb].reshape(N_mb); t_adv = c_adv[:, mb].reshape(N_mb)
                        t_ac = c_ac[:, mb].reshape(N_mb); t_ma = c_ma[:, mb].reshape(N_mb, N_ACT)
                        t_aux_tgt = c_pr[:, mb, :AUX_OPP_DIM].reshape(N_mb, AUX_OPP_DIM).float()
                        t_sty_tgt = c_sty[:, mb].reshape(N_mb)
                        t_fp_tgt = c_fp[:, mb].reshape(N_mb, OPP_FP_DIM)
                        t_fp_mask = c_fpm[:, mb].reshape(N_mb)

                        idx_n = torch.arange(N_mb, device=train_dev)
                        mv_ok = t_ma[idx_n, t_ac].float()
                        kl_ref = (
                            cat_kl(rl_act, nl_act)
                            + mv_ok * cat_kl(rl_mv[idx_n, t_ac], nl_mv[idx_n, t_ac])
                            + (t_ac == 1).float() * cat_kl(rl_th, nl_th)
                            + (t_ac == 2).float() * cat_kl(rl_ml, nl_ml)
                            + (t_ac == 3).float() * cat_kl(rl_da, nl_da)
                        ).mean()

                        v_pred_clip = t_oval + (val - t_oval).clamp(-0.2, 0.2)
                        vf = 0.5 * torch.max((val - t_ret) ** 2, (v_pred_clip - t_ret) ** 2).mean()
                        ovf = 0.5 * ((obs_v - t_ret) ** 2).mean()
                        aux_l = F.smooth_l1_loss(opp_pred.float(), t_aux_tgt)

                        valid_sty = t_sty_tgt >= 0
                        sty_l = F.cross_entropy(sty_logits, t_sty_tgt, ignore_index=-100) if bool(valid_sty.any().item()) else torch.zeros((), device=train_dev)

                        # 连续 8 维对手行为指纹 Smooth-L1 监督（迫使慢 GRU 学出可 Zero-Shot 外推的风格流形）
                        # Continuous 8-dim opponent behavioral fingerprint loss for zero-shot OOD adaptation
                        fp_per_tok = F.smooth_l1_loss(opp_fp_pred.float(), t_fp_tgt, reduction="none").mean(dim=-1)
                        fp_denom = t_fp_mask.sum().clamp_min(1.0)
                        fp_l = (fp_per_tok * t_fp_mask).sum() / fp_denom

                        log_ratio = (nlp - t_olp).clamp(-6.0, 6.0)
                        ratio = log_ratio.exp()
                        approx_kl_t = ((ratio - 1.0) - log_ratio).mean()
                        pg = -torch.min(ratio * t_adv, torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * t_adv).mean()
                        loss = (
                            pg + 0.5 * vf + 0.25 * ovf + 0.12 * aux_l
                            + eff_style_cls_coef * sty_l
                            + eff_opp_fp_coef * fp_l
                            - ent_coef * ent.mean()
                            + kl_anc * kl_ref
                        )

                        # Offline-to-Online 选择性高光策略吸收（带 warmup、独立梯度裁剪与 KL 保护）
                        # Selective AWR policy absorption with GRU warmup, independent grad norm cap & KL anchor
                        abs_l_val = torch.zeros((), device=train_dev)
                        abs_loss = None
                        abs_fired = (not args.disable_offline_bc) and abs_buf is not None and abs_coef_now > 0.0 and (mb_i % max(1, args.abs_every_mb) == 0)
                        if abs_fired:
                            abs_batch = abs_buf.sample_batch(args.abs_batch_seqs, train_dev)
                            abs_loss, _ = compute_absorption_loss(
                                model, map_grids_abs, abs_batch,
                                abs_coef=abs_coef_now, ref_model=ref_model,
                                kl_coef=args.abs_kl_coef, fp_coef=args.abs_fp_coef,
                                is_xla=accel.is_xla, warmup_len=args.abs_warmup_len,
                            )
                            abs_l_val = abs_loss.detach().float()
                            if accel.is_xla or args.abs_grad_cap <= 0.0:
                                loss = loss + abs_loss

                    if abs_fired and abs_loss is not None and (not accel.is_xla) and args.abs_grad_cap > 0.0:
                        # 先反传并裁剪在线 PPO，再对离线吸收独立求导并限幅 <= abs_grad_cap 后叠加，杜绝 BC 淹没 PPO
                        # Backward & clip online PPO first, then cap offline absorption grad norm independently
                        opt.zero_grad(set_to_none=True)
                        if accel.use_scaler:
                            scaler.scale(loss).backward()
                            scaler.unscale_(opt)
                        else:
                            loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                        active_p = [p for p in model.parameters() if p.requires_grad]
                        abs_grads = torch.autograd.grad(abs_loss.float(), active_p, allow_unused=True)
                        sq_sum = torch.zeros((), device=train_dev, dtype=torch.float32)
                        for g_t in abs_grads:
                            if g_t is not None:
                                sq_sum = sq_sum + g_t.float().pow(2).sum()
                        abs_gnorm = sq_sum.sqrt().clamp_min(1e-8)
                        abs_scale = float(torch.clamp(float(args.abs_grad_cap) / abs_gnorm, max=1.0).item())
                        for p_t, g_t in zip(active_p, abs_grads):
                            if g_t is not None and bool(torch.isfinite(g_t).all().item()):
                                if p_t.grad is None:
                                    p_t.grad = (g_t.float() * abs_scale).to(p_t.dtype)
                                else:
                                    p_t.grad.add_(g_t.to(p_t.grad.dtype), alpha=abs_scale)
                        if accel.use_scaler:
                            scaler.step(opt)
                            scaler.update()
                        else:
                            opt.step()
                    else:
                        accel.backward_and_step(loss, opt, scaler, model, max_grad_norm=0.5)
                    with torch.no_grad():
                        ep_kl_sum_t = ep_kl_sum_t + approx_kl_t.detach().float()
                        last_ent_t = ent.detach().mean().float()
                        last_kl_t = approx_kl_t.detach().float()
                        last_kl_ref_t = kl_ref.detach().float()
                        last_fpl_t = fp_l.detach().float()
                        if abs_fired:
                            last_absl_t = abs_l_val
                        if bool(valid_sty.any().item()):
                            last_sacc_t = (sty_logits.detach().argmax(dim=-1)[valid_sty] == t_sty_tgt[valid_sty]).float().mean() * 100.0
                    n_mb_cnt += 1

                accel.sync()
                mean_ep_kl = float(ep_kl_sum_t.item()) / max(1, n_mb_cnt)
                last_ent = float(last_ent_t.item())
                last_kl = float(last_kl_t.item())
                last_kl_ref = float(last_kl_ref_t.item())
                last_sacc = float(last_sacc_t.item())
                last_fp_l = float(last_fpl_t.item())
                last_abs_l = float(last_absl_t.item())
                if mean_ep_kl > args.target_kl:
                    kl_stop = True
                    break

            accel.sync_model_to_rollout(model, roll_model)
            upd_dt = time.time() - t_upd_0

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
                    if cur_snap == easiest:
                        cur_snap = max(0, len(snap_pool) - 1)
                        load_v10_compatible_sd(opp_net, snap_pool[cur_snap]["sd"]); opp_net.eval()
                        h_opp.zero_(); s_opp.zero_(); pfsp_ep_clean[:] = False
                    elif cur_snap > easiest:
                        cur_snap -= 1

            if upd in (1, 3, 5, 10) or upd % 15 == 0 or upd == total_updates:
                def tier_wr(tid: int) -> str:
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
                gc = float(torch.tanh(g_src.style_ctx_gate).abs().mean().item())
                print(
                    f"[{args.run_name}] {cur_steps/1e6:5.2f}M/{args.target_steps/1e6:.0f}M (u={upd}/{total_updates} {stg}) "
                    f"{fps:.0f}fps (r={roll_dt:.2f}s/u={upd_dt:.2f}s) sh={sh:.2f} kl={last_kl:.4f}{'*' if kl_stop else ''} klR={last_kl_ref:.3f} ent={last_ent:.2f} "
                    f"| sAcc={last_sacc:4.1f}% fpL={last_fp_l:.3f} absL={last_abs_l:.3f}(c={abs_coef_now:.2f}) gZ={gz:.2f} gA={ga:.2f} gCtx={gc:.2f} "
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

            if sigterm_hit[0]:
                payload = build_resume_payload(
                    clone_sd(ema_src_sd), clone_sd(ema_sd), state_dict_to_cpu(opt.state_dict()),
                    cur_steps, upd, best_score, eval_history, top_ckpts, cw, cg,
                    hi_drop_streak, reg_peak, reg_baseline, snap_pool=snap_pool, cur_snap=cur_snap, anchor_pool=anchor_pool,
                )
                atomic_torch_save(payload, out_dir / "ckpt_latest.pt")
                atomic_write_text(out_dir / "eval_history.json", json.dumps(eval_history, indent=2))
                sync_out_dir(out_dir, args.exp_name, args.drive_root_folder_id, args.enable_rclone)
                print(f"[{args.run_name}][SIGTERM] Atomically saved ckpt_latest.pt at {cur_steps/1e6:.2f}M; exiting cleanly.", flush=True)
                break

            if cur_steps >= next_save_step:
                next_save_step += roll_save_steps
                payload = build_resume_payload(
                    clone_sd(ema_src_sd), clone_sd(ema_sd), state_dict_to_cpu(opt.state_dict()),
                    cur_steps, upd, best_score, eval_history, top_ckpts, cw, cg,
                    hi_drop_streak, reg_peak, reg_baseline, snap_pool=snap_pool, cur_snap=cur_snap, anchor_pool=anchor_pool,
                )
                atomic_torch_save(payload, out_dir / "ckpt_latest.pt")
                sync_out_dir(out_dir, args.exp_name, args.drive_root_folder_id, args.enable_rclone)

            if next_ms_idx < len(milestones) and cur_steps >= milestones[next_ms_idx]:
                ms_m = int(round(milestones[next_ms_idx] / 1_000_000))
                next_ms_idx += 1
                sd_cpu = clone_sd(ema_src_sd)
                ema_snap = clone_sd(ema_sd)
                opt_cpu = state_dict_to_cpu(opt.state_dict())
                ms_hi_best = 0.0
                for etag, esd in [(f"{ms_m}M", sd_cpu), (f"{ms_m}M_ema", ema_snap)]:
                    cand_cpp = out_dir / f"av_eclogite_{etag}.cpp"
                    export_v10_as_v9_cpp(esd, feat_hpp, cand_cpp, inv_temp=args.inv_temp, tag=args.tag_name)
                    res = eval_fulltier_gate(
                        f"{args.run_name}_{etag}", cand_cpp, wd, held_bins,
                        seeds_unseen=(921,), seeds_hi=(901, 902), workers=args.eval_workers, max_ms_limit=8.5,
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
                    if res["faults"] == 0 and res["max_ms"] < 8.5:
                        top_ckpts.append((guarded_comp, res["hi_wr"], etag, clone_sd(esd)))
                        top_ckpts.sort(key=lambda x: -x[0])
                        top_ckpts = top_ckpts[:4]
                        min_hi_req = 55.0 if best_score < 0 else 60.0
                        if guarded_comp > best_score and res["hi_wr"] >= min_hi_req:
                            best_score = guarded_comp
                            atomic_torch_save({"model": clone_sd(esd), "steps": cur_steps, "tag": etag, "eval": res}, best_ckpt_path)
                            atomic_copy(cand_cpp, out_dir / "bot_best_so_far.cpp")
                            print(f"[{args.run_name}] *** NEW BEST guarded={guarded_comp:.2f} (raw={res['comp']:.2f}, alerts={len(reg_alerts)}) HI={res['hi_wr']:.1f}% duet={res['duet793_wr']:.1f}% at {etag} ***", flush=True)
                ms_payload = build_resume_payload(
                    sd_cpu, ema_snap, opt_cpu, cur_steps, upd, best_score, eval_history, top_ckpts, cw, cg,
                    hi_drop_streak, reg_peak, reg_baseline, snap_pool=snap_pool, cur_snap=cur_snap, anchor_pool=anchor_pool,
                )
                atomic_torch_save(ms_payload, out_dir / f"ckpt_{ms_m}M.pt")
                atomic_torch_save(ms_payload, out_dir / "ckpt_latest.pt")
                atomic_write_text(out_dir / "eval_history.json", json.dumps(eval_history, indent=2))
                sync_out_dir(out_dir, args.exp_name, args.drive_root_folder_id, args.enable_rclone)

                if ms_hi_best < 55.0:
                    hi_drop_streak += 1
                    if hi_drop_streak >= 2:
                        print(f"[{args.run_name}][EARLY-STOP] HI_5 dropped twice; stopping to protect ceiling!", flush=True)
                        break
                else:
                    hi_drop_streak = 0

        lib.storm_close()

        if sigterm_hit[0]:
            return

        if args.smoke_updates > 0:
            avg_fps = (total_updates * frames_per_upd) / max(1.0, time.time() - t0)
            print(f"[{args.run_name}] V10 SMOKE TEST PASSED! updates={total_updates} avg_fps={avg_fps:.0f} sAcc={last_sacc:.1f}% fpL={last_fp_l:.3f}", flush=True)
            return

        chosen = [x for x in top_ckpts[: min(3, len(top_ckpts))] if x[1] >= 60.0] or top_ckpts[: min(2, len(top_ckpts))]
        soup_sds = [x[3] for x in chosen] if chosen else [clone_sd(model.state_dict())]
        soup_tags = [x[2] for x in chosen] if chosen else ["final_raw"]
        soup_sd = {k_sd: sum(sd[k_sd].float() for sd in soup_sds) / len(soup_sds) for k_sd in soup_sds[0].keys()}
        atomic_torch_save({"model": soup_sd, "sources": soup_tags}, out_dir / "av-eclogite-soup.pt")

        soup_cpp = out_dir / "av-eclogite-soup.cpp"
        export_v10_as_v9_cpp(soup_sd, feat_hpp, soup_cpp, inv_temp=args.inv_temp, tag=args.tag_name)
        res_soup = eval_fulltier_gate(
            f"FINAL_{args.run_name}_SOUP", soup_cpp, wd, held_bins,
            seeds_unseen=(921, 922), seeds_hi=(901, 902, 903, 904), workers=args.eval_workers, max_ms_limit=7.5,
        )
        sa, sp = check_regression_alerts(res_soup, baseline=reg_baseline, peak=reg_peak)
        res_soup["reg_alerts"] = sa; res_soup["reg_penalty"] = sp; res_soup["guarded_comp"] = round(res_soup["comp"] - sp, 2)

        best_cpp = out_dir / "bot_best_so_far.cpp"
        res_best = eval_fulltier_gate(
            f"FINAL_{args.run_name}_BEST", best_cpp, wd, held_bins,
            seeds_unseen=(921, 922), seeds_hi=(901, 902, 903, 904), workers=args.eval_workers, max_ms_limit=7.5,
        ) if best_cpp.exists() else None
        if res_best is not None:
            ba, bp = check_regression_alerts(res_best, baseline=reg_baseline, peak=reg_peak)
            res_best["reg_alerts"] = ba; res_best["reg_penalty"] = bp; res_best["guarded_comp"] = round(res_best["comp"] - bp, 2)

        winner_cpp = soup_cpp if (res_best is None or res_soup["guarded_comp"] >= res_best["guarded_comp"]) else best_cpp
        winner_res = res_soup if winner_cpp == soup_cpp else res_best
        atomic_copy(winner_cpp, out_dir / "AV_ECLOGITE_CHAMPION.cpp")
        atomic_write_text(out_dir / "FINAL_ECLOGITE_SUMMARY.json", json.dumps({"soup_sources": soup_tags, "soup": res_soup, "best": res_best, "winner": winner_res}, indent=2))
        atomic_write_text(done_flag, "DONE\n")
        sync_out_dir(out_dir, args.exp_name, args.drive_root_folder_id, args.enable_rclone)
        print(f"[{args.run_name}] V10 COMPLETED! WINNER={winner_cpp.name} guarded={winner_res['guarded_comp']} (raw={winner_res['comp']})", flush=True)
    except Exception:
        tb = traceback.format_exc()
        print(f"[{args.run_name}][FATAL]\n{tb}", flush=True)
        atomic_write_text(out_dir / "FATAL_TRACEBACK.txt", tb)
        sync_out_dir(out_dir, args.exp_name, args.drive_root_folder_id, args.enable_rclone)
        sys.exit(1)
    finally:
        if abs_buf is not None:
            abs_buf.close()


if __name__ == "__main__":
    main()
