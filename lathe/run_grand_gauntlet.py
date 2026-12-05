"""Ultra-Strict Multi-Stage Grand Gauntlet for ApexVortex Candidate Selection.
严格无偏多阶段终审大考脚本：
- 严格对齐线上 dartfu-v3 10ms 单步 CPU 时限与完整编译标志，使用仓库相对路径规避 Windows MinGW 中文路径链接缺陷；
- 支持从本机 .pt 一键构造并导出同盆地线性权重融合（Soup）候选，全部统一 inv_temp=0.0 + AntiSelf(h=1) 干净导出；
- 两阶段防过拟合：Stage 1 对 27 名跨梯队强敌（含 7 名完全未见过的外部 MIT 强敌）初筛，Stage 2 换全套新种子做 1,440 局/候选终审 + 144 局/对直接正面对决与配对显著性检验；
- 每完成一位候选即通过 .tmp -> os.replace 原子落盘，随时中断可无损续跑。
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
COLAB_DIR = REPO_ROOT / "lathe"
KIT_DIR = REPO_ROOT / "kit"
OUT_DIR = REPO_ROOT / "benchmarks" / "grand_gauntlet"
CAND_SRC_DIR = OUT_DIR / "candidates"
BIN_DIR = OUT_DIR / "bins"
MAPS = ("twinlakes", "yinyang", "stonecircle", "skybridge", "ruins", "icefloes")

sys.path.insert(0, str(COLAB_DIR))
from certify_600_elo import fit_anchored_bt_elo  # noqa: E402
from export_v9_finedyn import export_v9_finedyn_cpp  # noqa: E402
from storm_v9_finedyn import StormNetV9FineDyn  # noqa: E402


def run_one_match(args):
    """Run one strict dartfu-v3 arena match using repo-relative paths (Windows UTF-8 safe).
    使用仓库相对路径与 kit/maps/{mp}.txt 执行单局严格裁判对局，完整解析耗时、故障、战技与败因。
    """
    arena_rel, b0_rel, b1_rel, mp, sd, seat, step_ms = args
    tmp_root = OUT_DIR / "tmp"
    tmp_root.mkdir(parents=True, exist_ok=True)
    td = tempfile.mkdtemp(prefix="gg_", dir=str(tmp_root))
    rp_abs = Path(td) / "r.json"
    rep_abs = Path(td) / "rep.txt"
    rp_rel = rel_posix(rp_abs)
    rep_rel = rel_posix(rep_abs)
    try:
        subprocess.run(
            [
                arena_rel, "--mode", "0", "--map", f"kit/maps/{mp}.txt", "--seed", str(sd),
                "--step-ms", str(step_ms), "--first-ms", "1000", "--match-cpu-ms", "10000", "--match-wall-ms", "35000",
                "--mem-mb", "512", "--stack-mb", "64", "--replay", rep_rel, "--result", rp_rel,
                "--bot", b0_rel, "--name", "p0", "--bot", b1_rel, "--name", "p1",
            ],
            cwd=str(REPO_ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=55,
        )
        rj = json.loads(rp_abs.read_text(encoding="utf-8"))
        w = int(rj["winner"])
        pts = 1.0 if w == seat else (0.5 if w == -1 else 0.0)
        opp = 1 - seat

        pinfo = rj.get("seats", rj.get("players", []))
        max_ms = 0.0
        p99_ms = 0.0
        seat_faults = 0
        if len(pinfo) > seat and isinstance(pinfo[seat], dict):
            max_ms = float(pinfo[seat].get("max_step_ms", pinfo[seat].get("max_ms", 0.0)))
            p99_ms = float(pinfo[seat].get("p99_step_ms", 0.0))
            fl = pinfo[seat].get("faults", 0)
            seat_faults = len(fl) if isinstance(fl, list) else int(fl)

        ev_m, ev_o = collections.Counter(), collections.Counter()
        last_alive = None
        last_opp_blk_step = -999
        cause, killer, end_step = 0, -1, 0
        replay_f_faults = 0

        for ln in rep_abs.read_text(errors="ignore").splitlines():
            if ln.startswith("S "):
                ps = [s.strip() for s in ln.split("|")]
                hdr = ps[0].split()
                step_i = int(hdr[1])
                p_me = [int(x) for x in ps[1 + seat].split()]
                p_op = [int(x) for x in ps[1 + opp].split()]
                d_me = [int(x) for x in ps[3 + seat].split()]
                end_step = step_i
                if p_me[0] == 1:
                    dist = math.hypot(p_me[1] - p_op[1], p_me[2] - p_op[2])
                    last_alive = (step_i, p_me[6], p_me[10], d_me[0], dist)
            elif ln.startswith("E "):
                p = ln.split()
                ev_step = int(p[1])
                ev_t = p[2]
                a0 = int(p[3]) if len(p) > 3 else -1
                if a0 == seat:
                    ev_m[ev_t] += 1
                elif a0 == opp:
                    ev_o[ev_t] += 1
                    if ev_t in ("BLOCK", "BLK"):
                        last_opp_blk_step = ev_step
            elif ln.startswith("RESULT "):
                p = ln.split()
                if int(p[1]) == seat:
                    cause, killer = int(p[4]), int(p[5])
            elif ln.startswith("F "):
                p = ln.split()
                if len(p) > 2 and int(p[2]) == seat:
                    replay_f_faults += 1

        faults = max(seat_faults, replay_f_faults)
        death_tag = "ALIVE"
        if pts == 0.0:
            if cause == 1:
                if last_alive:
                    st_i, st, cd, md, _ = last_alive
                    if st in (1, 2):
                        death_tag = "DART_in_throw"
                    elif md == 0 and cd == 0:
                        death_tag = "DART_hold_cd0"
                    elif md == 0:
                        death_tag = "DART_hold_cdpos"
                    elif st_i - last_opp_blk_step <= 45:
                        death_tag = "DART_post_opp_blk"
                    else:
                        death_tag = "DART_empty_other"
                else:
                    death_tag = "DART_other"
            elif cause == 2:
                if last_alive:
                    _, _, cd, md, _ = last_alive
                    death_tag = "SLASH_while_holding" if md == 0 else "SLASH_while_empty"
                else:
                    death_tag = "SLASH_other"
            elif cause == 3:
                st_i = last_alive[0] if last_alive else end_step
                if killer < 0:
                    death_tag = "FALL_self_collapse" if st_i >= 240 else "FALL_self_early"
                else:
                    death_tag = "FALL_knocked"
            else:
                death_tag = f"OTHER_c{cause}"

        return {
            "pts": pts, "ev_m": ev_m, "ev_o": ev_o, "cause": cause, "killer": killer,
            "death_tag": death_tag, "end_step": end_step, "max_ms": max_ms, "p99_ms": p99_ms, "faults": faults,
        }
    finally:
        shutil.rmtree(td, ignore_errors=True)


COMPILE_FLAGS = [
    "-std=c++17", "-O2", "-static", "-s",
    "-ftemplate-depth=128", "-fconstexpr-depth=128",
    "-fconstexpr-ops-limit=10000000", "-fmax-errors=20",
    "-fno-diagnostics-show-caret", "-Werror=return-type",
]

# Full 27-opponent strict benchmark pool covering 6 distinct tiers
# 27 名跨梯队强敌池：7 名全未见过 MIT 外部强敌 + 3 名训练池 MIT 强敌 + 4 名经典高段锚 + 5 名未见社区/EP12 + 5 名高段影子 + 3 名自家现役/旧版基线
# Anchors recalibrated on 2026-12-04:
# - HighUnseenBT & UnseenBT under --v10-unseen (strict zero-leakage): ONLY genuinely unseen external anchors (ext_omnidart=561.6, ext_opusnet=551.5; UNSEEN_MIT4)
# - Training-pool opponents (duet793, ref487, astra507, astra_t, u_opus12) are marked is_unseen=False under --v10-unseen so trained bots never contaminate UnseenBT/HighUnseenBT
# - Floor-gate-only low anchors: astra507=439.5 (>=75% floor), astra_t=328.2 (>=80% floor)
# - ext_doubao demoted to non-anchor (local v17 severely mismatched vs live v23 and trained in MIT_TRAIN)
OPPONENT_SPECS: list[dict] = [
    # Tier 1: UNSEEN_MIT7 (never in v15 or V9.6 training!)
    {"id": "ext_omnidart", "grp": "UNSEEN_MIT7", "cpp": "benchmarks/ext_mit_bots/holdout/omnidart_v3_2.cpp", "anchor": 561.6, "is_ext": True, "is_unseen": True, "is_high_anchor": True, "live_bot_id": "b_d5ba7112a3ee", "live_version_id": "v_ac49c0d5c988"},
    {"id": "ext_opusnet", "grp": "UNSEEN_MIT7", "cpp": "benchmarks/ext_mit_bots/holdout/opus_policy_net.cpp", "anchor": 551.5, "is_ext": True, "is_unseen": True, "is_high_anchor": True, "live_bot_id": "b_726f452d29e1", "live_version_id": "v_c847d4f30a2a"},
    {"id": "ext_challenger", "grp": "UNSEEN_MIT7", "cpp": "benchmarks/ext_mit_bots/holdout/orbit_challenger.cpp", "anchor": None, "is_ext": True, "is_unseen": True, "is_high_anchor": False},
    {"id": "ext_endeavour", "grp": "UNSEEN_MIT7", "cpp": "benchmarks/ext_mit_bots_v2/holdout/orbit_endeavour.cpp", "anchor": None, "is_ext": True, "is_unseen": True, "is_high_anchor": False},
    {"id": "ext_sol_mindread", "grp": "UNSEEN_MIT7", "cpp": "benchmarks/ext_mit_bots_v2/train/sol_mindread_pr121.cpp", "anchor": None, "is_ext": True, "is_unseen": True, "is_high_anchor": False},
    {"id": "ext_gpt56_sol", "grp": "UNSEEN_MIT7", "cpp": "benchmarks/ext_mit_bots_v2/train/gpt56_sol_pr120.cpp", "anchor": None, "is_ext": True, "is_unseen": True, "is_high_anchor": False},
    {"id": "ext_hy4flash", "grp": "UNSEEN_MIT7", "cpp": "benchmarks/ext_mit_bots_v2/train/zerodegress_hy4flash.cpp", "anchor": None, "is_ext": True, "is_unseen": True, "is_high_anchor": False},
    # Tier 2: MIT_TRAIN3 (unseen by v15, in V9.6 train pool)
    {"id": "ext_hyperion", "grp": "MIT_TRAIN3", "cpp": "benchmarks/ext_mit_bots/train/hyperion_v5.cpp", "anchor": 567.9, "is_ext": True, "is_unseen": False, "is_high_anchor": True, "live_bot_id": "b_df0c22cb5044", "live_version_id": "v_d251dbf903b5"},
    {"id": "ext_doubao", "grp": "MIT_TRAIN3", "cpp": "benchmarks/ext_mit_bots/train/doubao_v17.cpp", "anchor": None, "is_ext": True, "is_unseen": False, "is_high_anchor": False},
    {"id": "ext_discovery", "grp": "MIT_TRAIN3", "cpp": "benchmarks/ext_mit_bots/train/orbit_discovery.cpp", "anchor": None, "is_ext": True, "is_unseen": False, "is_high_anchor": False},
    # Tier 3: CLASSIC4 (duet793=v_5278ff767b22 retired@579.2 is high anchor; astra507 & astra_t are floor-gate anchors)
    {"id": "duet793", "grp": "CLASSIC4", "cpp": "benchmarks/public_top/claude_duet_791.cpp", "anchor": 579.2, "is_ext": True, "is_unseen": True, "is_high_anchor": True, "live_bot_id": "b_1bfa063adfdd", "live_version_id": "v_5278ff767b22"},
    {"id": "ref487", "grp": "CLASSIC4", "cpp": "benchmarks/ref_487_public.cpp", "anchor": None, "is_ext": True, "is_unseen": True, "is_high_anchor": False},
    {"id": "astra507", "grp": "CLASSIC4", "cpp": "benchmarks/public_top/pub_r507_b_0efea3348097.cpp", "anchor": 439.5, "is_ext": True, "is_unseen": True, "is_high_anchor": False, "live_bot_id": "b_0efea3348097", "live_version_id": "v_249c08387105"},
    {"id": "astra_t", "grp": "CLASSIC4", "cpp": "benchmarks/astra_t.cpp", "anchor": 328.2, "is_ext": True, "is_unseen": True, "is_high_anchor": False, "live_bot_id": "ai:ep11:astra-t", "live_version_id": "v:official:astra-t"},
    # Tier 4: COMM_EP12_5 (unseen community & EP12 bots)
    {"id": "u_astrasolo", "grp": "COMM_EP12_5", "cpp": "benchmarks/full_tier_bots/comm_boomerang_yvesooi09__astra-solo_bot.cpp", "anchor": None, "is_ext": True, "is_unseen": True, "is_high_anchor": False},
    {"id": "u_sword", "grp": "COMM_EP12_5", "cpp": "benchmarks/full_tier_bots/comm_boomerang_assdbdbdgghyu-alt__sword_bot.cpp", "anchor": None, "is_ext": True, "is_unseen": True, "is_high_anchor": False},
    {"id": "u_glmboom", "grp": "COMM_EP12_5", "cpp": "benchmarks/full_tier_bots/comm_boomerang_yunxiu0621__glm-boomerang_bot.cpp", "anchor": None, "is_ext": True, "is_unseen": True, "is_high_anchor": False},
    {"id": "u_riptide", "grp": "COMM_EP12_5", "cpp": "benchmarks/full_tier_bots/comm_boomerang_zzhou23__riptide_bot.cpp", "anchor": None, "is_ext": True, "is_unseen": True, "is_high_anchor": False},
    {"id": "u_opus12", "grp": "COMM_EP12_5", "cpp": "benchmarks/full_tier_bots/ep12_claude-opus-5.5_player.cpp", "anchor": None, "is_ext": True, "is_unseen": True, "is_high_anchor": False},
    # Tier 5: SHADOW5 (Top-15 ladder style shadow clones)
    {"id": "sh1_parry", "grp": "SHADOW5", "cpp": "colab_storm/overnight_results/Colab_P6_Shadow_Clones/av-shadow1_parry.cpp", "anchor": None, "is_ext": False, "is_unseen": False, "is_high_anchor": False},
    {"id": "sh2_fake", "grp": "SHADOW5", "cpp": "colab_storm/overnight_results/Colab_P6_Shadow_Clones/av-shadow2_fake.cpp", "anchor": None, "is_ext": False, "is_unseen": False, "is_high_anchor": False},
    {"id": "sh3_rl", "grp": "SHADOW5", "cpp": "colab_storm/overnight_results/Colab_P6_Shadow_Clones/av-shadow3_rl.cpp", "anchor": None, "is_ext": False, "is_unseen": False, "is_high_anchor": False},
    {"id": "sh4_midparry", "grp": "SHADOW5", "cpp": "colab_storm/overnight_results/Colab_P6_Shadow_Clones/av-shadow4_midparry.cpp", "anchor": None, "is_ext": False, "is_unseen": False, "is_high_anchor": False},
    {"id": "sh5_cheese", "grp": "SHADOW5", "cpp": "colab_storm/overnight_results/Colab_P6_Shadow_Clones/av-shadow5_cheese.cpp", "anchor": None, "is_ext": False, "is_unseen": False, "is_high_anchor": False},
    # Tier 6: SELF_LIVE3 (active & historical live online versions)
    {"id": "v15_Gabbro_Live", "grp": "SELF_LIVE3", "cpp": "versions/av_gabbro_finedyn.cpp", "anchor": 535.9, "is_ext": False, "is_unseen": False, "is_high_anchor": False},
    {"id": "v13_Hornfels_Live", "grp": "SELF_LIVE3", "cpp": "versions/av_hornfels_limitless.cpp", "anchor": 544.1, "is_ext": False, "is_unseen": False, "is_high_anchor": False},
    {"id": "v10_Quartzite_Live", "grp": "SELF_LIVE3", "cpp": "colab_storm/overnight_results/A4080S_P3_50M/av-quartzite-v1.cpp", "anchor": 541.2, "is_ext": False, "is_unseen": False, "is_high_anchor": False},
]

STAGE2_GROUPS = {"UNSEEN_MIT7", "UNSEEN_MIT4", "MIT_TRAIN3", "MIT_TRAIN6", "CLASSIC4", "SHADOW5"}
STAGE2_EXTRA_IDS = {"v15_Gabbro_Live"}
V10_TRAINED_MIT_IDS = {"ext_sol_mindread", "ext_gpt56_sol", "ext_hy4flash"}
# 下列 CLASSIC4/EP12 对手已以 t3_duet793/t3_ref487/t3_astra507/t2_astra12/t1_opus12 进训练池，启用 --v10-unseen 时必须剔除 is_unseen 防污染
# These CLASSIC4/EP12 bots are in the training plugin pool and must have is_unseen=False under --v10-unseen
V10_TRAINED_POOL_IDS = {"duet793", "ref487", "astra507", "astra_t", "u_opus12"}
FLOOR_MIN_WR = {"astra507": 75.0, "astra_t": 80.0}


def sync_live_anchor_ratings(opp_specs: list[dict], timeout: int = 15) -> dict:
    """Optionally sync active version-matched anchor ratings from live leaderboard API.
    可选在评测前拉取线上天梯校对同版本在役锚点分；若线上 Bot 已换代则打印告警并保留原版本冻结分，防止漂移污染。
    """
    report = {"synced": {}, "version_mismatch": {}, "error": None}
    try:
        entries: list[dict] = []
        for page in (1, 2):
            url = f"https://arena.meowllm.top/api/rank/leaderboard?page_size=200&page={page}"
            req = urllib.request.Request(url, headers={"User-Agent": "meow-agent/1"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            entries.extend(data.get("entries", []))
            if not data.get("has_more"):
                break
        by_bid = {e.get("bot_id"): e for e in entries if isinstance(e, dict) and e.get("bot_id")}
    except Exception as ex:
        report["error"] = str(ex)
        print(f"[anchor-sync] WARN live leaderboard fetch failed ({ex}); using calibrated offline anchors.", flush=True)
        return report

    for sp in opp_specs:
        bid = sp.get("live_bot_id")
        if not bid or sp.get("anchor") is None:
            continue
        ent = by_bid.get(bid)
        if not ent or ent.get("rating") is None:
            continue
        live_ver = ent.get("version_id") or ent.get("active_version_id")
        exp_ver = sp.get("live_version_id")
        old_a = float(sp["anchor"])
        live_r = round(float(ent["rating"]), 1)
        if exp_ver and live_ver and live_ver != exp_ver:
            report["version_mismatch"][sp["id"]] = {
                "expected_ver": exp_ver, "live_ver": live_ver, "frozen_anchor": old_a, "live_rating": live_r,
            }
            print(
                f"[anchor-sync] WARN {sp['id']} online version changed ({exp_ver} -> {live_ver}, live={live_r}); "
                f"keeping frozen version-matched anchor {old_a:.1f}.",
                flush=True,
            )
            continue
        sp["anchor"] = live_r
        report["synced"][sp["id"]] = {"old": old_a, "new": live_r, "delta": round(live_r - old_a, 1)}
        print(f"[anchor-sync] {sp['id']:14s}: {old_a:5.1f} -> {live_r:5.1f} ({live_r - old_a:+5.1f})", flush=True)
    return report


def get_opponent_specs(v10_unseen: bool = False) -> list[dict]:
    """Return opponent specs; when v10_unseen=True, exclude ALL training-pool opponents from is_unseen.
    当评估 V10+ 模型启用 v10_unseen=True 时，移出已进训练池的 3 名 MIT 强敌及 CLASSIC4/EP12 训练对手（duet793/ref487/astra507/astra_t/u_opus12），
    确保 UnseenBT 与 HighUnseenBT 仅由严格零泄漏外部锚点（UNSEEN_MIT4: ext_omnidart, ext_opusnet 等）拟合。
    """
    specs = [dict(sp) for sp in OPPONENT_SPECS]
    if v10_unseen:
        for sp in specs:
            if sp["id"] in V10_TRAINED_MIT_IDS:
                sp["grp"] = "MIT_TRAIN6"
                sp["is_unseen"] = False
                sp["is_high_anchor"] = False
            elif sp["id"] in V10_TRAINED_POOL_IDS:
                sp["is_unseen"] = False
            elif sp["grp"] == "UNSEEN_MIT7":
                sp["grp"] = "UNSEEN_MIT4"
            elif sp["grp"] == "MIT_TRAIN3":
                sp["grp"] = "MIT_TRAIN6"
    return specs


def atomic_write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def rel_posix(p: Path) -> str:
    return p.resolve().relative_to(REPO_ROOT.resolve()).as_posix()


def compile_rel(cpp_path: Path, out_bin: Path, extra_inc: Path | None = None, is_opponent: bool = False) -> Path:
    """Compile using repo-relative paths to avoid Windows MinGW ld.exe non-ASCII path issues.
    使用仓库相对路径调用 g++，避免 Windows MinGW ld.exe 在中文绝对路径下报错；
    己方候选严格使用线上原始参数，仅对依赖 Linux M_PI 的外部对手在失败时回退 -D_USE_MATH_DEFINES。
    """
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    if out_bin.exists() and out_bin.stat().st_mtime >= cpp_path.stat().st_mtime:
        return out_bin
    tmp_bin = out_bin.with_name(f"{out_bin.stem}_{os.getpid()}.tmp.exe")
    inc_flags = [f"-I{rel_posix(KIT_DIR)}"]
    if extra_inc is not None:
        inc_flags.append(f"-I{rel_posix(extra_inc)}")
    cmd = ["g++", *COMPILE_FLAGS, *inc_flags, rel_posix(cpp_path), "-o", rel_posix(tmp_bin)]
    r = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=180)
    if r.returncode != 0 and is_opponent:
        cmd_opp = ["g++", "-D_USE_MATH_DEFINES", *COMPILE_FLAGS, *inc_flags, rel_posix(cpp_path), "-o", rel_posix(tmp_bin)]
        r = subprocess.run(cmd_opp, cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=180)
        if r.returncode != 0:
            cmd_opp_ns = [c for c in cmd_opp if c != "-static"]
            r = subprocess.run(cmd_opp_ns, cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=180)
    # 己方候选严禁剥离 -static 回退，必须 100% 匹配 kit/config.json 线上编译参数
    # Own candidates never strip -static; must compile cleanly with exact kit/config.json online flags
    if r.returncode != 0:
        tmp_bin.unlink(missing_ok=True)
        raise RuntimeError(f"Compile failed for {cpp_path}:\n{r.stderr[:1500]}")
    os.replace(tmp_bin, out_bin)
    return out_bin


def ensure_arena() -> Path:
    prebuilt = REPO_ROOT / "benchmarks" / "ext_mit_bots_v2" / "bins" / "arena.exe"
    if prebuilt.exists():
        return prebuilt
    arena_out = BIN_DIR / "arena.exe"
    if arena_out.exists():
        return arena_out
    arena_cpp = KIT_DIR / "arena.cpp"
    tmp_bin = arena_out.with_name(f"arena_{os.getpid()}.tmp.exe")
    arena_out.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["g++", "-std=c++17", "-O2", "-static", "-s", f"-I{rel_posix(KIT_DIR)}", rel_posix(arena_cpp), "-o", rel_posix(tmp_bin)]
    r = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        raise RuntimeError(f"Arena compile failed:\n{r.stderr[:1500]}")
    os.replace(tmp_bin, arena_out)
    return arena_out


def load_model_sd(pt_path: Path) -> dict[str, torch.Tensor]:
    ck = torch.load(pt_path, map_location="cpu", weights_only=False)
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    return {k: v.detach().float().cpu() for k, v in sd.items()}


def build_and_export_soup(name: str, recipe: list[tuple[Path, float]], force: bool = False) -> Path:
    out_cpp = CAND_SRC_DIR / f"{name}.cpp"
    out_pt = CAND_SRC_DIR / f"{name}.pt"
    if out_cpp.exists() and out_pt.exists() and not force:
        return out_cpp
    CAND_SRC_DIR.mkdir(parents=True, exist_ok=True)
    sds = [(load_model_sd(p), w) for p, w in recipe]
    w_sum = sum(w for _, w in sds)
    merged: dict[str, torch.Tensor] = {}
    keys = list(sds[0][0].keys())
    for k in keys:
        t0 = sds[0][0][k]
        if t0.is_floating_point():
            acc = torch.zeros_like(t0)
            for sd, w in sds:
                acc.add_(sd[k], alpha=w / w_sum)
            merged[k] = acc
        else:
            merged[k] = t0.clone()
    model = StormNetV9FineDyn()
    model.load_state_dict(merged, strict=True)
    tmp_pt = out_pt.with_name(f"{out_pt.name}.{os.getpid()}.tmp")
    torch.save({"model": merged, "recipe": [(rel_posix(p), w) for p, w in recipe]}, tmp_pt)
    os.replace(tmp_pt, out_pt)
    export_v9_finedyn_cpp(
        model=model,
        feat_hpp_path=COLAB_DIR.parent / "cpp" / "storm_feat_v9_finedyn.hpp",
        out_cpp_path=out_cpp,
        inv_temp=0.0,
        tag=name,
        anti_self_fall=True,
    )
    return out_cpp


def build_candidate_registry(force_export: bool = False) -> dict[str, Path]:
    p_gabbro = REPO_ROOT / "benchmarks/autodl_pull/v15_gabbro_storm_best.pt"
    p_slate = REPO_ROOT / "benchmarks/autodl_pull/v96/av_slate_v96_24m.pt"
    p_syenite = REPO_ROOT / "benchmarks/autodl_pull/v96/av_syenite_v96_best.pt"
    p_basalt = REPO_ROOT / "benchmarks/autodl_pull/basalt_16m_storm_best.pt"
    p_granite = REPO_ROOT / "benchmarks/autodl_pull/granite_soup.pt"

    cands: dict[str, Path] = {
        "v15_Live_LegacyPP37": REPO_ROOT / "versions/av_gabbro_finedyn.cpp",
        "CleanGabbro": REPO_ROOT / "versions/av_gabbro_clean_argmax.cpp",
        "Slate_24M": REPO_ROOT / "versions/av_slate_v96_24m.cpp",
        "Syenite_24M_ema": REPO_ROOT / "versions/av_syenite_v96_24m_ema.cpp",
        "Basalt_16M_Clean": build_and_export_soup("Basalt_16M_Clean", [(p_basalt, 1.0)], force=force_export),
        "Granite_Soup_Clean": build_and_export_soup("Granite_Soup_Clean", [(p_granite, 1.0)], force=force_export),
        "Soup_Sy70_Ga30": build_and_export_soup("Soup_Sy70_Ga30", [(p_syenite, 0.70), (p_gabbro, 0.30)], force=force_export),
        "Soup_Sl70_Ga30": build_and_export_soup("Soup_Sl70_Ga30", [(p_slate, 0.70), (p_gabbro, 0.30)], force=force_export),
        "Soup_Sl50_Sy50": build_and_export_soup("Soup_Sl50_Sy50", [(p_slate, 0.50), (p_syenite, 0.50)], force=force_export),
        "Soup_Tri_40Sy_35Sl_25Ga": build_and_export_soup(
            "Soup_Tri_40Sy_35Sl_25Ga",
            [(p_syenite, 0.40), (p_slate, 0.35), (p_gabbro, 0.25)],
            force=force_export,
        ),
    }
    return cands


def check_source_budget(cpp_path: Path) -> dict:
    txt = cpp_path.read_text(encoding="utf-8")
    nc = len(txt)
    nb = len(txt.encode("utf-8"))
    return {"chars": nc, "bytes": nb, "ok": (nc <= 262144 and nb <= 1048576)}


def compile_all(cands: dict[str, Path]) -> tuple[dict[str, Path], dict[str, Path]]:
    cand_bins: dict[str, Path] = {}
    opp_bins: dict[str, Path] = {}
    print(f"[compile] Compiling {len(cands)} candidates + {len(OPPONENT_SPECS)} opponents (exact online flags)...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        futs = {}
        for nm, cp in cands.items():
            ob = BIN_DIR / "cands" / f"{nm}.exe"
            futs[ex.submit(compile_rel, cp, ob)] = ("cand", nm, ob)
        for sp in OPPONENT_SPECS:
            cp = REPO_ROOT / sp["cpp"]
            ob = BIN_DIR / "opps" / f"{sp['id']}.exe"
            futs[ex.submit(compile_rel, cp, ob, None, True)] = ("opp", sp["id"], ob)
        for fu in concurrent.futures.as_completed(futs):
            kind, nm, ob = futs[fu]
            res = fu.result()
            if kind == "cand":
                cand_bins[nm] = res
            else:
                opp_bins[nm] = res
    print(f"[compile] All {len(cand_bins)} candidates & {len(opp_bins)} opponents ready.", flush=True)
    return cand_bins, opp_bins


def eval_candidate_suite(
    cand_name: str,
    cand_bin: Path,
    cand_cpp: Path,
    arena: Path,
    opp_specs: list[dict],
    opp_bins: dict[str, Path],
    seeds: list[int],
    step_ms: int,
    workers: int,
) -> dict:
    t0 = time.time()
    jobs = []
    meta = []
    arena_rel = rel_posix(arena)
    cand_rel = rel_posix(cand_bin)
    for sp in opp_specs:
        ob_rel = rel_posix(opp_bins[sp["id"]])
        for mp in MAPS:
            for sd in seeds:
                for seat in (0, 1):
                    b0, b1 = (cand_rel, ob_rel) if seat == 0 else (ob_rel, cand_rel)
                    jobs.append((arena_rel, b0, b1, mp, sd, seat, step_ms))
                    meta.append((sp, mp, sd, seat))

    by_opp = {}
    by_grp = collections.defaultdict(lambda: [0.0, 0])
    by_map = collections.defaultdict(lambda: {"pts": 0.0, "n": 0, "falls": 0, "self_falls": 0, "draws": 0})
    deaths = collections.Counter()
    ev_tot = collections.Counter()
    opp_ev_tot = collections.Counter()
    tot_pts = 0.0
    tot_n = 0
    tot_faults = 0
    max_ms = 0.0
    p99_ms_list = []

    for sp in opp_specs:
        by_opp[sp["id"]] = {
            "grp": sp["grp"], "anchor": sp["anchor"], "is_ext": sp["is_ext"],
            "is_unseen": sp["is_unseen"], "is_high_anchor": bool(sp.get("is_high_anchor", False)),
            "pts": 0.0, "w": 0, "d": 0, "l": 0, "n": 0,
            "faults": 0, "max_ms": 0.0, "slash": 0, "blk": 0, "cut": 0, "dash": 0,
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(run_one_match, jobs))

    for (sp, mp, sd, seat), r in zip(meta, results):
        pts = r["pts"]
        oid = sp["id"]
        tot_pts += pts
        tot_n += 1
        tot_faults += r["faults"]
        max_ms = max(max_ms, r["max_ms"])
        p99_ms_list.append(r["p99_ms"])
        ev_m = r["ev_m"]
        ev_o = r["ev_o"]
        ev_tot.update(ev_m)
        opp_ev_tot.update(ev_o)

        o = by_opp[oid]
        o["pts"] += pts
        o["n"] += 1
        if pts == 1.0:
            o["w"] += 1
        elif pts == 0.5:
            o["d"] += 1
        else:
            o["l"] += 1
        o["faults"] += r["faults"]
        o["max_ms"] = max(o["max_ms"], r["max_ms"])
        o["slash"] += ev_m["SLASH"]
        o["blk"] += ev_m["BLOCK"] + ev_m["BLK"]
        o["cut"] += ev_m["CUT"]
        o["dash"] += ev_m["DASH"]

        by_grp[sp["grp"]][0] += pts
        by_grp[sp["grp"]][1] += 1

        bm = by_map[mp]
        bm["pts"] += pts
        bm["n"] += 1
        if pts == 0.5:
            bm["draws"] += 1
        if pts == 0.0:
            deaths[r["death_tag"]] += 1
            if r["cause"] == 3:
                bm["falls"] += 1
                if r["killer"] < 0:
                    bm["self_falls"] += 1

    # Four distinct BT Elo tracks:
    # 1. high_unseen_bt_elo (PRIMARY): >=550 version-aligned unseen external anchors ONLY (omnidart, opusnet, duet793)
    # 2. unseen_bt_elo (legacy comparison): all unseen external anchors including floor-gate astra507/astra_t
    # 3. ext_bt_elo: all external anchors (above + hyperion; ext_doubao excluded as non-anchor)
    # 4. all_bt_elo: all anchors including self-lineage live anchors
    high_unseen_rows = [(oid, o["anchor"], o["pts"], o["n"]) for oid, o in by_opp.items() if o["anchor"] is not None and o["is_ext"] and o["is_unseen"] and o["is_high_anchor"]]
    unseen_rows = [(oid, o["anchor"], o["pts"], o["n"]) for oid, o in by_opp.items() if o["anchor"] is not None and o["is_ext"] and o["is_unseen"]]
    ext_rows = [(oid, o["anchor"], o["pts"], o["n"]) for oid, o in by_opp.items() if o["anchor"] is not None and o["is_ext"]]
    all_rows = [(oid, o["anchor"], o["pts"], o["n"]) for oid, o in by_opp.items() if o["anchor"] is not None]

    high_unseen_elo, high_unseen_ci = fit_anchored_bt_elo(high_unseen_rows)
    unseen_elo, unseen_ci = fit_anchored_bt_elo(unseen_rows)
    ext_elo, ext_ci = fit_anchored_bt_elo(ext_rows)
    all_elo, all_ci = fit_anchored_bt_elo(all_rows)

    grp_wr = {g: round(100.0 * s / max(1, n), 2) for g, (s, n) in by_grp.items()}
    mit_s = by_grp["UNSEEN_MIT7"][0] + by_grp["UNSEEN_MIT4"][0] + by_grp["MIT_TRAIN3"][0] + by_grp["MIT_TRAIN6"][0]
    mit_n = by_grp["UNSEEN_MIT7"][1] + by_grp["UNSEEN_MIT4"][1] + by_grp["MIT_TRAIN3"][1] + by_grp["MIT_TRAIN6"][1]
    if mit_n > 0:
        grp_wr["MIT_ALL10"] = round(100.0 * mit_s / mit_n, 2)

    map_summary = {}
    for mp in MAPS:
        bm = by_map[mp]
        map_summary[mp] = {
            "wr": round(100.0 * bm["pts"] / max(1, bm["n"]), 2),
            "n": bm["n"],
            "falls": bm["falls"],
            "self_falls": bm["self_falls"],
            "draws": bm["draws"],
        }
    min_map_wr = min(v["wr"] for v in map_summary.values())
    min_map_name = min(map_summary.items(), key=lambda kv: kv[1]["wr"])[0]

    n_slash = ev_tot["SLASH"]
    n_blk = ev_tot["BLOCK"] + ev_tot["BLK"]
    n_cut = ev_tot["CUT"]
    whiff_pct = round(100.0 * max(0, n_slash - n_blk - n_cut) / max(1, n_slash), 2)
    self_falls_tot = deaths["FALL_self_early"] + deaths["FALL_self_collapse"]
    p99_ms_list.sort()
    p99_overall = round(p99_ms_list[int(0.99 * (len(p99_ms_list) - 1))], 2) if p99_ms_list else 0.0

    opp_out = {}
    for oid, o in by_opp.items():
        opp_out[oid] = {
            "grp": o["grp"],
            "anchor": o["anchor"],
            "wr": round(100.0 * o["pts"] / max(1, o["n"]), 2),
            "w": o["w"], "d": o["d"], "l": o["l"], "n": o["n"],
            "faults": o["faults"], "max_ms": round(o["max_ms"], 2),
            "slash_pg": round(o["slash"] / max(1, o["n"]), 2),
            "blk_pg": round(o["blk"] / max(1, o["n"]), 2),
            "dash_pg": round(o["dash"] / max(1, o["n"]), 2),
        }

    floor_checks = {
        oid: (round(100.0 * by_opp[oid]["pts"] / max(1, by_opp[oid]["n"]), 2) >= req)
        for oid, req in FLOOR_MIN_WR.items()
        if oid in by_opp and by_opp[oid]["n"] > 0
    }
    elapsed = round(time.time() - t0, 1)
    return {
        "candidate": cand_name,
        "cpp": rel_posix(cand_cpp),
        "budget": check_source_budget(cand_cpp),
        "step_ms": step_ms,
        "n_games": tot_n,
        "elapsed_s": elapsed,
        "overall_wr": round(100.0 * tot_pts / max(1, tot_n), 2),
        "high_unseen_bt_elo": high_unseen_elo, "high_unseen_bt_ci95": high_unseen_ci,
        "unseen_bt_elo": unseen_elo, "unseen_bt_ci95": unseen_ci,
        "ext_bt_elo": ext_elo, "ext_bt_ci95": ext_ci,
        "all_bt_elo": all_elo, "all_bt_ci95": all_ci,
        "floor_checks": floor_checks,
        "floor_ok": all(floor_checks.values()) if floor_checks else True,
        "groups": grp_wr,
        "min_map_wr": min_map_wr, "min_map_name": min_map_name,
        "by_map": map_summary,
        "faults": tot_faults,
        "max_ms": round(max_ms, 2),
        "p99_ms": p99_overall,
        "combat_pg": {
            "THR": round(ev_tot["THROW"] / max(1, tot_n), 3),
            "SLASH": round(n_slash / max(1, tot_n), 3),
            "BLK": round(n_blk / max(1, tot_n), 3),
            "CUT": round(n_cut / max(1, tot_n), 3),
            "DASH": round(ev_tot["DASH"] / max(1, tot_n), 3),
            "KICK": round(ev_tot["KICK"] / max(1, tot_n), 3),
            "KICKHIT": round(ev_tot["KICKHIT"] / max(1, tot_n), 3),
            "RECALL": round(ev_tot["RECALL"] / max(1, tot_n), 3),
            "CANCEL": round(ev_tot["CANCEL"] / max(1, tot_n), 3),
            "whiff_slash_pct": whiff_pct,
            "self_falls": self_falls_tot,
            "self_falls_pct": round(100.0 * self_falls_tot / max(1, tot_n), 2),
        },
        "deaths": dict(deaths),
        "by_opp": opp_out,
    }


def exact_two_sided_sign_p(wins: int, losses: int) -> float:
    """Exact two-sided binomial p-value for decisive mirror-pair outcomes (wins vs losses)."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    # Sum C(n, i) * 0.5^n for i = 0..k
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return round(min(1.0, 2.0 * tail), 6)


def run_h2h_matrix(
    names: list[str],
    cand_bins: dict[str, Path],
    arena: Path,
    seeds: list[int],
    step_ms: int,
    workers: int,
    out_path: Path,
) -> dict:
    existing = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {"pairs": {}}
    pairs_out = existing.get("pairs", {})

    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            key = f"{a}__vs__{b}"
            if key in pairs_out:
                print(f"[h2h] Cached {key}: {pairs_out[key]['a_wr']}% (p={pairs_out[key]['pair_p_value']})", flush=True)
                continue
            arena_rel = rel_posix(arena)
            ba, bb = rel_posix(cand_bins[a]), rel_posix(cand_bins[b])
            jobs = []
            meta = []
            for mp in MAPS:
                for sd in seeds:
                    jobs.append((arena_rel, ba, bb, mp, sd, 0, step_ms))
                    meta.append((mp, sd, 0))
                    jobs.append((arena_rel, bb, ba, mp, sd, 1, step_ms))
                    meta.append((mp, sd, 1))
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                res = list(ex.map(run_one_match, jobs))

            # Pair up seat 0 & seat 1 on each (map, seed) for paired significance testing
            # 按 (地图, 种子) 对镜像两局配对，消除先手/选图方差做精确双尾符号检验
            pair_scores = collections.defaultdict(float)
            a_pts = 0.0
            a_w = a_d = a_l = 0
            a_faults = 0
            a_max_ms = 0.0
            by_map = collections.defaultdict(lambda: [0.0, 0])
            for (mp, sd, seat), r in zip(meta, res):
                pts = r["pts"]
                a_pts += pts
                if pts == 1.0:
                    a_w += 1
                elif pts == 0.5:
                    a_d += 1
                else:
                    a_l += 1
                a_faults += r["faults"]
                a_max_ms = max(a_max_ms, r["max_ms"])
                pair_scores[(mp, sd)] += pts
                by_map[mp][0] += pts
                by_map[mp][1] += 1

            pw = sum(1 for v in pair_scores.values() if v > 1.0)
            pt = sum(1 for v in pair_scores.values() if abs(v - 1.0) < 1e-6)
            pl = sum(1 for v in pair_scores.values() if v < 1.0)
            n_tot = len(res)
            a_wr = round(100.0 * a_pts / max(1, n_tot), 2)
            p_val = exact_two_sided_sign_p(pw, pl)
            elo_diff = round(-400.0 * math.log10(max(1e-4, 1.0 / max(1e-4, a_pts / n_tot) - 1.0)), 1) if 0 < a_pts < n_tot else (400.0 if a_pts >= n_tot else -400.0)
            rec = {
                "a": a, "b": b, "n_games": n_tot,
                "a_wr": a_wr, "a_w": a_w, "a_d": a_d, "a_l": a_l,
                "pair_w": pw, "pair_t": pt, "pair_l": pl,
                "pair_p_value": p_val, "elo_diff_a_minus_b": elo_diff,
                "a_faults": a_faults, "a_max_ms": round(a_max_ms, 2),
                "by_map_a_wr": {mp: round(100.0 * s / max(1, n), 1) for mp, (s, n) in by_map.items()},
            }
            pairs_out[key] = rec
            existing["pairs"] = pairs_out
            existing["names"] = names
            existing["seeds"] = seeds
            existing["step_ms"] = step_ms
            atomic_write_json(out_path, existing)
            print(f"[h2h] {a:22s} vs {b:22s}: {a_wr:5.2f}% ({a_w}-{a_d}-{a_l}, pairs {pw}-{pt}-{pl}, dElo={elo_diff:+5.1f}, p={p_val:.4f})", flush=True)
    return existing


def print_summary_table(results: dict[str, dict], title: str) -> None:
    print(f"\n================ {title} ================", flush=True)
    hdr = f"{'Candidate':24s} | {'HighUnsBT':11s} | {'UnseenBT':11s} | {'ExtBT':11s} | {'MIT4/7':6s} | {'Duet':5s} | {'Floor':5s} | {'MinMap':12s} | {'Whf%':5s} | {'Flt':3s} | {'MaxMs':5s}"
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    rows = sorted(
        results.values(),
        key=lambda r: (
            r["faults"] == 0,
            r.get("high_unseen_bt_elo", r["unseen_bt_elo"]),
            r["groups"].get("UNSEEN_MIT4", r["groups"].get("UNSEEN_MIT7", 0.0)),
        ),
        reverse=True,
    )
    for r in rows:
        g = r["groups"]
        duet_wr = r["by_opp"].get("duet793", {}).get("wr", 0.0)
        hu_e = r.get("high_unseen_bt_elo", r["unseen_bt_elo"])
        hu_c = r.get("high_unseen_bt_ci95", r["unseen_bt_ci95"])
        mit_wr = g.get("UNSEEN_MIT4", g.get("UNSEEN_MIT7", 0.0))
        fl_str = "PASS" if r.get("floor_ok", True) else "FAIL"
        mm = f"{r['min_map_wr']:4.1f}({r['min_map_name'][:3]})"
        print(
            f"{r['candidate']:24s} | "
            f"{hu_e:5.1f}±{hu_c:4.1f} | "
            f"{r['unseen_bt_elo']:5.1f}±{r['unseen_bt_ci95']:4.1f} | "
            f"{r['ext_bt_elo']:5.1f}±{r['ext_bt_ci95']:4.1f} | "
            f"{mit_wr:5.2f}% | "
            f"{duet_wr:4.1f}% | "
            f"{fl_str:5s} | "
            f"{mm:12s} | "
            f"{r['combat_pg']['whiff_slash_pct']:4.1f}% | "
            f"{r['faults']:3d} | "
            f"{r['max_ms']:5.2f}",
            flush=True,
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["prepare", "1", "2", "h2h"], required=True)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--step-ms", type=int, default=10)
    ap.add_argument("--cands", nargs="*", default=[])
    ap.add_argument("--v10-unseen", action="store_true", help="Strict V10+ zero-leakage split (UNSEEN_MIT4 + MIT_TRAIN6)")
    ap.add_argument("--sync-live-anchors", action="store_true", help="Sync active version-matched anchor ratings from live leaderboard before eval")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    arena = ensure_arena()
    opp_specs = get_opponent_specs(v10_unseen=args.v10_unseen)
    if args.sync_live_anchors:
        sync_live_anchor_ratings(opp_specs)
    cands = build_candidate_registry(force_export=False)
    cand_bins, opp_bins = compile_all(cands)

    if args.stage == "prepare":
        for nm, cp in cands.items():
            b = check_source_budget(cp)
            print(f"[budget] {nm:24s}: {b['chars']:7d} chars, {b['bytes']:7d} B, ok={b['ok']}", flush=True)
        return

    if args.stage == "1":
        out_path = OUT_DIR / "stage1_results.json"
        saved = json.loads(out_path.read_text(encoding="utf-8")) if (out_path.exists() and not args.force) else {}
        seeds = [101, 202]  # 6 maps x 2 seeds x 2 seats = 24 mirrored games per opponent = 648 games/cand
        target_names = args.cands if args.cands else list(cands.keys())
        for nm in target_names:
            if nm in saved and not args.force:
                print(f"[stage1] Cached {nm}: UnseenBT={saved[nm]['unseen_bt_elo']}±{saved[nm]['unseen_bt_ci95']} MIT7={saved[nm]['groups'].get('UNSEEN_MIT7')}%", flush=True)
                continue
            print(f"[stage1] Running {nm} vs {len(opp_specs)} opponents (648g, strict {args.step_ms}ms)...", flush=True)
            rec = eval_candidate_suite(nm, cand_bins[nm], cands[nm], arena, opp_specs, opp_bins, seeds, args.step_ms, args.workers)
            saved[nm] = rec
            atomic_write_json(out_path, saved)
            print(
                f"[stage1] DONE {nm} ({rec['elapsed_s']}s): UnseenBT={rec['unseen_bt_elo']}±{rec['unseen_bt_ci95']} "
                f"ExtBT={rec['ext_bt_elo']}±{rec['ext_bt_ci95']} MIT7={rec['groups'].get('UNSEEN_MIT7')}% "
                f"Duet={rec['by_opp']['duet793']['wr']}% MinMap={rec['min_map_wr']}({rec['min_map_name']}) Flt={rec['faults']} Max={rec['max_ms']}ms",
                flush=True,
            )
        print_summary_table(saved, "STAGE 1: 27-OPPONENT 648-GAME STRICT 10MS SCREENING")
        return

    if args.stage == "2":
        out_path = OUT_DIR / "stage2_results.json"
        saved = json.loads(out_path.read_text(encoding="utf-8")) if (out_path.exists() and not args.force) else {}
        stage2_opps = [sp for sp in opp_specs if sp["grp"] in STAGE2_GROUPS or sp["id"] in STAGE2_EXTRA_IDS]
        seeds = [5001, 5002, 5003, 5004, 5005, 5006]  # Fresh unseen seeds: 6 maps x 6 seeds x 2 seats = 72g/opp = 1440g/cand
        target_names = args.cands
        if not target_names:
            s1_path = OUT_DIR / "stage1_results.json"
            s1 = json.loads(s1_path.read_text(encoding="utf-8"))
            ranked = sorted(
                s1.values(),
                key=lambda r: (
                    r["faults"] == 0,
                    r.get("high_unseen_bt_elo", r["unseen_bt_elo"]) + 2.0 * r["groups"].get("UNSEEN_MIT4", r["groups"].get("UNSEEN_MIT7", 0.0)),
                ),
                reverse=True,
            )
            target_names = [r["candidate"] for r in ranked[:4]]
            if "v15_Live_LegacyPP37" not in target_names:
                target_names.append("v15_Live_LegacyPP37")
        for nm in target_names:
            if nm in saved and not args.force:
                print(f"[stage2] Cached {nm}: UnseenBT={saved[nm]['unseen_bt_elo']}±{saved[nm]['unseen_bt_ci95']}", flush=True)
                continue
            print(f"[stage2] Running {nm} vs {len(stage2_opps)} core strong opps ({len(stage2_opps)*72}g fresh seeds, strict {args.step_ms}ms)...", flush=True)
            rec = eval_candidate_suite(nm, cand_bins[nm], cands[nm], arena, stage2_opps, opp_bins, seeds, args.step_ms, args.workers)
            saved[nm] = rec
            atomic_write_json(out_path, saved)
            print(
                f"[stage2] DONE {nm} ({rec['elapsed_s']}s): UnseenBT={rec['unseen_bt_elo']}±{rec['unseen_bt_ci95']} "
                f"ExtBT={rec['ext_bt_elo']}±{rec['ext_bt_ci95']} MIT7={rec['groups'].get('UNSEEN_MIT7')}% "
                f"Duet={rec['by_opp']['duet793']['wr']}% MinMap={rec['min_map_wr']}({rec['min_map_name']}) Flt={rec['faults']} Max={rec['max_ms']}ms",
                flush=True,
            )
        print_summary_table(saved, "STAGE 2: 1440-GAME FRESH-SEED STRICT 10MS FINALIST CERTIFICATION")
        return

    if args.stage == "h2h":
        out_path = OUT_DIR / "stage2_h2h.json"
        target_names = args.cands
        if not target_names:
            s2 = json.loads((OUT_DIR / "stage2_results.json").read_text(encoding="utf-8"))
            target_names = list(s2.keys())
        seeds = list(range(9001, 9013))  # 6 maps x 12 seeds x 2 seats = 144 mirrored games per pair
        run_h2h_matrix(target_names, cand_bins, arena, seeds, args.step_ms, args.workers, out_path)


if __name__ == "__main__":
    main()
