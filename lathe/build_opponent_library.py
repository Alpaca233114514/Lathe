"""Unified Opponent Modeling & Behavioral Fingerprint Profiling Engine (V10).

Automatically discovers C++17 opponent bots (ext_mit_bots, ext_mit_bots_v2, sparring,
and optional official anchors), compiles them, runs standardized 12-24 game mirrored
arena matches against a fixed ruler (default: versions/av_gabbro_clean_argmax.cpp),
extracts the exact 8-dim continuous behavioral fingerprint matching
cpp/replay_to_absorption_v10.cpp, assigns data-driven (archetype, style_class),
and emits benchmarks/opponent_library/opponent_library.json.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

WINDOWS = os.name == "nt"
EXE = ".exe" if WINDOWS else ""

MAPS: tuple[str, ...] = (
    "twinlakes",
    "yinyang",
    "stonecircle",
    "skybridge",
    "ruins",
    "icefloes",
)

# 与 storm_v10_absorb.py 及 replay_to_absorption_v10.cpp 逐维对齐的 8 维连续指纹定义
# Exact 8-dim continuous behavioral fingerprint schema aligned with V10 absorption
OPP_FP_NAMES: tuple[str, ...] = (
    "throw_per_100t",
    "slash_per_100t",
    "blk_per_slash",
    "cancel_per_recall",
    "dash_per_100t",
    "kick_per_100t",
    "close_dist_ratio",
    "avg_steps_norm",
)

# 语义化行为原型中心与 style_class (0..15) 映射，供无硬编码自动归类
# Semantic behavioral archetype centroids and style_class (0..15) taxonomy
STYLE_CLASS_LEGEND: dict[str, dict[str, Any]] = {
    "0":  {"archetype": "passive_basic",     "desc": "Low-activity or weak baseline opponent"},
    "1":  {"archetype": "iron_parry",        "desc": "High parry efficiency (high blk_per_slash, disciplined slash)"},
    "2":  {"archetype": "feint_recall",      "desc": "Recall-cancel mindgame & wall-recall specialist"},
    "3":  {"archetype": "tempo_sniper",      "desc": "Ranged spacing sniper (high throw, low close_dist_ratio)"},
    "4":  {"archetype": "allround_rl",       "desc": "Balanced high-tempo neural/all-round contender"},
    "5":  {"archetype": "gatekeeper",        "desc": "Defensive mid-parry & controlled-dash gatekeeper"},
    "6":  {"archetype": "brawler_kick",      "desc": "Close-quarters melee/kick pressure specialist"},
    "7":  {"archetype": "av_base",           "desc": "ApexVortex base checkpoint family"},
    "8":  {"archetype": "av_v9",             "desc": "ApexVortex V9 fine-dynamic family"},
    "9":  {"archetype": "high_parry_aggro",  "desc": "Elite high-tempo aggressive parry/throw hybrid"},
    "10": {"archetype": "adaptive_tactician","desc": "Opponent-modeling / adaptive melee-recall tactician"},
    "11": {"archetype": "rollout_search",    "desc": "Nowcast / deep rollout search specialist"},
    "12": {"archetype": "holdout_precision", "desc": "Frozen holdout precision high-WR benchmark"},
    "13": {"archetype": "holdout_policy",    "desc": "Frozen holdout policy-net benchmark"},
    "14": {"archetype": "sparring_mid_hi",   "desc": "Mid-to-strong sparring / heuristic reference"},
    "15": {"archetype": "official_search",   "desc": "Official / Astra-derived search contender"},
}

# 用于行为聚类归类的标准原型特征中心（按 OPP_FP_NAMES 顺序）及维度权重
# Canonical behavioral centroids (ordered as OPP_FP_NAMES) and per-dimension weights
_ARCHETYPE_CENTROIDS: list[tuple[int, str, tuple[float, ...]]] = [
    (1,  "iron_parry",         (1.50, 1.20, 0.58, 0.15, 0.95, 0.25, 0.25, 0.35)),
    (2,  "feint_recall",       (1.80, 0.75, 0.32, 0.55, 1.20, 0.20, 0.24, 0.35)),
    (3,  "tempo_sniper",       (2.40, 0.45, 0.22, 0.15, 1.05, 0.12, 0.15, 0.28)),
    (4,  "allround_rl",        (1.85, 1.00, 0.36, 0.22, 1.55, 0.32, 0.27, 0.30)),
    (5,  "gatekeeper",         (1.45, 0.85, 0.32, 0.20, 1.00, 0.25, 0.24, 0.34)),
    (6,  "brawler_kick",       (1.40, 1.35, 0.25, 0.12, 1.60, 0.75, 0.42, 0.26)),
    (9,  "high_parry_aggro",   (2.10, 1.40, 0.50, 0.25, 1.45, 0.40, 0.30, 0.32)),
    (10, "adaptive_tactician", (1.70, 1.15, 0.35, 0.35, 1.30, 0.50, 0.32, 0.32)),
    (11, "rollout_search",     (2.20, 0.90, 0.38, 0.18, 1.25, 0.28, 0.24, 0.30)),
]
_FP_SCALES: tuple[float, ...] = (0.75, 0.55, 0.22, 0.25, 0.65, 0.30, 0.12, 0.15)


@dataclass
class BotSpec:
    bot_id: str
    name: str
    source_path: Path
    group: str            # TRAIN | HOLDOUT | SPARRING | OFFICIAL | CUSTOM
    collection: str       # ext_mit_bots | ext_mit_bots_v2 | kit_sparring | official | custom
    license_name: str = "MIT"
    source_repo: str = ""
    plugin_name: str = ""
    live_elo: float | None = None
    extra_flags: tuple[str, ...] = ()


def clampf(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_compiled(
    source: Path,
    dest: Path,
    kit_dir: Path,
    extra_flags: tuple[str, ...] = (),
    reuse_bins: bool = True,
) -> tuple[bool, float, str]:
    """Compile a C++17 bot against kit/dart.hpp; auto-retry with -D_USE_MATH_DEFINES on MinGW M_PI errors.
    使用 g++ -std=c++17 -O2 -Ikit 编译单个 Bot，MinGW 遇 M_PI 缺失时自动补 -D_USE_MATH_DEFINES 重试。
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    src_hash = sha256_file(source)[:12]
    stamp_file = dest.with_suffix(dest.suffix + ".sha12")
    if reuse_bins and dest.is_file() and stamp_file.is_file():
        if stamp_file.read_text(encoding="utf-8").strip() == src_hash:
            return True, 0.0, ""

    repo_root = Path(__file__).resolve().parent.parent

    def _rel(p: Path) -> str:
        try:
            return p.resolve().relative_to(repo_root).as_posix()
        except ValueError:
            return p.as_posix()

    def _run_gxx(flags: list[str]) -> tuple[int, float, str]:
        # 使用相对路径 + cwd=repo_root，绕开 Windows MinGW ld.exe 不支持中文绝对路径的限制
        # Use repo-relative paths with cwd=repo_root to avoid MinGW ld.exe non-ASCII path errors on Windows
        cmd = ["g++", "-std=c++17", "-O2", f"-I{_rel(kit_dir)}", *flags, _rel(source), "-o", _rel(dest)]
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, cwd=str(repo_root), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
        return proc.returncode, time.perf_counter() - t0, (proc.stderr or proc.stdout or "")

    flags = list(extra_flags)
    rc, dt, err = _run_gxx(flags)
    if rc != 0 and "M_PI" in err and "-D_USE_MATH_DEFINES" not in flags:
        flags.append("-D_USE_MATH_DEFINES")
        rc, dt2, err = _run_gxx(flags)
        dt += dt2
    if rc == 0:
        stamp_file.write_text(src_hash, encoding="utf-8")
        return True, round(dt, 2), ""
    return False, round(dt, 2), err[:600]


def parse_replay_metrics(replay_path: Path, target_seat: int) -> dict[str, Any]:
    """Parse DART-REPLAY 2 replay and compute exact V10 8-dim behavioral fingerprint for target_seat.
    严格按 replay_to_absorption_v10.cpp 口径解析回放并计算目标座位的 8 维连续行为指纹与事件统计。
    """
    opp_seat = 1 - target_seat
    cf_steps = 800
    actual_ticks = 0
    live_ticks = 0
    close_ticks = 0

    cnt_throw = 0
    cnt_slash = 0
    cnt_kick = 0
    cnt_dash = 0
    cnt_recall = 0
    cnt_block = 0
    cnt_cut = 0
    cnt_kickhit = 0
    cnt_recall_ko = 0
    cnt_fall_self = 0
    cnt_fall_knock = 0
    slash_swings = 0
    slash_whiffs = 0

    target_cancel_ticks: list[int] = []
    opp_kickhit_ticks: set[int] = set()

    with replay_path.open("r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            if line.startswith("CFG "):
                for tok in line.split()[1:]:
                    if tok.startswith("steps="):
                        try:
                            cf_steps = max(1, int(tok.split("=", 1)[1]))
                        except ValueError:
                            pass
            elif line.startswith("S "):
                parts = line.split("|")
                if len(parts) >= 3:
                    p0 = parts[1].strip().split()
                    p1 = parts[2].strip().split()
                    if len(p0) >= 3 and len(p1) >= 3:
                        if p0[0] == "1" and p1[0] == "1":
                            live_ticks += 1
                            dx = int(p0[1]) - int(p1[1])
                            dy = int(p0[2]) - int(p1[2])
                            # 严格对齐 replay_to_absorption_v10.cpp L312：近距阈值 < 1900 mm
                            if dx * dx + dy * dy < 1900 * 1900:
                                close_ticks += 1
            elif line.startswith("A "):
                actual_ticks += 1
            elif line.startswith("E "):
                toks = line.split()
                if len(toks) < 4:
                    continue
                ev_t = int(toks[1])
                ev_type = toks[2]
                a = int(toks[3])
                b = int(toks[4]) if len(toks) > 4 else 0
                c = int(toks[5]) if len(toks) > 5 else 0

                if ev_type == "KICKHIT" and a == opp_seat:
                    opp_kickhit_ticks.add(ev_t)

                if a != target_seat:
                    continue
                if ev_type == "THROW":
                    cnt_throw += 1
                elif ev_type == "SLASH":
                    cnt_slash += 1
                elif ev_type == "KICK":
                    cnt_kick += 1
                elif ev_type == "DASH":
                    cnt_dash += 1
                elif ev_type == "RECALL":
                    cnt_recall += 1
                elif ev_type == "CANCEL":
                    target_cancel_ticks.append(ev_t)
                elif ev_type == "BLOCK":
                    cnt_block += 1
                elif ev_type == "CUT":
                    cnt_cut += 1
                elif ev_type == "KICKHIT":
                    cnt_kickhit += 1
                elif ev_type == "SWING":
                    # EV_SWING: a=seat, b=(slash?1:0), c=nh (hits+blocks)
                    if b == 1:
                        slash_swings += 1
                        if c == 0:
                            slash_whiffs += 1
                elif ev_type == "HIT":
                    # EV_HIT: a=dart_owner, b=victim, c=D.st (6 == D_CALL)
                    if c == 6 and b == opp_seat:
                        cnt_recall_ko += 1
                elif ev_type == "FALL":
                    # EV_FALL: a=victim, b=killer (-1 for self-fall)
                    if b < 0:
                        cnt_fall_self += 1
                    else:
                        cnt_fall_knock += 1

    # 排除同 tick 被敌方踢断的被动取消，仅统计主动假召回取消
    # Exclude involuntary cancels caused by opponent KICKHIT on the same tick
    int_cancel = sum(1 for ct in target_cancel_ticks if ct not in opp_kickhit_ticks)

    ticks_eff = max(1, actual_ticks)
    inv_100t = 100.0 / float(max(25, ticks_eff))
    fp8 = [
        clampf(float(cnt_throw) * inv_100t, 0.0, 10.0),
        clampf(float(cnt_slash) * inv_100t, 0.0, 10.0),
        clampf(float(cnt_block) / float(max(1, cnt_slash)), 0.0, 2.0),
        clampf(float(int_cancel) / float(max(1, cnt_recall)), 0.0, 2.0),
        clampf(float(cnt_dash) * inv_100t, 0.0, 10.0),
        clampf(float(cnt_kick) * inv_100t, 0.0, 10.0),
        clampf(float(close_ticks) / float(max(1, live_ticks)), 0.0, 1.0),
        clampf(float(ticks_eff) / float(max(1, cf_steps)), 0.0, 1.0),
    ]

    return {
        "fp8": fp8,
        "ticks": ticks_eff,
        "live_ticks": live_ticks,
        "close_ticks": close_ticks,
        "cf_steps": cf_steps,
        "throw": cnt_throw,
        "slash": cnt_slash,
        "kick": cnt_kick,
        "dash": cnt_dash,
        "recall": cnt_recall,
        "cancel_int": int_cancel,
        "block": cnt_block,
        "cut": cnt_cut,
        "kickhit": cnt_kickhit,
        "recall_ko": cnt_recall_ko,
        "fall_self": cnt_fall_self,
        "fall_knock": cnt_fall_knock,
        "slash_swings": slash_swings,
        "slash_whiffs": slash_whiffs,
    }


def run_arena_game(
    repo_root: Path,
    arena_rel: str,
    bot_rel: str,
    ref_rel: str,
    map_id: str,
    seed: int,
    swap: bool,
    step_ms: int,
    tmp_root: Path,
) -> dict[str, Any]:
    """Run one deterministic arena duel using workspace-relative POSIX paths (Windows CreateProcess-safe)."""
    run_dir = tmp_root / f"g_{uuid.uuid4().hex[:10]}"
    run_dir.mkdir(parents=True, exist_ok=True)
    try:
        rep_rel = run_dir.relative_to(repo_root).as_posix() + "/replay.txt"
        res_rel = run_dir.relative_to(repo_root).as_posix() + "/result.json"
        b0, n0 = (ref_rel, "ref") if swap else (bot_rel, "bot")
        b1, n1 = (bot_rel, "bot") if swap else (ref_rel, "ref")
        bot_seat = 1 if swap else 0
        cmd = [
            arena_rel,
            "--mode", "0",
            "--map", f"kit/maps/{map_id}.txt",
            "--seed", str(seed),
            "--step-ms", str(step_ms),
            "--first-ms", "1000",
            "--match-cpu-ms", "10000",
            "--match-wall-ms", "35000",
            "--replay", rep_rel,
            "--result", res_rel,
            "--bot", b0, "--name", n0,
            "--bot", b1, "--name", n1,
        ]
        subprocess.run(
            cmd, cwd=repo_root, check=True, timeout=45,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        summary = json.loads((repo_root / res_rel).read_text(encoding="utf-8"))
        seat = summary["seats"][bot_seat]
        winner = int(summary["winner"])
        score = 0.5 if winner == -1 else (1.0 if winner == bot_seat else 0.0)
        scpu = seat.get("step_cpu_ms_x10") or []
        steady = [v / 10.0 for v in scpu[1:]] if len(scpu) > 1 else [0.0]
        replay_stats = parse_replay_metrics(repo_root / rep_rel, bot_seat)
        return {
            "map_id": map_id,
            "seed": seed,
            "seat": bot_seat,
            "score": score,
            "steps": int(summary["steps"]),
            "faults": len(seat.get("faults") or []),
            "retired": bool(seat.get("retired")),
            "first_cpu_ms": float(seat.get("first_cpu_ms", 0.0)),
            "avg_step_ms": sum(steady) / max(1, len(steady)),
            "p99_step_ms": float(seat.get("p99_step_ms", 0.0)),
            "max_step_ms": float(seat.get("max_step_ms", 0.0)),
            "replay": replay_stats,
        }
    finally:
        shutil.rmtree(run_dir, ignore_errors=True)


def assign_archetype_and_style_class(
    fp8: list[float],
    win_rate: float,
    slash_whiff_rate: float,
    group: str,
    collection: str,
) -> tuple[str, int, str]:
    """Data-driven archetype and style_class (0..15) assignment purely from measured fingerprint & performance.
    纯数据驱动的对手原型与 style_class (0..15) 自动归类（完全脱离手写文件名 if/else）。
    """
    thr, sl, blk_sl, can_rec, dsh, kk, close_r, steps_n = fp8

    # 1. 极低活跃度或极低胜率弱陪练归类到 class 0
    if group == "SPARRING" and win_rate < 0.05 and (thr + sl + dsh) < 2.2:
        return "passive_basic", 0, "rule:low_activity_sparring"

    # 2. 冻结 HOLDOUT 高段基准单独标注清晰原型（同时仍由实测指纹区分 precision vs policy）
    if group == "HOLDOUT":
        if blk_sl >= 0.35 or slash_whiff_rate <= 0.65:
            return "holdout_precision", 12, "rule:holdout_high_precision"
        return "holdout_policy", 13, "rule:holdout_policy_benchmark"

    # 3. 显著主导行为特征优先识别（铁壁弹反 / 假召回心理战 / 近身踢砍莽夫 / 远距拉扯狙击）
    if blk_sl >= 0.48 and sl >= 0.45 and slash_whiff_rate <= 0.68:
        if win_rate >= 0.45 and thr >= 1.60:
            return "high_parry_aggro", 9, "rule:dominant_parry_aggro"
        return "iron_parry", 1, "rule:dominant_iron_parry"
    if can_rec >= 0.45 and (thr >= 0.80 or steps_n >= 0.20):
        return "feint_recall", 2, "rule:dominant_feint_recall"
    if kk >= 0.65 or (close_r >= 0.38 and (sl + kk) >= 1.60):
        return "brawler_kick", 6, "rule:dominant_brawler_kick"
    if thr >= 2.00 and close_r <= 0.18 and sl <= 0.70:
        return "tempo_sniper", 3, "rule:dominant_tempo_sniper"

    # 4. 其余对手按标准化 8 维连续指纹欧氏距离自动匹配最近行为原型中心
    # Nearest standardized 8-dim behavioral centroid classification
    best_cls, best_arch, best_dist = 5, "gatekeeper", 1e9
    for cls_id, arch, centroid in _ARCHETYPE_CENTROIDS:
        d2 = 0.0
        for v, c, s in zip(fp8, centroid, _FP_SCALES):
            diff = (v - c) / s
            d2 += diff * diff
        dist = math.sqrt(d2)
        if dist < best_dist:
            best_dist = dist
            best_cls = cls_id
            best_arch = arch

    # 陪练与官方参考锚点在行为无极端主导时落入对应语义参考槽
    if group == "SPARRING" and best_dist > 1.8:
        return "sparring_mid_hi", 14, f"rule:sparring_ref(nearest={best_arch}:{best_dist:.2f})"
    if group == "OFFICIAL" and best_dist > 1.8:
        return "official_search", 15, f"rule:official_ref(nearest={best_arch}:{best_dist:.2f})"
    return best_arch, best_cls, f"centroid:{best_arch}(d={best_dist:.2f})"


def profile_one_bot(
    spec: BotSpec,
    repo_root: Path,
    arena_rel: str,
    ref_rel: str,
    bin_dir: Path,
    tmp_root: Path,
    seeds: list[int],
    step_ms: int,
    workers: int,
    reuse_bins: bool,
) -> dict[str, Any]:
    """Compile and run mirrored arena games for one bot, returning its complete library metadata entry."""
    kit_dir = repo_root / "kit"
    bin_path = bin_dir / f"{spec.bot_id}{EXE}"
    ok, compile_s, compile_err = ensure_compiled(
        spec.source_path, bin_path, kit_dir, extra_flags=spec.extra_flags, reuse_bins=reuse_bins
    )
    if not ok:
        return {
            "id": spec.bot_id,
            "name": spec.name,
            "slug": spec.bot_id,
            "group": spec.group,
            "collection": spec.collection,
            "source_path": spec.source_path.relative_to(repo_root).as_posix(),
            "status": "compile_error",
            "compile_error": compile_err,
        }

    bot_rel = "./" + bin_path.relative_to(repo_root).as_posix()
    jobs = [
        (repo_root, arena_rel, bot_rel, ref_rel, m, sd, sw, step_ms, tmp_root)
        for sd in seeds
        for m in MAPS
        for sw in (False, True)
    ]

    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(lambda a: run_arena_game(*a), jobs))
    elapsed = time.perf_counter() - t0

    n_games = len(rows)
    wins = sum(1 for r in rows if r["score"] == 1.0)
    draws = sum(1 for r in rows if r["score"] == 0.5)
    losses = sum(1 for r in rows if r["score"] == 0.0)
    win_rate = sum(r["score"] for r in rows) / max(1, n_games)

    total_faults = sum(r["faults"] for r in rows)
    total_retired = sum(1 for r in rows if r["retired"])
    avg_step_ms = sum(r["avg_step_ms"] for r in rows) / max(1, n_games)
    p99_step_ms = max(r["p99_step_ms"] for r in rows)
    max_step_ms = max(r["max_step_ms"] for r in rows)
    avg_steps = sum(r["steps"] for r in rows) / max(1, n_games)

    # 聚合 8 维连续行为指纹：使用总事件/总有效步计算稳健池化比率，同时保留逐局均值供对比
    # Aggregate 8-dim continuous behavioral fingerprint (pooled counts for low-variance ratios + per-game mean)
    tot_ticks = sum(r["replay"]["ticks"] for r in rows)
    tot_live = sum(r["replay"]["live_ticks"] for r in rows)
    tot_close = sum(r["replay"]["close_ticks"] for r in rows)
    tot_cf_steps = sum(r["replay"]["cf_steps"] for r in rows)
    tot_throw = sum(r["replay"]["throw"] for r in rows)
    tot_slash = sum(r["replay"]["slash"] for r in rows)
    tot_kick = sum(r["replay"]["kick"] for r in rows)
    tot_dash = sum(r["replay"]["dash"] for r in rows)
    tot_recall = sum(r["replay"]["recall"] for r in rows)
    tot_cancel = sum(r["replay"]["cancel_int"] for r in rows)
    tot_block = sum(r["replay"]["block"] for r in rows)
    tot_cut = sum(r["replay"]["cut"] for r in rows)
    tot_kickhit = sum(r["replay"]["kickhit"] for r in rows)
    tot_recall_ko = sum(r["replay"]["recall_ko"] for r in rows)
    tot_fall_self = sum(r["replay"]["fall_self"] for r in rows)
    tot_fall_knock = sum(r["replay"]["fall_knock"] for r in rows)
    tot_swings = sum(r["replay"]["slash_swings"] for r in rows)
    tot_whiffs = sum(r["replay"]["slash_whiffs"] for r in rows)

    inv_100t_pooled = 100.0 / float(max(25, tot_ticks))
    fp8_pooled = [
        round(clampf(float(tot_throw) * inv_100t_pooled, 0.0, 10.0), 4),
        round(clampf(float(tot_slash) * inv_100t_pooled, 0.0, 10.0), 4),
        round(clampf(float(tot_block) / float(max(1, tot_slash)), 0.0, 2.0), 4),
        round(clampf(float(tot_cancel) / float(max(1, tot_recall)), 0.0, 2.0), 4),
        round(clampf(float(tot_dash) * inv_100t_pooled, 0.0, 10.0), 4),
        round(clampf(float(tot_kick) * inv_100t_pooled, 0.0, 10.0), 4),
        round(clampf(float(tot_close) / float(max(1, tot_live)), 0.0, 1.0), 4),
        round(clampf(float(tot_ticks) / float(max(1, tot_cf_steps)), 0.0, 1.0), 4),
    ]
    fp8_per_game_mean = [
        round(sum(r["replay"]["fp8"][d] for r in rows) / max(1, n_games), 4)
        for d in range(8)
    ]

    slash_whiff_rate = round(float(tot_whiffs) / float(max(1, tot_swings)), 4) if tot_swings > 0 else 0.0

    archetype, style_class, assign_reason = assign_archetype_and_style_class(
        fp8_pooled, win_rate, slash_whiff_rate, spec.group, spec.collection
    )

    plugin_alias = spec.plugin_name or (f"t3_{spec.bot_id}" if spec.group == "TRAIN" else spec.bot_id)

    return {
        "id": spec.bot_id,
        "name": spec.name,
        "slug": spec.bot_id,
        "plugin_name": plugin_alias,
        "alias": spec.source_path.stem,
        "group": spec.group,
        "collection": spec.collection,
        "source_path": spec.source_path.relative_to(repo_root).as_posix(),
        "source_sha256_12": sha256_file(spec.source_path)[:12],
        "source_bytes": spec.source_path.stat().st_size,
        "license": spec.license_name,
        "source_repo": spec.source_repo,
        "live_elo": spec.live_elo,
        "status": "ok",
        "archetype": archetype,
        "style_class": style_class,
        "style_assign_reason": assign_reason,
        # 主监督向量：与 OpponentLibraryRegistry & replay_to_absorption_v10.cpp 完全兼容
        "opp_fp": fp8_pooled,
        "opp_fp_per_game_mean": fp8_per_game_mean,
        "opp_fp_dict": {k: v for k, v in zip(OPP_FP_NAMES, fp8_pooled)},
        "metrics": {
            "games": n_games,
            "wins": wins,
            "draws": draws,
            "losses": losses,
            "win_rate_vs_ref": round(win_rate, 4),
            "avg_steps": round(avg_steps, 1),
            "avg_step_ms": round(avg_step_ms, 2),
            "p99_step_ms": round(p99_step_ms, 2),
            "max_step_ms": round(max_step_ms, 2),
            "faults": total_faults,
            "retired": total_retired,
            "slash_whiff_rate": slash_whiff_rate,
            "compile_sec": compile_s,
            "profile_sec": round(elapsed, 2),
        },
        "events_per_game": {
            "throw": round(tot_throw / max(1, n_games), 3),
            "slash": round(tot_slash / max(1, n_games), 3),
            "block": round(tot_block / max(1, n_games), 3),
            "cut": round(tot_cut / max(1, n_games), 3),
            "kick": round(tot_kick / max(1, n_games), 3),
            "kickhit": round(tot_kickhit / max(1, n_games), 3),
            "dash": round(tot_dash / max(1, n_games), 3),
            "recall": round(tot_recall / max(1, n_games), 3),
            "cancel_int": round(tot_cancel / max(1, n_games), 3),
            "recall_ko": round(tot_recall_ko / max(1, n_games), 3),
            "fall_self": round(tot_fall_self / max(1, n_games), 3),
            "fall_knock": round(tot_fall_knock / max(1, n_games), 3),
        },
    }


# 已知开源仓的轻量溯源表（用于给自动扫描到的源码补全仓库 URL 与线上参考分，不参与 style_class 决策）
_KNOWN_PROVENANCE: dict[str, dict[str, Any]] = {
    "hyperion_v5":                {"repo": "https://github.com/Chth1z/boomerang-hyperion-v5",            "live_elo": 572.5, "plugin": "t3_hyperion_v5"},
    "doubao_v17":                 {"repo": "https://github.com/Necrovel123/doubao-promax",               "live_elo": 551.8, "plugin": "t3_doubao_v17"},
    "orbit_discovery":            {"repo": "https://github.com/renellis-dev/dart-orbit",                 "live_elo": None,  "plugin": "t3_orbit_discovery"},
    "omnidart_v3_2":              {"repo": "https://github.com/Small-tailqwq/omnidart-boomerang",        "live_elo": 576.0, "plugin": "ext_omnidart"},
    "opus_policy_net":            {"repo": "https://github.com/C10H16N5O13P3-JKZL/boomerang-policy-net", "live_elo": 559.1, "plugin": "ext_opusnet"},
    "orbit_challenger":           {"repo": "https://github.com/renellis-dev/dart-orbit",                 "live_elo": None,  "plugin": "ext_challenger"},
    "orbit_endeavour":            {"repo": "https://github.com/renellis-dev/dart-orbit",                 "live_elo": None,  "plugin": "t3_orbit_endeavour"},
    "sol_mindread_pr121":         {"repo": "https://github.com/chen-006/meow-ai-arena/pull/121",         "live_elo": None,  "plugin": "t3_sol_mindread"},
    "gpt56_sol_pr120":            {"repo": "https://github.com/chen-006/meow-ai-arena/pull/120",         "live_elo": None,  "plugin": "t3_gpt56_sol"},
    "astra_challenger_v10_pr107": {"repo": "https://github.com/chen-006/meow-ai-arena/pull/107",         "live_elo": None,  "plugin": "t3_astra_challenger_v10"},
    "four_tick_parry_pr81":       {"repo": "https://github.com/chen-006/meow-ai-arena/pull/81",          "live_elo": None,  "plugin": "t3_four_tick_parry"},
    "xiaojingyu_v1_pr115":        {"repo": "https://github.com/chen-006/meow-ai-arena/pull/115",         "live_elo": None,  "plugin": "t3_xiaojingyu_v1"},
    "hy4_flash_pr88":             {"repo": "https://github.com/chen-006/meow-ai-arena/pull/88",          "live_elo": None,  "plugin": "t3_hy4_flash"},
    "sinan_v1_pr77":              {"repo": "https://github.com/chen-006/meow-ai-arena/pull/77",          "live_elo": None,  "plugin": "t3_sinan_v1"},
    "zerodegress_hy4":            {"repo": "https://github.com/zerodegress/meow-ai-arena-boomerang-code","live_elo": None,  "plugin": "t3_zerodegress_hy4"},
    "zerodegress_hy4flash":       {"repo": "https://github.com/zerodegress/meow-ai-arena-boomerang-code","live_elo": None,  "plugin": "t3_zerodegress_hy4flash"},
    "zerodegress_inkling2mini":   {"repo": "https://github.com/zerodegress/meow-ai-arena-boomerang-code","live_elo": None,  "plugin": "t3_zerodegress_inkling2mini"},
    "zerodegress_ling31flash":    {"repo": "https://github.com/zerodegress/meow-ai-arena-boomerang-code","live_elo": None,  "plugin": "t3_zerodegress_ling31flash"},
    "sparring_strong":            {"repo": "https://github.com/chen-006/meow-ai-arena",                  "live_elo": None,  "plugin": "strong"},
    "sparring_mid":               {"repo": "https://github.com/chen-006/meow-ai-arena",                  "live_elo": None,  "plugin": "mid"},
    "sparring_weak":              {"repo": "https://github.com/chen-006/meow-ai-arena",                  "live_elo": None,  "plugin": "weak"},
    "astra_t":                    {"repo": "https://github.com/chen-006/meow-ai-arena",                  "live_elo": 323.0, "plugin": "astra_t"},
    "astra11":                    {"repo": "https://github.com/chen-006/meow-ai-arena",                  "live_elo": 302.0, "plugin": "astra"},
}


def discover_bots(
    repo_root: Path,
    include_sparring: bool = True,
    include_official: bool = True,
    extra_bots: list[str] | None = None,
) -> list[BotSpec]:
    """Automatically scan ext_mit_bots, ext_mit_bots_v2, sparring, and official benchmark bots."""
    specs: list[BotSpec] = []
    seen_ids: set[str] = set()

    def _add(bot_id: str, path: Path, group: str, collection: str, name: str | None = None) -> None:
        if not path.is_file() or bot_id in seen_ids:
            return
        seen_ids.add(bot_id)
        prov = _KNOWN_PROVENANCE.get(bot_id, {})
        specs.append(
            BotSpec(
                bot_id=bot_id,
                name=name or bot_id,
                source_path=path.resolve(),
                group=group,
                collection=collection,
                license_name="MIT",
                source_repo=str(prov.get("repo", "")),
                plugin_name=str(prov.get("plugin", bot_id)),
                live_elo=prov.get("live_elo"),
            )
        )

    # 1. Existing MIT Top-25 pool (TRAIN + frozen HOLDOUT)
    for grp, sub in (("TRAIN", "train"), ("HOLDOUT", "holdout")):
        d = repo_root / "benchmarks/ext_mit_bots" / sub
        if d.is_dir():
            for p in sorted(d.glob("*.cpp")):
                _add(p.stem, p, grp, "ext_mit_bots")

    # 2. Expanded MIT v2 pool (TRAIN + HOLDOUT)
    for grp, sub in (("TRAIN", "train"), ("HOLDOUT", "holdout")):
        d = repo_root / "benchmarks/ext_mit_bots_v2" / sub
        if d.is_dir():
            for p in sorted(d.glob("*.cpp")):
                _add(p.stem, p, grp, "ext_mit_bots_v2")

    # 3. Official sparring references
    if include_sparring:
        for lv in ("strong", "mid"):
            p = repo_root / "kit/sparring" / f"{lv}.cpp"
            _add(f"sparring_{lv}", p, "SPARRING", "kit_sparring", name=f"sparring_{lv}")

    # 4. Official top reference (astra_t)
    if include_official:
        p = repo_root / "benchmarks/astra_t.cpp"
        _add("astra_t", p, "OFFICIAL", "official", name="astra_t")

    # 5. User-supplied extra bots (--extra-bot id=path)
    for item in extra_bots or []:
        if "=" in item:
            bid, pstr = item.split("=", 1)
            p = (repo_root / pstr) if not Path(pstr).is_absolute() else Path(pstr)
            _add(bid.strip(), p, "CUSTOM", "custom")

    return specs


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Build unified V10 opponent library & 8-dim behavioral fingerprints.")
    parser.add_argument("--ref", default="versions/av_gabbro_clean_argmax.cpp", help="Unified benchmark ruler .cpp")
    parser.add_argument("--output", default="benchmarks/opponent_library/opponent_library.json", help="Output JSON path")
    parser.add_argument("--bin-dir", default="benchmarks/ext_mit_bots_v2/bins/lib_cache", help="Compiled binary cache dir")
    parser.add_argument("--seeds", type=int, default=1, help="Number of seeds per map (1 => 12 games, 2 => 24 games)")
    parser.add_argument("--seed-base", type=int, default=201, help="Starting seed integer")
    parser.add_argument("--step-ms", type=int, default=10, help="Arena step CPU limit in ms")
    parser.add_argument("--workers", type=int, default=4 if WINDOWS else 8, help="Parallel arena worker threads")
    parser.add_argument("--no-sparring", action="store_true", help="Skip kit/sparring bots")
    parser.add_argument("--no-official", action="store_true", help="Skip benchmarks/astra_t.cpp")
    parser.add_argument("--no-reuse-bins", action="store_true", help="Force recompile all bots")
    parser.add_argument("--extra-bot", action="append", default=[], help="Extra bot in id=path format")
    args = parser.parse_args()

    ref_src = (repo_root / args.ref).resolve() if not Path(args.ref).is_absolute() else Path(args.ref).resolve()
    if not ref_src.is_file():
        print(f"ERROR: Reference bot not found: {ref_src}", file=sys.stderr)
        return 2

    out_path = (repo_root / args.output).resolve() if not Path(args.output).is_absolute() else Path(args.output).resolve()
    bin_dir = (repo_root / args.bin_dir).resolve() if not Path(args.bin_dir).is_absolute() else Path(args.bin_dir).resolve()
    bin_dir.mkdir(parents=True, exist_ok=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Ensure arena binary exists
    arena_bin = bin_dir / f"arena{EXE}"
    ok_arena, dt_a, err_a = ensure_compiled(
        repo_root / "kit/arena.cpp", arena_bin, repo_root / "kit", reuse_bins=not args.no_reuse_bins
    )
    if not ok_arena:
        print(f"ERROR: Failed to compile kit/arena.cpp:\n{err_a}", file=sys.stderr)
        return 2

    # Ensure reference ruler binary exists
    ref_bin = bin_dir / f"ref_{ref_src.stem}{EXE}"
    ok_ref, dt_r, err_r = ensure_compiled(
        ref_src, ref_bin, repo_root / "kit", reuse_bins=not args.no_reuse_bins
    )
    if not ok_ref:
        print(f"ERROR: Failed to compile ref {ref_src}:\n{err_r}", file=sys.stderr)
        return 2

    arena_rel = arena_bin.relative_to(repo_root).as_posix()
    ref_rel = "./" + ref_bin.relative_to(repo_root).as_posix()

    specs = discover_bots(
        repo_root,
        include_sparring=not args.no_sparring,
        include_official=not args.no_official,
        extra_bots=args.extra_bot,
    )
    seeds = [args.seed_base + i for i in range(max(1, args.seeds))]
    games_per_bot = len(MAPS) * len(seeds) * 2
    print(
        f"[build_opponent_library] Discovered {len(specs)} bots | ruler={ref_src.name} | "
        f"{games_per_bot} games/bot (seeds={seeds}, step_ms={args.step_ms}, workers={args.workers})",
        flush=True,
    )

    tmp_root = bin_dir / "_tmp_runs"
    tmp_root.mkdir(parents=True, exist_ok=True)

    def _flush_json(cur_entries: list[dict[str, Any]]) -> dict[str, Any]:
        grp_order = {"HOLDOUT": 0, "TRAIN": 1, "OFFICIAL": 2, "SPARRING": 3, "CUSTOM": 4}
        sorted_entries = sorted(
            cur_entries,
            key=lambda e: (
                grp_order.get(e.get("group", "CUSTOM"), 9),
                -(e.get("metrics", {}).get("win_rate_vs_ref", -1.0)),
                e["id"],
            ),
        )
        pl = {
            "schema_version": "v10.opponent_library.v1",
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "ruler": {
                "name": ref_src.stem,
                "source_path": ref_src.relative_to(repo_root).as_posix(),
                "games_per_bot": games_per_bot,
                "maps": list(MAPS),
                "seeds": seeds,
                "step_cpu_ms": args.step_ms,
            },
            "fp8_names": list(OPP_FP_NAMES),
            "fp8_formula": {
                "throw_per_100t": "clamp(throw * 100 / max(25, ticks), 0, 10)",
                "slash_per_100t": "clamp(slash * 100 / max(25, ticks), 0, 10)",
                "blk_per_slash": "clamp(block / max(1, slash), 0, 2)",
                "cancel_per_recall": "clamp(intentional_cancel / max(1, recall), 0, 2)",
                "dash_per_100t": "clamp(dash * 100 / max(25, ticks), 0, 10)",
                "kick_per_100t": "clamp(kick * 100 / max(25, ticks), 0, 10)",
                "close_dist_ratio": "clamp(ticks_dist_lt_1900mm / max(1, live_ticks), 0, 1)",
                "avg_steps_norm": "clamp(ticks / max(1, cf_steps), 0, 1)",
            },
            "style_class_legend": STYLE_CLASS_LEGEND,
            "summary": {
                "total_bots": len(sorted_entries),
                "ok_bots": sum(1 for e in sorted_entries if e.get("status") == "ok"),
                "train_bots": sum(1 for e in sorted_entries if e.get("group") == "TRAIN" and e.get("status") == "ok"),
                "holdout_bots": sum(1 for e in sorted_entries if e.get("group") == "HOLDOUT" and e.get("status") == "ok"),
                "total_profile_sec": round(time.perf_counter() - t_all, 2),
            },
            "opponents": sorted_entries,
        }
        tmp_out = out_path.with_suffix(".json.tmp")
        tmp_out.write_text(json.dumps(pl, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp_out, out_path)
        return pl

    entries: list[dict[str, Any]] = []
    t_all = time.perf_counter()
    try:
        header = (
            f"{'ID':28s} | {'GRP':8s} | {'WR':6s} | {'AvgMs':5s} | {'MaxMs':5s} | {'Flt':3s} | "
            f"{'Whiff':5s} | {'Cls':3s} {'ARCHETYPE':18s} | FP8 [thr,sl,b/s,c/r,dsh,kk,cls,stp]"
        )
        print(header, flush=True)
        print("-" * len(header), flush=True)
        for spec in specs:
            entry = profile_one_bot(
                spec=spec,
                repo_root=repo_root,
                arena_rel=arena_rel,
                ref_rel=ref_rel,
                bin_dir=bin_dir,
                tmp_root=tmp_root,
                seeds=seeds,
                step_ms=args.step_ms,
                workers=args.workers,
                reuse_bins=not args.no_reuse_bins,
            )
            entries.append(entry)
            _flush_json(entries)
            if entry["status"] != "ok":
                print(f"{spec.bot_id:28s} | {spec.group:8s} | COMPILE_ERROR", flush=True)
                continue
            m = entry["metrics"]
            fp = entry["opp_fp"]
            fp_str = ",".join(f"{v:.2f}" for v in fp)
            print(
                f"{entry['id']:28s} | {entry['group']:8s} | {m['win_rate_vs_ref']*100:5.1f}% | "
                f"{m['avg_step_ms']:5.2f} | {m['max_step_ms']:5.2f} | {m['faults']:3d} | "
                f"{m['slash_whiff_rate']*100:4.1f}% | {entry['style_class']:3d} {entry['archetype']:18s} | [{fp_str}]",
                flush=True,
            )
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    payload = _flush_json(entries)
    print(f"\n[build_opponent_library] Wrote {out_path} ({len(entries)} entries, {payload['summary']['total_profile_sec']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
