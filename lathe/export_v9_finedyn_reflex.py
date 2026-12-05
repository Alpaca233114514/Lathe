"""Exact-Physics Tactical Reflex Guardrail Exporter (v1 + Modular v2) for StormNetV9FineDyn.
精确物理战术护栏导出器（严格零误触发原则 / Hippocratic "First, Do No Harm"）：
保留原 export_v9_finedyn.py 完整压缩与推理逻辑，仅在导出后处理层注入模块化精确物理护栏（全参数从 gi->cfg 读取，零硬编码、零猜测对手主观走位）：

v2 模块化开关（全部默认关闭，便于同权重独立 2x2 消融）：
  - R1 --no-dash-air-slash : S_DASH 冲刺移动段仅在 (持镖且 exact_parry.valid) 或 (无墙且敌在近战冲刺可达距内) 才开放 A_MELEE，根治 0mm 位移空气挥砍废冲刺。
  - R2 --parry-dodge-v2    : 修复旧版 5 项物理 bug：
      (a) 外层白名单纳入 S_RECALL (0 延迟取消) 与 S_THROW/S_THROWN (50% 移速微调)；
      (b) AntiSelf-Lockout 按动作锁死时长动态检查自落坑与预警塌陷格；
      (c) 飞镖威胁触发补入 S_THROW 蓄势与 D_RISE 召回起飞，sim_dart 视野拉至 max(5, lockout)；
      (d) 格挡瞄准复用 predict_exact_parry_frame 精确 t+1 减速滑行坐标，救援优先 0 硬直走位 -> 精确格挡 -> 冲刺。
  - R3 --anti-bait-block   : 治中近距原地 BLOCK 诱饵镖交 7 步硬直被反杀；当持镖 A_MELEE 将触发格挡且敌在冲刺反杀距内 (cd<=slash_pre+2 且未晕眩) 且不击杀敌方时，优先改 6 步安全走位或安全侧冲。
  - R4 --exact-punish      : 仅当敌方新鲜可见且处于不可控硬直 (S_STUN/S_SLASHED/S_KICKED 或近身 S_THROWN) 且 timer>=pre 时，经 dart::Game::step 证实 100% 击杀且己方存活时直接斩杀/踢落坑。

同时完整保留 v1 build_reflex_snippet(anti_whiff, exact_parry_dodge) 接口以兼容 run_harvest_v10_gauntlet.py。
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import torch

COLAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(COLAB_DIR))

from export_v9_finedyn import export_v9_finedyn_cpp  # noqa: E402
from storm_v9_finedyn import StormNetV9FineDyn  # noqa: E402

_ORIG_FUSE_HEAD = (
    "if (gi->cfg.mode == 0 && gi->n == 2 && "
    "(o.me().st == dart::S_FREE || o.me().st == dart::S_THROW || o.me().st == dart::S_THROWN)) {"
)
_ORIG_FUSE_TAIL = "}\ntracker.advance_history(o, enc.foe_est, int(chosen.act));"


def build_reflex_snippet(anti_whiff: bool = True, exact_parry_dodge: bool = True) -> str:
    """Legacy v1 snippet kept intact for backward compatibility with run_harvest_v10_gauntlet.py."""
    parts: list[str] = []
    if anti_whiff:
        parts.append(
            "if (chosen.act == dart::A_MELEE && o.me().st == dart::S_FREE && o.d[o.seat].st == dart::D_HAND) {\n"
            "  const auto& cf = gi->cfg;\n"
            "  bool dart_threat = false;\n"
            "  if (dart::dart_flying(g_now.d[e].st)) {\n"
            "    dart::i64 dd = dart::ilen(g_now.d[e].x - o.me().x, g_now.d[e].y - o.me().y);\n"
            "    dart::i64 d_lim = cf.slash_reach + cf.dart_r + cf.dart_v * (cf.slash_pre + 2) + 300;\n"
            "    if (dd <= d_lim) dart_threat = true;\n"
            "  }\n"
            "  bool foe_possible = !enc.foe_known;\n"
            "  if (!foe_possible) {\n"
            "    dart::i64 fd = dart::ilen(enc.foe_est.x - o.me().x, enc.foe_est.y - o.me().y);\n"
            "    dart::i64 extra = (enc.foe_est.st == dart::S_DASH) ? (cf.dash_v * cf.dash_t) : 600;\n"
            "    dart::i64 f_lim = cf.slash_reach + cf.body_r + cf.delay * cf.run_v + extra;\n"
            "    bool blocked_w = dart::wall_between(gi->M(), o.me().x, o.me().y, enc.foe_est.x, enc.foe_est.y);\n"
            "    if (fd <= f_lim && !(blocked_w && fd > cf.slash_reach + 1000)) foe_possible = true;\n"
            "  }\n"
            "  if (!dart_threat && !foe_possible) {\n"
            "    chosen.act = dart::A_NONE; chosen.ax = 0; chosen.ay = 0; best_act = dart::A_NONE; best_aim = 0;\n"
            "  }\n"
            "}\n"
        )
    if exact_parry_dodge:
        parts.append(
            "if (dart::dart_flying(g_now.d[e].st) && (o.me().st == dart::S_FREE || (gi->cfg.dash_slash && o.me().st == dart::S_DASH))) {\n"
            "  auto sim_dart = [&](const dart::Action& a, int hz, bool& blocked_out) -> int {\n"
            "    dart::Game gd = g_now;\n"
            "    dart::i64 b0 = gd.p[o.seat].n_block;\n"
            "    dart::Action af[dart::MAXP]{};\n"
            "    for (int stp = 0; stp < hz && !gd.over; ++stp) {\n"
            "      af[o.seat] = (stp == 0) ? a : dart::Action{a.mx, a.my, 0, 0, 0, 0};\n"
            "      af[e] = dart::Action{};\n"
            "      gd.step(af);\n"
            "    }\n"
            "    blocked_out = (gd.p[o.seat].n_block > b0);\n"
            "    if (!gd.p[o.seat].alive) return int(gd.p[o.seat].cause);\n"
            "    return 0;\n"
            "  };\n"
            "  bool blk0 = false;\n"
            "  int c0 = sim_dart(chosen, 4, blk0);\n"
            "  if (c0 == dart::K_DART) {\n"
            "    bool rescued = false;\n"
            "    if (gi->cfg.block && o.d[o.seat].st == dart::D_HAND) {\n"
            "      dart::Game gp = g_now;\n"
            "      dart::Action nop[dart::MAXP]{};\n"
            "      for (int pt = 0; pt < 3 && !rescued; ++pt) {\n"
            "        if (pt > 0) gp.step(nop);\n"
            "        dart::i64 dx = gp.d[e].x - o.me().x, dy = gp.d[e].y - o.me().y;\n"
            "        dart::i64 ux = 0, uy = 0;\n"
            "        if (dart::scale_to(dx, dy, 1000, ux, uy)) {\n"
            "          dart::Action pa{chosen.mx, chosen.my, dart::A_MELEE, ux, uy, 0};\n"
            "          bool pb = false;\n"
            "          if (sim_dart(pa, 4, pb) == 0 && pb && !self_falls(pa, 1)) {\n"
            "            chosen = pa; best_act = dart::A_MELEE; rescued = true;\n"
            "          }\n"
            "        }\n"
            "      }\n"
            "    }\n"
            "    if (!rescued && o.me().st == dart::S_FREE) {\n"
            "      int idx[N_MOVE]; for (int i = 0; i < N_MOVE; ++i) idx[i] = i;\n"
            "      std::sort(idx, idx + N_MOVE, [&](int u, int v) { return lg.mv[0][u] > lg.mv[0][v]; });\n"
            "      for (int k = 0; k < N_MOVE; ++k) {\n"
            "        dart::Action wa = decode_action(dart::A_NONE, idx[k], 0);\n"
            "        bool wb = false;\n"
            "        if (sim_dart(wa, 4, wb) == 0 && !self_falls(wa, 1)) {\n"
            "          chosen = wa; best_act = dart::A_NONE; best_mv = idx[k]; best_aim = 0; rescued = true; break;\n"
            "        }\n"
            "      }\n"
            "    }\n"
            "    if (!rescued && o.me().st == dart::S_FREE && enc.act_mask[dart::A_DASH]) {\n"
            "      int didx[N_DASH]; for (int i = 0; i < N_DASH; ++i) didx[i] = i;\n"
            "      std::sort(didx, didx + N_DASH, [&](int u, int v) { return lg.da[u] > lg.da[v]; });\n"
            "      for (int k = 0; k < N_DASH; ++k) {\n"
            "        dart::Action da = decode_action(dart::A_DASH, 0, didx[k]);\n"
            "        bool db = false;\n"
            "        if (sim_dart(da, dh, db) == 0 && !self_falls(da, dh)) {\n"
            "          chosen = da; best_act = dart::A_DASH; best_mv = 0; best_aim = didx[k]; rescued = true; break;\n"
            "        }\n"
            "      }\n"
            "    }\n"
            "  }\n"
            "}\n"
        )
    return "".join(parts)


def _build_r1_mask_snippet() -> str:
    """R1: Mask air dash-slash during S_DASH unless exact parry or target within dash-melee reach."""
    return (
        "// R1: 屏蔽 S_DASH 无目标空气挥砍（仅精确格挡或近身可达时开放冲刺近战）\n"
        "// R1: Mask air dash-slash during S_DASH unless exact parry or foe in dash-melee reach\n"
        "if (gi->cfg.mode == 0 && gi->n == 2 && o.me().st == dart::S_DASH && enc.act_mask[dart::A_MELEE]) {\n"
        "  const auto& cf = gi->cfg;\n"
        "  const bool hold = (o.d[o.seat].st == dart::D_HAND);\n"
        "  auto ep = StormTracker::predict_exact_parry_frame(cf, gi->M(), o.me(), enc.foe_est, enc.fdart_est, o.t);\n"
        "  bool ok_p = (hold && cf.block && ep.valid);\n"
        "  bool ok_f = false;\n"
        "  if (enc.foe_known) {\n"
        "    dart::i64 reach = hold ? cf.slash_reach : cf.kick_reach;\n"
        "    dart::i64 dfe = dart::ilen(enc.foe_est.x - o.me().x, enc.foe_est.y - o.me().y);\n"
        "    if (dfe <= reach + cf.dash_v + cf.run_v && !dart::wall_between(gi->M(), o.me().x, o.me().y, enc.foe_est.x, enc.foe_est.y)) ok_f = true;\n"
        "  }\n"
        "  if (!ok_p && !ok_f) enc.act_mask[dart::A_MELEE] = 0;\n"
        "}\n"
    )


def _build_v2_fuse_block(
    *,
    parry_dodge_v2: bool,
    anti_bait_block: bool,
    exact_punish: bool,
    dodge_locked_dart: bool = False,
) -> str:
    """Build unified exact-physics guardrail block replacing the default AntiSelf block."""
    use_lockout = parry_dodge_v2 or dodge_locked_dart
    # Outer state whitelist: R2/R2L adds S_RECALL & S_DASH; R3/R4 alone keep original AntiSelf untouched on S_FREE/THROW/THROWN
    if use_lockout:
        st_cond = (
            "(o.me().st == dart::S_FREE || o.me().st == dart::S_THROW || o.me().st == dart::S_THROWN "
            "|| o.me().st == dart::S_RECALL || o.me().st == dart::S_DASH)"
        )
    else:
        st_cond = (
            "(o.me().st == dart::S_FREE || o.me().st == dart::S_THROW || o.me().st == dart::S_THROWN "
            "|| o.me().st == dart::S_DASH)"
        )

    lines: list[str] = [
        f"if (gi->cfg.mode == 0 && gi->n == 2 && {st_cond}) {{",
        "const auto& cf = gi->cfg;",
        "const int st_me = int(o.me().st);",
        "const bool hold_me = (o.d[o.seat].st == dart::D_HAND);",
        "const bool can_dm_now = (cf.dash_slash != 0 && st_me == dart::S_DASH && o.me().timer > cf.dash_post && o.me().timer <= cf.dash_t + cf.dash_post);",
        f"const bool can_dash_now = ((st_me == dart::S_FREE{' || st_me == dart::S_RECALL' if use_lockout else ''}) && o.me().cd == 0);",
        "dart::Game g_now = build_present_game(*gi, o, enc);",
        "const int e = 1 - o.seat;",
        "const int dh = int(cf.dash_pre + cf.dash_t + cf.dash_post + 1);",
        "const int sh_lock = int(cf.slash_pre + std::max(cf.slash_post, cf.slash_miss >= 0 ? cf.slash_miss : cf.slash_post));",
        "const int kh_lock = int(cf.kick_pre + cf.kick_post);",
        "const int th_lock = int(cf.throw_pre + cf.throw_post);",
        "auto self_falls = [&](const dart::Action& a, int steps, bool brake_after) -> bool {",
        "  dart::Game gf = g_now;",
        "  gf.d[o.seat].st = dart::D_GONE; gf.d[e].st = dart::D_GONE;",
        "  dart::Action af[dart::MAXP]{};",
        "  for (int stp = 0; stp < steps && !gf.over; ++stp) {",
        "    af[o.seat] = (stp == 0) ? a : (brake_after ? dart::Action{} : dart::Action{a.mx, a.my, 0, 0, 0, 0});",
        "    af[e] = dart::Action{};",
        "    gf.step(af);",
        "  }",
        "  return (!gf.p[o.seat].alive && gf.p[o.seat].cause == dart::K_FALL && gf.p[o.seat].killer < 0);",
        "};",
        "auto sim_dart = [&](const dart::Action& a, int hz, bool& blk_o, bool& fdead_o, dart::i64& lx_o, dart::i64& ly_o) -> int {",
        "  dart::Game gd = g_now;",
        "  dart::i64 b0 = gd.p[o.seat].n_block;",
        "  dart::Action af[dart::MAXP]{};",
        "  for (int stp = 0; stp < hz && !gd.over; ++stp) {",
        "    af[o.seat] = (stp == 0) ? a : dart::Action{a.mx, a.my, 0, 0, 0, 0};",
        "    af[e] = dart::Action{};",
        "    gd.step(af);",
        "  }",
        "  blk_o = (gd.p[o.seat].n_block > b0);",
        "  fdead_o = !gd.p[e].alive;",
        "  lx_o = gd.p[o.seat].x; ly_o = gd.p[o.seat].y;",
        "  if (!gd.p[o.seat].alive) return int(gd.p[o.seat].cause);",
        "  return 0;",
        "};",
        "auto lock_h = [&](const dart::Action& a) -> int {",
        "  if (a.act == dart::A_DASH) return dh;",
        "  if (a.act == dart::A_MELEE) return hold_me ? sh_lock : kh_lock;",
        "  if (a.act == dart::A_THROW) return th_lock;",
        "  if (a.act == dart::A_RECALL || (st_me == dart::S_RECALL && a.act == dart::A_NONE && !a.mx && !a.my)) return 3;",
        "  return 2;",
        "};",
    ]

    # Step A: R4 exact-punish (100% deterministic lethal slash or kick-into-pit)
    if exact_punish:
        lines.append(
            "// R4: 确定性不可控硬直必杀斩/踢落坑（仅新鲜可见且裁判实证100%击杀+己方存活）\n"
            "// R4: Exact lethal slash/kick-pit punish on locked visible foe verified by dart::Game::step\n"
            "if (enc.foe_known && o.p[e].vis && (st_me == dart::S_FREE || can_dm_now)) {\n"
            "  const int fst = int(enc.foe_est.st);\n"
            "  const int pre_m = int(hold_me ? cf.slash_pre : cf.kick_pre);\n"
            "  const dart::i64 mreach = hold_me ? cf.slash_reach : cf.kick_reach;\n"
            "  const dart::i64 dfe = dart::ilen(enc.foe_est.x - o.me().x, enc.foe_est.y - o.me().y);\n"
            "  bool locked_st = (fst == dart::S_STUN || fst == dart::S_SLASHED || fst == dart::S_KICKED);\n"
            "  bool thrown_ok = (fst == dart::S_THROWN && dfe <= mreach - (cf.delay + pre_m) * dart::rdiv(cf.run_v * cf.throw_move, 100));\n"
            "  if ((locked_st || thrown_ok) && enc.foe_est.timer >= pre_m && dfe <= mreach + cf.dash_v * 2) {\n"
            "    dart::Game gp = g_now;\n"
            "    dart::i64 ux0 = 0, uy0 = 0;\n"
            "    if (!dart::scale_to(enc.foe_est.x - o.me().x, enc.foe_est.y - o.me().y, dart::UNIT, ux0, uy0)) { ux0 = dart::UNIT; uy0 = 0; }\n"
            "    dart::Action afp[dart::MAXP]{};\n"
            "    for (int k = 0; k < pre_m && !gp.over; ++k) {\n"
            "      afp[o.seat] = (k == 0) ? dart::Action{0, 0, dart::A_MELEE, ux0, uy0, 0} : dart::Action{};\n"
            "      afp[e] = dart::Action{};\n"
            "      gp.step(afp);\n"
            "    }\n"
            "    dart::i64 ux = 0, uy = 0;\n"
            "    if (gp.p[e].alive && dart::scale_to(gp.p[e].x - gp.p[o.seat].x, gp.p[e].y - gp.p[o.seat].y, dart::UNIT, ux, uy)) {\n"
            "      dart::Action pa{0, 0, dart::A_MELEE, ux, uy, 0};\n"
            "      int phz = hold_me ? (pre_m + 1) : int(cf.kick_pre + cf.kick_stun + 2);\n"
            "      bool pb = false, fdead = false; dart::i64 lx = 0, ly = 0;\n"
            "      if (sim_dart(pa, phz, pb, fdead, lx, ly) == 0 && fdead) {\n"
            "        chosen = pa; best_act = dart::A_MELEE; best_mv = 0;\n"
            "      }\n"
            "    }\n"
            "  }\n"
            "}"
        )

    # Step B: R3 anti-bait-block
    if anti_bait_block:
        lines.append(
            "// R3: 反中近距诱饵镖格挡（敌在冲刺反杀距内且 cd<=slash_pre+2 时，有6步安全走位/侧冲则改闪避）\n"
            "// R3: Anti-bait-block — dodge instead of 7-tick BLOCK lockout when foe can dash-punish\n"
            "if (chosen.act == dart::A_MELEE && hold_me && (st_me == dart::S_FREE || can_dm_now) &&\n"
            "    enc.foe_known && enc.foe_est.st != dart::S_STUN &&\n"
            "    (dart::dart_flying(g_now.d[e].st) || g_now.d[e].st == dart::D_RISE || g_now.p[e].st == dart::S_THROW)) {\n"
            "  const dart::i64 dfe = dart::ilen(enc.foe_est.x - o.me().x, enc.foe_est.y - o.me().y);\n"
            "  const dart::i64 punish_r = cf.dash_t * cf.dash_v + std::max(cf.slash_reach, cf.kick_reach) + cf.run_v;\n"
            "  if (dfe > cf.slash_reach + 2 * cf.run_v && dfe < punish_r && enc.foe_est.cd <= cf.slash_pre + 2) {\n"
            "    bool cb = false, cfdead = false; dart::i64 clx = 0, cly = 0;\n"
            "    sim_dart(chosen, int(cf.slash_pre) + 2, cb, cfdead, clx, cly);\n"
            "    if (cb && !cfdead) {\n"
            "      bool dodged = false;\n"
            "      if (st_me == dart::S_DASH) {\n"
            "        dart::Action kd{};\n"
            "        bool kb = false, kfd = false; dart::i64 klx = 0, kly = 0;\n"
            "        int kh = std::max(6, int(o.me().timer));\n"
            "        if (sim_dart(kd, kh, kb, kfd, klx, kly) == 0 && !self_falls(kd, kh, true)) {\n"
            "          chosen = kd; best_act = dart::A_NONE; best_mv = 0; best_aim = 0; dodged = true;\n"
            "        }\n"
            "      } else {\n"
            "        int idx[N_MOVE]; for (int i = 0; i < N_MOVE; ++i) idx[i] = i;\n"
            "        std::sort(idx, idx + N_MOVE, [&](int u, int v) { return lg.mv[0][u] > lg.mv[0][v]; });\n"
            "        for (int k = 0; k < N_MOVE; ++k) {\n"
            "          dart::Action wa = decode_action(dart::A_NONE, idx[k], 0);\n"
            "          bool wb = false, wfd = false; dart::i64 wlx = 0, wly = 0;\n"
            "          if (sim_dart(wa, 6, wb, wfd, wlx, wly) == 0 && !self_falls(wa, 2, true)) {\n"
            "            chosen = wa; best_act = dart::A_NONE; best_mv = idx[k]; best_aim = 0; dodged = true; break;\n"
            "          }\n"
            "        }\n"
            "        if (!dodged && can_dash_now) {\n"
            "          int didx[N_DASH]; for (int i = 0; i < N_DASH; ++i) didx[i] = i;\n"
            "          std::sort(didx, didx + N_DASH, [&](int u, int v) { return lg.da[u] > lg.da[v]; });\n"
            "          for (int k = 0; k < N_DASH; ++k) {\n"
            "            dart::Action da = decode_action(dart::A_DASH, 0, didx[k]);\n"
            "            bool db = false, dfd = false; dart::i64 dlx = 0, dly = 0;\n"
            "            int hda = std::max(6, dh);\n"
            "            if (sim_dart(da, hda, db, dfd, dlx, dly) == 0 && !self_falls(da, dh, true) &&\n"
            "                dart::ilen(dlx - enc.foe_est.x, dly - enc.foe_est.y) > cf.slash_reach + cf.run_v) {\n"
            "              chosen = da; best_act = dart::A_DASH; best_mv = 0; best_aim = didx[k]; dodged = true; break;\n"
            "            }\n"
            "          }\n"
            "        }\n"
            "      }\n"
            "    }\n"
            "  }\n"
            "}"
        )

    # Step C: AntiSelf (Lockout-aware if parry_dodge_v2 or dodge_locked_dart else original AntiSelf(h=1))
    if use_lockout:
        lines.append(
            "// R2a: 动态硬直视野防自落坑与预警塌陷格熔断（含 S_RECALL 0延迟取消与 S_DASH 跨坑防断）\n"
            "// R2a: Dynamic lockout-horizon self-fall & collapse fuse covering S_RECALL and S_DASH\n"
            "if (st_me == dart::S_DASH) {\n"
            "  if (chosen.act == dart::A_MELEE && self_falls(chosen, hold_me ? sh_lock : kh_lock, true)) {\n"
            "    chosen = dart::Action{}; best_act = dart::A_NONE; best_mv = 0; best_aim = 0;\n"
            "  }\n"
            "} else {\n"
            "  int h0 = lock_h(chosen);\n"
            "  if (self_falls(chosen, h0, true)) {\n"
            "    bool fixed = false;\n"
            "    if (st_me == dart::S_FREE && (best_act == dart::A_NONE || best_act == dart::A_THROW)) {\n"
            "      int idx[N_MOVE]; for (int i = 0; i < N_MOVE; ++i) idx[i] = i;\n"
            "      std::sort(idx, idx + N_MOVE, [&](int u, int v) { return lg.mv[best_act][u] > lg.mv[best_act][v]; });\n"
            "      int h_keep = (best_act == dart::A_THROW) ? th_lock : 2;\n"
            "      for (int k = 0; k < N_MOVE; ++k) {\n"
            "        if (idx[k] == best_mv) continue;\n"
            "        dart::Action cand = decode_action(best_act, idx[k], best_aim);\n"
            "        if (!self_falls(cand, h_keep, true)) { chosen = cand; best_mv = idx[k]; fixed = true; break; }\n"
            "      }\n"
            "    }\n"
            "    if (!fixed) {\n"
            "      int idx[N_MOVE]; for (int i = 0; i < N_MOVE; ++i) idx[i] = i;\n"
            "      std::sort(idx, idx + N_MOVE, [&](int u, int v) { return lg.mv[0][u] > lg.mv[0][v]; });\n"
            "      int req_h = (h0 >= 3) ? 3 : 2;\n"
            "      for (int pass = 0; pass < 2 && !fixed; ++pass) {\n"
            "        for (int k = 0; k < N_MOVE; ++k) {\n"
            "          dart::Action cand = decode_action(dart::A_NONE, idx[k], 0);\n"
            "          if (pass == 1 && !cand.mx && !cand.my) continue;\n"
            "          if (!self_falls(cand, pass == 0 ? req_h : 2, true)) {\n"
            "            chosen = cand; best_act = dart::A_NONE; best_mv = idx[k]; best_aim = 0; fixed = true; break;\n"
            "          }\n"
            "        }\n"
            "      }\n"
            "    }\n"
            "    if (!fixed && can_dash_now) {\n"
            "      int didx[N_DASH]; for (int i = 0; i < N_DASH; ++i) didx[i] = i;\n"
            "      std::sort(didx, didx + N_DASH, [&](int u, int v) { return lg.da[u] > lg.da[v]; });\n"
            "      for (int k = 0; k < N_DASH; ++k) {\n"
            "        dart::Action cand = decode_action(dart::A_DASH, 0, didx[k]);\n"
            "        if (!self_falls(cand, dh, true)) { chosen = cand; best_act = dart::A_DASH; best_mv = 0; best_aim = didx[k]; fixed = true; break; }\n"
            "      }\n"
            "    }\n"
            "  }\n"
            "}"
        )
    else:
        lines.append(
            "if (st_me == dart::S_FREE || st_me == dart::S_THROW || st_me == dart::S_THROWN) {\n"
            "  int h0 = (best_act == dart::A_DASH) ? dh : 1;\n"
            "  if (self_falls(chosen, h0, false)) {\n"
            "    bool fixed = false;\n"
            "    if (best_act == dart::A_NONE || best_act == dart::A_THROW) {\n"
            "      int idx[N_MOVE]; for (int i = 0; i < N_MOVE; ++i) idx[i] = i;\n"
            "      std::sort(idx, idx + N_MOVE, [&](int u, int v) { return lg.mv[best_act][u] > lg.mv[best_act][v]; });\n"
            "      for (int k = 0; k < N_MOVE; ++k) {\n"
            "        if (idx[k] == best_mv) continue;\n"
            "        dart::Action cand = decode_action(best_act, idx[k], best_aim);\n"
            "        if (!self_falls(cand, 1, false)) { chosen = cand; best_mv = idx[k]; fixed = true; break; }\n"
            "      }\n"
            "    }\n"
            "    if (!fixed) {\n"
            "      int idx[N_MOVE]; for (int i = 0; i < N_MOVE; ++i) idx[i] = i;\n"
            "      std::sort(idx, idx + N_MOVE, [&](int u, int v) { return lg.mv[0][u] > lg.mv[0][v]; });\n"
            "      for (int k = 0; k < N_MOVE; ++k) {\n"
            "        dart::Action cand = decode_action(dart::A_NONE, idx[k], 0);\n"
            "        if (!self_falls(cand, 1, false)) { chosen = cand; best_act = dart::A_NONE; best_mv = idx[k]; best_aim = 0; fixed = true; break; }\n"
            "      }\n"
            "    }\n"
            "    if (!fixed && enc.act_mask[dart::A_DASH]) {\n"
            "      int didx[N_DASH]; for (int i = 0; i < N_DASH; ++i) didx[i] = i;\n"
            "      std::sort(didx, didx + N_DASH, [&](int u, int v) { return lg.da[u] > lg.da[v]; });\n"
            "      for (int k = 0; k < N_DASH; ++k) {\n"
            "        dart::Action cand = decode_action(dart::A_DASH, 0, didx[k]);\n"
            "        if (!self_falls(cand, dh, false)) { chosen = cand; best_act = dart::A_DASH; best_mv = 0; best_aim = didx[k]; fixed = true; break; }\n"
            "      }\n"
            "    }\n"
            "  }\n"
            "}"
        )

    # Step D: R2b ExactParryDodge v2
    if parry_dodge_v2:
        lines.append(
            "// R2b: 精确格挡/躲镖 v2（纳入 S_RECALL/S_THROW/D_RISE/敌S_THROW + 动态硬直视野 + 精确t+1滑行格挡瞄准）\n"
            "// R2b: ExactParryDodge v2 — walk-first 0-lockout dodge -> exact t+1 parry -> dash escape\n"
            "bool d_threat = (dart::dart_flying(g_now.d[e].st) || (g_now.d[e].st == dart::D_RISE && g_now.d[e].left <= 6) || g_now.p[e].st == dart::S_THROW);\n"
            "bool can_react = (st_me == dart::S_FREE || st_me == dart::S_RECALL || st_me == dart::S_THROW || st_me == dart::S_THROWN || can_dm_now);\n"
            "if (d_threat && can_react) {\n"
            "  int hz_c = std::max(5, lock_h(chosen));\n"
            "  if (st_me == dart::S_DASH && chosen.act == dart::A_NONE) hz_c = std::max(5, int(o.me().timer));\n"
            "  bool blk0 = false, fd0 = false; dart::i64 lx0 = 0, ly0 = 0;\n"
            "  int c0 = sim_dart(chosen, hz_c, blk0, fd0, lx0, ly0);\n"
            "  if (c0 == dart::K_DART) {\n"
            "    bool rescued = false;\n"
            "    if (st_me == dart::S_THROW || st_me == dart::S_THROWN) {\n"
            "      int idx[N_MOVE]; for (int i = 0; i < N_MOVE; ++i) idx[i] = i;\n"
            "      std::sort(idx, idx + N_MOVE, [&](int u, int v) { return lg.mv[0][u] > lg.mv[0][v]; });\n"
            "      for (int k = 0; k < N_MOVE; ++k) {\n"
            "        dart::Action wa = decode_action(dart::A_NONE, idx[k], 0);\n"
            "        bool wb = false, wfd = false; dart::i64 wlx = 0, wly = 0;\n"
            "        if (sim_dart(wa, 5, wb, wfd, wlx, wly) == 0 && !self_falls(wa, 2, true)) {\n"
            "          chosen = wa; best_act = dart::A_NONE; best_mv = idx[k]; best_aim = 0; rescued = true; break;\n"
            "        }\n"
            "      }\n"
            "    } else {\n"
            "      if (st_me == dart::S_FREE || st_me == dart::S_RECALL) {\n"
            "        int idx[N_MOVE]; for (int i = 0; i < N_MOVE; ++i) idx[i] = i;\n"
            "        std::sort(idx, idx + N_MOVE, [&](int u, int v) { return lg.mv[0][u] > lg.mv[0][v]; });\n"
            "        for (int k = 0; k < N_MOVE; ++k) {\n"
            "          dart::Action wa = decode_action(dart::A_NONE, idx[k], 0);\n"
            "          bool wb = false, wfd = false; dart::i64 wlx = 0, wly = 0;\n"
            "          if (sim_dart(wa, 5, wb, wfd, wlx, wly) == 0 && !self_falls(wa, 2, true)) {\n"
            "            chosen = wa; best_act = dart::A_NONE; best_mv = idx[k]; best_aim = 0; rescued = true; break;\n"
            "          }\n"
            "        }\n"
            "      }\n"
            "      if (!rescued && cf.block && hold_me && (st_me == dart::S_FREE || can_dm_now)) {\n"
            "        auto try_parry = [&](dart::i64 dx, dart::i64 dy) -> bool {\n"
            "          dart::i64 ux = 0, uy = 0;\n"
            "          if (!dart::scale_to(dx, dy, dart::UNIT, ux, uy)) return false;\n"
            "          dart::Action pa{0, 0, dart::A_MELEE, ux, uy, 0};\n"
            "          bool pb = false, pfd = false; dart::i64 plx = 0, ply = 0;\n"
            "          if (sim_dart(pa, sh_lock, pb, pfd, plx, ply) == 0 && pb && !self_falls(pa, sh_lock, true)) {\n"
            "            chosen = pa; best_act = dart::A_MELEE; best_mv = 0; return true;\n"
            "          }\n"
            "          return false;\n"
            "        };\n"
            "        auto ep = StormTracker::predict_exact_parry_frame(cf, gi->M(), o.me(), enc.foe_est, enc.fdart_est, o.t);\n"
            "        if (ep.valid && try_parry(ep.dx, ep.dy)) rescued = true;\n"
            "        if (!rescued) {\n"
            "          dart::Game gp = g_now;\n"
            "          dart::Action afp[dart::MAXP]{};\n"
            "          for (int pt = 0; pt < 3 && !rescued; ++pt) {\n"
            "            if (pt > 0) {\n"
            "              afp[o.seat] = (pt == 1) ? dart::Action{0, 0, dart::A_MELEE, dart::UNIT, 0, 0} : dart::Action{};\n"
            "              afp[e] = dart::Action{};\n"
            "              gp.step(afp);\n"
            "            }\n"
            "            if (try_parry(gp.d[e].x - gp.p[o.seat].x, gp.d[e].y - gp.p[o.seat].y)) rescued = true;\n"
            "          }\n"
            "        }\n"
            "      }\n"
            "      if (!rescued && can_dash_now) {\n"
            "        int didx[N_DASH]; for (int i = 0; i < N_DASH; ++i) didx[i] = i;\n"
            "        std::sort(didx, didx + N_DASH, [&](int u, int v) { return lg.da[u] > lg.da[v]; });\n"
            "        for (int k = 0; k < N_DASH; ++k) {\n"
            "          dart::Action da = decode_action(dart::A_DASH, 0, didx[k]);\n"
            "          bool db = false, dfd = false; dart::i64 dlx = 0, dly = 0;\n"
            "          if (sim_dart(da, dh, db, dfd, dlx, dly) == 0 && !self_falls(da, dh, true)) {\n"
            "            chosen = da; best_act = dart::A_DASH; best_mv = 0; best_aim = didx[k]; rescued = true; break;\n"
            "          }\n"
            "        }\n"
            "      }\n"
            "    }\n"
            "  }\n"
            "}"
        )

    # Step D2: R2L surgical locked-action dart fuse (ONLY A_THROW / S_RECALL / S_THROW / S_THROWN — zero walk false-pos & zero bait-block!)
    if dodge_locked_dart and not parry_dodge_v2:
        lines.append(
            "// R2L: 精准迎镖THROW与召回引导熔断（不干预自由走位、不强加诱饵格挡，纯走位/安全侧冲救命）\n"
            "// R2L: Surgical suicidal-throw & recall dart dodge fuse (zero walk false-positives, zero forced bait blocks)\n"
            "bool d_fly = (dart::dart_flying(g_now.d[e].st) || (g_now.d[e].st == dart::D_RISE && g_now.d[e].left <= 4) || g_now.p[e].st == dart::S_THROW);\n"
            "bool is_locked_vuln = ((st_me == dart::S_FREE && chosen.act == dart::A_THROW) || st_me == dart::S_RECALL || st_me == dart::S_THROW || st_me == dart::S_THROWN);\n"
            "if (d_fly && is_locked_vuln) {\n"
            "  int hz_c = (chosen.act == dart::A_THROW) ? std::max(4, th_lock) : 4;\n"
            "  bool blk0 = false, fd0 = false; dart::i64 lx0 = 0, ly0 = 0;\n"
            "  if (sim_dart(chosen, hz_c, blk0, fd0, lx0, ly0) == dart::K_DART) {\n"
            "    bool rescued = false;\n"
            "    int idx[N_MOVE]; for (int i = 0; i < N_MOVE; ++i) idx[i] = i;\n"
            "    std::sort(idx, idx + N_MOVE, [&](int u, int v) { return lg.mv[0][u] > lg.mv[0][v]; });\n"
            "    for (int k = 0; k < N_MOVE; ++k) {\n"
            "      dart::Action wa = decode_action(dart::A_NONE, idx[k], 0);\n"
            "      bool wb = false, wfd = false; dart::i64 wlx = 0, wly = 0;\n"
            "      if (sim_dart(wa, hz_c, wb, wfd, wlx, wly) == 0 && !self_falls(wa, 2, true)) {\n"
            "        chosen = wa; best_act = dart::A_NONE; best_mv = idx[k]; best_aim = 0; rescued = true; break;\n"
            "      }\n"
            "    }\n"
            "    if (!rescued && can_dash_now) {\n"
            "      int didx[N_DASH]; for (int i = 0; i < N_DASH; ++i) didx[i] = i;\n"
            "      std::sort(didx, didx + N_DASH, [&](int u, int v) { return lg.da[u] > lg.da[v]; });\n"
            "      for (int k = 0; k < N_DASH; ++k) {\n"
            "        dart::Action da = decode_action(dart::A_DASH, 0, didx[k]);\n"
            "        bool db = false, dfd = false; dart::i64 dlx = 0, dly = 0;\n"
            "        if (sim_dart(da, dh, db, dfd, dlx, dly) == 0 && !self_falls(da, dh, true)) {\n"
            "          chosen = da; best_act = dart::A_DASH; best_mv = 0; best_aim = didx[k]; rescued = true; break;\n"
            "        }\n"
            "      }\n"
            "    }\n"
            "  }\n"
            "}"
        )

    lines.append("}")
    return "\n".join(lines)


def _compact_cpp(code: str) -> str:
    """Strip comments and redundant whitespace in injected C++ snippet to stay well under 262,144 chars."""
    out: list[str] = []
    for ln in code.splitlines():
        s = ln.strip()
        if not s or s.startswith("//"):
            continue
        if "//" in s and '"' not in s:
            s = s.split("//", 1)[0].strip()
            if not s:
                continue
        if '"' not in s:
            s = re.sub(r"\s+", " ", s)
            s = re.sub(r"\s*([,;(){}\[\]=+\-*/<>!&|?:])\s*", r"\1", s)
            s = s.replace("return(", "return (").replace("else{", "else {")
        out.append(s)
    return "\n".join(out)


def apply_reflex_v2_patch(
    src: str,
    *,
    no_dash_air_slash: bool = False,
    parry_dodge_v2: bool = False,
    anti_bait_block: bool = False,
    exact_punish: bool = False,
    dodge_locked_dart: bool = False,
) -> str:
    """Apply modular v2 exact-physics guardrails cleanly onto a clean export_v9_finedyn.py C++ source."""
    out = src
    if no_dash_air_slash:
        enc_anchor = "EncodedStep enc; tracker.encode(*gi, o, enc);"
        if enc_anchor not in out:
            raise ValueError("Expected tracker.encode anchor not found for R1")
        out = out.replace(enc_anchor, f"{enc_anchor}\n{_compact_cpp(_build_r1_mask_snippet())}", 1)

    if parry_dodge_v2 or anti_bait_block or exact_punish or dodge_locked_dart:
        i0 = out.find(_ORIG_FUSE_HEAD)
        i1 = out.find(_ORIG_FUSE_TAIL, i0 if i0 >= 0 else 0)
        if i0 < 0 or i1 < 0:
            raise ValueError("Expected AntiSelf fuse block bounds not found for v2 patch")
        new_block = _compact_cpp(_build_v2_fuse_block(
            parry_dodge_v2=parry_dodge_v2,
            anti_bait_block=anti_bait_block,
            exact_punish=exact_punish,
            dodge_locked_dart=dodge_locked_dart,
        ))
        out = out[:i0] + new_block + "\ntracker.advance_history(o, enc.foe_est, int(chosen.act));" + out[i1 + len(_ORIG_FUSE_TAIL):]
    return out


def export_with_reflex(
    ckpt_path: Path,
    out_cpp: Path,
    *,
    use_ema: bool = False,
    anti_whiff: bool = False,
    exact_parry_dodge: bool = False,
    no_dash_air_slash: bool = False,
    parry_dodge_v2: bool = False,
    anti_bait_block: bool = False,
    exact_punish: bool = False,
    dodge_locked_dart: bool = False,
    tag: str = "ApexVortex Reflex",
) -> tuple[int, int]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(ck, dict):
        if use_ema:
            if isinstance(ck.get("ema"), dict):
                sd = ck["ema"]
            else:
                print(f"[export_reflex][warn] --use-ema requested but 'ema' key missing in {ckpt_path.name}; falling back to 'model'", flush=True)
                sd = ck["model"] if isinstance(ck.get("model"), dict) else ck
        elif isinstance(ck.get("model"), dict):
            sd = ck["model"]
        else:
            sd = ck
    else:
        sd = ck
    sd = {k: v.detach().float().cpu() for k, v in sd.items() if isinstance(v, torch.Tensor)}

    # 自动识别 V10/V11 原始 checkpoint 并通过 RepVGG 零字节折叠转为 StormNetV9FineDyn
    # Auto-detect raw V10/V11 checkpoints and RepVGG-fold into StormNetV9FineDyn before C++ export
    is_v10 = any(k.startswith("aux_opp_fp.") or k.startswith("style_ctx_") for k in sd.keys())
    if is_v10:
        from storm_v10_absorb import StormNetV10Absorb  # noqa: E402
        m10 = StormNetV10Absorb()
        m10.load_state_dict(sd, strict=True)
        m10.eval()
        model = m10.to_v9_export_model()
    else:
        model = StormNetV9FineDyn()
        model.load_state_dict(sd, strict=True)
        model.eval()
    feat_hpp = COLAB_DIR.parent / "cpp" / "storm_feat_v9_finedyn.hpp"
    export_v9_finedyn_cpp(model, feat_hpp, out_cpp, inv_temp=0.0, tag=tag, anti_self_fall=True)

    txt = out_cpp.read_text(encoding="utf-8")
    use_v2 = any([no_dash_air_slash, parry_dodge_v2, anti_bait_block, exact_punish, dodge_locked_dart])
    if use_v2:
        txt = apply_reflex_v2_patch(
            txt,
            no_dash_air_slash=no_dash_air_slash,
            parry_dodge_v2=parry_dodge_v2,
            anti_bait_block=anti_bait_block,
            exact_punish=exact_punish,
            dodge_locked_dart=dodge_locked_dart,
        )
        out_cpp.write_text(txt, encoding="utf-8", newline="\n")
    elif anti_whiff or exact_parry_dodge:
        snippet = build_reflex_snippet(anti_whiff=anti_whiff, exact_parry_dodge=exact_parry_dodge)
        new_head = (
            "if (gi->cfg.mode == 0 && gi->n == 2 && "
            "(o.me().st == dart::S_FREE || o.me().st == dart::S_THROW || o.me().st == dart::S_THROWN || o.me().st == dart::S_DASH)) {"
        )
        assert _ORIG_FUSE_HEAD in txt, "Expected AntiSelf fuse header not found"
        txt = txt.replace(_ORIG_FUSE_HEAD, new_head, 1)
        assert _ORIG_FUSE_TAIL in txt, "Expected AntiSelf fuse tail not found"
        txt = txt.replace(_ORIG_FUSE_TAIL, f"{snippet}}}\ntracker.advance_history(o, enc.foe_est, int(chosen.act));", 1)
        out_cpp.write_text(txt, encoding="utf-8", newline="\n")

    final_txt = out_cpp.read_text(encoding="utf-8")
    nc, nb = len(final_txt), len(final_txt.encode("utf-8"))
    print(f"[export_reflex] {out_cpp.name}: {nc:,} chars (<=262,144), {nb:,} B (<=1,048,576)", flush=True)
    assert nc <= 262144 and nb <= 1048576, f"Budget exceeded: {nc} chars / {nb} B"
    return nc, nb


def main() -> None:
    ap = argparse.ArgumentParser(description="Modular Exact-Physics Reflex Guardrail Exporter (v2 + legacy v1)")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="ApexVortex Reflex v2")
    ap.add_argument("--use-ema", action="store_true", help="Export ckpt['ema'] weights when available (falls back to 'model')")
    # Modular v2 flags (all default False so bare invocation produces clean Base)
    ap.add_argument("--no-dash-air-slash", action="store_true", help="R1: block air dash-slash during S_DASH")
    ap.add_argument("--parry-dodge-v2", action="store_true", help="R2: dynamic lockout AntiSelf + ExactParryDodge v2")
    ap.add_argument("--anti-bait-block", action="store_true", help="R3: prefer 6-tick dodge over mid-range bait BLOCK")
    ap.add_argument("--exact-punish", action="store_true", help="R4: deterministic lethal slash/kick-pit punish")
    ap.add_argument("--dodge-locked-dart", action="store_true", help="R2L: surgical locked-action (A_THROW/S_RECALL/S_THROW) dart & collapse fuse")
    # Optional legacy v1 flags
    ap.add_argument("--legacy-anti-whiff", action="store_true")
    ap.add_argument("--legacy-parry-dodge", action="store_true")
    args = ap.parse_args()
    export_with_reflex(
        Path(args.ckpt),
        Path(args.out),
        use_ema=args.use_ema,
        anti_whiff=args.legacy_anti_whiff,
        exact_parry_dodge=args.legacy_parry_dodge,
        no_dash_air_slash=args.no_dash_air_slash,
        parry_dodge_v2=args.parry_dodge_v2,
        anti_bait_block=args.anti_bait_block,
        exact_punish=args.exact_punish,
        dodge_locked_dart=args.dodge_locked_dart,
        tag=args.tag,
    )


if __name__ == "__main__":
    main()
