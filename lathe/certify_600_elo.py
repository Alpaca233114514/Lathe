"""Comprehensive 600-Elo Anchored Mock Exam & Deep Weight/Loss Autopsy for ApexVortex V9FineDyn.
600 分严苛锚定模拟考 + 权重门控诊断 + 逐帧败因解剖脚本：
- 严格 10ms 线上一致计时与编译标志，按进程/候选哈希隔离编译目录，杜绝并发写冲突与 faults 双重计数；
- 拆分两套独立 BT Elo：external_bt_elo（仅非自家同源的独立外部强敌，含自动发现的 heldout_top/manifest_top.json 550+ 永久冻结外部强敌）与 all_bt_elo（含自家旧版内战），彻底消除同源内战虚高假象；
- 补全 SLASH / SWING / DASH / 空挥率（whiff_slash_rate）统计与逐帧死因拆解，硬认证 PASS_600 同步卡死外部无偏分、0 故障与 <7.5ms 耗时。
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))


def compile_cpp(cpp: Path, out_bin: Path, kit_dir: Path) -> Path:
    """Compile C++17 candidate with exact online judge flags and atomic output replacement.
    使用与线上评测机逐项一致的编译参数，并通过临时文件原子替换避免并发竞争。
    """
    if out_bin.exists() and out_bin.stat().st_mtime >= cpp.stat().st_mtime:
        return out_bin
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    tmp_bin = out_bin.with_name(f"{out_bin.name}.{os.getpid()}.tmp")
    base_flags = [
        "g++", "-std=c++17", "-O2", "-static", "-s",
        "-ftemplate-depth=128", "-fconstexpr-depth=128",
        "-fconstexpr-ops-limit=10000000", "-fmax-errors=20",
        "-fno-diagnostics-show-caret", "-Werror=return-type",
        f"-I{kit_dir}", str(cpp), "-o", str(tmp_bin),
    ]
    r = subprocess.run(base_flags, capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        # Fallback without -static on environments lacking static libc (e.g. macOS/custom containers)
        flags_nostatic = [f for f in base_flags if f != "-static"]
        r2 = subprocess.run(flags_nostatic, capture_output=True, text=True, timeout=120)
        if r2.returncode != 0:
            if tmp_bin.exists():
                tmp_bin.unlink(missing_ok=True)
            raise RuntimeError(f"Compile failed for {cpp}:\n{r2.stderr[:1500]}")
    os.replace(tmp_bin, out_bin)
    return out_bin


def analyze_checkpoint(ckpt_path: Path, ref_path: Path | None) -> dict:
    """Inspect V9FineDyn gate activations and per-module L2 parameter drift vs reference base."""
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    step = sd.get("steps", -1) if isinstance(sd, dict) else -1
    msd = sd["model"] if isinstance(sd, dict) and "model" in sd else sd

    gates = {}
    for gk in ("style_z_gate", "style_act_gate", "style_fg_gate", "style_fb_gate", "style_temp_gate"):
        if gk in msd:
            t = torch.tanh(msd[gk].float())
            gates[gk] = {
                "mean_abs": round(float(t.abs().mean().item()), 4),
                "max_abs": round(float(t.abs().max().item()), 4),
                "mean_signed": round(float(t.mean().item()), 4),
            }

    drift = {}
    if ref_path and ref_path.exists():
        rsd = torch.load(ref_path, map_location="cpu", weights_only=False)
        rsd = rsd["model"] if isinstance(rsd, dict) and "model" in rsd else rsd
        buckets = collections.defaultdict(lambda: [0.0, 0.0])  # [diff_sq, ref_sq]
        for k, v in msd.items():
            if k not in rsd or v.shape != rsd[k].shape or not v.is_floating_point():
                continue
            pref = k.split(".")[0]
            d = v.float() - rsd[k].float()
            buckets[pref][0] += float((d * d).sum().item())
            buckets[pref][1] += float((rsd[k].float() ** 2).sum().item())
        for pref, (dsq, rsq) in sorted(buckets.items()):
            dl2 = math.sqrt(dsq)
            rl2 = math.sqrt(max(1e-12, rsq))
            drift[pref] = {"l2_diff": round(dl2, 4), "rel_pct": round(100.0 * dl2 / rl2, 2)}

    return {"steps": step, "gates": gates, "module_drift_vs_ref": drift}


def fit_anchored_bt_elo(anchor_results: list[tuple[str, float, float, int]]) -> tuple[float, float]:
    """1D Bradley-Terry MLE + Fisher 95% CI against opponents with fixed known live Elo ratings.
    anchor_results: list of (name, opp_elo, score_sum, n_games).
    """
    valid = [(nm, float(r_opp), float(sc), int(n)) for nm, r_opp, sc, n in anchor_results if n > 0]
    if not valid:
        return 0.0, 999.0

    # Add a tiny virtual draw ONLY on 100%/0% degenerate sweep to prevent MLE divergence
    # 仅在全胜/全败退化情况下加入微弱虚拟平局防发散，常规情形严格无偏 MLE
    tot_sc = sum(x[2] for x in valid)
    tot_n = sum(x[3] for x in valid)
    fit_rows = list(valid)
    if tot_sc <= 1e-6 or tot_sc >= tot_n - 1e-6:
        fit_rows.append(("_prior", 500.0, 0.5, 1))

    k_ln = math.log(10.0) / 400.0
    elo = 550.0
    for _ in range(50):
        grad = 0.0
        hess = 0.0
        for _, r_opp, sc, n in fit_rows:
            p = 1.0 / (1.0 + 10.0 ** ((r_opp - elo) / 400.0))
            grad += k_ln * (sc - n * p)
            hess += (k_ln ** 2) * n * p * (1.0 - p)
        if hess < 1e-12:
            break
        step = grad / hess
        elo += max(-80.0, min(80.0, step))
        if abs(step) < 1e-4:
            break

    # Fisher information standard error on real observed matches
    info = 0.0
    for _, r_opp, _, n in fit_rows:
        p = 1.0 / (1.0 + 10.0 ** ((r_opp - elo) / 400.0))
        info += (k_ln ** 2) * n * p * (1.0 - p)
    se = 1.0 / math.sqrt(max(1e-12, info))
    return round(elo, 1), round(1.96 * se, 1)


def load_heldout_top_manifest(wd: Path) -> list[tuple[str, Path, float | None]]:
    """Auto-discover frozen external 550+ MIT opponents from $BASE/bin/heldout_top/manifest_top.json.
    自动加载外部永久冻结强敌清单（由 external-pool-builder 落盘），加入独立外部无偏主锚。
    """
    mf_path = wd / "bin/heldout_top/manifest_top.json"
    if not mf_path.exists():
        return []
    try:
        raw = json.loads(mf_path.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"[WARN] Failed to load {mf_path}: {exc}", flush=True)
        return []

    if isinstance(raw, list):
        items = raw
    elif isinstance(raw, dict):
        items = None
        for k in ("bots", "entries", "items", "opponents", "heldout_top"):
            if isinstance(raw.get(k), list):
                items = raw[k]
                break
        if items is None:
            items = [{"name": k, **(v if isinstance(v, dict) else {"bin": v})} for k, v in raw.items()]
    else:
        return []

    out: list[tuple[str, Path, float | None]] = []
    for it in items:
        if not isinstance(it, dict):
            continue
        nm = str(it.get("name") or "").strip()
        b_raw = str(it.get("bin") or it.get("bin_path") or "").strip()
        if not nm or not b_raw:
            continue
        bp = Path(b_raw)
        if not bp.is_absolute():
            # Resolve relative to manifest dir first, then work_dir
            bp_mf = mf_path.parent / bp
            bp = bp_mf if bp_mf.exists() else (wd / bp)
        if not bp.exists():
            print(f"[WARN] manifest_top.json entry '{nm}' binary missing: {bp}", flush=True)
            continue
        elo_val = it.get("live_elo", it.get("elo"))
        anchor = float(elo_val) if isinstance(elo_val, (int, float)) else None
        out.append((nm, bp, anchor))
    return out


def run_one_match(args):
    arena, b0, b1, mp, sd, seat, step_ms = args
    shm_dir = "/dev/shm" if os.path.isdir("/dev/shm") else None
    td = tempfile.mkdtemp(prefix="me600_", dir=shm_dir)
    rp, rep = os.path.join(td, "r.json"), os.path.join(td, "rep.txt")
    try:
        subprocess.run(
            [
                str(arena), "--mode", "0", "--map", str(mp), "--seed", str(sd),
                "--step-ms", str(step_ms), "--first-ms", "1000", "--match-cpu-ms", "10000", "--match-wall-ms", "35000",
                "--mem-mb", "512", "--stack-mb", "64", "--replay", rep, "--result", rp,
                "--bot", str(b0), "--name", "p0", "--bot", str(b1), "--name", "p1",
            ],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=45,
        )
        rj = json.loads(Path(rp).read_text(encoding="utf-8"))
        w = int(rj["winner"])
        pts = 1.0 if w == seat else (0.5 if w == -1 else 0.0)
        opp = 1 - seat

        # Extract step timing & seat faults from result.json ("seats" schema in dartfu-v3)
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
        last_alive = None  # (step, st, cd, md, dist_opp)
        last_opp_blk_step = -999
        cause, killer, end_step = 0, -1, 0
        replay_f_faults = 0

        for ln in Path(rep).read_text(errors="ignore").splitlines():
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

        # Deduplicate faults between result.json seats and replay F lines
        # 对 result.json 与回放 F 行的故障计数取 max，修复双重计数 Bug
        faults = max(seat_faults, replay_f_faults)

        death_tag = "ALIVE"
        if pts == 0.0:
            if cause == 1:  # K_DART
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
            elif cause == 2:  # K_SLASH
                if last_alive:
                    _, _, cd, md, _ = last_alive
                    if md == 0:
                        death_tag = "SLASH_while_holding"
                    else:
                        death_tag = "SLASH_while_empty"
                else:
                    death_tag = "SLASH_other"
            elif cause == 3:  # K_FALL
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default="/root/autodl-tmp/av_v9fix")
    ap.add_argument("--cand-cpp", required=True)
    ap.add_argument("--cand-ckpt", default="")
    ap.add_argument("--ref-ckpt", default="")
    ap.add_argument("--hornfels-cpp", default="/tmp/mock_exam/av_hornfels_limitless.cpp")
    ap.add_argument("--eclogite-cpp", default="/tmp/mock_exam/av_eclogite_finedyn.cpp")
    ap.add_argument("--gabbro-cpp", default="")
    # Strict 10ms per step matching online dartfu-v3 judge
    # 严格对齐线上 10ms 单步 CPU 时限
    ap.add_argument("--step-ms", type=int, default=10)
    # Default 12 workers fits AutoDL 16 vCPU hard cap without contention spikes
    # 默认 12 并发适配 AutoDL 16 vCPU 硬限
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out-json", default="/tmp/mock_exam/certify_report.json")
    args = ap.parse_args()

    wd = Path(args.work_dir).resolve()
    kit_dir = wd / "kit"
    arena = wd / "bin/arena"
    maps = sorted((kit_dir / "maps").glob("*.txt"))

    cand_cpp = Path(args.cand_cpp).resolve()
    # Isolate compiled binaries per candidate path hash + PID to prevent concurrent write clobber
    # 按候选路径哈希 + PID 隔离编译输出目录，防止并发评测互相覆盖二进制
    cand_hash = hashlib.sha256(str(cand_cpp).encode("utf-8")).hexdigest()[:10]
    tmp_bins = Path(tempfile.gettempdir()) / "mock_exam" / "bins" / f"p_{os.getpid()}_{cand_hash}"
    tmp_bins.mkdir(parents=True, exist_ok=True)

    try:
        cand_bin = compile_cpp(cand_cpp, tmp_bins / f"cand_{cand_cpp.stem}", kit_dir)
        print(f"=== 600-ELO ANCHORED MOCK EXAM: {cand_cpp.name} (step_ms={args.step_ms}, workers={args.workers}) ===", flush=True)

        # 1. Checkpoint / Weight Internals
        ckpt_diag = {}
        if args.cand_ckpt and Path(args.cand_ckpt).exists():
            ref_p = Path(args.ref_ckpt) if args.ref_ckpt else (wd / "runs_v9fix_E1/storm_best.pt")
            if not ref_p.exists():
                ref_p = wd / "ckpts_in/quartzite_soup_raw.pt"
            ckpt_diag = analyze_checkpoint(Path(args.cand_ckpt), ref_p)
            print("\n[1] WEIGHT & GATE DIAGNOSTICS:", flush=True)
            print(f"  Steps: {ckpt_diag['steps']} | Ref: {ref_p.name if ref_p.exists() else 'None'}", flush=True)
            for gk, gv in ckpt_diag["gates"].items():
                print(f"  Gate {gk:16s}: mean|tanh|={gv['mean_abs']:.4f}  max|tanh|={gv['max_abs']:.4f}  mean={gv['mean_signed']:+.4f}", flush=True)
            dr_str = " | ".join(f"{k}:{v['rel_pct']:.1f}%(L2={v['l2_diff']:.2f})" for k, v in ckpt_diag["module_drift_vs_ref"].items())
            print(f"  Drift vs Ref: {dr_str}", flush=True)

        # 2. Build comprehensive exam suite with strict External vs Self-lineage separation
        # 构建评测套件：严格区分“非自家独立外部锚点”与“自家历史同源内战”，杜绝刷内战制造虚高 Elo
        # tuple: (name, bin_path, group, seeds, live_anchor_elo_or_None, is_external)
        suite: list[tuple[str, Path, str, list[int], float | None, bool]] = []

        # 2a. Auto-discovered frozen external 550+ MIT opponents (heldout_top/manifest_top.json)
        ext_top_entries = load_heldout_top_manifest(wd)
        if ext_top_entries:
            print(f"\n[EXT_TOP] Loaded {len(ext_top_entries)} frozen external top opponent(s) from bin/heldout_top/manifest_top.json:", flush=True)
            for enm, ebin, eelo in ext_top_entries:
                print(f"  - {enm}: live_elo={eelo} ({ebin.name})", flush=True)
                suite.append((enm, ebin, "EXT_TOP", [51001, 51002, 51003, 51004], eelo, True))

        # 2b. Self-lineage live anchors (2026-12-03 calibrated; excluded from external_bt_elo!)
        if Path(args.hornfels_cpp).exists():
            suite.append(("Hornfels_Live", compile_cpp(Path(args.hornfels_cpp), tmp_bins / "hornfels_live", kit_dir), "SELF_ANC", [51001, 51002, 51003, 51004], 544.1, False))
        if Path(args.eclogite_cpp).exists():
            suite.append(("E1_Eclogite", compile_cpp(Path(args.eclogite_cpp), tmp_bins / "e1_eclogite", kit_dir), "SELF_ANC", [51001, 51002, 51003, 51004], 524.0, False))

        gabbro_path = Path(args.gabbro_cpp) if args.gabbro_cpp else None
        if gabbro_path is None or not gabbro_path.exists():
            for gp in (wd / "versions/av_gabbro_finedyn.cpp", wd / "runs_v9fix_E1/av_eclogite_16M.cpp", Path("/tmp/mock_exam/av_gabbro_finedyn.cpp")):
                if gp.exists():
                    gabbro_path = gp
                    break
        if gabbro_path and gabbro_path.exists():
            suite.append(("Gabbro_Live", compile_cpp(gabbro_path, tmp_bins / "gabbro_live", kit_dir), "SELF_ANC", [51001, 51002, 51003, 51004], 544.3, False))

        if Path("/tmp/reg_audit/bot_Base_Quartz").exists():
            suite.append(("Base_Quartz_0M", Path("/tmp/reg_audit/bot_Base_Quartz"), "SELF_ANC", [51001, 51002, 51003, 51004], None, False))

        # 2c. External public / official anchors (2026-12-03 live calibrated) + high-tier opponents
        # duet793 = claude_duet_791.cpp (#11 Claude Dots Bot = 639.9); astra507 = #55 pub_r507 (430.7); astra_t = #138 astra-t (323.0)
        fixed_opps = [
            ("duet793", wd / "bin/bot_duet793", "EXT_HIGH", [51001, 51002, 51003, 51004], 639.9, True),
            ("astra507", wd / "bin/bot_astra507", "EXT_ANC", [51001, 51002], 430.7, True),
            ("ref487", wd / "bin/bot_ref487", "EXT_HIGH", [51001, 51002], None, True),
            ("astra_t", wd / "bin/bot_astra_t", "EXT_ANC", [51001, 51002], 323.0, True),
            ("live_v6", wd / "bin/bot_live_v6", "SELF_OLD", [51001, 51002], None, False),
        ]
        for onm, obin, grp, seeds, a_elo, is_ext in fixed_opps:
            if obin.exists():
                suite.append((onm, obin, grp, seeds, a_elo, is_ext))

        # 2d. Shadow v2 opponents (self-cloned meta approximations -> is_external=False)
        sh_dir = wd / "shadow_v2_out"
        if sh_dir.is_dir():
            for sh_fn in sorted(sh_dir.glob("av-v2_sh*.cpp")):
                snm = sh_fn.stem.replace("av-v2_", "")
                suite.append((snm, compile_cpp(sh_fn, tmp_bins / snm, kit_dir), "SHADOW", [51001, 51002], None, False))

        # 2e. Held-out community / official bots (is_external=True)
        for u_nm in ("u_sword", "u_astrasolo", "u_riptide", "u_xiaobai", "u_glmboom", "u_retarc_n", "u_opus11"):
            ub = wd / f"bin/heldout_v3/bot_{u_nm}"
            if ub.exists():
                suite.append((u_nm, ub, "HELDOUT", [51001, 51002], None, True))

        jobs, meta = [], []
        for onm, obin, grp, seeds, anchor_elo, is_ext in suite:
            for sd in seeds:
                for mp in maps:
                    jobs.append((arena, cand_bin, obin, mp, sd, 0, args.step_ms))
                    meta.append((onm, grp, mp.stem, anchor_elo, is_ext))
                    jobs.append((arena, obin, cand_bin, mp, sd, 1, args.step_ms))
                    meta.append((onm, grp, mp.stem, anchor_elo, is_ext))

        t0 = time.time()
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            results = list(ex.map(run_one_match, jobs))
        dt = time.time() - t0

        # 3. Aggregate metrics
        by_opp = collections.defaultdict(lambda: {
            "sc": 0.0, "w": 0, "d": 0, "l": 0, "n": 0, "grp": "",
            "anchor": None, "is_external": False,
            "em": collections.Counter(), "eo": collections.Counter(), "deaths": collections.Counter(),
        })
        by_map = collections.defaultdict(lambda: {"sc": 0.0, "n": 0, "falls": 0, "draws": 0, "deaths": collections.Counter()})
        by_grp = collections.defaultdict(lambda: {"sc": 0.0, "n": 0})
        tot_em, tot_eo, tot_deaths = collections.Counter(), collections.Counter(), collections.Counter()
        tot_sc = 0.0
        tot_w = 0
        tot_d = 0
        tot_l = 0
        tot_steps = 0
        max_ms = 0.0
        faults = 0

        for res, (onm, grp, mnm, anchor_elo, is_ext) in zip(results, meta):
            pts = res["pts"]
            tot_sc += pts
            tot_steps += res["end_step"]
            max_ms = max(max_ms, res["max_ms"])
            faults += res["faults"]
            if pts == 1.0:
                tot_w += 1
            elif pts == 0.5:
                tot_d += 1
            else:
                tot_l += 1

            o = by_opp[onm]
            o["sc"] += pts
            o["n"] += 1
            o["grp"] = grp
            o["anchor"] = anchor_elo
            o["is_external"] = is_ext
            if pts == 1.0:
                o["w"] += 1
            elif pts == 0.5:
                o["d"] += 1
            else:
                o["l"] += 1
                o["deaths"][res["death_tag"]] += 1
                tot_deaths[res["death_tag"]] += 1
            o["em"].update(res["ev_m"])
            o["eo"].update(res["ev_o"])

            m = by_map[mnm]
            m["sc"] += pts
            m["n"] += 1
            if pts == 0.5:
                m["draws"] += 1
            if pts == 0.0:
                m["deaths"][res["death_tag"]] += 1
                if res["cause"] == 3:
                    m["falls"] += 1

            by_grp[grp]["sc"] += pts
            by_grp[grp]["n"] += 1
            tot_em.update(res["ev_m"])
            tot_eo.update(res["ev_o"])

        n_all = max(1, len(results))

        # Two independent BT Elo tracks:
        # 1) external_bt_elo: strictly non-self external anchors (unbiased truth)
        # 2) all_bt_elo: external + self-lineage anchors (diagnostic reference only)
        # 拆出两套独立 BT Elo：外部独立无偏分 vs 含自家同源全锚点分
        ext_anchors = [(k, v["anchor"], v["sc"], v["n"]) for k, v in by_opp.items() if v["anchor"] is not None and v["is_external"]]
        all_anchors = [(k, v["anchor"], v["sc"], v["n"]) for k, v in by_opp.items() if v["anchor"] is not None]
        external_bt_elo, external_bt_ci = fit_anchored_bt_elo(ext_anchors)
        all_bt_elo, all_bt_ci = fit_anchored_bt_elo(all_anchors)

        # Direct H2H implied Elo diagnostics for key external and self opponents
        h2h_lines = []
        for k, v in sorted(by_opp.items(), key=lambda kv: (0 if kv[1]["is_external"] else 1, -(kv[1]["anchor"] or 0.0))):
            if v["anchor"] is None or v["n"] <= 0:
                continue
            base_r = float(v["anchor"])
            wr = v["sc"] / v["n"]
            wr_c = max(0.01, min(0.99, wr))
            de = -400.0 * math.log10(1.0 / wr_c - 1.0)
            tag_ext = "EXT" if v["is_external"] else "SELF"
            h2h_lines.append(
                f"[{tag_ext:4s}] vs {k:16s}({base_r:5.1f}): {100 * wr:5.1f}% ({v['w']:2d}W-{v['d']:2d}D-{v['l']:2d}L) "
                f"-> dElo={de:+6.1f} => est={base_r + de:5.1f}"
            )

        print(f"\n[2] MOCK EXAM SUMMARY ({len(results)} games, {dt:.1f}s | step_ms={args.step_ms} | faults={faults} max_ms={max_ms:.2f}ms):", flush=True)
        print(f"  OVERALL: WR={100 * tot_sc / n_all:.2f}% ({tot_w}W-{tot_d}D-{tot_l}L) | avg_len={tot_steps / n_all:.1f} steps ({tot_steps / n_all * 0.05:.1f}s)", flush=True)
        for g in ("EXT_TOP", "EXT_HIGH", "EXT_ANC", "HELDOUT", "SELF_ANC", "SELF_OLD", "SHADOW"):
            if g in by_grp:
                print(f"  GROUP {g:8s}: {100 * by_grp[g]['sc'] / by_grp[g]['n']:5.1f}% ({by_grp[g]['sc']:.1f}/{by_grp[g]['n']})", flush=True)
        print(f"  >>> EXTERNAL-ONLY BT ELO (Unbiased, {len(ext_anchors)} ext anchors): {external_bt_elo:.1f} +/- {external_bt_ci:.1f} (95% CI: [{external_bt_elo - external_bt_ci:.1f}, {external_bt_elo + external_bt_ci:.1f}]) <<<", flush=True)
        print(f"  >>> ALL-ANCHOR   BT ELO (Incl. Self, {len(all_anchors)} all anchors): {all_bt_elo:.1f} +/- {all_bt_ci:.1f} (95% CI: [{all_bt_elo - all_bt_ci:.1f}, {all_bt_elo + all_bt_ci:.1f}]) <<<", flush=True)
        for hl in h2h_lines:
            print(f"    {hl}", flush=True)

        # Combat profile including SLASH / SWING / DASH and whiff_slash_rate
        # 补全 SLASH / SWING / DASH 与挥砍空挥率统计，拦截刷空挥与盲冲刺策略
        print(f"\n[3] COMBAT PROFILE (per game over {len(results)}g):", flush=True)
        thr_c = tot_em["THROW"] + tot_em["THR"]
        slash_c = tot_em["SLASH"]
        swing_c = tot_em["SWING"]
        dash_c = tot_em["DASH"]
        blk_c = tot_em["BLOCK"] + tot_em["BLK"]
        cut_c = tot_em["CUT"]
        kik_c = tot_em["KICK"] + tot_em["KIK"]
        khit_c = tot_em["KICKHIT"]
        rcl_c = tot_em["RECALL"] + tot_em["RCL"]
        can_c = tot_em["CANCEL"]
        oblk_c = tot_eo["BLOCK"] + tot_eo["BLK"]
        ocut_c = tot_eo["CUT"]
        whiff_slash_cnt = max(0, slash_c - blk_c - cut_c)
        whiff_slash_rate = whiff_slash_cnt / max(1, slash_c)
        blk_per_slash = blk_c / max(1, slash_c)
        print(
            f"  THR={thr_c / n_all:.2f}  SLASH={slash_c / n_all:.2f}  SWING={swing_c / n_all:.2f}  DASH={dash_c / n_all:.2f}  "
            f"BLK={blk_c / n_all:.3f}  CUT={cut_c / n_all:.3f}  WHIFF_SLASH={100.0 * whiff_slash_rate:.1f}% ({whiff_slash_cnt}/{slash_c})  BLK/SL={100.0 * blk_per_slash:.1f}%",
            flush=True,
        )
        print(
            f"  KICK={kik_c / n_all:.3f}(hit={khit_c / n_all:.3f})  RECALL={rcl_c / n_all:.2f}(can={can_c / n_all:.2f})  |  "
            f"OPP_BLK={oblk_c / n_all:.3f}  OPP_CUT={ocut_c / n_all:.3f}",
            flush=True,
        )

        print(f"\n[4] DEATH AUTOPSY (total losses={tot_l}):", flush=True)
        for dt_k, cnt in tot_deaths.most_common():
            print(f"  {dt_k:22s}: {cnt:3d} ({100 * cnt / max(1, tot_l):5.1f}% of losses)", flush=True)

        print("\n[5] PER-MAP BREAKDOWN (weakest first):", flush=True)
        for mnm, mv in sorted(by_map.items(), key=lambda kv: kv[1]["sc"] / kv[1]["n"]):
            top_d = ", ".join(f"{k}:{c}" for k, c in mv["deaths"].most_common(3))
            print(f"  {mnm:12s}: WR={100 * mv['sc'] / mv['n']:5.1f}% ({mv['sc']:4.1f}/{mv['n']}) draws={mv['draws']:2d} falls={mv['falls']:2d} | top deaths: {top_d}", flush=True)

        print("\n[6] PER-OPPONENT BREAKDOWN (weakest first):", flush=True)
        for onm, ov in sorted(by_opp.items(), key=lambda kv: kv[1]["sc"] / kv[1]["n"]):
            wr = 100.0 * ov["sc"] / ov["n"]
            sl_cnt = ov["em"]["SLASH"]
            blk_cnt = ov["em"]["BLOCK"] + ov["em"]["BLK"]
            cut_cnt = ov["em"]["CUT"]
            dsh_pg = ov["em"]["DASH"] / ov["n"]
            sl_pg = sl_cnt / ov["n"]
            blk_pg = blk_cnt / ov["n"]
            cut_pg = cut_cnt / ov["n"]
            whiff_p = 100.0 * max(0, sl_cnt - blk_cnt - cut_cnt) / max(1, sl_cnt)
            oblk = (ov["eo"]["BLOCK"] + ov["eo"]["BLK"]) / ov["n"]
            top_d = ", ".join(f"{k}:{c}" for k, c in ov["deaths"].most_common(2))
            print(
                f"  {onm:16s} [{ov['grp']:8s}]: WR={wr:5.1f}% ({ov['w']:2d}W-{ov['d']:2d}D-{ov['l']:2d}L) | "
                f"SL={sl_pg:.2f}(wf={whiff_p:4.0f}%) DSH={dsh_pg:.2f} BLK={blk_pg:.2f} CUT={cut_pg:.2f} OPP_BLK={oblk:.2f} | {top_d}",
                flush=True,
            )

        # Hard 600-Elo certification gate: unbiased external BT + all BT + external top floor + 0 faults + <7.5ms
        # 硬认证门槛：外部无偏 BT>=600 + 综合 BT>=600 + 冻结 550+ 外部强敌胜率>=52%（若有）+ 0 故障 + max_ms<7.5
        ext_top_n = by_grp["EXT_TOP"]["n"] if "EXT_TOP" in by_grp else 0
        ext_top_wr = (100.0 * by_grp["EXT_TOP"]["sc"] / ext_top_n) if ext_top_n > 0 else 0.0
        gate_checks = {
            "external_bt_ge_600": (len(ext_anchors) > 0 and external_bt_elo >= 600.0),
            "all_bt_ge_600": (all_bt_elo >= 600.0),
            "ext_top_wr_ge_52": (ext_top_n == 0 or ext_top_wr >= 52.0),
            "faults_eq_0": (faults == 0),
            "max_ms_lt_7_5": (max_ms < 7.5),
        }
        verdict = "PASS_600" if all(gate_checks.values()) else "HOLD_BELOW_600"
        print(
            f"\n=== 600-ELO GATE VERDICT: {verdict} "
            f"(EXT_BT={external_bt_elo:.1f}+/-{external_bt_ci:.1f}, ALL_BT={all_bt_elo:.1f}+/-{all_bt_ci:.1f}, "
            f"EXT_TOP={ext_top_wr:.1f}%[{ext_top_n}g], flt={faults}, max_ms={max_ms:.2f}ms) ===",
            flush=True,
        )
        print(f"    Gate Checks: {gate_checks}", flush=True)

        report = {
            "cand": str(cand_cpp),
            "step_ms": args.step_ms,
            "n_games": len(results),
            "overall_wr": round(100 * tot_sc / n_all, 2),
            "external_bt_elo": external_bt_elo,
            "external_bt_ci95": external_bt_ci,
            "external_anchor_names": [x[0] for x in ext_anchors],
            "all_bt_elo": all_bt_elo,
            "all_bt_ci95": all_bt_ci,
            "all_anchor_names": [x[0] for x in all_anchors],
            # Keep anchored_bt_elo aliased to unbiased external_bt_elo for downstream compatibility
            "anchored_bt_elo": external_bt_elo,
            "anchored_bt_ci95": external_bt_ci,
            "gate_checks": gate_checks,
            "verdict": verdict,
            "faults": faults,
            "max_ms": round(max_ms, 2),
            "ckpt_diag": ckpt_diag,
            "groups": {k: round(100 * v["sc"] / v["n"], 2) for k, v in by_grp.items()},
            "combat_per_game": {
                "THR": round(thr_c / n_all, 3),
                "SLASH": round(slash_c / n_all, 3),
                "SWING": round(swing_c / n_all, 3),
                "DASH": round(dash_c / n_all, 3),
                "BLK": round(blk_c / n_all, 3),
                "CUT": round(cut_c / n_all, 3),
                "KICK": round(kik_c / n_all, 3),
                "KICKHIT": round(khit_c / n_all, 3),
                "RECALL": round(rcl_c / n_all, 3),
                "CANCEL": round(can_c / n_all, 3),
                "OPP_BLK": round(oblk_c / n_all, 3),
                "OPP_CUT": round(ocut_c / n_all, 3),
                "whiff_slash_rate": round(whiff_slash_rate, 4),
                "whiff_slash_pct": round(100.0 * whiff_slash_rate, 2),
                "blk_per_slash_pct": round(100.0 * blk_per_slash, 2),
            },
            "deaths": dict(tot_deaths),
            "by_map": {
                k: {"wr": round(100 * v["sc"] / v["n"], 1), "falls": v["falls"], "draws": v["draws"], "deaths": dict(v["deaths"])}
                for k, v in by_map.items()
            },
            "by_opp": {
                k: {
                    "grp": v["grp"],
                    "is_external": v["is_external"],
                    "anchor": v["anchor"],
                    "wr": round(100 * v["sc"] / v["n"], 1),
                    "w": v["w"], "d": v["d"], "l": v["l"],
                    "slash": round(v["em"]["SLASH"] / v["n"], 2),
                    "swing": round(v["em"]["SWING"] / v["n"], 2),
                    "dash": round(v["em"]["DASH"] / v["n"], 2),
                    "blk": round((v["em"]["BLOCK"] + v["em"]["BLK"]) / v["n"], 2),
                    "cut": round(v["em"]["CUT"] / v["n"], 2),
                    "whiff_slash_pct": round(
                        100.0 * max(0, v["em"]["SLASH"] - (v["em"]["BLOCK"] + v["em"]["BLK"]) - v["em"]["CUT"]) / max(1, v["em"]["SLASH"]),
                        1,
                    ),
                    "opp_blk": round((v["eo"]["BLOCK"] + v["eo"]["BLK"]) / v["n"], 2),
                    "deaths": dict(v["deaths"]),
                }
                for k, v in by_opp.items()
            },
        }
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    finally:
        shutil.rmtree(tmp_bins, ignore_errors=True)


if __name__ == "__main__":
    main()
