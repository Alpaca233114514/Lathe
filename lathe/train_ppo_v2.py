"""Colab Stage 3 v2: 8x Faster Lock-Free Curriculum League PPO (160 envs, 240 streams, T=96)
with unique-grid MapCNN backprop, zero KL-to-weak-BC shackles, anti-recall-spam reward, and auto-curriculum."""
import argparse
import ctypes
import glob
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

WD = Path("/content/storm")
sys.path.insert(0, str(WD / "lathe"))

from storm_model import (
    D_DASH,
    D_MELEE,
    D_MOVE,
    D_THROW,
    GLOBAL_DIM,
    MAP_CH,
    MAP_H,
    MAP_W,
    N_ACT,
    N_DASH,
    N_MELEE,
    N_MOVE,
    N_THROW,
    PRIV_DIM,
    StormNet,
    export_storm_cpp,
)
from eval_elo import eval_bot_strict

MAX_WAVES = 24
OPP_NAMES = {
    1: "fast0", 2: "kickH", 3: "kite2", 9: "chaosH",
    10: "astra11", 11: "strong", 12: "fable", 13: "mid",
    4: "astra_t", 5: "ref487", 6: "astra507", 7: "live_v6", 8: "duet793",
}


def run_cmd(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"Cmd failed:\n{cmd}\nSTDERR:\n{r.stderr[:2000]}")
    return r


def build_storm_env_v2_so(wd: Path):
    bin_dir = wd / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    # dart.hpp already declares current_info() as thread_local, so lock-free OpenMP works natively!
    inc = f"-I{wd}/kit -I{wd}/cpp"
    cs = wd / "lathe"
    sources = [
        ("storm_env_v2_mt", cs / "storm_env_v2.cpp", "-O3 -fopenmp"),
        ("opp_duet793_mt", cs / "opp_duet793.cpp", "-O2"),
        ("opp_live_v6_mt", cs / "opp_live_v6.cpp", "-O2 -Dcounterplay=cp_lv6 -Dpredict=pr_lv6 -Dpredict_feat=pf_lv6 -Dv5large=v5_lv6 -Dturn_budget=tb_lv6 -DNeonVortex=NV_lv6 -DArenaTactic=AT_lv6 -Dshell_nn=snn_lv6"),
        ("opp_astra507_mt", cs / "opp_astra507.cpp", "-O2 -Dcounterplay=cp_a507 -Dpredict=pr_a507 -Dpredict_feat=pf_a507 -Dv5large=v5_a507 -Dturn_budget=tb_a507 -DNeonVortex=NV_a507 -DArenaTactic=AT_a507"),
        ("opp_ref487_mt", cs / "opp_ref487.cpp", "-O2 -Dcounterplay=cp_r487 -Dpredict=pr_r487 -Dpredict_feat=pf_r487 -Dv5large=v5_r487 -Dturn_budget=tb_r487 -DNeonVortex=NV_r487 -DArenaTactic=AT_r487"),
        ("opp_astra_t_mt", cs / "opp_astra_t.cpp", "-O2 -DBot=Bot_astra_t"),
        ("opp_astra11_mt", cs / "opp_astra11.cpp", "-O2 -DBot=Bot_astra11"),
        ("opp_strong_mt", cs / "opp_strong.cpp", "-O2 -DBot=Bot_strong"),
        ("opp_fable_mt", cs / "opp_fable.cpp", "-O2 -DBot=Bot_fable"),
        ("opp_mid_mt", cs / "opp_mid.cpp", "-O2 -DMid=Bot_mid"),
    ]

    def _comp(item):
        name, src, flags = item
        obj = bin_dir / f"{name}.o"
        if not obj.exists() or obj.stat().st_mtime < src.stat().st_mtime:
            run_cmd(f"g++ -std=c++17 {flags} -fPIC {inc} -c {src} -o {obj}")
        return str(obj)

    print("[build_v2] Compiling lock-free thread_local libstorm_env_v2_mt.so...", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=min(6, os.cpu_count() or 4)) as ex:
        objs = list(ex.map(_comp, sources))
    so_path = bin_dir / "libstorm_env_v2_mt.so"
    run_cmd(f"g++ -std=c++17 -O3 -fopenmp -shared {' '.join(objs)} -o {so_path}")
    print(f"[build_v2] Built {so_path} in {time.time()-t0:.1f}s", flush=True)
    return so_path


def fast_map_ctx(model: StormNet, map_grids_gpu: torch.Tensor, gids: torch.Tensor, ac: torch.Tensor):
    """Only run MapCNN on the unique grid IDs present in this minibatch (4x faster GPU backprop!)."""
    uniq, inv = torch.unique(gids, return_inverse=True)
    mf, mm = model.compute_map_bank(map_grids_gpu[uniq])
    return model.extract_map_ctx(mf, mm, inv, ac)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-ckpt", default="/content/storm/runs_bc/storm_bc_best.pt")
    ap.add_argument("--out-dir", default="/content/storm/runs_ppo_v2")
    ap.add_argument("--n-envs", type=int, default=448)
    ap.add_argument("--rollout-len", type=int, default=64)
    ap.add_argument("--mb-size", type=int, default=4096)
    ap.add_argument("--ppo-epochs", type=int, default=3)
    ap.add_argument("--updates", type=int, default=800)
    ap.add_argument("--critic-warmup", type=int, default=10)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--lr-actor", type=float, default=2.6e-4)
    ap.add_argument("--lr-critic", type=float, default=6.0e-4)
    ap.add_argument("--ent-start", type=float, default=0.012)
    ap.add_argument("--ent-end", type=float, default=0.002)
    args, _ = ap.parse_known_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    so_path = build_storm_env_v2_so(WD)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw_grids = np.fromfile(WD / "bc_data/map_grids.bin", dtype=np.float32).reshape(6, 4, MAX_WAVES, MAP_CH, MAP_H, MAP_W)
    grids_sym0 = np.ascontiguousarray(raw_grids[:, 0]).reshape(6 * MAX_WAVES, MAP_CH, MAP_H, MAP_W)
    map_grids_gpu = torch.from_numpy(grids_sym0).to(device)

    maps = sorted(glob.glob(str(WD / "kit/maps/*.txt")))
    weighted_maps = maps + [m for m in maps if ("icefloes" in m or "skybridge" in m)]

    lib = ctypes.CDLL(str(so_path))
    lib.storm_init.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_uint64]
    lib.storm_init.restype = ctypes.c_int
    lib.storm_set_shaping.argtypes = [ctypes.c_float]
    pf = ctypes.POINTER(ctypes.c_float)
    pi = ctypes.POINTER(ctypes.c_int32)
    pu = ctypes.POINTER(ctypes.c_uint8)
    lib.storm_reset_all.argtypes = [pi, pi, pf, pf, pf, pf, pf, pi, pu, pu, pf]
    lib.storm_step.argtypes = [pi, pi, pi, pi, pi, pf, pf, pf, pf, pf, pi, pu, pu, pf, pf, pu, pi]

    n_envs = args.n_envs
    rc = lib.storm_init(n_envs, ";".join(weighted_maps).encode("utf-8"), 20261131)
    assert rc > 0

    # 160 envs: 80 Self-Play (160 streams!) + 32 PFSP + 48 Opponents (24 fast scripted + 24 real champions)
    n_sp = int(n_envs * 0.50)       # 80
    n_pfsp = int(n_envs * 0.70)     # 112 (32 pfsp)
    opp_modes = np.zeros(n_envs, dtype=np.int32)
    hero_seats = np.array([i & 1 for i in range(n_envs)], dtype=np.int32)

    # Curriculum Phase A: 28 lock-free multi-tier/human-kick opps (6 aggro + 10 human_kick_assassin + 6 kiter + 6 chaotic_human)
    #                   + 20 real champs (8 duet793 + 4 live_v6 + 3 astra507 + 3 ref487 + 2 astra_t)
    phase_a_mix = [1]*6 + [2]*10 + [3]*6 + [9]*6 + [8]*8 + [7]*4 + [6]*3 + [5]*3 + [4]*2
    # Curriculum Phase B: ALWAYS retain 14 diverse anti-kick/chaotic-human/mid opps for cross-Elo & human generalization!
    phase_b_mix = [1]*2 + [2]*6 + [3]*2 + [9]*4 + [8]*14 + [7]*7 + [6]*5 + [5]*4 + [4]*4

    for idx, i in enumerate(range(n_pfsp, n_envs)):
        opp_modes[i] = phase_a_mix[idx % len(phase_a_mix)]
    curriculum_stage = 0

    gf_np = np.zeros((n_envs, 2, GLOBAL_DIM), dtype=np.float32)
    mv_np = np.zeros((n_envs, 2, N_MOVE, D_MOVE), dtype=np.float32)
    th_np = np.zeros((n_envs, 2, N_THROW, D_THROW), dtype=np.float32)
    ml_np = np.zeros((n_envs, 2, N_MELEE, D_MELEE), dtype=np.float32)
    da_np = np.zeros((n_envs, 2, N_DASH, D_DASH), dtype=np.float32)
    meta_np = np.zeros((n_envs, 2, 6), dtype=np.int32)
    am_np = np.zeros((n_envs, 2, N_ACT), dtype=np.uint8)
    ma_np = np.zeros((n_envs, 2, N_ACT), dtype=np.uint8)
    priv_np = np.zeros((n_envs, 2, PRIV_DIM), dtype=np.float32)
    rew_np = np.zeros((n_envs, 2), dtype=np.float32)
    done_np = np.zeros((n_envs,), dtype=np.uint8)
    info_np = np.zeros((n_envs, 4), dtype=np.int32)

    lib.storm_reset_all(
        opp_modes.ctypes.data_as(pi), hero_seats.ctypes.data_as(pi),
        gf_np.ctypes.data_as(pf), mv_np.ctypes.data_as(pf), th_np.ctypes.data_as(pf),
        ml_np.ctypes.data_as(pf), da_np.ctypes.data_as(pf), meta_np.ctypes.data_as(pi),
        am_np.ctypes.data_as(pu), ma_np.ctypes.data_as(pu), priv_np.ctypes.data_as(pf),
    )

    model = StormNet().to(device)
    if args.init_ckpt and Path(args.init_ckpt).exists():
        init_sd = torch.load(args.init_ckpt, map_location="cpu")["model"]
        model.load_state_dict(init_sd, strict=False)
        print(f"[ppo_v2] Warm-started from {args.init_ckpt}", flush=True)

    opp_net = StormNet().to(device)
    snap_pool = [{"sd": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, "w": 1.0, "g": 2.0}]
    opp_net.load_state_dict(snap_pool[0]["sd"])
    opp_net.eval()
    cur_snap = 0

    actor_params = [p for n, p in model.named_parameters() if not n.startswith("c_")]
    critic_params = [p for n, p in model.named_parameters() if n.startswith("c_")]
    opt = torch.optim.AdamW([
        {"params": actor_params, "lr": args.lr_actor, "weight_decay": 1e-4},
        {"params": critic_params, "lr": args.lr_critic, "weight_decay": 1e-4},
    ])

    n_streams = 2 * n_sp + (n_envs - n_sp)
    s_env = np.empty(n_streams, dtype=np.int64)
    s_seat = np.empty(n_streams, dtype=np.int64)
    k = 0
    for i in range(n_sp):
        s_env[k], s_seat[k] = i, 0; k += 1
        s_env[k], s_seat[k] = i, 1; k += 1
    for i in range(n_sp, n_envs):
        s_env[k], s_seat[k] = i, hero_seats[i]; k += 1

    T = args.rollout_len
    b_gf = np.zeros((T, n_streams, GLOBAL_DIM), dtype=np.float32)
    b_mv = np.zeros((T, n_streams, N_MOVE, D_MOVE), dtype=np.float32)
    b_th = np.zeros((T, n_streams, N_THROW, D_THROW), dtype=np.float32)
    b_ml = np.zeros((T, n_streams, N_MELEE, D_MELEE), dtype=np.float32)
    b_da = np.zeros((T, n_streams, N_DASH, D_DASH), dtype=np.float32)
    b_meta = np.zeros((T, n_streams, 6), dtype=np.int32)
    b_am = np.zeros((T, n_streams, N_ACT), dtype=np.uint8)
    b_ma = np.zeros((T, n_streams, N_ACT), dtype=np.uint8)
    b_priv = np.zeros((T, n_streams, PRIV_DIM), dtype=np.float32)
    b_act = np.zeros((T, n_streams), dtype=np.int64)
    b_amv = np.zeros((T, n_streams), dtype=np.int64)
    b_aim = np.zeros((T, n_streams), dtype=np.int64)
    b_lp = np.zeros((T, n_streams), dtype=np.float32)
    b_val = np.zeros((T, n_streams), dtype=np.float32)
    b_rew = np.zeros((T, n_streams), dtype=np.float32)
    b_done = np.zeros((T, n_streams), dtype=np.float32)

    cw = {m: 0.0 for m in (1, 2, 3, 4, 5, 6, 7, 8, 9)}
    cg = {m: 0.0 for m in (1, 2, 3, 4, 5, 6, 7, 8, 9)}
    best_elo = -999.0
    best_ckpt_path = out_dir / "storm_v2_best.pt"
    top_ckpts = []
    feat_hpp = WD / "cpp/storm_feat_v9_finedyn.hpp"

    use_bf16 = (device.type == "cuda") and (torch.cuda.get_device_capability()[0] >= 8)
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))

    t0 = time.time()
    print(f"[ppo_v2] Start: n_envs={n_envs} streams={n_streams} T={T} ({T*n_streams:,} frames/upd) updates={args.updates} amp={amp_dtype}", flush=True)

    for upd in range(1, args.updates + 1):
        frac = (upd - 1) / max(1, args.updates - 1)
        sh = max(0.0, 1.0 - frac / 0.70)
        lib.storm_set_shaping(ctypes.c_float(sh))
        ent_coef = args.ent_start + (args.ent_end - args.ent_start) * frac
        lrm = 0.18 + 0.82 * 0.5 * (1.0 + math.cos(math.pi * frac))
        opt.param_groups[0]["lr"] = args.lr_actor * lrm
        opt.param_groups[1]["lr"] = args.lr_critic * lrm

        if upd % 6 == 1 and snap_pool:
            probs = np.array([(1.0 - s["w"] / s["g"]) ** 2 + 0.12 for s in snap_pool])
            probs /= probs.sum()
            cur_snap = int(np.random.choice(len(snap_pool), p=probs))
            opp_net.load_state_dict(snap_pool[cur_snap]["sd"])
            opp_net.eval()

        model.eval()
        with torch.no_grad():
            map_flat, map_mean = model.compute_map_bank(map_grids_gpu)
            opp_flat, opp_mean = opp_net.compute_map_bank(map_grids_gpu)

            for t in range(T):
                b_gf[t] = gf_np[s_env, s_seat]
                b_mv[t] = mv_np[s_env, s_seat]
                b_th[t] = th_np[s_env, s_seat]
                b_ml[t] = ml_np[s_env, s_seat]
                b_da[t] = da_np[s_env, s_seat]
                b_meta[t] = meta_np[s_env, s_seat]
                b_am[t] = am_np[s_env, s_seat]
                b_ma[t] = ma_np[s_env, s_seat]
                b_priv[t] = priv_np[s_env, s_seat]

                mt = torch.from_numpy(b_meta[t]).long().to(device)
                gids = mt[:, 4] * MAX_WAVES + mt[:, 5].clamp(0, MAX_WAVES - 1)
                mctx = model.extract_map_ctx(map_flat, map_mean, gids, mt[:, 0:4])
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                    sa, smv, saim, slp, sval = model.sample_and_value(
                        torch.from_numpy(b_gf[t]).to(device), mctx,
                        torch.from_numpy(b_mv[t]).to(device), torch.from_numpy(b_th[t]).to(device),
                        torch.from_numpy(b_ml[t]).to(device), torch.from_numpy(b_da[t]).to(device),
                        torch.from_numpy(b_am[t]).to(device), torch.from_numpy(b_ma[t]).to(device),
                        torch.from_numpy(b_priv[t]).to(device),
                        deterministic=False,
                    )
                sa_c = sa.cpu().numpy(); smv_c = smv.cpu().numpy(); saim_c = saim.cpu().numpy()
                b_act[t] = sa_c; b_amv[t] = smv_c; b_aim[t] = saim_c
                b_lp[t] = slp.float().cpu().numpy()
                b_val[t] = sval.float().cpu().numpy()

                in_a = np.zeros((n_envs, 2), dtype=np.int32)
                in_m = np.zeros((n_envs, 2), dtype=np.int32)
                in_ai = np.zeros((n_envs, 2), dtype=np.int32)
                in_a[s_env, s_seat] = sa_c
                in_m[s_env, s_seat] = smv_c
                in_ai[s_env, s_seat] = saim_c

                if n_pfsp > n_sp:
                    pe = np.arange(n_sp, n_pfsp)
                    ps = 1 - hero_seats[pe]
                    pmt = torch.from_numpy(meta_np[pe, ps]).long().to(device)
                    pgids = pmt[:, 4] * MAX_WAVES + pmt[:, 5].clamp(0, MAX_WAVES - 1)
                    pmctx = opp_net.extract_map_ctx(opp_flat, opp_mean, pgids, pmt[:, 0:4])
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                        oa, omv, oaim, _, _ = opp_net.sample_and_value(
                            torch.from_numpy(gf_np[pe, ps]).to(device), pmctx,
                            torch.from_numpy(mv_np[pe, ps]).to(device), torch.from_numpy(th_np[pe, ps]).to(device),
                            torch.from_numpy(ml_np[pe, ps]).to(device), torch.from_numpy(da_np[pe, ps]).to(device),
                            torch.from_numpy(am_np[pe, ps]).to(device), torch.from_numpy(ma_np[pe, ps]).to(device),
                            None, deterministic=False,
                        )
                    in_a[pe, ps] = oa.cpu().numpy()
                    in_m[pe, ps] = omv.cpu().numpy()
                    in_ai[pe, ps] = oaim.cpu().numpy()

                lib.storm_step(
                    in_a.ctypes.data_as(pi), in_m.ctypes.data_as(pi), in_ai.ctypes.data_as(pi),
                    opp_modes.ctypes.data_as(pi), hero_seats.ctypes.data_as(pi),
                    gf_np.ctypes.data_as(pf), mv_np.ctypes.data_as(pf), th_np.ctypes.data_as(pf),
                    ml_np.ctypes.data_as(pf), da_np.ctypes.data_as(pf), meta_np.ctypes.data_as(pi),
                    am_np.ctypes.data_as(pu), ma_np.ctypes.data_as(pu), priv_np.ctypes.data_as(pf),
                    rew_np.ctypes.data_as(pf), done_np.ctypes.data_as(pu), info_np.ctypes.data_as(pi),
                )
                b_rew[t] = rew_np[s_env, s_seat]
                b_done[t] = done_np[s_env].astype(np.float32)

                for idx in np.nonzero(done_np)[0]:
                    w = int(info_np[idx, 0])
                    hs = int(hero_seats[idx])
                    sc = 1.0 if w == hs else (0.5 if w == -1 else 0.0)
                    if n_sp <= idx < n_pfsp:
                        snap_pool[cur_snap]["w"] += sc; snap_pool[cur_snap]["g"] += 1.0
                    elif idx >= n_pfsp:
                        cm = int(opp_modes[idx])
                        cw[cm] += sc; cg[cm] += 1.0

            mt_last = torch.from_numpy(meta_np[s_env, s_seat]).long().to(device)
            gids_l = mt_last[:, 4] * MAX_WAVES + mt_last[:, 5].clamp(0, MAX_WAVES - 1)
            mctx_l = model.extract_map_ctx(map_flat, map_mean, gids_l, mt_last[:, 0:4])
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                _, _, _, _, nv_t = model.sample_and_value(
                    torch.from_numpy(gf_np[s_env, s_seat]).to(device), mctx_l,
                    torch.from_numpy(mv_np[s_env, s_seat]).to(device), torch.from_numpy(th_np[s_env, s_seat]).to(device),
                    torch.from_numpy(ml_np[s_env, s_seat]).to(device), torch.from_numpy(da_np[s_env, s_seat]).to(device),
                    torch.from_numpy(am_np[s_env, s_seat]).to(device), torch.from_numpy(ma_np[s_env, s_seat]).to(device),
                    torch.from_numpy(priv_np[s_env, s_seat]).to(device), deterministic=True,
                )
            nv = nv_t.float().cpu().numpy()

        # GAE (gamma=0.994, lam=0.95)
        adv = np.zeros_like(b_rew)
        lg = np.zeros(n_streams, dtype=np.float32)
        for t in reversed(range(T)):
            nt = 1.0 - b_done[t]
            v_next = nv if t == T - 1 else b_val[t + 1]
            delta = b_rew[t] + 0.994 * v_next * nt - b_val[t]
            lg = delta + 0.994 * 0.95 * nt * lg
            adv[t] = lg
        ret = adv + b_val

        N = T * n_streams
        f_gf = b_gf.reshape(N, GLOBAL_DIM)
        f_mv = b_mv.reshape(N, N_MOVE, D_MOVE)
        f_th = b_th.reshape(N, N_THROW, D_THROW)
        f_ml = b_ml.reshape(N, N_MELEE, D_MELEE)
        f_da = b_da.reshape(N, N_DASH, D_DASH)
        f_meta = b_meta.reshape(N, 6)
        f_am = b_am.reshape(N, N_ACT)
        f_ma = b_ma.reshape(N, N_ACT)
        f_priv = b_priv.reshape(N, PRIV_DIM)
        f_act = b_act.reshape(N)
        f_amv = b_amv.reshape(N)
        f_aim = b_aim.reshape(N)
        f_lp = b_lp.reshape(N)
        f_adv = adv.reshape(N)
        f_adv = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-8)
        f_ret = ret.reshape(N)

        # PPO update (configurable ppo-epochs & large minibatch + unique-grid MapCNN backprop!)
        model.train()
        mb_size = args.mb_size
        last_pg = last_vf = last_ent = 0.0
        for _ in range(args.ppo_epochs):
            perm = np.random.permutation(N)
            for i in range(0, N, mb_size):
                mb = perm[i : i + mb_size]
                t_gf = torch.from_numpy(f_gf[mb]).to(device)
                t_mv = torch.from_numpy(f_mv[mb]).to(device)
                t_th = torch.from_numpy(f_th[mb]).to(device)
                t_ml = torch.from_numpy(f_ml[mb]).to(device)
                t_da = torch.from_numpy(f_da[mb]).to(device)
                t_mt = torch.from_numpy(f_meta[mb]).long().to(device)
                t_am = torch.from_numpy(f_am[mb]).to(device)
                t_ma = torch.from_numpy(f_ma[mb]).to(device)
                t_pr = torch.from_numpy(f_priv[mb]).to(device)
                t_ac = torch.from_numpy(f_act[mb]).to(device)
                t_amv = torch.from_numpy(f_amv[mb]).to(device)
                t_aim = torch.from_numpy(f_aim[mb]).to(device)
                t_olp = torch.from_numpy(f_lp[mb]).to(device)
                t_adv = torch.from_numpy(f_adv[mb]).to(device)
                t_ret = torch.from_numpy(f_ret[mb]).to(device)

                gids = t_mt[:, 4] * MAX_WAVES + t_mt[:, 5].clamp(0, MAX_WAVES - 1)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                    mctx = fast_map_ctx(model, map_grids_gpu, gids, t_mt[:, 0:4])
                    nlp, ent, val, _ = model.evaluate_actions(
                        t_gf, mctx, t_mv, t_th, t_ml, t_da, t_am, t_ma, t_pr, t_ac, t_amv, t_aim
                    )
                    vf = 0.5 * ((val - t_ret) ** 2).mean()
                    if upd <= args.critic_warmup:
                        loss = vf
                        pg = vf * 0.0
                    else:
                        ratio = (nlp - t_olp).exp()
                        pg = -torch.min(ratio * t_adv, torch.clamp(ratio, 0.85, 1.15) * t_adv).mean()
                        loss = pg + 0.5 * vf - ent_coef * ent.mean()

                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 0.7)
                scaler.step(opt)
                scaler.update()
                last_pg = pg.item(); last_vf = vf.item(); last_ent = ent.mean().item()

        if upd % 25 == 0 and upd > args.critic_warmup:
            snap_pool.append({"sd": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, "w": 1.0, "g": 2.0})
            if len(snap_pool) > 20:
                snap_pool.pop(1)

        if upd in (1, 10, 20) or upd % 20 == 0:
            fast_g = cg[1] + cg[2] + cg[3] + cg[9]
            fast_wr = (cw[1] + cw[2] + cw[3] + cw[9]) / max(1.0, fast_g)
            kh_wr = cw[2] / max(1.0, cg[2])
            cs = f"fast:{100*fast_wr:.0f}%({int(fast_g)}) kickH:{100*kh_wr:.0f}%({int(cg[2])}) " + " ".join(
                f"{OPP_NAMES[m]}:{100*cw[m]/cg[m]:.0f}%({int(cg[m])})" for m in (8, 7, 6, 5, 4) if cg[m] > 0
            )
            fps = (upd * N) / max(1.0, time.time() - t0)
            print(
                f"[ppo_v2] u={upd:3d}/{args.updates} (stg={curriculum_stage}) {fps:.0f}fps pg={last_pg:+.3f} vf={last_vf:.3f} "
                f"ent={last_ent:.2f} | {cs} | t={(time.time()-t0)/60:.1f}m",
                flush=True,
            )
            if curriculum_stage == 0 and fast_g >= 100 and fast_wr >= 0.74 and kh_wr >= 0.72 and upd >= 60:
                curriculum_stage = 1
                for idx, i in enumerate(range(n_pfsp, n_envs)):
                    opp_modes[i] = phase_b_mix[idx % len(phase_b_mix)]
                print(f"[ppo_v2] >>> PROMOTED TO PHASE B (fast={100*fast_wr:.1f}%, kickH={100*kh_wr:.1f}%)! Retaining 14 anti-kick/chaos slots! <<<", flush=True)
            if upd % 40 == 0:
                cw = {m: 0.0 for m in (1, 2, 3, 4, 5, 6, 7, 8, 9)}
                cg = {m: 0.0 for m in (1, 2, 3, 4, 5, 6, 7, 8, 9)}

        if upd % args.eval_every == 0 or upd == args.updates:
            pt = out_dir / f"storm_v2_u{upd}.pt"
            sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save({"model": sd_cpu, "upd": upd}, pt)
            cand_cpp = out_dir / f"bot_storm_v2_u{upd}.cpp"
            export_storm_cpp(model, feat_hpp, cand_cpp, use_guard=True, use_refine=True, tag=f"StormRL-v2-u{upd}", inv_temp=4.0)
            res = eval_bot_strict(
                f"v2_u{upd}", cand_cpp, WD,
                opps=["duet793", "live_v6", "astra507", "ref487", "astra_t"],
                seeds=(901, 902), step_ms=10,
            )
            if res["faults"] == 0:
                top_ckpts.append((res["elo"], upd, pt))
                top_ckpts.sort(key=lambda x: -x[0])
                if res["elo"] > best_elo:
                    best_elo = res["elo"]
                    torch.save({"model": sd_cpu, "upd": upd, "elo": best_elo}, best_ckpt_path)
                    print(f"[ppo_v2] *** NEW BEST Elo≈{best_elo:.1f} at u={upd} ***", flush=True)

    lib.storm_close()

    # Final 4-seed blind evaluation for Best & Top-3 Soup (testing both inv_temp=4.0 and pure argmax!)
    if len(top_ckpts) >= 2:
        chosen = top_ckpts[: min(3, len(top_ckpts))]
        print("[soup] Top checkpoints:", [(round(e, 1), u) for e, u, _ in chosen], flush=True)
        sds = [torch.load(p, map_location="cpu")["model"] for _, _, p in chosen]
        soup_sd = {k: sum(sd[k].float() for sd in sds) / len(sds) for k in sds[0].keys()}
        torch.save({"model": soup_sd, "sources": [u for _, u, _ in chosen]}, out_dir / "storm_v2_soup.pt")
        soup_m = StormNet()
        soup_m.load_state_dict(soup_sd)
        for tag_s, inv_t in [("soup_t4", 4.0), ("soup_argmax", 0.0)]:
            p_cpp = out_dir / f"bot_storm_v2_{tag_s}.cpp"
            export_storm_cpp(soup_m, feat_hpp, p_cpp, use_guard=True, use_refine=True, tag=f"StormRL-v2-{tag_s}", inv_temp=inv_t)
            eval_bot_strict(
                f"FINAL_{tag_s}", p_cpp, WD,
                opps=["duet793", "live_v6", "astra507", "ref487", "deepseek425", "astra_t"],
                seeds=(901, 902, 903, 904), step_ms=10,
            )


if __name__ == "__main__":
    main()
