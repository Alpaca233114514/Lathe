// Phase-7 Fine-Grained Dynamic Policy (StormNetV9FineDyn) Vectorized C++17 League RL Environment v9.
// Upgrades over storm_env_v8_apex650.cpp:
//  1) Uses storm_feat_v9_finedyn.hpp: exports 16-dim full-episode online opponent behavioral profiler (opp_prof)
//     for the 56-dim Slow Style GRU + Full-Trunk Residual + Per-Head FiLM + Adaptive Neuro-Knife Temp.
//  2) Preserves full Amakira wall-piercing recall-kill (+0.55) / recall-death (-0.35), anti-fall (-0.60/-0.42),
//     strict whiff-slash (-0.110), far spam-dash (-0.015), and Limitless parry (+0.42) + parry-KO (+0.48) shaping.
//  3) Exposes 8-int episode telemetry: [winner, ticks, cause0, cause1, hero_blocks, hero_parry_ko, hero_recall_ko, hero_fall_type].
#include "dart.hpp"
#include "storm_feat_v9_finedyn.hpp"
#include "storm_opp.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace storm_env9 {

using namespace storm;
using CreateOppFn = storm_opp::OppBot* (*)();

struct OppPlugin {
    std::string name;
    void* handle = nullptr;
    CreateOppFn create_fn = nullptr;
    std::unique_ptr<std::mutex> mtx;
    bool lock_decide = true;
};

inline dart::Action fast_scripted_decide(const dart::GameInfo& gi, StormTracker& tr, const dart::Obs& o, int style, uint64_t& rng) {
    auto next_u64 = [&]() {
        uint64_t z = (rng += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    };
    dart::Action a;
    const dart::Map& m = gi.M();
    const dart::Config& cf = gi.cfg;
    const int s = o.seat;
    const auto& me = o.p[s];
    const auto& md = o.d[s];
    if (!me.alive) return a;

    dart::Player foe;
    dart::Dart fd;
    dart::i64 fd_svx = 0, fd_svy = 0;
    tr.estimate_present(gi, o, foe, fd, fd_svx, fd_svy);
    const bool foe_known = tr.has_foe;

    dart::i64 tx = foe_known ? foe.x : m.width() / 2;
    dart::i64 ty = foe_known ? foe.y : m.height() / 2;
    dart::i64 dx = tx - me.x, dy = ty - me.y;
    dart::i64 dist = dart::ilen(dx, dy);
    const auto& D = dirs();

    auto find_pit_kick_dir = [&](dart::i64& kax, dart::i64& kay) -> bool {
        if (!foe_known) return false;
        dart::i64 fpx = foe.x + foe.vx * cf.kick_pre;
        dart::i64 fpy = foe.y + foe.vy * cf.kick_pre;
        dart::i64 bdx = fpx - me.x, bdy = fpy - me.y;
        dart::i64 bdist = dart::ilen(bdx, bdy);
        if (bdist > cf.kick_reach + 150 || dart::wall_between(m, me.x, me.y, fpx, fpy)) return false;
        for (int k = 0; k < 16; ++k) {
            int idx = k * 4;
            double cos_v = (D.c64[idx] * double(bdx) + D.s64[idx] * double(bdy)) / std::max(1.0, double(bdist));
            if (cos_v < double(cf.kick_cos) / 1000.0) continue;
            dart::i64 kx = fpx, ky = fpy;
            dart::i64 kvx = dart::rdiv(D.ix64[idx] * cf.kick_v, dart::UNIT);
            dart::i64 kvy = dart::rdiv(D.iy64[idx] * cf.kick_v, dart::UNIT);
            for (int ks = 0; ks < cf.kick_stun; ++ks) {
                dart::move_body(m, cf.body_r, kx, ky, kvx, kvy);
                kvx = dart::rdiv(kvx * cf.kick_keep, 1000);
                kvy = dart::rdiv(kvy * cf.kick_keep, 1000);
            }
            if (dart::cell_of_point(cf, m, kx, ky, o.t + cf.kick_pre + cf.kick_stun) == dart::C_PIT) {
                kax = D.ix64[idx]; kay = D.iy64[idx];
                return true;
            }
        }
        return false;
    };

    bool danger = false;
    dart::i64 dodge_x = 0, dodge_y = 0;
    if (md.st == dart::D_HAND) {
        auto ep = StormTracker::predict_exact_parry_frame(cf, m, me, foe, fd, o.t);
        bool parry_style = (style == 2 || style == 3 || style == 5);
        if (ep.valid && (ep.will_hit_me || (parry_style && ep.dist <= cf.slash_reach - 80))) {
            a.act = dart::A_MELEE;
            a.ax = ep.dx;
            a.ay = ep.dy;
            return a;
        }
    }
    if (dart::dart_flying(fd.st)) {
        dart::i64 rdx = me.x - fd.x, rdy = me.y - fd.y;
        dart::i64 dlen = dart::ilen(rdx, rdy);
        dart::i64 fv = dart::ilen(fd_svx, fd_svy);
        if (fv > 40 && dlen < 5200 && (!dart::wall_between(m, me.x, me.y, fd.x, fd.y) || fd.st == dart::D_CALL)) {
            dart::i64 dot = (fd_svx * rdx + fd_svy * rdy) / std::max<dart::i64>(1, fv);
            if (dot > 0) {
                dart::i64 cross = std::llabs(fd_svx * rdy - fd_svy * rdx) / std::max<dart::i64>(1, fv);
                if (cross < cf.body_r + cf.dart_r + 380) {
                    danger = true;
                    dart::i64 px1 = -fd_svy, py1 = fd_svx;
                    dart::i64 px2 = fd_svy, py2 = -fd_svx;
                    dart::i64 x1 = me.x + dart::rdiv(px1 * 650, fv), y1 = me.y + dart::rdiv(py1 * 650, fv);
                    int c1 = dart::cell_of_point(cf, m, x1, y1, o.t + 2);
                    if (c1 != dart::C_PIT && c1 != dart::C_WALL) { dodge_x = px1; dodge_y = py1; }
                    else { dodge_x = px2; dodge_y = py2; }
                }
            }
        }
    }

    bool can_dm = (me.st == dart::S_DASH && me.timer > cf.dash_post && me.timer <= cf.dash_t + cf.dash_post);
    if (foe_known && (me.st == dart::S_FREE || can_dm)) {
        dart::i64 pkx = 0, pky = 0;
        if (md.st != dart::D_HAND && find_pit_kick_dir(pkx, pky)) {
            a.act = dart::A_MELEE; a.ax = pkx; a.ay = pky;
        } else if (dist < (style == 3 ? 1850 : 1680) && !dart::wall_between(m, me.x, me.y, foe.x, foe.y)) {
            a.act = dart::A_MELEE;
            a.ax = dx + foe.vx * 2;
            a.ay = dy + foe.vy * 2;
        }
    }

    if (a.act == dart::A_NONE && (style == 1 || style == 3) && foe_known && me.st == dart::S_FREE && me.cd == 0 &&
        dist > 1550 && dist < 4300) {
        bool should_rush = (style == 3) ? ((next_u64() & 3) != 0) : ((next_u64() & 7) < 5);
        if (should_rush) {
            dart::i64 ux = 0, uy = 0;
            dart::i64 aimx = foe.x + foe.vx * 3 - me.x;
            dart::i64 aimy = foe.y + foe.vy * 3 - me.y;
            if (dart::scale_to(aimx, aimy, 1000, ux, uy)) {
                DashSim ds = simulate_dash(cf, m, o.t, me.x, me.y, me.vx, me.vy, ux, uy);
                if (ds.safe) { a.act = dart::A_DASH; a.ax = ux; a.ay = uy; }
            }
        }
    }

    if (a.act == dart::A_NONE && style != 3 && foe_known && md.st == dart::D_HAND && me.st == dart::S_FREE) {
        dart::i64 max_r = (style == 2 || style == 5) ? 5600 : (style == 6 ? 7600 : 7200);
        bool clear_los = !dart::wall_between(m, me.x, me.y, foe.x, foe.y);
        bool allow_th = (style == 2) ? (fd.st != dart::D_HAND || dist < 4200)
                      : (style == 5) ? (foe.st != dart::S_FREE || dist < 4500)
                      : true;
        if (dist < max_r && clear_los && allow_th) {
            double lead_t = std::min(10.0, double(dist) / 760.0) + 1.0;
            double lf = (style == 0) ? 0.75 : (style == 1 ? 0.45 : (style == 4 ? 0.85 : (style == 6 ? (0.25 + 0.25 * double(next_u64() % 4)) : 0.60)));
            dart::i64 lx = foe.x + dart::i64(std::llround(double(foe.vx) * lead_t * lf));
            dart::i64 ly = foe.y + dart::i64(std::llround(double(foe.vy) * lead_t * lf));
            if (!dart::wall_between(m, me.x, me.y, lx, ly)) {
                a.act = dart::A_THROW; a.ax = lx - me.x; a.ay = ly - me.y;
            }
        }
    }

    if (a.act == dart::A_NONE && md.st == dart::D_GROUND && me.st == dart::S_FREE) {
        dart::i64 gdist = dart::ilen(md.x - me.x, md.y - me.y);
        if (style == 4 || style == 6) {
            dart::i64 rx = me.x - md.x, ry = me.y - md.y;
            dart::i64 rl = std::max<dart::i64>(1, dart::ilen(rx, ry));
            dart::i64 fx = tx - md.x, fy = ty - md.y;
            dart::i64 proj = (rx * fx + ry * fy) / rl;
            dart::i64 perp = std::llabs(rx * fy - ry * fx) / rl;
            if ((proj > 0 && proj < rl && perp < 1200) || (gdist > 2000 && dist > 2300)) {
                a.act = dart::A_RECALL;
            }
        } else if (gdist > 2600 && dist > 3000) {
            a.act = dart::A_RECALL;
        }
    }

    dart::i64 mvx = 0, mvy = 0;
    if (danger) {
        mvx = dodge_x; mvy = dodge_y;
        bool use_dash_dodge = (style != 5) || (dart::ilen(me.x - fd.x, me.y - fd.y) < 1600);
        if (use_dash_dodge && a.act == dart::A_NONE && me.st == dart::S_FREE && me.cd == 0) {
            dart::i64 ux = 0, uy = 0;
            if (dart::scale_to(dodge_x, dodge_y, 1000, ux, uy)) {
                DashSim ds = simulate_dash(cf, m, o.t, me.x, me.y, me.vx, me.vy, ux, uy);
                if (ds.safe) { a.act = dart::A_DASH; a.ax = ux; a.ay = uy; }
            }
        }
    } else if (style == 6 && (md.st == dart::D_BACK || md.st == dart::D_CALL) && foe_known) {
        int sgn = ((o.t / 12 + s) & 1) ? 1 : -1;
        mvx = -dy * sgn + dx / 4; mvy = dx * sgn + dy / 4;
    } else if (md.st == dart::D_GROUND && style != 1 && style != 4) {
        dart::path_next(gi, me.x, me.y, md.x, md.y, o.t, mvx, mvy);
    } else if (foe_known) {
        dart::i64 target_d = (style == 1 || style == 3) ? 950 : (style == 2 ? 4200 : (style == 5 ? 4800 : (style == 6 ? 3800 : 3400)));
        if (dist > target_d + 400) {
            dart::path_next(gi, me.x, me.y, tx, ty, o.t, mvx, mvy);
        } else if (dist < target_d - 400) {
            mvx = -dx; mvy = -dy;
        } else {
            int sgn = (((o.t / (style == 3 ? 8 : 16)) + s) & 1) ? 1 : -1;
            mvx = -dy * sgn; mvy = dx * sgn;
        }
    } else {
        dart::path_next(gi, me.x, me.y, m.width() / 2, m.height() / 2, o.t, mvx, mvy);
    }

    if (mvx != 0 || mvy != 0) {
        dart::i64 ux = 0, uy = 0;
        if (dart::scale_to(mvx, mvy, 1000, ux, uy)) {
            dart::i64 nx = me.x + dart::rdiv(ux * cf.run_v, 1000) * 2;
            dart::i64 ny = me.y + dart::rdiv(uy * cf.run_v, 1000) * 2;
            if (dart::cell_of_point(cf, m, nx, ny, o.t + 2) == dart::C_PIT) {
                dart::i64 cx = m.width() / 2 - me.x, cy = m.height() / 2 - me.y;
                dart::scale_to(cx, cy, 1000, ux, uy);
            }
            a.mx = ux; a.my = uy;
        }
    }
    return a;
}

inline int map_name_to_id(const std::string& p) {
    if (p.find("icefloes") != std::string::npos) return 0;
    if (p.find("ruins") != std::string::npos) return 1;
    if (p.find("skybridge") != std::string::npos) return 2;
    if (p.find("stonecircle") != std::string::npos) return 3;
    if (p.find("twinlakes") != std::string::npos) return 4;
    if (p.find("yinyang") != std::string::npos) return 5;
    return 0;
}

struct Slot {
    dart::Game g;
    dart::GameInfo gi[2];
    StormTracker tr[2];
    dart::Player last_foe_est[2]{};
    std::unique_ptr<storm_opp::OppBot> champ;
    int plugin_idx = -1;
    int map_id = 0;
    int opp_mode = 0;
    int hero_seat = 0;
    uint64_t rng = 12345;
    dart::i64 prev_block[2] = {0, 0};
    dart::i64 prev_kick[2] = {0, 0};
    dart::i64 last_block_tick[2] = {-999, -999};
    dart::i64 last_opp_blk_tick[2] = {-999, -999};
    int ep_blk_rew[2] = {0, 0};
    int ep_kick_rew[2] = {0, 0};
    int ep_near_dart[2] = {0, 0};
};

struct VecEnv {
    int n_envs = 0;
    std::vector<std::shared_ptr<const dart::Map>> maps;
    std::vector<int> map_ids;
    std::vector<OppPlugin> plugins;
    std::vector<Slot> slots;
    dart::Config base_cfg;
    uint64_t seed_counter = 9000000;
    float shaping = 0.35f;

    ~VecEnv() { slots.clear(); }

    bool load_maps(const std::vector<std::string>& paths) {
        maps.clear(); map_ids.clear();
        for (const auto& p : paths) {
            std::ifstream ifs(p);
            if (!ifs) return false;
            std::stringstream ss; ss << ifs.rdbuf();
            auto m = std::make_shared<dart::Map>();
            if (!dart::parse_map(ss.str(), *m).empty()) return false;
            m->name = p;
            maps.push_back(m);
            map_ids.push_back(map_name_to_id(p));
        }
        return !maps.empty();
    }

    int register_plugin(const char* name, const char* so_path) {
        void* h = dlopen(so_path, RTLD_NOW | RTLD_LOCAL);
        if (!h) return -1;
        auto fn = reinterpret_cast<CreateOppFn>(dlsym(h, "storm_create_opp"));
        if (!fn) { dlclose(h); return -1; }
        OppPlugin pl;
        pl.name = name; pl.handle = h; pl.create_fn = fn;
        pl.mtx = std::make_unique<std::mutex>();
        std::string nm(name);
        // 经 nm/readelf 与多线程压测逐一审计：以下 25 个 T0-T2 + t3_hyperion_v5 + 原 T3 白名单无共享可变状态；
        // t1_opus12、t3_doubao_v17、t3_orbit_discovery 及任何未知新插件均默认 lock_decide=true 保安全。
        // Audited whitelist: 25 stateless T0-T2 + t3_hyperion_v5 + legacy T3 unlocked; t1_opus12, t3_doubao_v17,
        // t3_orbit_discovery, and any unknown plugins stay lock_decide=true.
        static const char* const kUnlocked[] = {
            "t0_carbon11", "t0_ds11", "t0_glm11", "t0_grok11", "t0_kimi11",
            "t0_mid", "t0_qwen11", "t0_strong", "t0_weak",
            "t1_carbon12", "t1_fable11", "t1_fable12", "t1_glm12", "t1_glm_unt",
            "t1_hydro12", "t1_sol12",
            "t2_astra11", "t2_astra12", "t2_doubao11", "t2_hunyuan",
            "t2_neon_ml", "t2_neonboom", "t2_retarc_b", "t2_spinhunt", "t2_undertow",
            "t3_duet793", "t3_astra507", "t3_live_v6", "t3_nvortex", "t3_hyperion_v5",
            "t3_v7_runb45", "t3_exp2_fus40", "t3_runA_75m", "t3_p3b_30m",
        };
        pl.lock_decide = true;
        for (const char* ok : kUnlocked) {
            if (nm == ok) { pl.lock_decide = false; break; }
        }
        plugins.push_back(std::move(pl));
        return int(plugins.size()) - 1;
    }

    void reset_slot(int i, int midx, uint64_t sd, int opp_mode, int hero_seat) {
        Slot& S = slots[i];
        int k = midx % int(maps.size());
        S.map_id = map_ids[k];
        S.opp_mode = opp_mode;
        S.hero_seat = hero_seat & 1;
        S.rng = sd ^ (uint64_t(i) * 0x9E3779B97F4A7C15ULL);
        S.g = dart::Game(base_cfg, maps[k], false, sd);
        for (int s = 0; s < 2; ++s) {
            S.gi[s] = S.g.info_for(s, 10, 1000);
            S.tr[s].reset(S.gi[s]);
            S.last_foe_est[s] = S.tr[s].last_foe;
            S.prev_block[s] = 0;
            S.prev_kick[s] = 0;
            S.last_block_tick[s] = -999;
            S.last_opp_blk_tick[s] = -999;
            S.ep_blk_rew[s] = 0;
            S.ep_kick_rew[s] = 0;
            S.ep_near_dart[s] = 0;
        }
        if (opp_mode >= 10 && (opp_mode - 10) < int(plugins.size())) {
            int pidx = opp_mode - 10;
            S.plugin_idx = pidx;
            std::lock_guard<std::mutex> lk(*plugins[pidx].mtx);
            S.champ.reset(plugins[pidx].create_fn());
            S.champ->init(S.gi[1 - S.hero_seat]);
        } else {
            S.plugin_idx = -1;
            S.champ.reset();
        }
    }

    void encode_slot(int i, float* gf, float* mv, float* th, float* ml, float* da,
                     float* prof, int32_t* meta, uint8_t* am, uint8_t* ma, float* priv) {
        Slot& S = slots[i];
        for (int s = 0; s < 2; ++s) {
            int flat = i * 2 + s;
            bool need = (S.opp_mode == 0) || (s == S.hero_seat);
            if (!need) {
                std::memset(gf + size_t(flat) * GLOBAL_DIM, 0, sizeof(float) * GLOBAL_DIM);
                std::memset(prof + size_t(flat) * OPP_PROF_DIM, 0, sizeof(float) * OPP_PROF_DIM);
                std::memset(am + size_t(flat) * N_ACT, 0, N_ACT);
                am[size_t(flat) * N_ACT] = 1;
                std::memset(ma + size_t(flat) * N_ACT, 0, N_ACT);
                int32_t* mp = meta + size_t(flat) * 6;
                mp[0] = mp[1] = mp[2] = mp[3] = -1; mp[4] = S.map_id; mp[5] = 0;
                continue;
            }
            dart::Obs o = S.g.observe(s);
            EncodedStep enc;
            S.tr[s].encode(S.gi[s], o, enc);
            S.last_foe_est[s] = enc.foe_est;
            std::memcpy(gf + size_t(flat) * GLOBAL_DIM, enc.global_f, sizeof(float) * GLOBAL_DIM);
            std::memcpy(mv + size_t(flat) * N_MOVE * D_MOVE, enc.mv_f, sizeof(float) * N_MOVE * D_MOVE);
            std::memcpy(th + size_t(flat) * N_THROW * D_THROW, enc.th_f, sizeof(float) * N_THROW * D_THROW);
            std::memcpy(ml + size_t(flat) * N_MELEE * D_MELEE, enc.ml_f, sizeof(float) * N_MELEE * D_MELEE);
            std::memcpy(da + size_t(flat) * N_DASH * D_DASH, enc.da_f, sizeof(float) * N_DASH * D_DASH);
            std::memcpy(prof + size_t(flat) * OPP_PROF_DIM, enc.opp_prof, sizeof(float) * OPP_PROF_DIM);
            int32_t* mp = meta + size_t(flat) * 6;
            for (int k = 0; k < 4; ++k) mp[k] = enc.anchor_cell[k];
            mp[4] = S.map_id; mp[5] = enc.wave_idx;
            std::memcpy(am + size_t(flat) * N_ACT, enc.act_mask, N_ACT);
            std::memcpy(ma + size_t(flat) * N_ACT, enc.move_allowed, N_ACT);
            encode_privileged(S.g, s, priv + size_t(flat) * PRIV_DIM);
        }
    }
};

static VecEnv* g_env = nullptr;

} // namespace storm_env9

extern "C" {

int storm_init(int n_envs, const char* map_paths_semi, uint64_t seed) {
    std::cerr.setstate(std::ios_base::failbit);
    delete storm_env9::g_env;
    storm_env9::g_env = new storm_env9::VecEnv();
    auto* E = storm_env9::g_env;
    E->n_envs = n_envs;
    E->seed_counter = seed;
    std::vector<std::string> paths;
    std::stringstream ss(map_paths_semi);
    std::string tok;
    while (std::getline(ss, tok, ';')) if (!tok.empty()) paths.push_back(tok);
    if (!E->load_maps(paths)) return -1;
    E->slots.resize(n_envs);
    return int(E->maps.size());
}

int storm_register_plugin(const char* name, const char* so_path) {
    return storm_env9::g_env ? storm_env9::g_env->register_plugin(name, so_path) : -1;
}

void storm_set_shaping(float s) {
    if (storm_env9::g_env) storm_env9::g_env->shaping = s;
}

void storm_reset_all(const int32_t* opp_modes, const int32_t* hero_seats,
                     float* gf, float* mv, float* th, float* ml, float* da,
                     float* prof, int32_t* meta, uint8_t* am, uint8_t* ma, float* priv) {
    auto* E = storm_env9::g_env;
    for (int i = 0; i < E->n_envs; ++i) E->reset_slot(i, i, ++E->seed_counter, opp_modes[i], hero_seats[i]);
    #pragma omp parallel for schedule(dynamic, 2)
    for (int i = 0; i < E->n_envs; ++i) E->encode_slot(i, gf, mv, th, ml, da, prof, meta, am, ma, priv);
}

// out_info stride = 8: [winner, ticks, cause0, cause1, hero_blocks, hero_parry_ko, hero_recall_ko, hero_fall_type]
void storm_step(const int32_t* in_act, const int32_t* in_mv, const int32_t* in_aim,
                const int32_t* opp_modes, const int32_t* hero_seats,
                float* gf, float* mv, float* th, float* ml, float* da,
                float* prof, int32_t* meta, uint8_t* am, uint8_t* ma, float* priv,
                float* out_rew, uint8_t* out_done, int32_t* out_info) {
    auto* E = storm_env9::g_env;
    const float sh = E->shaping;

    std::vector<uint64_t> next_seeds(E->n_envs);
    for (int i = 0; i < E->n_envs; ++i) next_seeds[i] = ++E->seed_counter;

    #pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < E->n_envs; ++i) {
        auto& S = E->slots[i];
        dart::Action acts[dart::MAXP]{};
        for (int s = 0; s < 2; ++s) {
            if (S.opp_mode == 0 || s == S.hero_seat) {
                int flat = i * 2 + s;
                acts[s] = storm::decode_action(in_act[flat], in_mv[flat], in_aim[flat]);
                dart::Obs o = S.g.observe(s);
                // 严格对齐导出端 export_v9_finedyn.py L497：传入前推现时 foe_est 而非延迟原始 last_foe
                // Match export_v9_finedyn.py exactly: pass forward-estimated foe_est instead of delayed last_foe
                S.tr[s].advance_history(o, S.last_foe_est[s], int(acts[s].act));
            } else if (S.opp_mode >= 1 && S.opp_mode <= 7) {
                dart::Obs o = S.g.observe(s);
                acts[s] = storm_env9::fast_scripted_decide(S.gi[s], S.tr[s], o, S.opp_mode - 1, S.rng);
            } else if (S.champ && S.plugin_idx >= 0) {
                dart::Obs o = S.g.observe(s);
                const auto& pl = E->plugins[S.plugin_idx];
                if (pl.lock_decide) {
                    std::lock_guard<std::mutex> lk(*pl.mtx);
                    acts[s] = S.champ->decide(o);
                } else {
                    acts[s] = S.champ->decide(o);
                }
            }
        }

        int prev_st[2] = {int(S.g.p[0].st), int(S.g.p[1].st)};
        int prev_fd_st[2] = {int(S.g.d[1].st), int(S.g.d[0].st)};
        int prev_dst[2] = {int(S.g.d[0].st), int(S.g.d[1].st)};
        int prev_cd[2] = {int(S.g.p[0].cd), int(S.g.p[1].cd)};
        dart::i64 prev_blk_snap[2] = {S.g.p[0].n_block, S.g.p[1].n_block};
        dart::i64 prev_kick_snap[2] = {S.g.p[0].kick_hits, S.g.p[1].kick_hits};
        S.g.step(acts);

        float r[2] = {-0.0004f, -0.0004f};
        for (int s = 0; s < 2; ++s) {
            int e = 1 - s;
            if (S.g.p[s].n_block > S.prev_block[s]) {
                // 全距离分级格挡奖（限 2 次/局）：脱离对手冲刺反杀距 (>=3.6m 或对手 cd>2/硬直) +0.22*sh，反杀危险带内 +0.12*sh
                // Range-aware parry bonus (cap 2/ep): +0.22*sh outside dash-punish range (>=3.6m), +0.12*sh inside
                dart::i64 d_blk = dart::ilen(S.g.p[s].x - S.g.p[e].x, S.g.p[s].y - S.g.p[e].y);
                bool safe_blk = (d_blk >= 3600 || S.g.p[e].cd > 3 || S.g.p[e].st == dart::S_STUN || S.g.p[e].st == dart::S_SLASHED);
                if (S.ep_blk_rew[s] < 2) {
                    r[s] += (safe_blk ? 0.22f : 0.12f) * sh;
                    ++S.ep_blk_rew[s];
                }
                S.prev_block[s] = S.g.p[s].n_block;
                S.last_block_tick[s] = S.g.t;
            }
            if (S.g.p[e].n_block > prev_blk_snap[e]) {
                r[s] -= 0.20f * sh;
                S.last_opp_blk_tick[s] = S.g.t;
            }
            if (S.g.p[s].kick_hits > S.prev_kick[s]) {
                // 踢击命中限局内前 2 次给激励，防止无限刷分 / Cap kick-hit shaping to 2 per episode
                if (S.ep_kick_rew[s] < 2) {
                    r[s] += 0.10f * sh;
                    ++S.ep_kick_rew[s];
                }
                S.prev_kick[s] = S.g.p[s].kick_hits;
            }
            if (prev_st[s] == dart::S_KICK && S.g.p[s].st == dart::S_KICKED && S.g.p[s].kick_hits == prev_kick_snap[s])
                r[s] -= 0.085f * sh;
            // 恢复严格空挥罚并保留轻保底，根治 F2 阶段空挥率飙升至 80%-86%
            // Restore strict whiff-slash penalty with light F2 floor to prevent 80%-86% whiff inflation
            if (prev_st[s] == dart::S_SLASH && S.g.p[s].st == dart::S_SLASHED &&
                S.g.p[s].n_block == prev_blk_snap[s] && S.g.p[e].alive) {
                dart::i64 d_sl = dart::ilen(S.g.p[s].x - S.g.p[e].x, S.g.p[s].y - S.g.p[e].y);
                if (d_sl > S.g.cf.slash_reach + 400) r[s] -= 0.095f * std::max(0.25f, sh);
                else r[s] -= 0.045f * std::max(0.20f, sh);
            }
            if (prev_st[s] == dart::S_FREE && S.g.p[s].st == dart::S_DASH && !dart::dart_flying(S.g.d[e].st)) {
                dart::i64 d_fe = dart::ilen(S.g.p[s].x - S.g.p[e].x, S.g.p[s].y - S.g.p[e].y);
                if (d_fe > 4400) r[s] -= 0.015f * sh;
            }
            // 惩罚冲刺中途无目标空气挥砍自断（线上审计显示废掉 51% 冲刺）
            // Penalize air dash-slash self-interrupt when no enemy/flying dart is in range
            if (prev_st[s] == dart::S_DASH && S.g.p[s].st == dart::S_SLASH && !dart::dart_flying(S.g.d[e].st)) {
                dart::i64 d_fe = dart::ilen(S.g.p[s].x - S.g.p[e].x, S.g.p[s].y - S.g.p[e].y);
                if (d_fe > S.g.cf.slash_reach + S.g.cf.dash_v + 400) r[s] -= 0.085f * std::max(0.25f, sh);
            }
            // 防被踢下坑站位预警（扩大至 2.8m 且覆盖冲刺逼近，补全 !wall_between 掩体检查）
            // Cliff-knockoff hazard shaping expanded to 2.8m with wall_between cover check
            if (sh > 0.0f && S.g.p[s].alive && S.g.p[e].alive && (S.g.d[e].st != dart::D_HAND || S.g.p[e].st == dart::S_DASH)) {
                dart::i64 kdx = S.g.p[s].x - S.g.p[e].x, kdy = S.g.p[s].y - S.g.p[e].y;
                dart::i64 kd = dart::ilen(kdx, kdy);
                if (kd > 10 && kd < 2800 && !dart::wall_between(S.g.LM(), S.g.p[s].x, S.g.p[s].y, S.g.p[e].x, S.g.p[e].y)) {
                    dart::i64 lx1 = S.g.p[s].x + dart::rdiv(kdx * 1850, kd);
                    dart::i64 ly1 = S.g.p[s].y + dart::rdiv(kdy * 1850, kd);
                    dart::i64 lx2 = S.g.p[s].x + dart::rdiv(kdx * 2650, kd);
                    dart::i64 ly2 = S.g.p[s].y + dart::rdiv(kdy * 2650, kd);
                    if (dart::cell_of_point(S.g.cf, S.g.LM(), lx1, ly1, S.g.t + 12) == dart::C_PIT ||
                        dart::cell_of_point(S.g.cf, S.g.LM(), lx2, ly2, S.g.t + 12) == dart::C_PIT) {
                        r[s] -= 0.014f * sh;
                    }
                }
            }
            // 空手无掩体进入持镖对手 4 步延迟盲区必杀带预警（<1.8m 重预警, 1.8-2.75m 轻预警，治 46% 盲区穿心死）
            // Empty-handed 4-tick lag blind-zone spacing warning (<1.8m strong, <2.75m mild) with wall cover check
            if (sh > 0.0f && S.g.p[s].alive && S.g.p[e].alive && S.g.d[s].st != dart::D_HAND && S.g.d[e].st == dart::D_HAND) {
                dart::i64 sd_fe = dart::ilen(S.g.p[s].x - S.g.p[e].x, S.g.p[s].y - S.g.p[e].y);
                if (sd_fe < 2750 && !dart::wall_between(S.g.LM(), S.g.p[s].x, S.g.p[s].y, S.g.p[e].x, S.g.p[e].y)) {
                    r[s] -= (sd_fe < 1800 ? 0.012f : 0.006f) * sh;
                }
            }
            // 擦弹微奖限局内最多触发 3 次，杜绝绕圈刷分 / Cap near-dart graze bonus to 3 triggers per episode
            if (S.ep_near_dart[s] < 3 && (S.g.d[s].st == dart::D_OUT || S.g.d[s].st == dart::D_BACK) && S.g.p[e].alive) {
                dart::i64 dd = dart::ilen(S.g.d[s].x - S.g.p[e].x, S.g.d[s].y - S.g.p[e].y);
                if (dd < 1100) {
                    r[s] += 0.005f * sh;
                    ++S.ep_near_dart[s];
                }
            }
        }

        if (S.g.over) {
            int w = int(S.g.winner);
            int parry_ko[2] = {0, 0};
            int recall_ko[2] = {0, 0};
            int fall_type[2] = {0, 0};
            if (w == 0) { r[0] += 1.0f; r[1] -= 1.0f; }
            else if (w == 1) { r[1] += 1.0f; r[0] -= 1.0f; }
            else { r[0] -= 0.10f; r[1] -= 0.10f; }
            for (int s = 0; s < 2; ++s) {
                if (w == s && (S.g.t - S.last_block_tick[s]) <= 35) {
                    r[s] += 0.30f * sh;
                    parry_ko[s] = 1;
                }
                if (w == s && S.g.p[1 - s].cause == dart::K_SLASH) {
                    r[s] += 0.32f * sh;
                }
                // 修复同 tick 召回击杀并接镖导致 d[s].st 已转 D_HAND 的漏判
                // Fix same-tick catch miss on recall KO by checking prev_dst[s] || current d[s].st
                if (w == s && S.g.p[1 - s].cause == dart::K_DART &&
                    (prev_dst[s] == dart::D_CALL || S.g.d[s].st == dart::D_CALL)) {
                    r[s] += 0.32f * sh;
                    recall_ko[s] = 1;
                }
                if (!S.g.p[s].alive) {
                    // 挡后 12 步内且敌在 4.2m 冲刺反杀带内被反杀施加明确负反馈（覆盖 3.87m 冲刺捡镖斩杀实盘案）
                    // Penalize post-block counter-kills within 12 ticks inside 4.2m dash-punish reach
                    if ((S.g.t - S.last_block_tick[s]) <= 12 &&
                        dart::ilen(S.g.p[s].x - S.g.p[1 - s].x, S.g.p[s].y - S.g.p[1 - s].y) < 4200) {
                        r[s] -= 0.18f * std::max(0.15f, sh);
                    }
                    if (S.g.p[s].cause == dart::K_FALL) {
                        // 自落坑与被踢落坑均保留轻保底，防止 F2 晚期遗忘（线上被踢落坑占 19.2%）
                        // Keep light F2 floors for both self-fall and knocked-fall (19.2% of live losses)
                        if (S.g.p[s].killer < 0) { r[s] -= 0.25f * std::max(0.12f, sh); fall_type[s] = 1; }
                        else { r[s] -= 0.30f * std::max(0.15f, sh); fall_type[s] = 2; }
                    } else if (S.g.p[s].cause == dart::K_SLASH) {
                        if (prev_dst[s] == dart::D_HAND || prev_st[s] == dart::S_THROW || prev_st[s] == dart::S_THROWN) {
                            r[s] -= 0.24f * sh;
                        } else {
                            r[s] -= 0.28f * sh;
                        }
                    } else if (S.g.p[s].cause == dart::K_DART) {
                        if (prev_st[s] == dart::S_RECALL) r[s] -= 0.20f * sh;
                        else if (prev_st[s] == dart::S_KICK || prev_st[s] == dart::S_KICKED) r[s] -= 0.16f * sh;
                        else if (prev_st[s] == dart::S_THROW || prev_st[s] == dart::S_THROWN) r[s] -= 0.24f * sh;
                        else if (prev_dst[s] == dart::D_HAND) {
                            r[s] -= (prev_cd[s] > 0 ? 0.30f : 0.24f) * sh;
                        } else if ((S.g.t - S.last_opp_blk_tick[s]) <= 45) {
                            r[s] -= 0.24f * sh;
                        }
                        if (prev_fd_st[s] == dart::D_CALL || S.g.d[1 - s].st == dart::D_CALL) {
                            r[s] -= 0.30f * sh;
                        }
                    }
                }
            }
            out_done[i] = 1;
            out_info[i * 8 + 0] = w;
            out_info[i * 8 + 1] = int32_t(S.g.t);
            out_info[i * 8 + 2] = int32_t(S.g.p[0].cause);
            out_info[i * 8 + 3] = int32_t(S.g.p[1].cause);
            out_info[i * 8 + 4] = int32_t(S.g.p[S.hero_seat].n_block);
            out_info[i * 8 + 5] = int32_t(parry_ko[S.hero_seat]);
            out_info[i * 8 + 6] = int32_t(recall_ko[S.hero_seat]);
            out_info[i * 8 + 7] = int32_t(fall_type[S.hero_seat]);

            int next_midx = int((next_seeds[i] ^ (uint64_t(i) * 1315423911ULL)) % E->maps.size());
            E->reset_slot(i, next_midx, next_seeds[i], opp_modes[i], hero_seats[i]);
        } else {
            out_done[i] = 0;
            out_info[i * 8 + 0] = -2;
            out_info[i * 8 + 1] = int32_t(S.g.t);
            for (int k = 2; k < 8; ++k) out_info[i * 8 + k] = 0;
        }
        out_rew[i * 2 + 0] = r[0];
        out_rew[i * 2 + 1] = r[1];
        E->encode_slot(i, gf, mv, th, ml, da, prof, meta, am, ma, priv);
    }
}

void storm_close() {
    delete storm_env9::g_env;
    storm_env9::g_env = nullptr;
}

} // extern "C"
