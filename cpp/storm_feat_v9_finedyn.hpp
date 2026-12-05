#pragma once
// StormRL-700 Original Physics-Aware Feature Extractor, 4-Tick Delay Estimator,
// Candidate-Action Geometric Encoder, 4-Fold Symmetry Helper & True-Engine Safety Guard.
// StormRL-700 原创物理特征提取、4步延迟前推器、候选动作几何编码与真裁判安全守卫。
#include "dart.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

namespace storm {

constexpr int MAP_W = 36;
constexpr int MAP_H = 24;
constexpr int MAP_CELLS = MAP_W * MAP_H;
constexpr int MAP_CH = 7;

constexpr int GLOBAL_DIM = 192;
constexpr int PRIV_DIM = 40;
constexpr int OPP_PROF_DIM = 16;

constexpr int N_ACT = 5;    // 0=NONE, 1=THROW, 2=MELEE, 3=DASH, 4=RECALL
constexpr int N_MOVE = 17;  // 0=stop, 1..16 = 16 uniform dirs
constexpr int N_THROW = 64; // 64 uniform dirs (5.625 deg)
constexpr int N_MELEE = 32; // 32 uniform dirs (11.25 deg)
constexpr int N_DASH = 32;  // 32 uniform dirs (11.25 deg)

constexpr int D_MOVE = 14;
constexpr int D_THROW = 10;
constexpr int D_MELEE = 8;
constexpr int D_DASH = 10;

constexpr double PI = 3.14159265358979323846;

struct DirTable {
    float c64[64], s64[64];
    dart::i64 ix64[64], iy64[64];
    DirTable() {
        for (int i = 0; i < 64; ++i) {
            double a = i * (2.0 * PI / 64.0);
            c64[i] = float(std::cos(a));
            s64[i] = float(std::sin(a));
            ix64[i] = dart::i64(std::llround(1000.0 * std::cos(a)));
            iy64[i] = dart::i64(std::llround(1000.0 * std::sin(a)));
        }
    }
};

inline const DirTable& dirs() {
    static const DirTable t;
    return t;
}

inline float clampf(float x, float lo = -4.0f, float hi = 4.0f) {
    return x < lo ? lo : (x > hi ? hi : x);
}

inline int quantize_dir(dart::i64 dx, dart::i64 dy, int K) {
    if (dx == 0 && dy == 0) return 0;
    double a = std::atan2(double(dy), double(dx));
    if (a < 0.0) a += 2.0 * PI;
    int bin = int(std::llround(a * K / (2.0 * PI))) % K;
    return bin < 0 ? bin + K : bin;
}

inline int quantize_move(dart::i64 mx, dart::i64 my) {
    if (mx * mx + my * my < 10000LL) return 0; // <100 mm treated as stop
    return 1 + quantize_dir(mx, my, 16);
}

inline dart::Action decode_action(int act, int mv, int aim_bin) {
    dart::Action a;
    a.act = act;
    const auto& D = dirs();
    if (mv > 0 && mv <= 16) {
        int idx = (mv - 1) * 4;
        a.mx = D.ix64[idx];
        a.my = D.iy64[idx];
    }
    if (act == dart::A_THROW) {
        int idx = ((aim_bin % 64) + 64) % 64;
        a.ax = D.ix64[idx];
        a.ay = D.iy64[idx];
    } else if (act == dart::A_MELEE || act == dart::A_DASH) {
        int idx = (((aim_bin % 32) + 32) % 32) * 2;
        a.ax = D.ix64[idx];
        a.ay = D.iy64[idx];
    }
    return a;
}

// 4-fold exact spatial symmetry (sym: bit0=flipX, bit1=flipY) for data augmentation
// 精确 4 折空间对称变换（用于大师回放 4x 无损增强）
inline dart::Map transform_map(const dart::Map& src, int sym) {
    if (sym == 0) return src;
    bool fx = (sym & 1) != 0, fy = (sym & 2) != 0;
    dart::Map m = src;
    int nx = src.nx, ny = src.ny;
    for (int y = 0; y < ny; ++y) {
        int ny_i = fy ? (ny - 1 - y) : y;
        for (int x = 0; x < nx; ++x) {
            int nx_i = fx ? (nx - 1 - x) : x;
            m.c[size_t(ny_i) * nx + nx_i] = src.c[size_t(y) * nx + x];
            m.w[size_t(ny_i) * nx + nx_i] = src.w[size_t(y) * nx + x];
        }
    }
    dart::i64 W = src.width(), H = src.height();
    for (int md = 0; md < 6; ++md) {
        for (int k = 0; k < dart::MAXP; ++k) {
            if (fx) m.spx[md][k] = W - src.spx[md][k];
            if (fy) m.spy[md][k] = H - src.spy[md][k];
        }
    }
    return m;
}

inline dart::GameInfo transform_info(const dart::GameInfo& src, const std::shared_ptr<const dart::Map>& tmap, int sym) {
    dart::GameInfo gi = src;
    gi.map = tmap;
    if (sym == 0) return gi;
    bool fx = (sym & 1) != 0, fy = (sym & 2) != 0;
    dart::i64 W = src.M().width(), H = src.M().height();
    for (int k = 0; k < src.n; ++k) {
        if (fx) gi.spx[k] = W - src.spx[k];
        if (fy) gi.spy[k] = H - src.spy[k];
    }
    return gi;
}

inline dart::Obs transform_obs(const dart::Obs& src, dart::i64 W, dart::i64 H, int sym) {
    if (sym == 0) return src;
    bool fx = (sym & 1) != 0, fy = (sym & 2) != 0;
    dart::Obs o = src;
    for (int k = 0; k < o.n; ++k) {
        auto& p = o.p[k];
        if (p.vis || k == o.seat) {
            if (fx) { p.x = W - p.x; p.vx = -p.vx; p.ax = -p.ax; }
            if (fy) { p.y = H - p.y; p.vy = -p.vy; p.ay = -p.ay; }
            double ang = double(p.face) * (PI / 18000.0);
            double cx = std::cos(ang), sy = std::sin(ang);
            if (fx) cx = -cx;
            if (fy) sy = -sy;
            p.face = dart::iatan2(dart::i64(std::llround(sy * 10000.0)), dart::i64(std::llround(cx * 10000.0)));
        }
        auto& d = o.d[k];
        if (d.st != dart::D_GONE && (p.vis || k == o.seat || d.st == dart::D_OUT || d.st == dart::D_BACK || d.st == dart::D_GROUND || d.st == dart::D_RISE || d.st == dart::D_CALL)) {
            if (d.x != 0 || d.y != 0) {
                if (fx) { d.x = W - d.x; d.vx = -d.vx; }
                if (fy) { d.y = H - d.y; d.vy = -d.vy; }
            }
        }
    }
    return o;
}

inline dart::Action transform_action(const dart::Action& a, int sym) {
    if (sym == 0) return a;
    dart::Action r = a;
    if (sym & 1) { r.mx = -r.mx; r.ax = -r.ax; }
    if (sym & 2) { r.my = -r.my; r.ay = -r.ay; }
    return r;
}

// Build static 2D map tensor for wave w: shape [MAP_CH, MAP_H, MAP_W]
// 为第 w 波塌陷生成静态地图张量，在 init() 阶段仅算一次
inline void build_map_grid(const dart::Config& cf, const dart::Map& m, int wave_idx, float* out_chw) {
    dart::i64 t_wave = (wave_idx <= 0) ? 0 : dart::wave_fall_step(cf, wave_idx - 1);
    dart::i64 t_next = dart::wave_fall_step(cf, wave_idx);
    auto setc = [&](int c, int y, int x, float v) {
        out_chw[(c * MAP_H + y) * MAP_W + x] = v;
    };
    float cx = 0.5f * float(m.nx - 1), cy = 0.5f * float(m.ny - 1);
    float max_r = std::hypot(cx, cy) + 1e-5f;
    for (int y = 0; y < MAP_H; ++y) {
        for (int x = 0; x < MAP_W; ++x) {
            int ct = dart::cell_at_step(cf, m, x, y, t_wave);
            int ct_next = (wave_idx < m.nwave) ? dart::cell_at_step(cf, m, x, y, t_next) : ct;
            int w = m.wave(x, y);
            setc(0, y, x, ct == dart::C_WALL ? 1.0f : 0.0f);
            setc(1, y, x, ct == dart::C_PIT ? 1.0f : 0.0f);
            setc(2, y, x, ct == dart::C_GRASS ? 1.0f : 0.0f);
            setc(3, y, x, (ct != dart::C_PIT && ct_next == dart::C_PIT) ? 1.0f : 0.0f);
            float w_norm = (w < 0) ? 1.0f : clampf(float(w - wave_idx) / 10.0f, 0.0f, 1.0f);
            setc(4, y, x, (ct == dart::C_PIT) ? 0.0f : w_norm);
            setc(5, y, x, 1.0f - std::hypot(float(x) - cx, float(y) - cy) / max_r);
            int walk_nb = 0;
            static constexpr int dx4[4] = {1, -1, 0, 0};
            static constexpr int dy4[4] = {0, 0, 1, -1};
            for (int k = 0; k < 4; ++k) {
                int cnb = dart::cell_at_step(cf, m, x + dx4[k], y + dy4[k], t_wave);
                if (cnb != dart::C_WALL && cnb != dart::C_PIT) ++walk_nb;
            }
            setc(6, y, x, float(walk_nb) * 0.25f);
        }
    }
}

inline float cell_urgency(const dart::Config& cf, const dart::Map& m, int gx, int gy, dart::i64 t) {
    if (!m.inside(gx, gy)) return 1.0f;
    if (m.at(gx, gy) == dart::C_PIT) return 1.0f;
    int w = m.wave(gx, gy);
    if (w < 0) return 0.0f;
    dart::i64 f = dart::wave_fall_step(cf, w);
    if (f < 0) return 0.0f;
    if (t >= f) return 1.0f;
    return clampf(1.0f - float(f - t) / 75.0f, 0.0f, 1.0f);
}

inline int current_wave_idx(const dart::Config& cf, const dart::Map& m, dart::i64 t) {
    dart::i64 fallen = 0, warn = -1;
    dart::collapse_state(cf, m, t, fallen, warn);
    return int(std::clamp<dart::i64>(fallen, 0, m.nwave));
}

// Segment-to-point closest distance and time parameter s in [0, 1]
inline float seg_point_dist(float ax, float ay, float bx, float by, float px, float py, float& s_out) {
    float vx = bx - ax, vy = by - ay;
    float l2 = vx * vx + vy * vy;
    if (l2 < 1e-6f) { s_out = 0.0f; return std::hypot(px - ax, py - ay); }
    float s = ((px - ax) * vx + (py - ay) * vy) / l2;
    s = s < 0.0f ? 0.0f : (s > 1.0f ? 1.0f : s);
    s_out = s;
    return std::hypot(px - (ax + s * vx), py - (ay + s * vy));
}

// Distance to first wall along unit ray (ux, uy) up to max_d
inline float ray_wall_dist(const dart::Map& m, dart::i64 x0, dart::i64 y0, dart::i64 ux, dart::i64 uy, dart::i64 max_d) {
    dart::i64 x1 = x0 + dart::rdiv(ux * max_d, dart::UNIT);
    dart::i64 y1 = y0 + dart::rdiv(uy * max_d, dart::UNIT);
    dart::i64 hx = x1, hy = y1;
    if (dart::seg_wall(m, x0, y0, x1, y1, hx, hy)) {
        return float(dart::ilen(hx - x0, hy - y0));
    }
    return float(max_d);
}

// Exact dash physics simulation returning landing pos & safety code
struct DashSim {
    dart::i64 lx = 0, ly = 0;
    bool safe = false;
    bool crossed_pit = false;
    bool hit_wall = false;
    float urgency = 1.0f;
};

inline DashSim simulate_dash(const dart::Config& cf, const dart::Map& m, dart::i64 t,
                             dart::i64 x, dart::i64 y, dart::i64 vx, dart::i64 vy,
                             dart::i64 ux, dart::i64 uy) {
    DashSim r;
    dart::i64 sx = x, sy = y, svx = vx, svy = vy;
    for (dart::i64 i = 0; i < cf.dash_pre; ++i) {
        dart::i64 dvx = -svx, dvy = -svy;
        dart::cap_len(dvx, dvy, cf.acc);
        svx += dvx; svy += dvy;
        dart::move_body(m, cf.body_r, sx, sy, svx, svy);
        if (dart::cell_of_point(cf, m, sx, sy, t + i) == dart::C_PIT) {
            r.lx = sx; r.ly = sy; r.safe = false; return r;
        }
    }
    dart::i64 s0x = sx, s0y = sy;
    for (dart::i64 i = 0; i < cf.dash_t; ++i) {
        dart::i64 dvx = dart::rdiv(ux * cf.dash_v, dart::UNIT);
        dart::i64 dvy = dart::rdiv(uy * cf.dash_v, dart::UNIT);
        dart::move_body(m, cf.body_r, sx, sy, dvx, dvy);
        if (i + 1 < cf.dash_t && dart::cell_of_point(cf, m, sx, sy, t + cf.dash_pre + i) == dart::C_PIT)
            r.crossed_pit = true;
    }
    dart::i64 land_t = t + cf.dash_pre + cf.dash_t - 1;
    int lc = dart::cell_of_point(cf, m, sx, sy, land_t);
    if (lc == dart::C_PIT || lc == dart::C_WALL) {
        r.lx = sx; r.ly = sy; r.safe = false; return r;
    }
    dart::i64 pvx = dart::rdiv(ux * cf.run_v, dart::UNIT);
    dart::i64 pvy = dart::rdiv(uy * cf.run_v, dart::UNIT);
    for (dart::i64 i = 0; i < cf.dash_post; ++i) {
        dart::i64 dvx = -pvx, dvy = -pvy;
        dart::cap_len(dvx, dvy, cf.acc);
        pvx += dvx; pvy += dvy;
        dart::move_body(m, cf.body_r, sx, sy, pvx, pvy);
        if (dart::cell_of_point(cf, m, sx, sy, land_t + 1 + i) == dart::C_PIT) {
            r.lx = sx; r.ly = sy; r.safe = false; return r;
        }
    }
    r.lx = sx; r.ly = sy;
    r.safe = true;
    double moved = std::hypot(double(sx - s0x), double(sy - s0y));
    r.hit_wall = (moved < 0.65 * double(cf.dash_t * cf.dash_v));
    r.urgency = cell_urgency(cf, m, dart::cell_index(sx), dart::cell_index(sy), land_t + cf.dash_post + 4);
    return r;
}

struct EncodedStep {
    float global_f[GLOBAL_DIM];
    int anchor_cell[4]; // me, foe_est, my_dart, foe_dart (cell index y*MAP_W+x, or -1)
    int wave_idx = 0;
    float mv_f[N_MOVE * D_MOVE];
    float th_f[N_THROW * D_THROW];
    float ml_f[N_MELEE * D_MELEE];
    float da_f[N_DASH * D_DASH];
    uint8_t act_mask[N_ACT];
    uint8_t move_allowed[N_ACT]; // 1 if move matters for this act
    // Estimated present-time foe & foe dart for safety guard / refine
    dart::Player foe_est;
    dart::Dart fdart_est;
    float opp_prof[OPP_PROF_DIM];
    bool foe_known = false;
};

struct StormTracker {
    dart::Player last_foe{};
    dart::Dart last_fdart{};
    dart::i64 last_foe_obs_t = -100;
    dart::i64 last_fd_obs_t = -100;
    bool has_foe = false;
    bool has_fdart = false;

    // Short 4-tick motion history for me and estimated foe
    float me_hx[4]{}, me_hy[4]{}, foe_hx[4]{}, foe_hy[4]{};
    int hist_len = 0;
    int prof_ticks = 0, prof_vis_ticks = 0;
    int prev_foe_st = 0, prev_md_st = 0;
    int cnt_f_throw = 0, cnt_f_slash = 0, cnt_f_kick = 0, cnt_f_dash = 0;
    int cnt_f_recall = 0, cnt_f_cancel = 0, cnt_f_block_like = 0;
    int cnt_dist_close = 0, cnt_dist_mid = 0, cnt_dist_far = 0;
    float ema_tangential = 0.0f, ema_radial = 0.0f, ema_recent_act = 0.0f, ema_slow_act = 0.0f;
    int last_my_act = 0;
    int ticks_since_my_throw = 50;
    int ticks_since_foe_throw = 50;

    void reset(const dart::GameInfo& gi) {
        has_foe = true;
        has_fdart = true;
        int e = 1 - gi.seat;
        last_foe = dart::Player{};
        last_foe.alive = 1; last_foe.vis = 1;
        last_foe.x = gi.spx[e]; last_foe.y = gi.spy[e];
        last_foe.st = dart::S_FREE;
        last_foe_obs_t = 0;
        last_fdart = dart::Dart{};
        last_fdart.st = dart::D_HAND;
        last_fdart.x = gi.spx[e]; last_fdart.y = gi.spy[e];
        last_fd_obs_t = 0;
        hist_len = 0;
        prof_ticks = 0; prof_vis_ticks = 0; prev_foe_st = 0; prev_md_st = 0;
        cnt_f_throw = cnt_f_slash = cnt_f_kick = cnt_f_dash = 0;
        cnt_f_recall = cnt_f_cancel = cnt_f_block_like = 0;
        cnt_dist_close = cnt_dist_mid = cnt_dist_far = 0;
        ema_tangential = ema_radial = ema_recent_act = ema_slow_act = 0.0f;
        last_my_act = 0;
        ticks_since_my_throw = 50;
        ticks_since_foe_throw = 50;
        std::memset(me_hx, 0, sizeof(me_hx));
        std::memset(me_hy, 0, sizeof(me_hy));
        std::memset(foe_hx, 0, sizeof(foe_hx));
        std::memset(foe_hy, 0, sizeof(foe_hy));
    }

    // Forward-propagate delayed enemy & enemy dart to present tick o.t
    // 将 4 步延迟观测的敌方角色与飞镖按精确物理前推至当前时刻
    // 精确一步物理推演（严格对齐 dart.hpp 第 1500-1795 行）：返回第 t+1 步挥砍格挡判定瞬间我方位置与敌镖位置
    // Exact 1-step physics forecast matching dart.hpp: returns (me_t1, fd_t1) at the exact slash-block frame (tick t+1 phase 4)
    struct ExactParryInfo {
        bool valid = false;
        dart::i64 me_x = 0, me_y = 0;
        dart::i64 fd_x = 0, fd_y = 0;
        dart::i64 dx = 0, dy = 0;
        dart::i64 dist = 99999;
        bool will_hit_me = false;
    };

    static void step_dart_once_exact(const dart::Config& cf, const dart::Map& lm,
                                     const dart::Player& owner, dart::Dart& fd,
                                     dart::i64& out_step_vx, dart::i64& out_step_vy) {
        out_step_vx = 0; out_step_vy = 0;
        if (fd.st == dart::D_HAND) {
            fd.x = owner.x; fd.y = owner.y; fd.vx = 0; fd.vy = 0;
            return;
        }
        if (fd.st == dart::D_RISE) {
            if (fd.left > 1) {
                fd.left -= 1;
                return;
            }
            fd.st = dart::D_CALL;
            fd.left = 0;
            fd.age = 0;
            // 起飞当步立即飞第一步（dart.hpp 第 1648 行 -> 1753 行）
        }
        if (!dart::dart_flying(fd.st)) return;
        const bool call = (fd.st == dart::D_CALL);
        const dart::i64 spd = dart::dart_step_len(cf, fd);
        const dart::i64 x0 = fd.x, y0 = fd.y;
        dart::i64 x1 = x0, y1 = y0;
        bool reached = false;
        fd.age += 1;
        if (fd.st == dart::D_OUT) {
            const dart::i64 m1 = std::min(spd, fd.left);
            // 保持 D_OUT 的 (vx, vy) 为长度 1000 单位方向，匹配 dart::Game::step
            dart::i64 dirx = fd.vx, diry = fd.vy;
            if (dart::ilen(dirx, diry) != dart::UNIT) {
                dart::i64 ux = 0, uy = 0;
                if (dart::scale_to(dirx, diry, dart::UNIT, ux, uy)) { dirx = ux; diry = uy; fd.vx = ux; fd.vy = uy; }
            }
            x1 = x0 + dart::rdiv(dirx * m1, dart::UNIT);
            y1 = y0 + dart::rdiv(diry * m1, dart::UNIT);
            fd.left -= m1;
        } else if (spd > 0) {
            const dart::i64 gx = owner.x - x0, gy = owner.y - y0;
            const dart::i64 gl = dart::ilen(gx, gy);
            if (gl <= spd) {
                x1 = owner.x; y1 = owner.y; reached = true;
            } else {
                x1 = x0 + dart::rdiv(gx * spd, gl);
                y1 = y0 + dart::rdiv(gy * spd, gl);
            }
        }
        dart::i64 hx = x1, hy = y1;
        bool wall = (call && cf.recall_wall) ? false : dart::seg_wall(lm, x0, y0, x1, y1, hx, hy);
        if (wall) {
            x1 = hx; y1 = hy; reached = false;
            fd.x = x1; fd.y = y1; fd.st = dart::D_GROUND; fd.vx = 0; fd.vy = 0; fd.left = 0; fd.age = 0;
            out_step_vx = x1 - x0; out_step_vy = y1 - y0;
            return;
        }
        out_step_vx = x1 - x0; out_step_vy = y1 - y0;
        fd.x = x1; fd.y = y1;
        if (fd.st != dart::D_OUT) {
            fd.vx = out_step_vx; fd.vy = out_step_vy;
        }
        if (fd.st == dart::D_OUT && fd.left <= 0) {
            fd.st = dart::D_BACK; fd.age = 0; fd.vx = 0; fd.vy = 0;
        } else if (fd.st != dart::D_OUT && (reached || dart::ilen(owner.x - fd.x, owner.y - fd.y) <= cf.catch_r)) {
            fd.st = dart::D_HAND; fd.x = owner.x; fd.y = owner.y; fd.vx = 0; fd.vy = 0; fd.age = 0;
        }
    }

    static ExactParryInfo predict_exact_parry_frame(const dart::Config& cf, const dart::Map& m,
                                                    const dart::Player& me, const dart::Player& fe,
                                                    const dart::Dart& fd_eng, dart::i64 cur_t) {
        ExactParryInfo res;
        const bool can_free = (me.st == dart::S_FREE);
        const bool can_dm = (cf.dash_slash != 0 && me.st == dart::S_DASH &&
                             me.timer > cf.dash_post && me.timer <= cf.dash_t + cf.dash_post);
        if (!can_free && !can_dm) return res;
        if (!dart::dart_flying(fd_eng.st) && !(fd_eng.st == dart::D_RISE && fd_eng.left <= 1)) return res;

        // 1. 逐帧联合推演挥砍前摇前 (slash_pre-1) 步，检查我方是否在第 t 步出刀前就已被敌镖穿心击杀！
        // Jointly step pre-swing ticks and reject if the dart kills us BEFORE slash fires at tick t+slash_pre-1
        dart::i64 mx = me.x, my = me.y, mvx = me.vx, mvy = me.vy;
        dart::Player fe1 = fe;
        dart::Dart fd1 = fd_eng;
        const float lethal_r = float(cf.body_r + cf.dart_r);
        for (int k = 0; k < cf.slash_pre; ++k) {
            dart::i64 dvx = -mvx, dvy = -mvy;
            dart::cap_len(dvx, dvy, cf.acc);
            mvx += dvx; mvy += dvy;
            dart::Map lmk = dart::live_map(cf, m, cur_t + k);
            dart::move_body(lmk, cf.body_r, mx, my, mvx, mvy);
            if (k < cf.slash_pre - 1) {
                // 在第 cur_t+k 步阶段 5，敌镖飞行前我方挥砍尚未触发；若本步线段已命中则无法格挡
                dart::i64 nvx = fe1.vx, nvy = fe1.vy;
                dart::move_body(lmk, cf.body_r, fe1.x, fe1.y, nvx, nvy);
                dart::i64 fx0 = fd1.x, fy0 = fd1.y;
                bool was_flying = dart::dart_flying(fd1.st) || (fd1.st == dart::D_RISE && fd1.left <= 1);
                dart::i64 svx = 0, svy = 0;
                step_dart_once_exact(cf, lmk, fe1, fd1, svx, svy);
                if (was_flying) {
                    float s_hit = 0.0f;
                    float d_hit = seg_point_dist(float(fx0), float(fy0), float(fd1.x), float(fd1.y), float(mx), float(my), s_hit);
                    if (d_hit <= lethal_r) return res;
                }
                if (!dart::dart_flying(fd1.st)) return res;
            }
        }
        res.me_x = mx; res.me_y = my;

        dart::Map lm1 = dart::live_map(cf, m, cur_t + cf.slash_pre - 1);
        res.fd_x = fd1.x; res.fd_y = fd1.y;
        res.dx = fd1.x - mx; res.dy = fd1.y - my;
        res.dist = dart::ilen(res.dx, res.dy);
        if (res.dist <= cf.slash_reach && !dart::wall_between(lm1, mx, my, fd1.x, fd1.y)) {
            res.valid = true;
            // 检查如果不格挡，未来 1..3 步内该镖是否会命中或掠过我方圆心（供策略/Guard判断紧迫度）
            dart::Dart fdt = fd1;
            dart::Player fet = fe1;
            const dart::i64 hit_r = cf.body_r + cf.dart_r + 120;
            for (int stp = 1; stp <= 3 && dart::dart_flying(fdt.st); ++stp) {
                dart::i64 x0 = fdt.x, y0 = fdt.y;
                dart::i64 tvx = 0, tvy = 0;
                dart::Map lms = dart::live_map(cf, m, cur_t + cf.slash_pre - 2 + stp);
                step_dart_once_exact(cf, lms, fet, fdt, tvx, tvy);
                float s_tmp = 0.0f;
                if (seg_point_dist(float(x0), float(y0), float(fdt.x), float(fdt.y), float(mx), float(my), s_tmp) <= float(hit_r)) {
                    res.will_hit_me = true;
                    break;
                }
            }
        }
        return res;
    }

    void estimate_present(const dart::GameInfo& gi, const dart::Obs& o, dart::Player& fe, dart::Dart& fd,
                          dart::i64& fd_step_vx, dart::i64& fd_step_vy) {
        const auto& cf = gi.cfg;
        const auto& m = gi.M();
        int e = 1 - o.seat;
        dart::i64 obs_t = std::max<dart::i64>(0, o.t - cf.delay);

        if (o.p[e].vis) {
            last_foe = o.p[e];
            last_foe_obs_t = obs_t;
            has_foe = true;
            if (o.p[e].st == dart::S_THROW || o.p[e].st == dart::S_THROWN) ticks_since_foe_throw = 0;
        }
        const auto& od = o.d[e];
        bool d_seen = (od.st == dart::D_OUT || od.st == dart::D_BACK || od.st == dart::D_GROUND ||
                       od.st == dart::D_RISE || od.st == dart::D_CALL || (od.st == dart::D_HAND && o.p[e].vis));
        if (d_seen) {
            last_fdart = od;
            last_fd_obs_t = obs_t;
            has_fdart = true;
        }

        fe = last_foe;
        fd = last_fdart;
        fd_step_vx = 0; fd_step_vy = 0;
        if (fd.st == dart::D_OUT) {
            dart::i64 sp = dart::dart_step_len(cf, fd);
            fd_step_vx = dart::rdiv(fd.vx * sp, dart::UNIT);
            fd_step_vy = dart::rdiv(fd.vy * sp, dart::UNIT);
        } else if (fd.st == dart::D_BACK || fd.st == dart::D_CALL) {
            fd_step_vx = fd.vx; fd_step_vy = fd.vy;
        }

        // 同步前推对手与敌镖（彻底修复 S_THROW 出镖被重复前推 lag_d 步的 Bug！）
        // Jointly step foe & foe dart across lag ticks so fresh releases are NEVER double-stepped
        int lag_p = int(std::clamp<dart::i64>(o.t - last_foe_obs_t, 0, 12));
        int lag_d = int(std::clamp<dart::i64>(o.t - last_fd_obs_t, 0, 10));
        int max_lag = std::max(lag_p, lag_d);
        dart::i64 start_t = o.t - max_lag;

        for (int k = 0; k < max_lag; ++k) {
            dart::i64 cur_t = start_t + k;
            bool step_foe = (cur_t >= last_foe_obs_t);
            bool step_dart = (cur_t >= last_fd_obs_t);
            bool fresh_release = false;
            dart::Map lm = dart::live_map(cf, m, cur_t);

            if (step_foe) {
                int s_idx = int(cur_t - last_foe_obs_t);
                if (fe.cd > 0) --fe.cd;
                if (fe.expose > 0) --fe.expose;
                if (fe.st == dart::S_DASH && fe.timer > 0) {
                    dart::i64 dvx = 0, dvy = 0;
                    if (fe.timer > cf.dash_t + cf.dash_post) {
                        dvx = -fe.vx; dvy = -fe.vy; dart::cap_len(dvx, dvy, cf.acc);
                        fe.vx += dvx; fe.vy += dvy;
                    } else if (fe.timer > cf.dash_post) {
                        fe.vx = dart::rdiv(fe.ax * cf.dash_v, dart::UNIT);
                        fe.vy = dart::rdiv(fe.ay * cf.dash_v, dart::UNIT);
                    } else {
                        dvx = -fe.vx; dvy = -fe.vy; dart::cap_len(dvx, dvy, cf.acc);
                        fe.vx += dvx; fe.vy += dvy;
                    }
                    dart::move_body(lm, cf.body_r, fe.x, fe.y, fe.vx, fe.vy);
                    if (--fe.timer == 0) fe.st = dart::S_FREE;
                } else if (fe.st == dart::S_STUN && fe.timer > 0) {
                    dart::move_body(lm, cf.body_r, fe.x, fe.y, fe.vx, fe.vy);
                    fe.vx = dart::rdiv(fe.vx * cf.kick_keep, 1000);
                    fe.vy = dart::rdiv(fe.vy * cf.kick_keep, 1000);
                    if (--fe.timer == 0) fe.st = dart::S_FREE;
                } else if (fe.st == dart::S_RECALL && fe.timer > 0) {
                    fe.vx = 0; fe.vy = 0;
                    if (--fe.timer == 0) fe.st = dart::S_FREE;
                } else {
                    dart::i64 nx = fe.x, ny = fe.y, nvx = fe.vx, nvy = fe.vy;
                    if (fe.st == dart::S_THROW || fe.st == dart::S_THROWN) {
                        dart::cap_len(nvx, nvy, dart::rdiv(cf.run_v * cf.throw_move, 100));
                    }
                    if (s_idx >= 4) { nvx = dart::rdiv(nvx * 800, 1000); nvy = dart::rdiv(nvy * 800, 1000); }
                    dart::move_body(lm, cf.body_r, nx, ny, nvx, nvy);
                    if (dart::cell_of_point(cf, lm, nx, ny, cur_t + 1) != dart::C_PIT) {
                        fe.x = nx; fe.y = ny; fe.vx = nvx; fe.vy = nvy;
                    } else {
                        fe.vx = 0; fe.vy = 0;
                    }
                    if (fe.timer > 0) {
                        --fe.timer;
                        if (fe.timer == 0) {
                            if (fe.st == dart::S_THROW) {
                                fe.st = dart::S_THROWN; fe.timer = cf.throw_post;
                                if (fd.st == dart::D_HAND) {
                                    // 出镖当步镖不动（fresh=true），且保留单位方向 (ax, ay)
                                    fd.st = dart::D_OUT; fd.x = fe.x; fd.y = fe.y;
                                    fd.vx = fe.ax; fd.vy = fe.ay;
                                    fd.left = cf.range; fd.age = 0;
                                    fresh_release = true;
                                    fd_step_vx = dart::rdiv(fe.ax * cf.dart_v, dart::UNIT);
                                    fd_step_vy = dart::rdiv(fe.ay * cf.dart_v, dart::UNIT);
                                }
                            } else if (fe.st == dart::S_SLASH) { fe.st = dart::S_SLASHED; fe.timer = cf.slash_post; }
                            else if (fe.st == dart::S_KICK) { fe.st = dart::S_KICKED; fe.timer = cf.kick_post; }
                            else fe.st = dart::S_FREE;
                        }
                    }
                }
            }

            if (step_dart && !fresh_release) {
                step_dart_once_exact(cf, lm, fe, fd, fd_step_vx, fd_step_vy);
            }
        }
    }

    // Main feature encoder: produces global_f, map anchors, 4 candidate feature tables, action masks
    void encode(const dart::GameInfo& gi, const dart::Obs& o, EncodedStep& out) {
        std::memset(out.global_f, 0, sizeof(out.global_f));
        std::memset(out.mv_f, 0, sizeof(out.mv_f));
        std::memset(out.th_f, 0, sizeof(out.th_f));
        std::memset(out.ml_f, 0, sizeof(out.ml_f));
        std::memset(out.da_f, 0, sizeof(out.da_f));
        std::memset(out.opp_prof, 0, sizeof(out.opp_prof));

        const auto& cf = gi.cfg;
        const auto& m = gi.M();
        const int s = o.seat, e = 1 - s;
        const auto& me = o.p[s];
        const auto& md = o.d[s];
        const auto& foe_raw = o.p[e];

        dart::Player fe;
        dart::Dart fd;
        dart::i64 fd_svx = 0, fd_svy = 0;
        estimate_present(gi, o, fe, fd, fd_svx, fd_svy);
        out.foe_est = fe;
        out.fdart_est = fd;
        const ExactParryInfo exact_parry = (md.st == dart::D_HAND) ? predict_exact_parry_frame(cf, m, me, fe, fd, o.t) : ExactParryInfo{};
        out.foe_known = has_foe;
        out.wave_idx = current_wave_idx(cf, m, o.t);
        ++prof_ticks;
        if (foe_raw.vis) {
            ++prof_vis_ticks;
            int fst = int(foe_raw.st), act_trig = 0;
            if (fst != prev_foe_st) {
                if (fst == dart::S_THROW) { ++cnt_f_throw; act_trig = 1; }
                else if (fst == dart::S_SLASH) { ++cnt_f_slash; act_trig = 1; }
                else if (fst == dart::S_KICK) { ++cnt_f_kick; act_trig = 1; }
                else if (fst == dart::S_DASH) { ++cnt_f_dash; act_trig = 1; }
                else if (fst == dart::S_RECALL) { ++cnt_f_recall; act_trig = 1; }
                if (prev_foe_st == dart::S_RECALL && fst != dart::S_RECALL && o.d[e].st == dart::D_GROUND) ++cnt_f_cancel;
            }
            if (dart::dart_flying(prev_md_st) && md.st == dart::D_GROUND &&
                dart::ilen(md.x - fe.x, md.y - fe.y) <= cf.slash_reach + 600) ++cnt_f_block_like;
            dart::i64 d_cur = dart::ilen(fe.x - me.x, fe.y - me.y);
            if (d_cur < 1900) ++cnt_dist_close; else if (d_cur < 4600) ++cnt_dist_mid; else ++cnt_dist_far;
            if (d_cur > 10) {
                float dxn = float(fe.x - me.x) / float(d_cur), dyn = float(fe.y - me.y) / float(d_cur);
                ema_radial = 0.92f * ema_radial + 0.08f * ((float(fe.vx) * dxn + float(fe.vy) * dyn) / 250.0f);
                ema_tangential = 0.92f * ema_tangential + 0.08f * ((-float(fe.vx) * dyn + float(fe.vy) * dxn) / 250.0f);
            }
            ema_recent_act = 0.90f * ema_recent_act + 0.10f * float(act_trig);
            ema_slow_act = 0.985f * ema_slow_act + 0.015f * float(act_trig);
            prev_foe_st = fst;
        }
        prev_md_st = int(md.st);
        {
            float inv_t = 100.0f / float(std::max(25, prof_ticks));
            float inv_v = 1.0f / float(std::max(1, prof_vis_ticks));
            out.opp_prof[0]  = clampf(float(cnt_f_throw) * inv_t, 0.0f, 3.0f);
            out.opp_prof[1]  = clampf(float(cnt_f_slash) * inv_t, 0.0f, 3.0f);
            out.opp_prof[2]  = clampf(float(cnt_f_kick) * inv_t, 0.0f, 3.0f);
            out.opp_prof[3]  = clampf(float(cnt_f_dash) * inv_t, 0.0f, 3.0f);
            out.opp_prof[4]  = clampf(float(cnt_f_recall) * inv_t, 0.0f, 3.0f);
            out.opp_prof[5]  = clampf(float(cnt_f_cancel) * inv_t, 0.0f, 3.0f);
            out.opp_prof[6]  = clampf(float(cnt_f_block_like) / float(std::max(1, cnt_f_slash + 1)), 0.0f, 2.0f);
            out.opp_prof[7]  = clampf(float(cnt_f_cancel) / float(std::max(1, cnt_f_recall + 1)), 0.0f, 2.0f);
            out.opp_prof[8]  = float(cnt_dist_close) * inv_v;
            out.opp_prof[9]  = float(cnt_dist_mid) * inv_v;
            out.opp_prof[10] = float(cnt_dist_far) * inv_v;
            out.opp_prof[11] = clampf(ema_radial, -1.5f, 1.5f);
            out.opp_prof[12] = clampf(ema_tangential, -1.5f, 1.5f);
            out.opp_prof[13] = clampf((ema_recent_act - ema_slow_act) * 8.0f, -2.0f, 2.0f);
            out.opp_prof[14] = (cnt_f_dash == 0 && prof_ticks > 40) ? 1.0f : clampf(1.0f - float(cnt_f_dash) * inv_t * 0.5f, 0.0f, 1.0f);
            out.opp_prof[15] = std::min(1.0f, float(prof_ticks) / 80.0f);
        }

        auto to_cell = [&](dart::i64 x, dart::i64 y) -> int {
            int cx = std::clamp(dart::cell_index(x), 0, MAP_W - 1);
            int cy = std::clamp(dart::cell_index(y), 0, MAP_H - 1);
            return cy * MAP_W + cx;
        };
        out.anchor_cell[0] = to_cell(me.x, me.y);
        out.anchor_cell[1] = has_foe ? to_cell(fe.x, fe.y) : -1;
        out.anchor_cell[2] = (md.st != dart::D_GONE) ? to_cell(md.x, md.y) : -1;
        out.anchor_cell[3] = (has_fdart && fd.st != dart::D_GONE) ? to_cell(fd.x, fd.y) : -1;

        const float W = float(m.width()), H = float(m.height());
        const float cx_m = 0.5f * W, cy_m = 0.5f * H;

        // Action validity masks (exact rules from dart.hpp)
        bool can_free = (me.st == dart::S_FREE);
        bool can_dash_melee = (cf.dash_slash != 0 && me.st == dart::S_DASH && me.timer > cf.dash_post && me.timer <= cf.dash_t + cf.dash_post);
        out.act_mask[0] = 1;
        out.act_mask[1] = (can_free && md.st == dart::D_HAND) ? 1 : 0;
        out.act_mask[2] = (can_free || can_dash_melee) ? 1 : 0;
        out.act_mask[3] = (can_free && me.cd == 0) ? 1 : 0;
        out.act_mask[4] = (cf.recall != 0 && can_free && md.st == dart::D_GROUND) ? 1 : 0;

        // Move mask per act: recall locks movement; during stun/dash/slash/kick move is ignored
        bool can_move_base = (me.st == dart::S_FREE || me.st == dart::S_THROW || me.st == dart::S_THROWN || me.st == dart::S_RECALL);
        out.move_allowed[0] = can_move_base ? 1 : 0;
        out.move_allowed[1] = 1; // throw allows THROW_MOVE% speed
        out.move_allowed[2] = 0; // melee locks movement
        out.move_allowed[3] = 0; // dash locks movement
        out.move_allowed[4] = 0; // recall cancels if moved!

        // Compute enemy dart threat geometry (trajectory + recall corridor)
        float fd_speed = float(dart::ilen(fd_svx, fd_svy));
        bool fd_fly = dart::dart_flying(fd.st);
        float fd_endx = float(fd.x), fd_endy = float(fd.y);
        if (fd_fly) {
            if (fd.st == dart::D_OUT) {
                float fdist = std::min<float>(float(fd.left), 4500.0f);
                if (fd_speed > 1.0f) {
                    fd_endx = float(fd.x) + float(fd_svx) / fd_speed * fdist;
                    fd_endy = float(fd.y) + float(fd_svy) / fd_speed * fdist;
                }
            } else {
                fd_endx = float(fe.x);
                fd_endy = float(fe.y);
            }
        } else if (fd.st == dart::D_RISE || fd.st == dart::D_GROUND) {
            fd_endx = float(fe.x);
            fd_endy = float(fe.y);
        }

        // Recall corridor danger (enemy dart on ground/rise/call -> enemy body, ignores walls!)
        float rc_s = 0.0f;
        float rc_dist = seg_point_dist(float(fd.x), float(fd.y), float(fe.x), float(fe.y), float(me.x), float(me.y), rc_s);
        bool rc_active = (fd.st == dart::D_RISE || fd.st == dart::D_CALL || (fd.st == dart::D_GROUND && fe.st == dart::S_RECALL));

        // Enemy flying dart CPA & TTC
        float fd_s = 0.0f;
        float fd_cpa = fd_fly ? seg_point_dist(float(fd.x), float(fd.y), fd_endx, fd_endy, float(me.x), float(me.y), fd_s) : 9999.0f;
        float fd_ttc = 20.0f;
        if (fd_fly && fd_speed > 20.0f) {
            float d_along = fd_s * std::hypot(fd_endx - float(fd.x), fd_endy - float(fd.y));
            fd_ttc = clampf(d_along / std::max(200.0f, fd_speed), 0.0f, 20.0f);
        }
        bool fd_wall = dart::wall_between(m, me.x, me.y, fd.x, fd.y);
        bool foe_wall = dart::wall_between(m, me.x, me.y, fe.x, fe.y);

        // --- Fill GLOBAL_DIM (192) ---
        int p = 0;
        auto push = [&](float v) { if (p < GLOBAL_DIM) out.global_f[p++] = v; };

        // [0..25] Self state
        push((float(me.x) - cx_m) / (0.5f * W));
        push((float(me.y) - cy_m) / (0.5f * H));
        push(float(me.vx) / 750.0f);
        push(float(me.vy) / 750.0f);
        double my_ang = double(me.face) * (PI / 18000.0);
        push(float(std::cos(my_ang)));
        push(float(std::sin(my_ang)));
        for (int k = 0; k < 10; ++k) push(me.st == k ? 1.0f : 0.0f);
        push(clampf(float(me.timer) / 15.0f, 0.0f, 2.0f));
        push(clampf(float(me.cd) / float(std::max<dart::i64>(1, cf.dash_cd)), 0.0f, 1.5f));
        push(me.cd == 0 ? 1.0f : 0.0f);
        push(clampf(float(me.expose) / 20.0f, 0.0f, 1.5f));
        push((me.st == dart::S_FREE && me.timer == 1) ? 1.0f : 0.0f); // kick-immune frame
        push(dart::cell_at_step(cf, m, dart::cell_index(me.x), dart::cell_index(me.y), o.t) == dart::C_GRASS ? 1.0f : 0.0f);
        push(cell_urgency(cf, m, dart::cell_index(me.x), dart::cell_index(me.y), o.t));
        push(clampf(std::hypot(float(me.x) - cx_m, float(me.y) - cy_m) / 9000.0f, 0.0f, 1.5f));
        push(clampf(float(ticks_since_my_throw) / 40.0f, 0.0f, 1.5f));
        push(float(o.seat));

        // [26..42] My dart state
        for (int k = 0; k < 7; ++k) push(md.st == k ? 1.0f : 0.0f);
        push(clampf(float(md.x - me.x) / 6000.0f, -2.0f, 2.0f));
        push(clampf(float(md.y - me.y) / 6000.0f, -2.0f, 2.0f));
        push(clampf(float(dart::ilen(md.x - me.x, md.y - me.y)) / 8000.0f, 0.0f, 2.0f));
        push(clampf(float(md.vx) / 900.0f, -1.5f, 1.5f));
        push(clampf(float(md.vy) / 900.0f, -1.5f, 1.5f));
        push(clampf(float(md.left) / float(std::max<dart::i64>(1, cf.range)), 0.0f, 1.5f));
        push(clampf(float(md.age) / 20.0f, 0.0f, 2.0f));
        push(clampf(float(dart::ilen(md.x - fe.x, md.y - fe.y)) / 8000.0f, 0.0f, 2.0f));
        push(dart::wall_between(m, md.x, md.y, me.x, me.y) ? 1.0f : 0.0f);
        push(dart::wall_between(m, md.x, md.y, fe.x, fe.y) ? 1.0f : 0.0f);

        // [43..79] Estimated present-time foe state + delayed raw visibility
        float dx_fe = float(fe.x - me.x), dy_fe = float(fe.y - me.y);
        float dist_fe = std::hypot(dx_fe, dy_fe);
        float inv_dfe = 1.0f / std::max(1.0f, dist_fe);
        push(foe_raw.vis ? 1.0f : 0.0f);
        push(clampf(float(o.t - last_foe_obs_t) / 20.0f, 0.0f, 2.0f));
        push((float(fe.x) - cx_m) / (0.5f * W));
        push((float(fe.y) - cy_m) / (0.5f * H));
        push(clampf(dx_fe / 6000.0f, -2.5f, 2.5f));
        push(clampf(dy_fe / 6000.0f, -2.5f, 2.5f));
        push(dx_fe * inv_dfe);
        push(dy_fe * inv_dfe);
        push(clampf(dist_fe / 8000.0f, 0.0f, 2.5f));
        push(dist_fe < 1600.0f ? 1.0f : 0.0f);
        push(dist_fe < 3400.0f ? 1.0f : 0.0f);
        push(dist_fe < 6800.0f ? 1.0f : 0.0f);
        push(float(fe.vx) / 750.0f);
        push(float(fe.vy) / 750.0f);
        // Radial & tangential foe velocity relative to me
        push((float(fe.vx) * dx_fe + float(fe.vy) * dy_fe) * inv_dfe / 500.0f);
        push((-float(fe.vx) * dy_fe + float(fe.vy) * dx_fe) * inv_dfe / 500.0f);
        push(float(fe.ax) / 1000.0f);
        push(float(fe.ay) / 1000.0f);
        for (int k = 0; k < 10; ++k) push(fe.st == k ? 1.0f : 0.0f);
        push(clampf(float(fe.timer) / 15.0f, 0.0f, 2.0f));
        push(clampf(float(fe.cd) / float(std::max<dart::i64>(1, cf.dash_cd)), 0.0f, 1.5f));
        push(fe.cd == 0 ? 1.0f : 0.0f);
        push((fe.st == dart::S_FREE && fe.timer == 1) ? 1.0f : 0.0f);
        push(foe_wall ? 1.0f : 0.0f);
        push(cell_urgency(cf, m, dart::cell_index(fe.x), dart::cell_index(fe.y), o.t));
        push(clampf(float(ticks_since_foe_throw) / 40.0f, 0.0f, 1.5f));
        // Raw delayed foe delta vs est
        push(foe_raw.vis ? clampf(float(foe_raw.x - fe.x) / 2000.0f, -2.0f, 2.0f) : 0.0f);
        push(foe_raw.vis ? clampf(float(foe_raw.y - fe.y) / 2000.0f, -2.0f, 2.0f) : 0.0f);

        // [80..107] Enemy dart state & threat geometry
        for (int k = 0; k < 7; ++k) push(fd.st == k ? 1.0f : 0.0f);
        float dx_fd = float(fd.x - me.x), dy_fd = float(fd.y - me.y);
        float dist_fd = std::hypot(dx_fd, dy_fd);
        float inv_dfd = 1.0f / std::max(1.0f, dist_fd);
        push(clampf(dx_fd / 6000.0f, -2.5f, 2.5f));
        push(clampf(dy_fd / 6000.0f, -2.5f, 2.5f));
        push(dx_fd * inv_dfd);
        push(dy_fd * inv_dfd);
        push(clampf(dist_fd / 8000.0f, 0.0f, 2.5f));
        push(clampf(float(fd_svx) / 900.0f, -1.5f, 1.5f));
        push(clampf(float(fd_svy) / 900.0f, -1.5f, 1.5f));
        push(clampf(float(fd.left) / float(std::max<dart::i64>(1, cf.range)), 0.0f, 1.5f));
        push(clampf(float(fd.age) / 20.0f, 0.0f, 2.0f));
        push(fd_wall ? 1.0f : 0.0f);
        push(fd_fly ? 1.0f : 0.0f);
        push(clampf(1.0f - fd_cpa / 1600.0f, 0.0f, 1.0f));
        push(clampf(1.0f - fd_ttc / 10.0f, 0.0f, 1.0f));
        push((fd_fly && fd_cpa < float(cf.body_r + cf.dart_r + 250) && (!fd_wall || fd.st == dart::D_CALL)) ? 1.0f : 0.0f);
        // Dot of enemy dart velocity toward me
        push(fd_speed > 10.0f ? (float(fd_svx) * (-dx_fd) + float(fd_svy) * (-dy_fd)) / (fd_speed * std::max(1.0f, dist_fd)) : 0.0f);
        push(rc_active ? 1.0f : 0.0f);
        push(clampf(1.0f - rc_dist / 1200.0f, 0.0f, 1.0f));
        push(rc_active && rc_dist < float(cf.body_r + cf.dart_r + 200) ? 1.0f : 0.0f);
        push(clampf(float(o.t - last_fd_obs_t) / 20.0f, 0.0f, 2.0f));
        // Enemy dart to enemy distance
        push(clampf(float(dart::ilen(fd.x - fe.x, fd.y - fe.y)) / 8000.0f, 0.0f, 2.0f));
        // Can I clash enemy flying dart with my flying dart?
        push(clampf(float(dart::ilen(fd.x - md.x, fd.y - md.y)) / 6000.0f, 0.0f, 2.0f));

        // [108..123] Match phase, collapse, action masks, tactical asymmetry
        push(float(o.t) / float(std::max<dart::i64>(1, cf.steps)));
        push(o.t >= cf.col_start ? 1.0f : 0.0f);
        dart::i64 next_col = dart::wave_fall_step(cf, out.wave_idx);
        push(next_col >= 0 ? clampf(float(next_col - o.t) / 60.0f, -0.5f, 2.0f) : 2.0f);
        push(float(out.wave_idx) / float(std::max(1, m.nwave)));
        for (int k = 0; k < N_ACT; ++k) push(float(out.act_mask[k]));
        push((md.st == dart::D_HAND && fd.st != dart::D_HAND) ? 1.0f : 0.0f); // I hold dart, foe doesn't!
        push((md.st != dart::D_HAND && fd.st == dart::D_HAND) ? 1.0f : 0.0f); // Foe holds dart, I don't!
        push((md.st == dart::D_HAND && fd.st == dart::D_HAND) ? 1.0f : 0.0f);
        push((md.st != dart::D_HAND && fd.st != dart::D_HAND) ? 1.0f : 0.0f);
        push(can_dash_melee ? 1.0f : 0.0f);
        push(float(last_my_act) / 4.0f);
        push(hist_len > 0 ? 1.0f : 0.0f);

        // [124..155] 8-direction local lidar around me (wall dist, pit/collapse dist, safety at 1m, 2m)
        const auto& D = dirs();
        for (int k = 0; k < 8; ++k) {
            int idx = k * 8;
            float wd = ray_wall_dist(m, me.x, me.y, D.ix64[idx], D.iy64[idx], 4000) / 4000.0f;
            float pd = 1.0f;
            for (int stp = 1; stp <= 8; ++stp) {
                dart::i64 px = me.x + dart::rdiv(D.ix64[idx] * stp * 450, dart::UNIT);
                dart::i64 py = me.y + dart::rdiv(D.iy64[idx] * stp * 450, dart::UNIT);
                int c = dart::cell_of_point(cf, m, px, py, o.t + stp);
                if (c == dart::C_PIT) { pd = float(stp - 1) / 8.0f; break; }
                if (c == dart::C_WALL) { pd = float(stp) / 8.0f; break; }
            }
            dart::i64 qx = me.x + dart::rdiv(D.ix64[idx] * 900, dart::UNIT);
            dart::i64 qy = me.y + dart::rdiv(D.iy64[idx] * 900, dart::UNIT);
            float urg = cell_urgency(cf, m, dart::cell_index(qx), dart::cell_index(qy), o.t + 4);
            // Also pit distance around foe in this direction (for kick-into-pit awareness!)
            dart::i64 fx1 = fe.x + dart::rdiv(D.ix64[idx] * 1400, dart::UNIT);
            dart::i64 fy1 = fe.y + dart::rdiv(D.iy64[idx] * 1400, dart::UNIT);
            float fpit = (dart::cell_of_point(cf, m, fx1, fy1, o.t + 6) == dart::C_PIT) ? 1.0f : 0.0f;
            push(wd);
            push(pd);
            push(urg);
            push(fpit);
        }

        // [156..171] 4-tick motion history (me & foe displacements)
        for (int h = 0; h < 4; ++h) {
            push(me_hx[h]); push(me_hy[h]);
            push(foe_hx[h]); push(foe_hy[h]);
        }

        // [172..191] Extra endgame & spatial context (center escape direction, safe-area ratio, foe-to-my-dart threat)
        float dcx = cx_m - float(me.x), dcy = cy_m - float(me.y);
        float dcl = std::max(1.0f, std::hypot(dcx, dcy));
        push(dcx / dcl);
        push(dcy / dcl);
        // Foe predicted positions at +3, +6 ticks relative to me
        float f3x = float(fe.x + fe.vx * 3 - me.x), f3y = float(fe.y + fe.vy * 3 - me.y);
        float f6x = float(fe.x + fe.vx * 6 - me.x), f6y = float(fe.y + fe.vy * 6 - me.y);
        push(clampf(f3x / 6000.0f, -2.5f, 2.5f));
        push(clampf(f3y / 6000.0f, -2.5f, 2.5f));
        push(clampf(f6x / 6000.0f, -2.5f, 2.5f));
        push(clampf(f6y / 6000.0f, -2.5f, 2.5f));
        // My dart to foe threat (if flying)
        float md_sp = float(dart::ilen(md.vx, md.vy));
        bool md_fly = dart::dart_flying(md.st);
        float md_cpa = 9999.0f, md_s = 0.0f;
        if (md_fly && md_sp > 10.0f) {
            float m_ex = (md.st == dart::D_OUT) ? float(md.x) + float(md.vx) / md_sp * std::min<float>(float(md.left), 4000.0f) : float(me.x);
            float m_ey = (md.st == dart::D_OUT) ? float(md.y) + float(md.vy) / md_sp * std::min<float>(float(md.left), 4000.0f) : float(me.y);
            md_cpa = seg_point_dist(float(md.x), float(md.y), m_ex, m_ey, float(fe.x), float(fe.y), md_s);
        }
        push(md_fly ? 1.0f : 0.0f);
        push(clampf(1.0f - md_cpa / 1600.0f, 0.0f, 1.0f));
        // Distance to nearest pit around me (normalized)
        float min_pit_me = 1.0f;
        for (int k = 0; k < 8; ++k) min_pit_me = std::min(min_pit_me, out.global_f[124 + k * 4 + 1]);
        push(min_pit_me);
        // Foe grass status & distance to nearest bush/wall cover
        push(dart::cell_at_step(cf, m, dart::cell_index(fe.x), dart::cell_index(fe.y), o.t) == dart::C_GRASS ? 1.0f : 0.0f);
        // Remaining 10 slots: fine distance bands & speed norms
        push(clampf(float(dart::ilen(me.vx, me.vy)) / 750.0f, 0.0f, 1.5f));
        push(clampf(float(dart::ilen(fe.vx, fe.vy)) / 750.0f, 0.0f, 1.5f));
        push(clampf(fd_speed / 900.0f, 0.0f, 1.5f));
        push(clampf(md_sp / 900.0f, 0.0f, 1.5f));
        // 精确裁判对齐格挡窗口（100% 匹配 dart.hpp 第 t+1 步阶段 4 判定帧）
        // Exact referee-aligned parry window (matches tick t+1 phase 4 block check in dart.hpp)
        float parry_win = exact_parry.valid ? (exact_parry.will_hit_me ? 1.5f : 1.0f) : 0.0f;
        push(parry_win);
        // Can I kick/slash enemy right now?
        push((!foe_wall && dist_fe <= cf.slash_reach + 200) ? 1.0f : 0.0f);
        // Can I pick up my ground dart within 3 ticks?
        push((md.st == dart::D_GROUND && dart::ilen(md.x - me.x, md.y - me.y) <= cf.pick_r + cf.run_v * 3) ? 1.0f : 0.0f);
        // Enemy can pick up their ground dart soon?
        push((fd.st == dart::D_GROUND && dart::ilen(fd.x - fe.x, fd.y - fe.y) <= cf.pick_r + cf.run_v * 3) ? 1.0f : 0.0f);
        // Relative bearing cos/sin from foe facing to me (is foe aiming at me?)
        double fang = double(fe.face) * (PI / 18000.0);
        push(float(std::cos(fang) * (-dx_fe * inv_dfe) + std::sin(fang) * (-dy_fe * inv_dfe)));
        push(float(-std::sin(fang) * (-dx_fe * inv_dfe) + std::cos(fang) * (-dy_fe * inv_dfe)));

        // --- Candidate Group 0: MOVE (17 x 14) ---
        for (int i = 0; i < N_MOVE; ++i) {
            float* mf = out.mv_f + i * D_MOVE;
            dart::i64 ux = (i == 0) ? 0 : D.ix64[(i - 1) * 4];
            dart::i64 uy = (i == 0) ? 0 : D.iy64[(i - 1) * 4];
            float fux = (i == 0) ? 0.0f : D.c64[(i - 1) * 4];
            float fuy = (i == 0) ? 0.0f : D.s64[(i - 1) * 4];

            // Exact 2-tick and 4-tick movement simulation
            dart::i64 x2 = me.x, y2 = me.y, vx2 = me.vx, vy2 = me.vy;
            bool pit2 = false, pit4 = false, blocked = false;
            dart::i64 x4 = me.x, y4 = me.y;
            for (int stp = 1; stp <= 4; ++stp) {
                dart::i64 tvx = dart::rdiv(ux * cf.run_v, dart::UNIT);
                dart::i64 tvy = dart::rdiv(uy * cf.run_v, dart::UNIT);
                dart::i64 dvx = tvx - vx2, dvy = tvy - vy2;
                dart::cap_len(dvx, dvy, cf.acc);
                vx2 += dvx; vy2 += dvy;
                dart::i64 ox = x2, oy = y2;
                dart::move_body(m, cf.body_r, x2, y2, vx2, vy2);
                if (stp == 2 && i > 0 && dart::ilen(x2 - ox, y2 - oy) < cf.run_v / 3) blocked = true;
                int c = dart::cell_of_point(cf, m, x2, y2, o.t + stp);
                if (c == dart::C_PIT) { if (stp <= 2) pit2 = true; pit4 = true; }
                if (stp == 2) { x4 = x2; y4 = y2; }
            }
            float s_tmp = 0.0f;
            float fd_d2 = fd_fly ? seg_point_dist(float(fd.x), float(fd.y), fd_endx, fd_endy, float(x4), float(y4), s_tmp) : 3000.0f;
            float fd_d4 = fd_fly ? seg_point_dist(float(fd.x), float(fd.y), fd_endx, fd_endy, float(x2), float(y2), s_tmp) : 3000.0f;
            float rc_d4 = rc_active ? seg_point_dist(float(fd.x), float(fd.y), float(fe.x), float(fe.y), float(x2), float(y2), s_tmp) : 3000.0f;
            float new_dfe = std::hypot(float(fe.x - x2), float(fe.y - y2));
            float new_dmd = (md.st == dart::D_GROUND) ? std::hypot(float(md.x - x2), float(md.y - y2)) : 0.0f;
            float cur_dmd = (md.st == dart::D_GROUND) ? std::hypot(float(md.x - me.x), float(md.y - me.y)) : 0.0f;

            mf[0]  = (i == 0) ? 1.0f : 0.0f;
            mf[1]  = fux;
            mf[2]  = fuy;
            mf[3]  = pit2 ? 1.0f : 0.0f;
            mf[4]  = pit4 ? 1.0f : 0.0f;
            mf[5]  = blocked ? 1.0f : 0.0f;
            mf[6]  = cell_urgency(cf, m, dart::cell_index(x2), dart::cell_index(y2), o.t + 4);
            mf[7]  = clampf((fd_d2 - fd_cpa) / 1000.0f, -1.5f, 1.5f);
            mf[8]  = clampf(1.0f - fd_d4 / 1200.0f, 0.0f, 1.0f);
            mf[9]  = clampf(1.0f - rc_d4 / 1000.0f, 0.0f, 1.0f);
            mf[10] = clampf((dist_fe - new_dfe) / 1000.0f, -1.5f, 1.5f);
            mf[11] = (md.st == dart::D_GROUND) ? clampf((cur_dmd - new_dmd) / 1000.0f, -1.5f, 1.5f) : 0.0f;
            mf[12] = dart::wall_between(m, x2, y2, fe.x, fe.y) ? 1.0f : 0.0f;
            mf[13] = (fux * float(me.vx) + fuy * float(me.vy)) / 300.0f;
        }

        // --- Candidate Group 1: THROW (64 x 10) ---
        float f_t[4][2] = {
            {float(fe.x), float(fe.y)},
            {float(fe.x + fe.vx * 3), float(fe.y + fe.vy * 3)},
            {float(fe.x + fe.vx * 6), float(fe.y + fe.vy * 6)},
            {float(fe.x + fe.vx * 10), float(fe.y + fe.vy * 10)},
        };
        const float hit_r = float(cf.body_r + cf.dart_r); // 720mm
        for (int i = 0; i < N_THROW; ++i) {
            float* tf = out.th_f + i * D_THROW;
            dart::i64 ux = D.ix64[i], uy = D.iy64[i];
            float fux = D.c64[i], fuy = D.s64[i];
            float wd = ray_wall_dist(m, me.x, me.y, ux, uy, cf.range);
            float ex = float(me.x) + fux * wd;
            float ey = float(me.y) + fuy * wd;

            float hits[4];
            float min_s = 1.0f;
            for (int k = 0; k < 4; ++k) {
                float s_k = 0.0f;
                float d_k = seg_point_dist(float(me.x), float(me.y), ex, ey, f_t[k][0], f_t[k][1], s_k);
                hits[k] = std::exp(-(d_k * d_k) / (2.0f * hit_r * hit_r));
                if (k == 1) min_s = s_k;
            }
            // Also check clash with incoming enemy dart
            float cs = 0.0f;
            float cd_d = fd_fly ? seg_point_dist(float(me.x), float(me.y), ex, ey, float(fd.x + fd_svx * 2), float(fd.y + fd_svy * 2), cs) : 9999.0f;
            bool wall_before_foe = (wd < dist_fe - 250.0f);
            // Dot with vector to foe
            float dot_foe = fux * (dx_fe * inv_dfe) + fuy * (dy_fe * inv_dfe);

            tf[0] = fux;
            tf[1] = fuy;
            tf[2] = wd / float(cf.range);
            tf[3] = hits[0];
            tf[4] = hits[1];
            tf[5] = hits[2];
            tf[6] = hits[3];
            tf[7] = wall_before_foe ? 1.0f : 0.0f;
            tf[8] = std::exp(-(cd_d * cd_d) / (2.0f * 700.0f * 700.0f));
            tf[9] = dot_foe;
        }

        // --- Candidate Group 2: MELEE (32 x 8) ---
        dart::i64 fd_p1x = exact_parry.valid ? exact_parry.fd_x : (fd.x + fd_svx);
        dart::i64 fd_p1y = exact_parry.valid ? exact_parry.fd_y : (fd.y + fd_svy);
        dart::i64 me_p1x = exact_parry.valid ? exact_parry.me_x : me.x;
        dart::i64 me_p1y = exact_parry.valid ? exact_parry.me_y : me.y;
        float dfd2x = float(fd_p1x - me_p1x), dfd2y = float(fd_p1y - me_p1y);
        float dfd2 = std::max(1.0f, std::hypot(dfd2x, dfd2y));
        float dfe2x = float(fe.x + fe.vx * cf.slash_pre - me.x);
        float dfe2y = float(fe.y + fe.vy * cf.slash_pre - me.y);
        float dfe2 = std::max(1.0f, std::hypot(dfe2x, dfe2y));
        bool holding = (md.st == dart::D_HAND);
        float slash_cos_f = float(cf.slash_cos) / 1000.0f;
        float block_cos_f = float(cf.block_cos) / 1000.0f;

        for (int i = 0; i < N_MELEE; ++i) {
            float* lf = out.ml_f + i * D_MELEE;
            int idx = i * 2;
            float fux = D.c64[idx], fuy = D.s64[idx];
            float cos_foe = fux * (dfe2x / dfe2) + fuy * (dfe2y / dfe2);
            float cos_fd = fux * (dfd2x / dfd2) + fuy * (dfd2y / dfd2);
            bool hit_foe = (!foe_wall && dfe2 <= float(cf.slash_reach) + 150.0f && cos_foe >= slash_cos_f);
            bool block_fd = (holding && exact_parry.valid &&
                             (exact_parry.dist == 0 || cos_fd >= block_cos_f));
            // If kicking in this direction, does foe slide into pit?
            float kick_pit = 0.0f;
            if (!holding && hit_foe) {
                dart::i64 kx = fe.x, ky = fe.y;
                dart::i64 kvx = dart::rdiv(D.ix64[idx] * cf.kick_v, dart::UNIT);
                dart::i64 kvy = dart::rdiv(D.iy64[idx] * cf.kick_v, dart::UNIT);
                for (int ks = 0; ks < cf.kick_stun; ++ks) {
                    dart::move_body(m, cf.body_r, kx, ky, kvx, kvy);
                    kvx = dart::rdiv(kvx * cf.kick_keep, 1000);
                    kvy = dart::rdiv(kvy * cf.kick_keep, 1000);
                }
                if (dart::cell_of_point(cf, m, kx, ky, o.t + cf.kick_pre + cf.kick_stun) == dart::C_PIT) kick_pit = 1.0f;
            }
            lf[0] = fux;
            lf[1] = fuy;
            lf[2] = cos_foe;
            lf[3] = hit_foe ? 1.0f : 0.0f;
            lf[4] = cos_fd;
            lf[5] = block_fd ? 1.0f : 0.0f;
            lf[6] = kick_pit;
            lf[7] = holding ? 1.0f : 0.0f;
        }

        // --- Candidate Group 3: DASH (32 x 10) ---
        for (int i = 0; i < N_DASH; ++i) {
            float* df = out.da_f + i * D_DASH;
            int idx = i * 2;
            float fux = D.c64[idx], fuy = D.s64[idx];
            DashSim ds = simulate_dash(cf, m, o.t, me.x, me.y, me.vx, me.vy, D.ix64[idx], D.iy64[idx]);
            float d_land_foe = std::hypot(float(fe.x - ds.lx), float(fe.y - ds.ly));
            float d_land_md = (md.st == dart::D_GROUND) ? std::hypot(float(md.x - ds.lx), float(md.y - ds.ly)) : 4000.0f;
            float s_tmp = 0.0f;
            float d_land_fd = fd_fly ? seg_point_dist(float(fd.x), float(fd.y), fd_endx, fd_endy, float(ds.lx), float(ds.ly), s_tmp) : 3000.0f;
            bool land_cover = dart::wall_between(m, ds.lx, ds.ly, fe.x, fe.y);

            df[0] = fux;
            df[1] = fuy;
            df[2] = ds.safe ? 1.0f : -1.0f;
            df[3] = ds.crossed_pit ? 1.0f : 0.0f;
            df[4] = ds.hit_wall ? 1.0f : 0.0f;
            df[5] = ds.urgency;
            df[6] = clampf((dist_fe - d_land_foe) / 3000.0f, -1.5f, 1.5f);
            df[7] = (d_land_foe < 1650.0f && !land_cover) ? 1.0f : 0.0f; // lands in melee/dash-kick range!
            df[8] = clampf(1.0f - d_land_fd / 1400.0f, 0.0f, 1.0f);
            df[9] = (md.st == dart::D_GROUND && d_land_md < 1000.0f) ? 1.0f : 0.0f;
        }
    }

    void advance_history(const dart::Obs& o, const dart::Player& fe, int chosen_act) {
        const auto& me = o.me();
        for (int h = 3; h > 0; --h) {
            me_hx[h] = me_hx[h - 1]; me_hy[h] = me_hy[h - 1];
            foe_hx[h] = foe_hx[h - 1]; foe_hy[h] = foe_hy[h - 1];
        }
        me_hx[0] = float(me.vx) / 750.0f;
        me_hy[0] = float(me.vy) / 750.0f;
        foe_hx[0] = float(fe.vx) / 750.0f;
        foe_hy[0] = float(fe.vy) / 750.0f;
        if (hist_len < 4) ++hist_len;
        last_my_act = chosen_act;
        if (chosen_act == dart::A_THROW) ticks_since_my_throw = 0;
        else if (ticks_since_my_throw < 100) ++ticks_since_my_throw;
        if (ticks_since_foe_throw < 100) ++ticks_since_foe_throw;
    }
};

// Zero-delay privileged features for Asymmetric Critic (training only!)
inline void encode_privileged(const dart::Game& g, int seat, float* out_priv) {
    std::memset(out_priv, 0, sizeof(float) * PRIV_DIM);
    int e = 1 - seat;
    const auto& me = g.p[seat];
    const auto& foe = g.p[e];
    const auto& fd = g.d[e];
    const auto& m = g.M();
    const auto& cf = g.cf;
    const float W = float(m.width()), H = float(m.height());
    int p = 0;
    auto push = [&](float v) { if (p < PRIV_DIM) out_priv[p++] = v; };

    push((float(foe.x) - 0.5f * W) / (0.5f * W));
    push((float(foe.y) - 0.5f * H) / (0.5f * H));
    push(clampf(float(foe.x - me.x) / 6000.0f, -2.5f, 2.5f));
    push(clampf(float(foe.y - me.y) / 6000.0f, -2.5f, 2.5f));
    push(float(foe.vx) / 750.0f);
    push(float(foe.vy) / 750.0f);
    push(float(foe.ax) / 1000.0f);
    push(float(foe.ay) / 1000.0f);
    for (int k = 0; k < 10; ++k) push(foe.st == k ? 1.0f : 0.0f);
    push(clampf(float(foe.timer) / 15.0f, 0.0f, 2.0f));
    push(clampf(float(foe.cd) / float(std::max<dart::i64>(1, cf.dash_cd)), 0.0f, 1.5f));
    for (int k = 0; k < 7; ++k) push(fd.st == k ? 1.0f : 0.0f);
    push(clampf(float(fd.x - me.x) / 6000.0f, -2.5f, 2.5f));
    push(clampf(float(fd.y - me.y) / 6000.0f, -2.5f, 2.5f));
    push(clampf(float(fd.vx) / 900.0f, -1.5f, 1.5f));
    push(clampf(float(fd.vy) / 900.0f, -1.5f, 1.5f));
    push(clampf(float(fd.left) / float(std::max<dart::i64>(1, cf.range)), 0.0f, 1.5f));
    push(clampf(float(fd.age) / 20.0f, 0.0f, 2.0f));
    push(cell_urgency(cf, m, dart::cell_index(foe.x), dart::cell_index(foe.y), g.t));
    push(dart::wall_between(m, me.x, me.y, foe.x, foe.y) ? 1.0f : 0.0f);
    push(foe.alive ? 1.0f : 0.0f);
    push(float(foe.expose) / 20.0f);
    push(float(g.t) / float(std::max<dart::i64>(1, cf.steps)));
    push(clampf(float(dart::ilen(foe.x - me.x, foe.y - me.y)) / 8000.0f, 0.0f, 2.5f));
    push((foe.st == dart::S_FREE && foe.timer == 1) ? 1.0f : 0.0f);
}

// --- Lightweight True-Engine Safety Guard & Sub-Bin Aim Refinement (<0.8ms) ---
// 轻量级真裁判安全守卫 + 子角度微调（防暴毙掉坑/接镖，并提升投掷/近战/冲刺精度）
struct RolloutEval {
    int deaths = 0;    // out of 3 opponent scenarios
    int kills = 0;
    int blocks = 0;
    int kicks = 0;
    double min_foe_dart_dist = 9999.0;
};

inline dart::Game build_present_game(const dart::GameInfo& gi, const dart::Obs& o, const EncodedStep& enc) {
    dart::Game g(gi, o);
    int e = 1 - o.seat;
    if (enc.foe_known) {
        auto& p = g.p[e];
        p = enc.foe_est;
        p.px = p.x; p.py = p.y;
        p.alive = 1; p.unknown = 0;
        g.d[e] = enc.fdart_est;
    }
    return g;
}

inline RolloutEval eval_action_3step(const dart::Game& base_g, int seat, const dart::Action& my_a,
                                     const dart::Action opp_scens[3], int horizon = 4) {
    RolloutEval r;
    int e = 1 - seat;
    for (int sc = 0; sc < 3; ++sc) {
        dart::Game g = base_g;
        dart::Action acts[dart::MAXP]{};
        dart::i64 b0 = g.p[seat].n_block, k0 = g.p[seat].kick_hits;
        for (int stp = 0; stp < horizon && !g.over; ++stp) {
            acts[seat] = (stp == 0) ? my_a : dart::Action{my_a.mx, my_a.my, 0, 0, 0, 0};
            acts[e] = (stp == 0) ? opp_scens[sc] : dart::Action{opp_scens[sc].mx, opp_scens[sc].my, 0, 0, 0, 0};
            g.step(acts);
            if (dart::dart_flying(g.d[seat].st) && g.p[e].alive) {
                double dd = double(dart::ilen(g.d[seat].x - g.p[e].x, g.d[seat].y - g.p[e].y));
                if (dd < r.min_foe_dart_dist) r.min_foe_dart_dist = dd;
            }
        }
        if (!g.p[seat].alive) ++r.deaths;
        if (!g.p[e].alive) ++r.kills;
        if (g.p[seat].n_block > b0) ++r.blocks;
        if (g.p[seat].kick_hits > k0) ++r.kicks;
    }
    return r;
}

} // namespace storm
