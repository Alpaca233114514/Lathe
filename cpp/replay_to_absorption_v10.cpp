// V10 Sequential Replay-to-Absorption Parser (100% isomorphic with storm_feat_v9_finedyn.hpp).
// V10 顺序回放解析器：基于 storm_feat_v9_finedyn.hpp 精确复现推演特征（advance_history 严传 enc.foe_est 防偏斜），
// 导出 16 维在线画像 + 8 维对手整局连续指纹目标，标记 5 类 Top-15 高光帧并对无效空挥自动降权，支持 1/4 折对称增强。
#include "dart.hpp"
#include "storm_feat_v9_finedyn.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <vector>

constexpr uint16_t FLAG_BLOCK = 1;
constexpr uint16_t FLAG_KICKHIT = 2;
constexpr uint16_t FLAG_CANCEL = 4;
constexpr uint16_t FLAG_CUT = 8;
constexpr uint16_t FLAG_RECALL_KO = 16;
constexpr uint16_t FLAG_WHIFF_SLASH = 32;
constexpr uint16_t FLAG_ESCAPE_DART = 64;

#pragma pack(push, 1)
struct AbsSampleV10 {
    float global_f[storm::GLOBAL_DIM];            // 192
    float mv_f[storm::N_MOVE * storm::D_MOVE];    // 238
    float th_f[storm::N_THROW * storm::D_THROW];  // 640
    float ml_f[storm::N_MELEE * storm::D_MELEE];  // 256
    float da_f[storm::N_DASH * storm::D_DASH];    // 320
    float opp_prof[storm::OPP_PROF_DIM];          // 16
    float opp_fp_target[8];                       // 8: opponent full-match continuous behavioral fingerprint
    int16_t anchor_cell[4];                       // 4
    int16_t map_id;                               // 0..5
    int16_t sym;                                  // 0..3
    int16_t wave_idx;                             // collapse wave
    uint16_t highlight_flags;                     // bitmask of FLAG_*
    uint8_t act_mask[storm::N_ACT];               // 5
    uint8_t move_allowed[storm::N_ACT];           // 5
    uint8_t target_act;                           // 0..4
    uint8_t target_mv;                            // 0..16
    uint8_t target_aim;                           // 0..63 or 0..31
    uint8_t ep_start;                             // 1 iff episode start (GRU h0/s0 reset)
    uint8_t pad[2];                               // 4-byte alignment padding
    float target_score;                           // 0.0 / 0.5 / 1.0
    float weight;                                 // importance weight
};
#pragma pack(pop)

static_assert(sizeof(AbsSampleV10) == (192 + 238 + 640 + 256 + 320 + 16 + 8) * 4 + 16 + 16 + 8,
              "AbsSampleV10 struct size mismatch");
static_assert(sizeof(AbsSampleV10) == 6720, "AbsSampleV10 must be exactly 6720 bytes");

struct ReplayStep {
    dart::i64 t = 0;
    dart::Action a[2];
    bool has_a = false;
    bool fault[2] = {false, false};
};

static int map_name_to_id(const std::string& nm) {
    if (nm.find("icefloes") != std::string::npos) return 0;
    if (nm.find("ruins") != std::string::npos) return 1;
    if (nm.find("skybridge") != std::string::npos) return 2;
    if (nm.find("stonecircle") != std::string::npos) return 3;
    if (nm.find("twinlakes") != std::string::npos) return 4;
    if (nm.find("yinyang") != std::string::npos) return 5;
    return -1;
}

int main(int argc, char** argv) {
    // Usage: replay_to_absorption_v10 <replay_path> <out_bin> <target_seat:0|1> <target_score:0|0.5|1|auto> <aug_folds:1|4> [--verbose]
    if (argc < 6) {
        std::cerr << "Usage: replay_to_absorption_v10 <replay> <out_bin> <target_seat:0|1> <target_score:0|0.5|1|auto> <aug_folds:1|4> [--verbose]\n";
        return 1;
    }
    std::string rep_path = argv[1];
    std::string out_path = argv[2];
    int seat = std::atoi(argv[3]);
    std::string score_arg = argv[4];
    bool auto_score = (score_arg == "auto");
    float target_score = auto_score ? 0.5f : float(std::atof(argv[4]));
    int aug_folds = std::atoi(argv[5]);
    bool verbose = (argc >= 7 && std::string(argv[6]) == "--verbose");

    if (seat != 0 && seat != 1) return 2;
    if (aug_folds != 1 && aug_folds != 4) aug_folds = 1;
    const int opp = 1 - seat;

    std::ifstream ifs(rep_path);
    if (!ifs) return 3;

    std::string line;
    dart::Config cf;
    std::string map_name;
    auto base_map = std::make_shared<dart::Map>();
    int n_players = 2;
    int end_winner = -2;
    std::vector<ReplayStep> steps;

    // 统计双方整局规则事件（用于高光帧精确回溯与对手 8 维连续行为指纹）
    // Collect rule events for both seats (exact highlight backtracking + opponent 8-dim behavioral fingerprint)
    std::set<int> block_ticks[2];
    std::set<int> kickhit_ticks[2];
    std::set<int> cancel_ticks[2];
    std::set<int> cut_ticks[2];
    std::set<int> recall_ko_ticks[2];
    std::set<int> whiff_slash_ticks[2];
    int cnt_throw[2] = {0, 0};
    int cnt_slash[2] = {0, 0};
    int cnt_kick[2] = {0, 0};
    int cnt_dash[2] = {0, 0};
    int cnt_recall[2] = {0, 0};
    int cnt_block[2] = {0, 0};
    bool got_map = false, got_wave = false;

    while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        if (line.back() == '\r') line.pop_back();
        if (line.empty()) continue;

        if (line.rfind("CFG ", 0) == 0) {
            std::istringstream ss(line.substr(4));
            std::string kv;
            while (ss >> kv) {
                auto eq = kv.find('=');
                if (eq != std::string::npos) cf.set(kv.substr(0, eq), kv.substr(eq + 1));
            }
        } else if (line.rfind("MAPNAME ", 0) == 0) {
            map_name = line.substr(8);
        } else if (line.rfind("MAP ", 0) == 0) {
            int W = 0, H = 0, C = 500;
            std::sscanf(line.c_str() + 4, "%d %d %d", &W, &H, &C);
            base_map->nx = W;
            base_map->ny = H;
            base_map->c.assign(size_t(W) * H, 0);
            base_map->w.assign(size_t(W) * H, -1);
            for (int y = 0; y < H; ++y) {
                std::string row;
                if (!std::getline(ifs, row)) return 4;
                if (!row.empty() && row.back() == '\r') row.pop_back();
                for (int x = 0; x < W && x < int(row.size()); ++x)
                    base_map->c[size_t(y) * W + x] = (signed char)(row[x] - '0');
            }
            got_map = true;
        } else if (line == "WAVE") {
            int maxw = -1;
            for (int y = 0; y < base_map->ny; ++y) {
                std::string row;
                if (!std::getline(ifs, row)) return 5;
                if (!row.empty() && row.back() == '\r') row.pop_back();
                for (int x = 0; x < base_map->nx && x < int(row.size()); ++x) {
                    int wv = dart::wave_char_value(row[x]);
                    base_map->w[size_t(y) * base_map->nx + x] = (signed char)wv;
                    if (wv > maxw) maxw = wv;
                }
            }
            base_map->nwave = maxw + 1;
            got_wave = true;
        } else if (line.rfind("PLAYERS ", 0) == 0) {
            n_players = std::atoi(line.c_str() + 8);
        } else if (line.rfind("S 0 ", 0) == 0 || line.rfind("S 0|", 0) == 0) {
            size_t b1 = line.find('|');
            if (b1 != std::string::npos) {
                size_t b2 = line.find('|', b1 + 1);
                if (b2 != std::string::npos) {
                    std::istringstream s0(line.substr(b1 + 1, b2 - b1 - 1));
                    dart::i64 al0 = 0, x0 = 0, y0 = 0;
                    s0 >> al0 >> x0 >> y0;
                    base_map->spx[0][0] = x0;
                    base_map->spy[0][0] = y0;
                    size_t b3 = line.find('|', b2 + 1);
                    std::istringstream s1(line.substr(b2 + 1, b3 == std::string::npos ? std::string::npos : b3 - b2 - 1));
                    dart::i64 al1 = 0, x1 = 0, y1 = 0;
                    s1 >> al1 >> x1 >> y1;
                    base_map->spx[0][1] = x1;
                    base_map->spy[0][1] = y1;
                }
            }
        } else if (line.rfind("A ", 0) == 0) {
            dart::i64 t = std::atoll(line.c_str() + 2);
            size_t b1 = line.find('|');
            size_t b2 = (b1 != std::string::npos) ? line.find('|', b1 + 1) : std::string::npos;
            if (b1 == std::string::npos || b2 == std::string::npos) continue;
            if (t >= dart::i64(steps.size())) steps.resize(size_t(t + 1));
            auto& rs = steps[size_t(t)];
            rs.t = t;
            rs.has_a = true;
            std::istringstream s0(line.substr(b1 + 1, b2 - b1 - 1));
            s0 >> rs.a[0].mx >> rs.a[0].my >> rs.a[0].act >> rs.a[0].ax >> rs.a[0].ay >> rs.a[0].msg;
            std::istringstream s1(line.substr(b2 + 1));
            s1 >> rs.a[1].mx >> rs.a[1].my >> rs.a[1].act >> rs.a[1].ax >> rs.a[1].ay >> rs.a[1].msg;
        } else if (line.rfind("E ", 0) == 0) {
            std::istringstream es(line.substr(2));
            int et = -1, a = -1, b = 0, c = 0, d = 0;
            std::string kind;
            es >> et >> kind >> a >> b >> c >> d;
            if (a == 0 || a == 1) {
                if (kind == "THROW") ++cnt_throw[a];
                else if (kind == "SLASH") ++cnt_slash[a];
                else if (kind == "KICK") ++cnt_kick[a];
                else if (kind == "DASH") ++cnt_dash[a];
                else if (kind == "RECALL") ++cnt_recall[a];
                else if (kind == "BLOCK") { ++cnt_block[a]; block_ticks[a].insert(et); }
                else if (kind == "KICKHIT") { kickhit_ticks[a].insert(et); }
                else if (kind == "CANCEL") { cancel_ticks[a].insert(et); }
                else if (kind == "CUT") { cut_ticks[a].insert(et); }
                else if (kind == "SWING") {
                    // b=1 表示挥砍，c=nh 表示命中/格挡数；b==1 && c==0 即空挥无效挥砍
                    if (b == 1 && c == 0) whiff_slash_ticks[a].insert(et);
                } else if (kind == "HIT") {
                    // c == dart::D_CALL (6) 表示穿墙召回飞行击杀
                    if (c == int(dart::D_CALL)) recall_ko_ticks[a].insert(et);
                }
            }
        } else if (line.rfind("F ", 0) == 0) {
            dart::i64 t = 0;
            int fseat = -1;
            std::sscanf(line.c_str() + 2, "%lld %d", &t, &fseat);
            if (fseat >= 0 && fseat < 2 && t >= 0 && t < dart::i64(steps.size()))
                steps[size_t(t)].fault[fseat] = true;
        } else if (line.rfind("END ", 0) == 0) {
            int est = 0, ewin = -1;
            if (std::sscanf(line.c_str() + 4, "%d %d", &est, &ewin) == 2) end_winner = ewin;
        }
    }

    if (auto_score && end_winner >= -1) {
        target_score = (end_winner == seat) ? 1.0f : (end_winner == -1 ? 0.5f : 0.0f);
    }

    int mid = map_name_to_id(map_name);
    if (!got_map || !got_wave || n_players != 2 || mid < 0 ||
        base_map->nx != storm::MAP_W || base_map->ny != storm::MAP_H || steps.size() < 16) {
        std::cout << "0 0 0 0 0 0 0\n";
        return 0;
    }
    base_map->modes[0] = true;
    base_map->name = map_name;

    // 精确回溯 5 类制胜高光启动帧 + 无效空挥启动帧
    // Backtrack exact action-initiation ticks for all 5 highlight classes & whiffed slashes
    std::set<int> block_init, kickhit_init, cancel_init, cut_init, recall_ko_init, whiff_init;

    auto backtrack_act = [&](const std::set<int>& ev_ticks, int want_act, int max_back, std::set<int>& dst) {
        for (int et : ev_ticks) {
            for (int dt = 0; dt <= max_back; ++dt) {
                int t0 = et - dt;
                if (t0 >= 0 && t0 < int(steps.size()) && steps[t0].has_a && steps[t0].a[seat].act == want_act) {
                    dst.insert(t0);
                    break;
                }
            }
        }
    };

    backtrack_act(block_ticks[seat], dart::A_MELEE, int(cf.slash_pre) + 1, block_init);
    backtrack_act(kickhit_ticks[seat], dart::A_MELEE, int(cf.kick_pre) + 1, kickhit_init);
    backtrack_act(cut_ticks[seat], dart::A_MELEE, int(cf.slash_pre) + 1, cut_init);
    backtrack_act(recall_ko_ticks[seat], dart::A_RECALL, int(cf.recall_pre) + 36, recall_ko_init);
    backtrack_act(whiff_slash_ticks[seat], dart::A_MELEE, int(cf.slash_pre) + 1, whiff_init);

    // 假召回取消帧：排除同 tick 被敌方踢断的被动取消（dart.hpp L1926）
    // Feint-cancel frames: exclude involuntary interrupts caused by opponent KICKHIT on the same tick
    for (int ct : cancel_ticks[seat]) {
        if (kickhit_ticks[opp].count(ct) > 0) continue;
        if (ct >= 0 && ct < int(steps.size()) && steps[ct].has_a) {
            cancel_init.insert(ct);
        }
    }

    int opp_int_cancel = 0;
    for (int ct : cancel_ticks[opp]) {
        if (kickhit_ticks[seat].count(ct) == 0) ++opp_int_cancel;
    }

    dart::Config cf_exact = cf;
    cf_exact.spawn_jit = 0;
    dart::Game g(cf_exact, base_map, false, 0);

    std::shared_ptr<const dart::Map> tmaps[4];
    dart::GameInfo tgi[4];
    storm::StormTracker trackers[4];
    for (int sym = 0; sym < aug_folds; ++sym) {
        tmaps[sym] = (sym == 0) ? base_map : std::make_shared<const dart::Map>(storm::transform_map(*base_map, sym));
        tgi[sym] = storm::transform_info(g.info_for(seat, 10, 1000), tmaps[sym], sym);
        trackers[sym].reset(tgi[sym]);
    }

    const float base_w = (target_score >= 0.99f) ? 1.25f : (target_score >= 0.49f ? 1.0f : 0.80f);
    const float seat_whiff_rate = (cnt_slash[seat] > 0) ? (float(whiff_slash_ticks[seat].size()) / float(cnt_slash[seat])) : 0.0f;

    std::vector<AbsSampleV10> per_sym[4];
    for (int sym = 0; sym < aug_folds; ++sym) per_sym[sym].reserve(steps.size());

    const dart::i64 W = base_map->width(), H = base_map->height();
    const int total_steps = int(steps.size());

    int sim_ticks = 0;
    int live_ticks = 0;
    int close_ticks = 0;
    size_t n_block = 0, n_kickhit = 0, n_cancel = 0, n_cut = 0, n_recall_ko = 0, n_whiff = 0;

    for (int t = 0; t < total_steps && !g.over; ++t) {
        if (!steps[t].has_a) break;
        ++sim_ticks;
        if (g.p[0].alive && g.p[1].alive) {
            ++live_ticks;
            if (dart::ilen(g.p[0].x - g.p[1].x, g.p[0].y - g.p[1].y) < 1900) ++close_ticks;
        }

        dart::Obs raw_obs = g.observe(seat);
        if (raw_obs.p[seat].alive && !steps[t].fault[seat]) {
            uint16_t hflags = 0;
            if (block_init.count(t) > 0) hflags |= FLAG_BLOCK;
            if (kickhit_init.count(t) > 0) hflags |= FLAG_KICKHIT;
            if (cancel_init.count(t) > 0) hflags |= FLAG_CANCEL;
            if (cut_init.count(t) > 0) hflags |= FLAG_CUT;
            if (recall_ko_init.count(t) > 0) hflags |= FLAG_RECALL_KO;
            if (whiff_init.count(t) > 0 && (hflags & (FLAG_BLOCK | FLAG_CUT)) == 0) {
                hflags |= FLAG_WHIFF_SLASH;
            }

            for (int sym = 0; sym < aug_folds; ++sym) {
                dart::Obs to = storm::transform_obs(raw_obs, W, H, sym);
                dart::Action ta = storm::transform_action(steps[t].a[seat], sym);
                storm::EncodedStep enc;
                trackers[sym].encode(tgi[sym], to, enc);

                int act_id = int(std::clamp<dart::i64>(ta.act, 0, 4));
                if (!enc.act_mask[act_id]) act_id = 0;
                int mv_id = storm::quantize_move(ta.mx, ta.my);
                int aim_id = 0;
                if (act_id == dart::A_THROW) aim_id = storm::quantize_dir(ta.ax, ta.ay, storm::N_THROW);
                else if (act_id == dart::A_MELEE) aim_id = storm::quantize_dir(ta.ax, ta.ay, storm::N_MELEE);
                else if (act_id == dart::A_DASH) aim_id = storm::quantize_dir(ta.ax, ta.ay, storm::N_DASH);

                // 严传 enc.foe_est 以与 V9.6/V10 线上推理完全同构，杜绝 Train-Test 偏斜
                // Always pass enc.foe_est (never delayed last_foe) for bit-exact train/inference parity
                trackers[sym].advance_history(to, enc.foe_est, act_id);

                // 检测“不可格挡致命飞镖逃生帧”（空手或已晚1步必死帧时，高手靠走位/冲刺成功躲过并存活）
                // Detect unparryable lethal-dart escape frames (master dodges/dashes & survives when parry is invalid)
                uint16_t sym_hflags = hflags;
                if ((act_id == dart::A_DASH || (act_id == dart::A_NONE && mv_id > 0)) &&
                    (target_score >= 0.99f || (t + 4 < total_steps))) {
                    const auto& fd_e = enc.fdart_est;
                    if (dart::dart_flying(fd_e.st)) {
                        const auto& me_o = to.me();
                        dart::i64 d_me_fd = dart::ilen(fd_e.x - me_o.x, fd_e.y - me_o.y);
                        bool has_wall = dart::wall_between(tgi[sym].M(), me_o.x, me_o.y, fd_e.x, fd_e.y);
                        if (d_me_fd <= 2600 && (!has_wall || fd_e.st == dart::D_CALL)) {
                            auto ep_chk = (to.d[seat].st == dart::D_HAND)
                                ? storm::StormTracker::predict_exact_parry_frame(cf, tgi[sym].M(), me_o, enc.foe_est, fd_e, to.t)
                                : storm::StormTracker::ExactParryInfo{};
                            if (!ep_chk.valid) {
                                sym_hflags |= FLAG_ESCAPE_DART;
                            }
                        }
                    }
                }

                // 高光加权 + 必死镖逃生加权 + 临死误操作/空挥自动降权
                // Highlight & lethal-dart escape boosting + pre-death/whiff downweighting
                float hl_mult = 1.0f;
                if (sym_hflags & FLAG_BLOCK) hl_mult = std::max(hl_mult, 6.0f);
                if (sym_hflags & FLAG_KICKHIT) hl_mult = std::max(hl_mult, 5.0f);
                if (sym_hflags & FLAG_CANCEL) hl_mult = std::max(hl_mult, 4.0f);
                if (sym_hflags & FLAG_CUT) hl_mult = std::max(hl_mult, 5.0f);
                if (sym_hflags & FLAG_RECALL_KO) hl_mult = std::max(hl_mult, 5.0f);
                if (sym_hflags & FLAG_ESCAPE_DART) hl_mult = std::max(hl_mult, 4.5f);

                float w = base_w;
                if (hl_mult > 1.0f) {
                    w = base_w * hl_mult;
                } else if (sym_hflags & FLAG_WHIFF_SLASH) {
                    w = base_w * ((seat_whiff_rate > 0.55f) ? 0.15f : 0.25f);
                } else if (act_id == dart::A_RECALL) {
                    w = base_w * 1.40f;
                } else if (act_id >= 1 && act_id <= 3) {
                    w = base_w * 1.20f;
                }
                if (target_score < 0.01f && t >= total_steps - 6) {
                    w *= 0.20f;
                }

                if (sym == 0) {
                    if (sym_hflags & FLAG_BLOCK) ++n_block;
                    if (sym_hflags & FLAG_KICKHIT) ++n_kickhit;
                    if (sym_hflags & FLAG_CANCEL) ++n_cancel;
                    if (sym_hflags & FLAG_CUT) ++n_cut;
                    if (sym_hflags & FLAG_RECALL_KO) ++n_recall_ko;
                    if (sym_hflags & FLAG_WHIFF_SLASH) ++n_whiff;
                }

                AbsSampleV10 smp{};
                std::memcpy(smp.global_f, enc.global_f, sizeof(smp.global_f));
                std::memcpy(smp.mv_f, enc.mv_f, sizeof(smp.mv_f));
                std::memcpy(smp.th_f, enc.th_f, sizeof(smp.th_f));
                std::memcpy(smp.ml_f, enc.ml_f, sizeof(smp.ml_f));
                std::memcpy(smp.da_f, enc.da_f, sizeof(smp.da_f));
                std::memcpy(smp.opp_prof, enc.opp_prof, sizeof(smp.opp_prof));
                for (int k = 0; k < 4; ++k) smp.anchor_cell[k] = int16_t(enc.anchor_cell[k]);
                smp.map_id = int16_t(mid);
                smp.sym = int16_t(sym);
                smp.wave_idx = int16_t(enc.wave_idx);
                smp.highlight_flags = sym_hflags;
                std::memcpy(smp.act_mask, enc.act_mask, storm::N_ACT);
                std::memcpy(smp.move_allowed, enc.move_allowed, storm::N_ACT);
                smp.target_act = uint8_t(act_id);
                smp.target_mv = uint8_t(mv_id);
                smp.target_aim = uint8_t(aim_id);
                smp.ep_start = uint8_t(per_sym[sym].empty() ? 1 : 0);
                smp.target_score = target_score;
                smp.weight = w;
                per_sym[sym].push_back(smp);
            }
        }

        dart::Action acts[dart::MAXP]{};
        acts[0] = steps[t].a[0];
        acts[1] = steps[t].a[1];
        g.step(acts);
    }

    // 计算对手整局真实 8 维连续行为指纹并回填全序列
    // Compute opponent's true full-match 8-dim behavioral fingerprint and backfill every frame
    const int actual_ticks = std::max(1, sim_ticks);
    const float inv_100t = 100.0f / float(std::max(25, actual_ticks));
    float opp_fp[8];
    opp_fp[0] = storm::clampf(float(cnt_throw[opp]) * inv_100t, 0.0f, 10.0f);
    opp_fp[1] = storm::clampf(float(cnt_slash[opp]) * inv_100t, 0.0f, 10.0f);
    opp_fp[2] = storm::clampf(float(cnt_block[opp]) / float(std::max(1, cnt_slash[opp])), 0.0f, 2.0f);
    opp_fp[3] = storm::clampf(float(opp_int_cancel) / float(std::max(1, cnt_recall[opp])), 0.0f, 2.0f);
    opp_fp[4] = storm::clampf(float(cnt_dash[opp]) * inv_100t, 0.0f, 10.0f);
    opp_fp[5] = storm::clampf(float(cnt_kick[opp]) * inv_100t, 0.0f, 10.0f);
    opp_fp[6] = storm::clampf(float(close_ticks) / float(std::max(1, live_ticks)), 0.0f, 1.0f);
    opp_fp[7] = storm::clampf(float(actual_ticks) / float(std::max<dart::i64>(1, cf.steps)), 0.0f, 1.0f);

    size_t total_written = 0;
    std::ofstream ofs(out_path, std::ios::binary);
    for (int sym = 0; sym < aug_folds; ++sym) {
        if (per_sym[sym].size() < 16) continue;
        for (auto& smp : per_sym[sym]) {
            std::memcpy(smp.opp_fp_target, opp_fp, sizeof(opp_fp));
        }
        ofs.write(reinterpret_cast<const char*>(per_sym[sym].data()), per_sym[sym].size() * sizeof(AbsSampleV10));
        total_written += per_sym[sym].size();
    }

    std::cout << total_written << " " << n_block << " " << n_kickhit << " "
              << n_cancel << " " << n_cut << " " << n_recall_ko << " " << n_whiff << "\n";
    if (verbose) {
        std::cerr << "[replay_to_absorption_v10] map=" << map_name << "(" << mid << ") ticks=" << actual_ticks
                  << " score=" << target_score << " aug=" << aug_folds << " written=" << total_written
                  << " opp_fp=[" << opp_fp[0] << "," << opp_fp[1] << "," << opp_fp[2] << "," << opp_fp[3]
                  << "," << opp_fp[4] << "," << opp_fp[5] << "," << opp_fp[6] << "," << opp_fp[7] << "]\n";
    }
    return 0;
}
