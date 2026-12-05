"""Compact C++17 Exporter for StormNetV9FineDyn (Dual-Timescale Fast+Slow GRU + Per-Head FiLM + Runtime AVX2/SSE2 + Optional Anti-Self-Fall Fuse).
Drops unused USE_NASH dead branch and destructive rollout overrides to keep source <= 262,144 chars & < 1.0ms CPU."""
from __future__ import annotations

import heapq
import re
from pathlib import Path

from storm_model import (
    D_DASH, D_MELEE, D_MOVE, D_THROW, GLOBAL_DIM, MAP_CH, MAP_H, MAP_W,
    N_ACT, N_DASH, N_MELEE, N_MOVE, N_THROW, TRUNK_H, pack_bytes_19bit,
)
from storm_v8_dyn import DYN_H, DYN_IN
from storm_v9_finedyn import (
    FILM_RANK, OPP_PROF_DIM, STYLE_H, STYLE_IN,
    StormNetV9FineDyn, serialize_v9_finedyn_weights,
)


def huff_encode_bytes(raw: bytes) -> bytes:
    """Lossless canonical Huffman compression (max code len <= 16) for Q8 weight payload."""
    freq = [0] * 256
    for b in raw:
        freq[b] += 1
    # Limit max code length to 16 bits by gentle count smoothing if ever needed
    scale = 0
    while True:
        f = [((c >> scale) + 1) if c > 0 else 0 for c in freq] if scale > 0 else freq[:]
        heap = [(c, i, None, None) for i, c in enumerate(f) if c > 0]
        if len(heap) == 1:
            lengths = [0] * 256
            lengths[heap[0][1]] = 1
            break
        heapq.heapify(heap)
        nid = 256
        while len(heap) > 1:
            c1, i1, l1, r1 = heapq.heappop(heap)
            c2, i2, l2, r2 = heapq.heappop(heap)
            heapq.heappush(heap, (c1 + c2, nid, (i1, l1, r1), (i2, l2, r2)))
            nid += 1
        lengths = [0] * 256

        def walk(node, d):
            idx, l, r = node
            if l is None:
                lengths[idx] = d
            else:
                walk(l, d + 1); walk(r, d + 1)

        _, ri, rl, rr = heap[0]
        walk((ri, rl, rr), 0)
        if max(lengths) <= 16:
            break
        scale += 1

    # Canonical MSB-first codes sorted by (len, sym)
    codes = [0] * 256
    code = 0
    for bl in range(1, 17):
        for sym in range(256):
            if lengths[sym] == bl:
                codes[sym] = code
                code += 1
        code <<= 1

    out = bytearray(lengths)
    acc = 0
    nbits = 0
    for b in raw:
        bl = lengths[b]
        acc = (acc << bl) | codes[b]
        nbits += bl
        while nbits >= 8:
            nbits -= 8
            out.append((acc >> nbits) & 0xFF)
            acc &= (1 << nbits) - 1
    if nbits > 0:
        out.append((acc << (8 - nbits)) & 0xFF)
    return bytes(out)


def _compact_feat_hpp(feat_hpp_path: Path) -> str:
    lines = feat_hpp_path.read_text(encoding="utf-8").splitlines()
    out = []
    skip_priv = False
    depth = 0
    for ln in lines:
        s = ln.strip()
        if not s or s == "#pragma once" or s == '#include "dart.hpp"' or s.startswith("//"):
            continue
        if not skip_priv and s.startswith("inline void encode_privileged("):
            skip_priv = True
            depth = s.count("{") - s.count("}")
            continue
        if skip_priv:
            depth += s.count("{") - s.count("}")
            if depth <= 0:
                skip_priv = False
            continue
        if "//" in s and '"' not in s:
            s = s.split("//", 1)[0].strip()
            if not s:
                continue
        if '"' not in s:
            s = re.sub(r"\s+", " ", s)
            s = re.sub(r"\s*([,;(){}\[\]=+\-*/<>!&|?:])\s*", r"\1", s)
            # Keep space before unary/keywords where needed
            s = s.replace("return(", "return (").replace("else{", "else {")
        out.append(s)
    return "\n".join(out)


def export_v9_finedyn_cpp(
    model: StormNetV9FineDyn,
    feat_hpp_path: Path,
    out_cpp_path: Path,
    inv_temp: float = 0.0,
    tag: str = "ApexVortex",
    anti_self_fall: bool = True,
):
    model.eval()
    raw = serialize_v9_finedyn_weights(model)
    comp = huff_encode_bytes(raw)
    packed_str = pack_bytes_19bit(comp)
    feat_body = _compact_feat_hpp(feat_hpp_path)

    fuse_code = '''if (gi->cfg.mode == 0 && gi->n == 2 && (o.me().st == dart::S_FREE || o.me().st == dart::S_THROW || o.me().st == dart::S_THROWN)) {
// 极简防自走/自冲落坑熔断：因 acc==run_v 可 1 步急停，走位仅检 1 步必落坑(零误触发)，冲刺检完整落点
// Minimal self-fall fuse: walk checks 1-tick immediate K_FALL (zero false positives since acc==run_v), dash checks full landing
dart::Game g_now = build_present_game(*gi, o, enc);
int e = 1 - o.seat;
auto self_falls = [&](const dart::Action& a, int steps) -> bool {
dart::Game gf = g_now;
gf.d[o.seat].st = dart::D_GONE; gf.d[e].st = dart::D_GONE;
dart::Action af[dart::MAXP]{};
for (int stp = 0; stp < steps && !gf.over; ++stp) {
af[o.seat] = (stp == 0) ? a : dart::Action{a.mx, a.my, 0, 0, 0, 0};
af[e] = dart::Action{};
gf.step(af);
}
return (!gf.p[o.seat].alive && gf.p[o.seat].cause == dart::K_FALL && gf.p[o.seat].killer < 0);
};
int dh = int(gi->cfg.dash_pre + gi->cfg.dash_t + gi->cfg.dash_post + 1);
int h0 = (best_act == dart::A_DASH) ? dh : 1;
if (self_falls(chosen, h0)) {
bool fixed = false;
if (best_act == dart::A_NONE || best_act == dart::A_THROW) {
int idx[N_MOVE]; for (int i = 0; i < N_MOVE; ++i) idx[i] = i;
std::sort(idx, idx + N_MOVE, [&](int u, int v) { return lg.mv[best_act][u] > lg.mv[best_act][v]; });
for (int k = 0; k < N_MOVE; ++k) {
if (idx[k] == best_mv) continue;
dart::Action cand = decode_action(best_act, idx[k], best_aim);
if (!self_falls(cand, 1)) { chosen = cand; best_mv = idx[k]; fixed = true; break; }
}
}
if (!fixed) {
int idx[N_MOVE]; for (int i = 0; i < N_MOVE; ++i) idx[i] = i;
std::sort(idx, idx + N_MOVE, [&](int u, int v) { return lg.mv[0][u] > lg.mv[0][v]; });
for (int k = 0; k < N_MOVE; ++k) {
dart::Action cand = decode_action(dart::A_NONE, idx[k], 0);
if (!self_falls(cand, 1)) { chosen = cand; best_act = dart::A_NONE; best_mv = idx[k]; best_aim = 0; fixed = true; break; }
}
}
if (!fixed && enc.act_mask[dart::A_DASH]) {
int didx[N_DASH]; for (int i = 0; i < N_DASH; ++i) didx[i] = i;
std::sort(didx, didx + N_DASH, [&](int u, int v) { return lg.da[u] > lg.da[v]; });
for (int k = 0; k < N_DASH; ++k) {
dart::Action cand = decode_action(dart::A_DASH, 0, didx[k]);
if (!self_falls(cand, dh)) { chosen = cand; best_act = dart::A_DASH; best_mv = 0; best_aim = didx[k]; fixed = true; break; }
}
}
}
}''' if anti_self_fall else ""

    cpp_code = f'''// {tag}
#include "dart.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
{feat_body}
namespace storm_infer {{
using namespace storm;
static const char* PACKED_W = u8R"STORM_W({packed_str})STORM_W";
static constexpr size_t COMP_W_BYTES = {len(comp)}ULL;
static constexpr size_t RAW_W_BYTES = {len(raw)}ULL;
static constexpr float INV_TEMP = {inv_temp:.4f}f;

inline std::vector<uint8_t> unpack_huff_19bit(const char* s, size_t comp_bytes, size_t raw_bytes) {{
std::vector<uint8_t> c; c.reserve(comp_bytes + 4);
uint64_t acc = 0; int nbits = 0;
const unsigned char* p = reinterpret_cast<const unsigned char*>(s);
while (*p && c.size() < comp_bytes) {{
uint32_t cp = 0;
if ((*p & 0xF8) == 0xF0) {{
cp = ((uint32_t(p[0] & 0x07) << 18) | (uint32_t(p[1] & 0x3F) << 12) | (uint32_t(p[2] & 0x3F) << 6) | uint32_t(p[3] & 0x3F));
p += 4;
}} else {{ ++p; continue; }}
acc |= (uint64_t(cp - 0x10000u) << nbits); nbits += 20;
while (nbits >= 8 && c.size() < comp_bytes) {{ c.push_back(uint8_t(acc & 0xFFu)); acc >>= 8; nbits -= 8; }}
}}
int cnt[17]{{}}, fcode[17]{{}}, fsym[17]{{}}, off[17]{{}};
uint8_t syms[256]{{}};
for (int i = 0; i < 256; ++i) if (c[i] <= 16) cnt[c[i]]++;
int fc = 0, fs = 0;
for (int b = 1; b <= 16; ++b) {{ fcode[b] = fc; fsym[b] = fs; off[b] = fs; fc = (fc + cnt[b]) << 1; fs += cnt[b]; }}
for (int i = 0; i < 256; ++i) if (c[i] >= 1 && c[i] <= 16) syms[off[c[i]]++] = uint8_t(i);
std::vector<uint8_t> out; out.reserve(raw_bytes);
size_t bp = 256; int bit_left = 0; uint8_t cur = 0;
while (out.size() < raw_bytes) {{
int code = 0;
for (int b = 1; b <= 16; ++b) {{
if (bit_left == 0) {{ cur = (bp < c.size()) ? c[bp++] : 0; bit_left = 8; }}
code = (code << 1) | ((cur >> (--bit_left)) & 1);
int d = code - fcode[b];
if (d >= 0 && d < cnt[b]) {{ out.push_back(syms[fsym[b] + d]); break; }}
}}
}}
return out;
}}
struct Reader {{
const uint8_t* data; size_t pos = 0, len = 0;
void read_f32(float* dst, size_t n) {{ std::memcpy(dst, data + pos, n * 4); pos += n * 4; }}
void read_i8(int8_t* dst, size_t n) {{ std::memcpy(dst, data + pos, n); pos += n; }}
}};
struct Q8Mat {{
int out_d = 0, in_d = 0;
std::vector<float> scale, bias;
std::vector<int8_t> q;
void load(Reader& r, int o, int i) {{
out_d = o; in_d = i; scale.resize(o); bias.resize(o); q.resize(size_t(o) * i);
r.read_f32(scale.data(), o); r.read_f32(bias.data(), o); r.read_i8(q.data(), size_t(o) * i);
}}
}};
struct LN {{
int d = 0; std::vector<float> w, b;
void load(Reader& r, int dim) {{ d = dim; w.resize(dim); b.resize(dim); r.read_f32(w.data(), dim); r.read_f32(b.data(), dim); }}
inline void apply(float* x) const {{
float m = 0.f; for (int i = 0; i < d; ++i) m += x[i]; m /= float(d);
float v = 0.f; for (int i = 0; i < d; ++i) {{ float t = x[i] - m; v += t * t; }}
float inv = 1.f / std::sqrt(v / float(d) + 1e-5f);
for (int i = 0; i < d; ++i) x[i] = (x[i] - m) * inv * w[i] + b[i];
}}
}};
inline float silu(float x) {{ return x / (1.f + std::exp(-x)); }}
inline float sigm(float x) {{ return 1.f / (1.f + std::exp(-x)); }}
using MatVecFn = void (*)(const Q8Mat&, const float*, float*);
static void matvec_sse2(const Q8Mat& M, const float* x, float* y) {{
const int8_t* qp = M.q.data(); const int n = M.in_d;
for (int r = 0; r < M.out_d; ++r, qp += n) {{
int i = 0; float acc = 0.f;
#if defined(__SSE2__)
__m128 s = _mm_setzero_ps();
for (; i + 4 <= n; i += 4) {{
__m128 wf = _mm_set_ps(float(qp[i+3]), float(qp[i+2]), float(qp[i+1]), float(qp[i]));
s = _mm_add_ps(s, _mm_mul_ps(wf, _mm_loadu_ps(x + i)));
}}
float t4[4]; _mm_storeu_ps(t4, s); acc = t4[0] + t4[1] + t4[2] + t4[3];
#endif
for (; i < n; ++i) acc += float(qp[i]) * x[i];
y[r] = acc * M.scale[r] + M.bias[r];
}}
}}
#if defined(__x86_64__) && defined(__GNUC__)
// 运行时 AVX2/FMA 分发：评测机不带 -mavx2 编译时仍自动启用 AVX2 加速
// Runtime AVX2/FMA dispatch so online builds without -mavx2 still use AVX2
__attribute__((target("avx2,fma")))
static void matvec_avx2(const Q8Mat& M, const float* x, float* y) {{
const int8_t* qp = M.q.data(); const int n = M.in_d;
for (int r = 0; r < M.out_d; ++r, qp += n) {{
int i = 0;
__m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
for (; i + 16 <= n; i += 16) {{
__m128i b0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qp + i));
__m128i b1 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qp + i + 8));
__m256 wf0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b0));
__m256 wf1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b1));
s0 = _mm256_fmadd_ps(wf0, _mm256_loadu_ps(x + i), s0);
s1 = _mm256_fmadd_ps(wf1, _mm256_loadu_ps(x + i + 8), s1);
}}
s0 = _mm256_add_ps(s0, s1);
for (; i + 8 <= n; i += 8) {{
__m128i b8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qp + i));
__m256 wf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b8));
s0 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x + i), s0);
}}
__m128 lo = _mm256_castps256_ps128(s0), hi = _mm256_extractf128_ps(s0, 1);
__m128 r4 = _mm_add_ps(lo, hi); r4 = _mm_hadd_ps(r4, r4); r4 = _mm_hadd_ps(r4, r4);
float acc = _mm_cvtss_f32(r4);
for (; i < n; ++i) acc += float(qp[i]) * x[i];
y[r] = acc * M.scale[r] + M.bias[r];
}}
}}
#endif
struct Net {{
MatVecFn mv_fn = matvec_sse2;
inline void matvec(const Q8Mat& M, const float* x, float* y) const {{ mv_fn(M, x, y); }}
Q8Mat c1, c2, c3, cand_fc1[4], cand_fc2[4], cand_sc[4], in_fc, res_fc1[2], res_fc2[2];
LN in_ln, res_ln1[2], res_ln2[2], style_ln;
Q8Mat h_act, h_mv_base, h_aim_base, h_mod;
Q8Mat dyn_in, gru_ih, gru_hh, dyn_out;
Q8Mat st_in, st_ih, st_hh, st_act, st_fmid, st_z, st_fg, st_fb, st_temp;
float st_fg_g[4], st_fb_g[4];
void init() {{
#if defined(__x86_64__) && defined(__GNUC__)
__builtin_cpu_init();
if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) mv_fn = matvec_avx2;
#endif
auto raw = unpack_huff_19bit(PACKED_W, COMP_W_BYTES, RAW_W_BYTES);
Reader rd{{raw.data(), 0, raw.size()}};
c1.load(rd, 24, MAP_CH * 9); c2.load(rd, 24, 24 * 9); c3.load(rd, 24, 24 * 9);
int din[4] = {{D_MOVE, D_THROW, D_MELEE, D_DASH}}, dout[4] = {{N_ACT, 1, 1, 1}};
for (int k = 0; k < 4; ++k) {{ cand_fc1[k].load(rd, 32, din[k]); cand_fc2[k].load(rd, 32, 32); cand_sc[k].load(rd, dout[k], 32); }}
in_fc.load(rd, {TRUNK_H}, GLOBAL_DIM + 120 + 128); in_ln.load(rd, {TRUNK_H});
for (int b = 0; b < 2; ++b) {{ res_fc1[b].load(rd, {TRUNK_H}, {TRUNK_H}); res_ln1[b].load(rd, {TRUNK_H}); res_fc2[b].load(rd, {TRUNK_H}, {TRUNK_H}); res_ln2[b].load(rd, {TRUNK_H}); }}
h_act.load(rd, N_ACT, {TRUNK_H}); h_mv_base.load(rd, N_ACT * N_MOVE, {TRUNK_H});
h_aim_base.load(rd, N_THROW + N_MELEE + N_DASH, {TRUNK_H}); h_mod.load(rd, 128, {TRUNK_H});
dyn_in.load(rd, {DYN_IN}, {TRUNK_H}); gru_ih.load(rd, 3 * {DYN_H}, {DYN_IN}); gru_hh.load(rd, 3 * {DYN_H}, {DYN_H}); dyn_out.load(rd, {TRUNK_H}, {DYN_H});
st_in.load(rd, {STYLE_H}, {STYLE_IN}); st_ih.load(rd, 3 * {STYLE_H}, {STYLE_H}); st_hh.load(rd, 3 * {STYLE_H}, {STYLE_H});
style_ln.load(rd, {STYLE_H});
st_act.load(rd, N_ACT, {STYLE_H}); st_fmid.load(rd, {FILM_RANK}, {STYLE_H});
st_z.load(rd, {TRUNK_H}, {FILM_RANK}); st_fg.load(rd, 128, {FILM_RANK}); st_fb.load(rd, 128, {FILM_RANK});
st_temp.load(rd, 2, {STYLE_H});
rd.read_f32(st_fg_g, 4); rd.read_f32(st_fb_g, 4);
}}
void conv3x3(const Q8Mat& W, const float* in_c, int C_in, float* out_c) const {{
float patch[24 * 9];
for (int y = 0; y < MAP_H; ++y) for (int x = 0; x < MAP_W; ++x) {{
int p = 0;
for (int c = 0; c < C_in; ++c) for (int dy = -1; dy <= 1; ++dy) for (int dx = -1; dx <= 1; ++dx) {{
int yy = y + dy, xx = x + dx;
patch[p++] = (yy >= 0 && yy < MAP_H && xx >= 0 && xx < MAP_W) ? in_c[(c * MAP_H + yy) * MAP_W + xx] : 0.f;
}}
float tmp[24]; matvec(W, patch, tmp);
for (int o = 0; o < 24; ++o) out_c[(o * MAP_H + y) * MAP_W + x] = tmp[o];
}}
}}
void run_map_cnn(const float* grid, std::vector<float>& flat, std::array<float, 24>& mean) const {{
std::vector<float> f1(24 * MAP_CELLS), f2(24 * MAP_CELLS), f3(24 * MAP_CELLS);
conv3x3(c1, grid, MAP_CH, f1.data()); for (float& v : f1) v = silu(v);
conv3x3(c2, f1.data(), 24, f2.data()); for (size_t i = 0; i < f2.size(); ++i) f2[i] = silu(f1[i] + f2[i]);
conv3x3(c3, f2.data(), 24, f3.data()); for (size_t i = 0; i < f3.size(); ++i) f3[i] = silu(f2[i] + f3[i]);
flat.resize(MAP_CELLS * 24); mean.fill(0.f);
for (int idx = 0; idx < MAP_CELLS; ++idx) for (int c = 0; c < 24; ++c) {{
float v = f3[c * MAP_CELLS + idx]; flat[idx * 24 + c] = v; mean[c] += v;
}}
for (int c = 0; c < 24; ++c) mean[c] /= float(MAP_CELLS);
}}
struct Logits {{ float act[N_ACT]; float mv[N_ACT][N_MOVE]; float th[N_THROW]; float ml[N_MELEE]; float da[N_DASH]; }};
void forward(const EncodedStep& enc, const std::vector<float>& mf, const std::array<float, 24>& mm,
             float* gru_h, float* style_h, Logits& out) const {{
float mv_emb[N_MOVE][32], th_emb[N_THROW][32], ml_emb[N_MELEE][32], da_emb[N_DASH][32], pools[4][32];
auto eg = [&](int k, const float* feat, int nc, int di, float (*emb)[32]) {{
for (int j = 0; j < 32; ++j) pools[k][j] = -1e9f;
float tmp[32];
for (int i = 0; i < nc; ++i) {{
matvec(cand_fc1[k], feat + i * di, tmp); for (int j = 0; j < 32; ++j) tmp[j] = silu(tmp[j]);
matvec(cand_fc2[k], tmp, emb[i]);
for (int j = 0; j < 32; ++j) {{ emb[i][j] = silu(emb[i][j]); if (emb[i][j] > pools[k][j]) pools[k][j] = emb[i][j]; }}
}}
}};
eg(0, enc.mv_f, N_MOVE, D_MOVE, mv_emb); eg(1, enc.th_f, N_THROW, D_THROW, th_emb);
eg(2, enc.ml_f, N_MELEE, D_MELEE, ml_emb); eg(3, enc.da_f, N_DASH, D_DASH, da_emb);
float x[GLOBAL_DIM + 120 + 128]; int p = 0;
std::memcpy(x + p, enc.global_f, sizeof(float) * GLOBAL_DIM); p += GLOBAL_DIM;
for (int k = 0; k < 4; ++k) {{
int ac = enc.anchor_cell[k];
if (ac >= 0 && ac < MAP_CELLS) std::memcpy(x + p, mf.data() + ac * 24, sizeof(float) * 24);
else std::memset(x + p, 0, sizeof(float) * 24);
p += 24;
}}
std::memcpy(x + p, mm.data(), sizeof(float) * 24); p += 24;
for (int k = 0; k < 4; ++k) {{ std::memcpy(x + p, pools[k], sizeof(float) * 32); p += 32; }}
float z[{TRUNK_H}], h[{TRUNK_H}];
matvec(in_fc, x, z); in_ln.apply(z); for (int i = 0; i < {TRUNK_H}; ++i) z[i] = silu(z[i]);
for (int b = 0; b < 2; ++b) {{
matvec(res_fc1[b], z, h); res_ln1[b].apply(h); for (int i = 0; i < {TRUNK_H}; ++i) h[i] = silu(h[i]);
float h2[{TRUNK_H}]; matvec(res_fc2[b], h, h2); res_ln2[b].apply(h2);
for (int i = 0; i < {TRUNK_H}; ++i) z[i] = silu(z[i] + h2[i]);
}}
float u[{DYN_IN}]; matvec(dyn_in, z, u); for (int i = 0; i < {DYN_IN}; ++i) u[i] = silu(u[i]);
float gi[3 * {DYN_H}], gh[3 * {DYN_H}], hn[{DYN_H}];
matvec(gru_ih, u, gi); matvec(gru_hh, gru_h, gh);
for (int i = 0; i < {DYN_H}; ++i) {{
float r = sigm(gi[i] + gh[i]), zg = sigm(gi[{DYN_H} + i] + gh[{DYN_H} + i]);
float ng = std::tanh(gi[2 * {DYN_H} + i] + r * gh[2 * {DYN_H} + i]);
hn[i] = (1.f - zg) * ng + zg * gru_h[i];
}}
std::memcpy(gru_h, hn, sizeof(hn));
float dz[{TRUNK_H}]; matvec(dyn_out, hn, dz);
for (int i = 0; i < {TRUNK_H}; ++i) z[i] += dz[i];

float sx[{STYLE_IN}];
std::memcpy(sx, hn, sizeof(float) * {DYN_H});
std::memcpy(sx + {DYN_H}, enc.opp_prof, sizeof(float) * {OPP_PROF_DIM});
float su[{STYLE_H}]; matvec(st_in, sx, su); for (int i = 0; i < {STYLE_H}; ++i) su[i] = silu(su[i]);
float sgi[3 * {STYLE_H}], sgh[3 * {STYLE_H}], sn[{STYLE_H}];
matvec(st_ih, su, sgi); matvec(st_hh, style_h, sgh);
for (int i = 0; i < {STYLE_H}; ++i) {{
float r = sigm(sgi[i] + sgh[i]), zg = sigm(sgi[{STYLE_H} + i] + sgh[{STYLE_H} + i]);
float ng = std::tanh(sgi[2 * {STYLE_H} + i] + r * sgh[2 * {STYLE_H} + i]);
sn[i] = (1.f - zg) * ng + zg * style_h[i];
}}
std::memcpy(style_h, sn, sizeof(sn));
style_ln.apply(sn);

float mods[128], fm[{FILM_RANK}], fg[128], fb[128], dact[N_ACT], dt[2];
matvec(st_fmid, sn, fm); for (int i = 0; i < {FILM_RANK}; ++i) fm[i] = silu(fm[i]);
matvec(st_z, fm, dz); for (int i = 0; i < {TRUNK_H}; ++i) z[i] += dz[i];
matvec(h_mod, z, mods);
matvec(st_fg, fm, fg); matvec(st_fb, fm, fb);
for (int g = 0; g < 4; ++g) {{
float gg = std::tanh(st_fg_g[g]), gb = std::tanh(st_fb_g[g]);
for (int j = 0; j < 32; ++j) {{
int idx = g * 32 + j;
mods[idx] = mods[idx] * (1.f + gg * std::tanh(fg[idx])) + gb * fb[idx];
}}
}}
matvec(st_temp, sn, dt);
float tau_act = std::exp(std::clamp(dt[0], -0.55f, 0.55f));
float tau_dir = std::exp(std::clamp(dt[1], -0.55f, 0.55f));
matvec(h_act, z, out.act); matvec(st_act, sn, dact);
for (int a = 0; a < N_ACT; ++a) {{
out.act[a] = enc.act_mask[a] ? ((out.act[a] + dact[a]) * tau_act) : -1e9f;
}}
float mv_b[N_ACT * N_MOVE]; matvec(h_mv_base, z, mv_b);
for (int a = 0; a < N_ACT; ++a) for (int i = 0; i < N_MOVE; ++i) out.mv[a][i] = mv_b[a * N_MOVE + i];
float y32[32], sc5[5], sc1[1];
for (int i = 0; i < N_MOVE; ++i) {{
for (int j = 0; j < 32; ++j) y32[j] = std::max(0.f, mv_emb[i][j] + mods[j]);
matvec(cand_sc[0], y32, sc5); for (int a = 0; a < N_ACT; ++a) out.mv[a][i] = (out.mv[a][i] + sc5[a]) * tau_dir;
}}
float aim_b[N_THROW + N_MELEE + N_DASH]; matvec(h_aim_base, z, aim_b);
for (int i = 0; i < N_THROW; ++i) {{ for (int j = 0; j < 32; ++j) y32[j] = std::max(0.f, th_emb[i][j] + mods[32 + j]); matvec(cand_sc[1], y32, sc1); out.th[i] = (aim_b[i] + sc1[0]) * tau_dir; }}
for (int i = 0; i < N_MELEE; ++i) {{ for (int j = 0; j < 32; ++j) y32[j] = std::max(0.f, ml_emb[i][j] + mods[64 + j]); matvec(cand_sc[2], y32, sc1); out.ml[i] = (aim_b[N_THROW + i] + sc1[0]) * tau_dir; }}
for (int i = 0; i < N_DASH; ++i) {{ for (int j = 0; j < 32; ++j) y32[j] = std::max(0.f, da_emb[i][j] + mods[96 + j]); matvec(cand_sc[3], y32, sc1); out.da[i] = (aim_b[N_THROW + N_MELEE + i] + sc1[0]) * tau_dir; }}
}}
}};

struct StormV9Bot {{
Net net;
StormTracker tracker;
const dart::GameInfo* gi = nullptr;
std::vector<std::vector<float>> wave_flat;
std::vector<std::array<float, 24>> wave_mean;
float gru_h[{DYN_H}]{{}}, style_h[{STYLE_H}]{{}};
bool initialized = false;
void ensure_init(const dart::GameInfo& info_ref) {{
if (initialized && gi == &info_ref) return;
gi = &info_ref; net.init(); tracker.reset(*gi);
std::memset(gru_h, 0, sizeof(gru_h)); std::memset(style_h, 0, sizeof(style_h));
int nw = gi->M().nwave + 1; wave_flat.resize(nw); wave_mean.resize(nw);
std::vector<float> grid(MAP_CH * MAP_CELLS);
for (int w = 0; w < nw; ++w) {{ build_map_grid(gi->cfg, gi->M(), w, grid.data()); net.run_map_cnn(grid.data(), wave_flat[w], wave_mean[w]); }}
initialized = true;
}}
static int argmax(const float* arr, int n) {{ int b = 0; for (int i = 1; i < n; ++i) if (arr[i] > arr[b]) b = i; return b; }}
dart::Action decide(const dart::Obs& o) {{
ensure_init(dart::info());
if (!o.me().alive) return dart::Action{{}};
EncodedStep enc; tracker.encode(*gi, o, enc);
int w = std::clamp(enc.wave_idx, 0, int(wave_flat.size()) - 1);
Net::Logits lg; net.forward(enc, wave_flat[w], wave_mean[w], gru_h, style_h, lg);
auto sample_temp = [&](const float* arr, int n, float inv_t, uint64_t salt) {{
if (inv_t <= 0.f) return argmax(arr, n);
float mx = -1e30f; for (int i = 0; i < n; ++i) if (arr[i] > mx) mx = arr[i];
double wt[64], tot = 0.0;
for (int i = 0; i < n; ++i) {{ wt[i] = (arr[i] < -1e8f) ? 0.0 : std::exp(double(inv_t) * double(arr[i] - mx)); tot += wt[i]; }}
uint64_t z = uint64_t(o.t) * 6364136223846793005ULL + uint64_t(o.seat) * 1442695040888963407ULL + salt + uint64_t(gi->spx[0] * 131 + gi->spy[0] * 17);
z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL; z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL; z ^= (z >> 31);
double u = double(z >> 11) * 0x1.0p-53 * tot; int pick = 0;
for (int i = 0; i < n; ++i) {{ if (wt[i] > 0.0) pick = i; if (u < wt[i]) return i; u -= wt[i]; }}
return pick;
}};
int best_act = sample_temp(lg.act, N_ACT, INV_TEMP, 17ULL);
int best_mv = enc.move_allowed[best_act] ? sample_temp(lg.mv[best_act], N_MOVE, INV_TEMP, 99ULL) : 0;
int best_aim = (best_act == 1) ? sample_temp(lg.th, N_THROW, INV_TEMP, 211ULL)
             : (best_act == 2 ? sample_temp(lg.ml, N_MELEE, INV_TEMP, 313ULL)
             : (best_act == 3 ? sample_temp(lg.da, N_DASH, INV_TEMP, 419ULL) : 0));
dart::Action chosen = decode_action(best_act, best_mv, best_aim);
{fuse_code}
tracker.advance_history(o, enc.foe_est, int(chosen.act));
return chosen;
}}
}};
}}
#ifndef DART_NO_MAIN
DART_MAIN(storm_infer::StormV9Bot)
#endif
'''
    out_cpp_path.write_text(cpp_code, encoding="utf-8", newline="\n")
    nc, nb = len(cpp_code), len(cpp_code.encode("utf-8"))
    print(f"[export_v9_finedyn] {out_cpp_path.name}: {nc:,} chars (<=262,144), {nb:,} B (<=1,048,576)", flush=True)
    assert nc <= 262144 and nb <= 1048576, f"Budget exceeded: {nc} chars / {nb} B"
    return nc, nb
