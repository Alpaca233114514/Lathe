"""StormNet-700: Original MapCNN + Candidate-Conditioned Geometric ResMLP Actor + Asymmetric Critic,
plus exact 8-bit per-channel quantized 19-bit Unicode C++17 single-file exporter with AVX2/SSE2 acceleration."""
import math
import struct
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MAP_W = 36
MAP_H = 24
MAP_CH = 7
MAP_CNN_C = 24

GLOBAL_DIM = 192
PRIV_DIM = 40

N_ACT = 5
N_MOVE = 17
N_THROW = 64
N_MELEE = 32
N_DASH = 32

D_MOVE = 14
D_THROW = 10
D_MELEE = 8
D_DASH = 10

CAND_H = 32
TRUNK_H = 240


def ortho_init(m, gain=math.sqrt(2.0)):
    if isinstance(m, (nn.Linear, nn.Conv2d)):
        nn.init.orthogonal_(m.weight, gain=gain)
        if m.bias is not None:
            nn.init.zeros_(m.bias)


class MapCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(MAP_CH, MAP_CNN_C, 3, padding=1)
        self.c2 = nn.Conv2d(MAP_CNN_C, MAP_CNN_C, 3, padding=1)
        self.c3 = nn.Conv2d(MAP_CNN_C, MAP_CNN_C, 3, padding=1)
        ortho_init(self.c1)
        ortho_init(self.c2, gain=0.7)
        ortho_init(self.c3, gain=0.7)

    def forward(self, grid):
        # grid: [B, 7, 24, 36] -> [B, 24, 24, 36]
        h1 = F.silu(self.c1(grid))
        h2 = F.silu(h1 + self.c2(h1))
        h3 = F.silu(h2 + self.c3(h2))
        return h3


class CandEncoder(nn.Module):
    def __init__(self, d_in, n_out):
        super().__init__()
        self.fc1 = nn.Linear(d_in, CAND_H)
        self.fc2 = nn.Linear(CAND_H, CAND_H)
        self.score = nn.Linear(CAND_H, n_out)
        ortho_init(self.fc1)
        ortho_init(self.fc2)
        ortho_init(self.score, gain=0.05)

    def encode(self, x):
        # x: [B, N, d_in] -> e: [B, N, 32], pool: [B, 32]
        h = F.silu(self.fc1(x))
        e = F.silu(self.fc2(h))
        pool = e.max(dim=1).values
        return e, pool

    def score_with_mod(self, e, u):
        # e: [B, N, 32], u: [B, 32] -> [B, N, n_out]
        y = F.relu(e + u.unsqueeze(1))
        return self.score(y)


class ResBlock(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.fc1 = nn.Linear(h, h)
        self.ln1 = nn.LayerNorm(h)
        self.fc2 = nn.Linear(h, h)
        self.ln2 = nn.LayerNorm(h)
        ortho_init(self.fc1)
        ortho_init(self.fc2, gain=0.7)

    def forward(self, x):
        h = F.silu(self.ln1(self.fc1(x)))
        h = self.ln2(self.fc2(h))
        return F.silu(x + h)


class StormNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.map_cnn = MapCNN()
        self.cand_mv = CandEncoder(D_MOVE, N_ACT)
        self.cand_th = CandEncoder(D_THROW, 1)
        self.cand_ml = CandEncoder(D_MELEE, 1)
        self.cand_da = CandEncoder(D_DASH, 1)

        in_dim = GLOBAL_DIM + 5 * MAP_CNN_C + 4 * CAND_H  # 192 + 120 + 128 = 440
        self.in_fc = nn.Linear(in_dim, TRUNK_H)
        self.in_ln = nn.LayerNorm(TRUNK_H)
        self.res1 = ResBlock(TRUNK_H)
        self.res2 = ResBlock(TRUNK_H)

        self.head_act = nn.Linear(TRUNK_H, N_ACT)
        self.head_mv_base = nn.Linear(TRUNK_H, N_ACT * N_MOVE)
        self.head_aim_base = nn.Linear(TRUNK_H, N_THROW + N_MELEE + N_DASH)
        self.head_mod = nn.Linear(TRUNK_H, 4 * CAND_H)

        ortho_init(self.in_fc)
        ortho_init(self.head_act, gain=0.05)
        ortho_init(self.head_mv_base, gain=0.05)
        ortho_init(self.head_aim_base, gain=0.05)
        ortho_init(self.head_mod, gain=0.5)

        # Asymmetric Critic (training only, NOT exported to C++)
        self.c_fc1 = nn.Linear(TRUNK_H + PRIV_DIM, 384)
        self.c_ln1 = nn.LayerNorm(384)
        self.c_fc2 = nn.Linear(384, 256)
        self.c_ln2 = nn.LayerNorm(256)
        self.c_val = nn.Linear(256, 1)
        ortho_init(self.c_fc1)
        ortho_init(self.c_fc2)
        ortho_init(self.c_val, gain=1.0)

    def compute_map_bank(self, all_grids):
        """all_grids: [N_TOTAL_MAPS, 7, 24, 36] -> (flat_cells [N, 864, 24], mean_pool [N, 24])."""
        feat = self.map_cnn(all_grids)  # [N, 24, 24, 36]
        mean_pool = feat.mean(dim=(2, 3))  # [N, 24]
        flat = feat.flatten(2).transpose(1, 2).contiguous()  # [N, 864, 24]
        return flat, mean_pool

    def extract_map_ctx(self, map_flat, map_mean, grid_ids, anchor_cells):
        """Gather 4 anchor embeddings + global mean pool -> [B, 120]."""
        B = grid_ids.shape[0]
        g_mean = map_mean[grid_ids]  # [B, 24]
        outs = []
        for k in range(4):
            ac = anchor_cells[:, k]  # [B]
            valid = (ac >= 0).unsqueeze(-1).to(map_flat.dtype)
            idx = ac.clamp(0, MAP_H * MAP_W - 1)
            emb = map_flat[grid_ids, idx] * valid
            outs.append(emb)
        outs.append(g_mean)
        return torch.cat(outs, dim=-1)  # [B, 120]

    def forward_actor(self, global_f, map_ctx, mv_f, th_f, ml_f, da_f, act_mask=None):
        e_mv, p_mv = self.cand_mv.encode(mv_f)
        e_th, p_th = self.cand_th.encode(th_f)
        e_ml, p_ml = self.cand_ml.encode(ml_f)
        e_da, p_da = self.cand_da.encode(da_f)

        x = torch.cat([global_f, map_ctx, p_mv, p_th, p_ml, p_da], dim=-1)
        z = F.silu(self.in_ln(self.in_fc(x)))
        z = self.res1(z)
        z = self.res2(z)

        mods = self.head_mod(z)
        u_mv = mods[:, 0:32]
        u_th = mods[:, 32:64]
        u_ml = mods[:, 64:96]
        u_da = mods[:, 96:128]

        l_act = self.head_act(z).float()
        if act_mask is not None:
            l_act = l_act.masked_fill(act_mask <= 0, -1e9)

        # Conditional move logits: [B, 5, 17]
        mv_base = self.head_mv_base(z).float().view(-1, N_ACT, N_MOVE)
        mv_cand = self.cand_mv.score_with_mod(e_mv, u_mv).float().transpose(1, 2)  # [B, 5, 17]
        l_mv = mv_base + mv_cand

        aim_base = self.head_aim_base(z).float()
        l_th = aim_base[:, 0:64] + self.cand_th.score_with_mod(e_th, u_th).float().squeeze(-1)
        l_ml = aim_base[:, 64:96] + self.cand_ml.score_with_mod(e_ml, u_ml).float().squeeze(-1)
        l_da = aim_base[:, 96:128] + self.cand_da.score_with_mod(e_da, u_da).float().squeeze(-1)
        return l_act, l_mv, l_th, l_ml, l_da, z

    def forward_critic(self, z, priv):
        # 强制输出 FP32 价值估计，避免 bf16/fp16 autocast 截断引发 GAE 与价值损失抖动
        # Cast critic value to fp32 so bf16/fp16 autocast never truncates GAE or value loss
        h = F.silu(self.c_ln1(self.c_fc1(torch.cat([z.detach(), priv], dim=-1))))
        h = F.silu(self.c_ln2(self.c_fc2(h)))
        return self.c_val(h).squeeze(-1).float()

    def sample_and_value(self, global_f, map_ctx, mv_f, th_f, ml_f, da_f, act_mask, move_allowed, priv=None, deterministic=False):
        l_act, l_mv, l_th, l_ml, l_da, z = self.forward_actor(global_f, map_ctx, mv_f, th_f, ml_f, da_f, act_mask)
        if deterministic:
            a_act = l_act.argmax(dim=-1)
            l_mv_sel = l_mv[torch.arange(l_act.shape[0], device=l_act.device), a_act]
            a_mv = l_mv_sel.argmax(dim=-1)
            a_th = l_th.argmax(dim=-1)
            a_ml = l_ml.argmax(dim=-1)
            a_da = l_da.argmax(dim=-1)
            logp = torch.zeros_like(a_act, dtype=torch.float32)
        else:
            d_act = torch.distributions.Categorical(logits=l_act)
            a_act = d_act.sample()
            idx_b = torch.arange(l_act.shape[0], device=l_act.device)
            l_mv_sel = l_mv[idx_b, a_act]
            d_mv = torch.distributions.Categorical(logits=l_mv_sel)
            d_th = torch.distributions.Categorical(logits=l_th)
            d_ml = torch.distributions.Categorical(logits=l_ml)
            d_da = torch.distributions.Categorical(logits=l_da)
            a_mv = d_mv.sample()
            a_th = d_th.sample()
            a_ml = d_ml.sample()
            a_da = d_da.sample()
            mv_ok = move_allowed[idx_b, a_act].float()
            logp = (
                d_act.log_prob(a_act)
                + mv_ok * d_mv.log_prob(a_mv)
                + (a_act == 1).float() * d_th.log_prob(a_th)
                + (a_act == 2).float() * d_ml.log_prob(a_ml)
                + (a_act == 3).float() * d_da.log_prob(a_da)
            )
        a_aim = torch.where(a_act == 1, a_th, torch.where(a_act == 2, a_ml, torch.where(a_act == 3, a_da, torch.zeros_like(a_act))))
        val = self.forward_critic(z, priv) if priv is not None else torch.zeros_like(logp)
        return a_act, a_mv, a_aim, logp, val

    def evaluate_actions(self, global_f, map_ctx, mv_f, th_f, ml_f, da_f, act_mask, move_allowed, priv, a_act, a_mv, a_aim):
        l_act, l_mv, l_th, l_ml, l_da, z = self.forward_actor(global_f, map_ctx, mv_f, th_f, ml_f, da_f, act_mask)
        idx_b = torch.arange(l_act.shape[0], device=l_act.device)
        d_act = torch.distributions.Categorical(logits=l_act)
        l_mv_sel = l_mv[idx_b, a_act]
        d_mv = torch.distributions.Categorical(logits=l_mv_sel)
        d_th = torch.distributions.Categorical(logits=l_th)
        d_ml = torch.distributions.Categorical(logits=l_ml)
        d_da = torch.distributions.Categorical(logits=l_da)

        mv_ok = move_allowed[idx_b, a_act].float()
        is_th = (a_act == 1).float()
        is_ml = (a_act == 2).float()
        is_da = (a_act == 3).float()

        logp = (
            d_act.log_prob(a_act)
            + mv_ok * d_mv.log_prob(a_mv)
            + is_th * d_th.log_prob(a_aim.clamp(0, N_THROW - 1))
            + is_ml * d_ml.log_prob(a_aim.clamp(0, N_MELEE - 1))
            + is_da * d_da.log_prob(a_aim.clamp(0, N_DASH - 1))
        )
        ent = (
            d_act.entropy()
            + mv_ok * d_mv.entropy()
            + is_th * d_th.entropy()
            + is_ml * d_ml.entropy()
            + is_da * d_da.entropy()
        )
        val = self.forward_critic(z, priv)
        return logp, ent, val, (l_act, l_mv, l_th, l_ml, l_da)


# ---------------- Exact 19-bit Unicode Packer & C++17 Single-File Exporter ----------------

def pack_bytes_19bit(data: bytes) -> str:
    """Pack raw bytes into U+10000..U+10FFFF (exact 20 bits per Unicode scalar value, 4 UTF-8 bytes each)."""
    out = []
    acc = 0
    nbits = 0
    for b in data:
        acc |= b << nbits
        nbits += 8
        while nbits >= 20:
            out.append(chr(0x10000 + (acc & 0xFFFFF)))
            acc >>= 20
            nbits -= 20
    if nbits > 0:
        out.append(chr(0x10000 + (acc & 0xFFFFF)))
    return "".join(out)


def serialize_storm_weights(model: StormNet) -> bytes:
    """Serialize all Actor weights using per-row int8 symmetric quantization + fp32 scales/biases/LN."""
    buf = bytearray()

    def write_f32(arr: np.ndarray):
        buf.extend(arr.astype("<f4").tobytes())

    def write_q8_matrix(w: torch.Tensor, b: torch.Tensor):
        wn = w.detach().cpu().float().numpy()  # [out, in]
        bn = b.detach().cpu().float().numpy()  # [out]
        if wn.ndim > 2:
            wn = wn.reshape(wn.shape[0], -1)
        scale = np.maximum(np.abs(wn).max(axis=1), 1e-8) / 127.0  # [out]
        q = np.clip(np.round(wn / scale[:, None]), -127, 127).astype(np.int8)
        write_f32(scale)
        write_f32(bn)
        buf.extend(q.tobytes())

    def write_ln(ln: nn.LayerNorm):
        write_f32(ln.weight.detach().cpu().float().numpy())
        write_f32(ln.bias.detach().cpu().float().numpy())

    # 1. MapCNN (3 conv layers: [out, in*9])
    for conv in (model.map_cnn.c1, model.map_cnn.c2, model.map_cnn.c3):
        write_q8_matrix(conv.weight, conv.bias)

    # 2. 4 Candidate encoders
    for ce in (model.cand_mv, model.cand_th, model.cand_ml, model.cand_da):
        write_q8_matrix(ce.fc1.weight, ce.fc1.bias)
        write_q8_matrix(ce.fc2.weight, ce.fc2.bias)
        write_q8_matrix(ce.score.weight, ce.score.bias)

    # 3. Trunk
    write_q8_matrix(model.in_fc.weight, model.in_fc.bias)
    write_ln(model.in_ln)
    for rb in (model.res1, model.res2):
        write_q8_matrix(rb.fc1.weight, rb.fc1.bias)
        write_ln(rb.ln1)
        write_q8_matrix(rb.fc2.weight, rb.fc2.bias)
        write_ln(rb.ln2)

    # 4. Heads
    write_q8_matrix(model.head_act.weight, model.head_act.bias)
    write_q8_matrix(model.head_mv_base.weight, model.head_mv_base.bias)
    write_q8_matrix(model.head_aim_base.weight, model.head_aim_base.bias)
    write_q8_matrix(model.head_mod.weight, model.head_mod.bias)
    return bytes(buf)


def export_storm_cpp(model: StormNet, feat_hpp_path: Path, out_cpp_path: Path,
                     use_guard: bool = True, use_refine: bool = True, tag: str = "StormRL-700",
                     inv_temp: float = 4.0):
    model.eval()
    raw = serialize_storm_weights(model)
    packed_str = pack_bytes_19bit(raw)

    # Inline storm_feat.hpp cleanly (strip #pragma once, #include "dart.hpp", and full-line comments to save chars)
    feat_lines = []
    for line in feat_hpp_path.read_text(encoding="utf-8").splitlines():
        st = line.strip()
        if not st or st == "#pragma once" or st == '#include "dart.hpp"' or st.startswith("//"):
            continue
        feat_lines.append(st)
    feat_body = "\n".join(feat_lines)

    cpp_code = f'''// {tag}: Original End-to-End Spatial + Candidate-Action RL Bot (MapCNN + Geometric ResMLP + True-Engine Guard)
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
static constexpr size_t RAW_W_BYTES = {len(raw)}ULL;
static constexpr bool USE_GUARD = {"true" if use_guard else "false"};
static constexpr bool USE_REFINE = {"true" if use_refine else "false"};
static constexpr float INV_TEMP = {inv_temp:.4f}f;

inline std::vector<uint8_t> unpack_19bit(const char* s, size_t target_bytes) {{
    std::vector<uint8_t> out;
    out.reserve(target_bytes + 4);
    uint64_t acc = 0;
    int nbits = 0;
    const unsigned char* p = reinterpret_cast<const unsigned char*>(s);
    while (*p && out.size() < target_bytes) {{
        uint32_t cp = 0;
        if ((*p & 0xF8) == 0xF0) {{
            cp = ((uint32_t(p[0] & 0x07) << 18) | (uint32_t(p[1] & 0x3F) << 12) |
                  (uint32_t(p[2] & 0x3F) << 6) | uint32_t(p[3] & 0x3F));
            p += 4;
        }} else {{
            ++p;
            continue;
        }}
        uint32_t val = cp - 0x10000u;
        acc |= (uint64_t(val) << nbits);
        nbits += 20;
        while (nbits >= 8 && out.size() < target_bytes) {{
            out.push_back(uint8_t(acc & 0xFFu));
            acc >>= 8;
            nbits -= 8;
        }}
    }}
    return out;
}}

struct Reader {{
    const uint8_t* data;
    size_t pos = 0, len = 0;
    void read_f32(float* dst, size_t n) {{
        std::memcpy(dst, data + pos, n * 4);
        pos += n * 4;
    }}
    void read_i8(int8_t* dst, size_t n) {{
        std::memcpy(dst, data + pos, n);
        pos += n;
    }}
}};

struct LinearLayer {{
    int in_d = 0, out_d = 0;
    std::vector<float> w; // dequantized [out_d, in_d] for max AVX2/SSE2 speed
    std::vector<float> b;
    void load(Reader& r, int in_dim, int out_dim) {{
        in_d = in_dim; out_d = out_dim;
        std::vector<float> sc(out_dim);
        b.resize(out_dim);
        std::vector<int8_t> q(size_t(out_dim) * in_dim);
        r.read_f32(sc.data(), out_dim);
        r.read_f32(b.data(), out_dim);
        r.read_i8(q.data(), q.size());
        w.resize(q.size());
        for (int o = 0; o < out_dim; ++o) {{
            float s = sc[o];
            const int8_t* qr = q.data() + size_t(o) * in_dim;
            float* wr = w.data() + size_t(o) * in_dim;
            for (int i = 0; i < in_dim; ++i) wr[i] = float(qr[i]) * s;
        }}
    }}
}};

struct LNLayer {{
    int d = 0;
    std::vector<float> g, b;
    void load(Reader& r, int dim) {{
        d = dim; g.resize(dim); b.resize(dim);
        r.read_f32(g.data(), dim);
        r.read_f32(b.data(), dim);
    }}
    void apply(float* x) const {{
        float mean = 0.0f;
        for (int i = 0; i < d; ++i) mean += x[i];
        mean /= float(d);
        float var = 0.0f;
        for (int i = 0; i < d; ++i) {{ float t = x[i] - mean; var += t * t; }}
        float inv = 1.0f / std::sqrt(var / float(d) + 1e-5f);
        for (int i = 0; i < d; ++i) x[i] = (x[i] - mean) * inv * g[i] + b[i];
    }}
}};

inline float silu(float x) {{ return x / (1.0f + std::exp(-x)); }}

using DotFn = float (*)(const float*, const float*, int);

inline float dot_scalar(const float* a, const float* b, int n) {{
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    int i = 0;
    for (; i + 4 <= n; i += 4) {{
        s0 += a[i] * b[i]; s1 += a[i+1] * b[i+1];
        s2 += a[i+2] * b[i+2]; s3 += a[i+3] * b[i+3];
    }}
    float s = (s0 + s1) + (s2 + s3);
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}}

#if defined(__x86_64__) && defined(__GNUC__)
__attribute__((target("avx2,fma")))
inline float dot_avx2(const float* a, const float* b, int n) {{
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {{
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }}
    acc0 = _mm256_add_ps(acc0, acc1);
    for (; i + 8 <= n; i += 8) {{
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    }}
    __m128 hi = _mm256_extractf128_ps(acc0, 1);
    __m128 lo = _mm256_castps256_ps128(acc0);
    __m128 sum = _mm_add_ps(lo, hi);
    sum = _mm_hadd_ps(sum, sum);
    sum = _mm_hadd_ps(sum, sum);
    float s = _mm_cvtss_f32(sum);
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}}
#endif

struct Net {{
    DotFn dot = dot_scalar;
    LinearLayer conv[3];
    LinearLayer cand_fc1[4], cand_fc2[4], cand_sc[4];
    LinearLayer in_fc, res_fc1[2], res_fc2[2];
    LNLayer in_ln, res_ln1[2], res_ln2[2];
    LinearLayer h_act, h_mv_base, h_aim_base, h_mod;

    void init() {{
#if defined(__x86_64__) && defined(__GNUC__)
        if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) dot = dot_avx2;
#endif
        auto bytes = unpack_19bit(PACKED_W, RAW_W_BYTES);
        Reader r{{bytes.data(), 0, bytes.size()}};
        conv[0].load(r, MAP_CH * 9, 24);
        conv[1].load(r, 24 * 9, 24);
        conv[2].load(r, 24 * 9, 24);
        int cd[4] = {{D_MOVE, D_THROW, D_MELEE, D_DASH}};
        int co[4] = {{N_ACT, 1, 1, 1}};
        for (int k = 0; k < 4; ++k) {{
            cand_fc1[k].load(r, cd[k], 32);
            cand_fc2[k].load(r, 32, 32);
            cand_sc[k].load(r, 32, co[k]);
        }}
        in_fc.load(r, GLOBAL_DIM + 120 + 128, {TRUNK_H});
        in_ln.load(r, {TRUNK_H});
        for (int b = 0; b < 2; ++b) {{
            res_fc1[b].load(r, {TRUNK_H}, {TRUNK_H}); res_ln1[b].load(r, {TRUNK_H});
            res_fc2[b].load(r, {TRUNK_H}, {TRUNK_H}); res_ln2[b].load(r, {TRUNK_H});
        }}
        h_act.load(r, {TRUNK_H}, N_ACT);
        h_mv_base.load(r, {TRUNK_H}, N_ACT * N_MOVE);
        h_aim_base.load(r, {TRUNK_H}, N_THROW + N_MELEE + N_DASH);
        h_mod.load(r, {TRUNK_H}, 128);
    }}

    void matvec(const LinearLayer& L, const float* x, float* y) const {{
        for (int o = 0; o < L.out_d; ++o) {{
            y[o] = L.b[o] + dot(L.w.data() + size_t(o) * L.in_d, x, L.in_d);
        }}
    }}

    // Run 3-layer 3x3 MapCNN once per collapse wave -> flat [864 * 24] + mean [24]
    void run_map_cnn(const float* in_chw, std::vector<float>& flat_out, std::array<float, 24>& mean_out) const {{
        auto conv_layer = [&](const LinearLayer& L, const float* src, int c_in, float* dst, bool add_res) {{
            float patch[24 * 9];
            for (int y = 0; y < MAP_H; ++y) {{
                for (int x = 0; x < MAP_W; ++x) {{
                    int idx = 0;
                    for (int c = 0; c < c_in; ++c) {{
                        for (int dy = -1; dy <= 1; ++dy) {{
                            int yy = y + dy;
                            for (int dx = -1; dx <= 1; ++dx) {{
                                int xx = x + dx;
                                patch[idx++] = (yy >= 0 && yy < MAP_H && xx >= 0 && xx < MAP_W)
                                                   ? src[(c * MAP_H + yy) * MAP_W + xx]
                                                   : 0.0f;
                            }}
                        }}
                    }}
                    float out24[24];
                    matvec(L, patch, out24);
                    for (int o = 0; o < 24; ++o) {{
                        float v = out24[o];
                        if (add_res) v += src[(o * MAP_H + y) * MAP_W + x];
                        dst[(o * MAP_H + y) * MAP_W + x] = silu(v);
                    }}
                }}
            }}
        }};
        std::vector<float> h1(24 * MAP_CELLS), h2(24 * MAP_CELLS), h3(24 * MAP_CELLS);
        conv_layer(conv[0], in_chw, MAP_CH, h1.data(), false);
        conv_layer(conv[1], h1.data(), 24, h2.data(), true);
        conv_layer(conv[2], h2.data(), 24, h3.data(), true);
        flat_out.assign(MAP_CELLS * 24, 0.0f);
        mean_out.fill(0.0f);
        for (int cell = 0; cell < MAP_CELLS; ++cell) {{
            for (int c = 0; c < 24; ++c) {{
                float v = h3[c * MAP_CELLS + cell];
                flat_out[cell * 24 + c] = v;
                mean_out[c] += v;
            }}
        }}
        for (int c = 0; c < 24; ++c) mean_out[c] /= float(MAP_CELLS);
    }}

    struct Logits {{
        float act[N_ACT];
        float mv[N_ACT][N_MOVE];
        float th[N_THROW];
        float ml[N_MELEE];
        float da[N_DASH];
    }};

    void forward(const EncodedStep& enc, const std::vector<float>& map_flat, const std::array<float, 24>& map_mean, Logits& out) const {{
        float mv_emb[N_MOVE][32], th_emb[N_THROW][32], ml_emb[N_MELEE][32], da_emb[N_DASH][32];
        float pools[4][32];

        auto enc_group = [&](int k, const float* feat, int n_c, int d_in, float (*emb)[32]) {{
            for (int j = 0; j < 32; ++j) pools[k][j] = -1e9f;
            float tmp[32];
            for (int i = 0; i < n_c; ++i) {{
                matvec(cand_fc1[k], feat + i * d_in, tmp);
                for (int j = 0; j < 32; ++j) tmp[j] = silu(tmp[j]);
                matvec(cand_fc2[k], tmp, emb[i]);
                for (int j = 0; j < 32; ++j) {{
                    emb[i][j] = silu(emb[i][j]);
                    if (emb[i][j] > pools[k][j]) pools[k][j] = emb[i][j];
                }}
            }}
        }};
        enc_group(0, enc.mv_f, N_MOVE, D_MOVE, mv_emb);
        enc_group(1, enc.th_f, N_THROW, D_THROW, th_emb);
        enc_group(2, enc.ml_f, N_MELEE, D_MELEE, ml_emb);
        enc_group(3, enc.da_f, N_DASH, D_DASH, da_emb);

        float x[GLOBAL_DIM + 120 + 128];
        int p = 0;
        std::memcpy(x + p, enc.global_f, sizeof(float) * GLOBAL_DIM); p += GLOBAL_DIM;
        for (int k = 0; k < 4; ++k) {{
            int ac = enc.anchor_cell[k];
            if (ac >= 0 && ac < MAP_CELLS) std::memcpy(x + p, map_flat.data() + ac * 24, sizeof(float) * 24);
            else std::memset(x + p, 0, sizeof(float) * 24);
            p += 24;
        }}
        std::memcpy(x + p, map_mean.data(), sizeof(float) * 24); p += 24;
        for (int k = 0; k < 4; ++k) {{ std::memcpy(x + p, pools[k], sizeof(float) * 32); p += 32; }}

        float z[{TRUNK_H}], h[{TRUNK_H}];
        matvec(in_fc, x, z);
        in_ln.apply(z);
        for (int i = 0; i < {TRUNK_H}; ++i) z[i] = silu(z[i]);

        for (int b = 0; b < 2; ++b) {{
            matvec(res_fc1[b], z, h);
            res_ln1[b].apply(h);
            for (int i = 0; i < {TRUNK_H}; ++i) h[i] = silu(h[i]);
            float h2[{TRUNK_H}];
            matvec(res_fc2[b], h, h2);
            res_ln2[b].apply(h2);
            for (int i = 0; i < {TRUNK_H}; ++i) z[i] = silu(z[i] + h2[i]);
        }}

        float mods[128];
        matvec(h_mod, z, mods);
        matvec(h_act, z, out.act);
        for (int a = 0; a < N_ACT; ++a) if (!enc.act_mask[a]) out.act[a] = -1e9f;

        float mv_b[N_ACT * N_MOVE];
        matvec(h_mv_base, z, mv_b);
        for (int a = 0; a < N_ACT; ++a)
            for (int i = 0; i < N_MOVE; ++i) out.mv[a][i] = mv_b[a * N_MOVE + i];

        float y32[32], sc5[5];
        for (int i = 0; i < N_MOVE; ++i) {{
            for (int j = 0; j < 32; ++j) y32[j] = std::max(0.0f, mv_emb[i][j] + mods[j]);
            matvec(cand_sc[0], y32, sc5);
            for (int a = 0; a < N_ACT; ++a) out.mv[a][i] += sc5[a];
        }}

        float aim_b[N_THROW + N_MELEE + N_DASH];
        matvec(h_aim_base, z, aim_b);
        float sc1[1];
        for (int i = 0; i < N_THROW; ++i) {{
            for (int j = 0; j < 32; ++j) y32[j] = std::max(0.0f, th_emb[i][j] + mods[32 + j]);
            matvec(cand_sc[1], y32, sc1);
            out.th[i] = aim_b[i] + sc1[0];
        }}
        for (int i = 0; i < N_MELEE; ++i) {{
            for (int j = 0; j < 32; ++j) y32[j] = std::max(0.0f, ml_emb[i][j] + mods[64 + j]);
            matvec(cand_sc[2], y32, sc1);
            out.ml[i] = aim_b[N_THROW + i] + sc1[0];
        }}
        for (int i = 0; i < N_DASH; ++i) {{
            for (int j = 0; j < 32; ++j) y32[j] = std::max(0.0f, da_emb[i][j] + mods[96 + j]);
            matvec(cand_sc[3], y32, sc1);
            out.da[i] = aim_b[N_THROW + N_MELEE + i] + sc1[0];
        }}
    }}
}};

struct StormBot {{
    Net net;
    StormTracker tracker;
    const dart::GameInfo* gi = nullptr;
    std::vector<std::vector<float>> wave_flat;
    std::vector<std::array<float, 24>> wave_mean;
    bool initialized = false;

    void ensure_init(const dart::GameInfo& info_ref) {{
        if (initialized && gi == &info_ref) return;
        gi = &info_ref;
        net.init();
        tracker.reset(*gi);
        int nw = gi->M().nwave + 1;
        wave_flat.resize(nw);
        wave_mean.resize(nw);
        std::vector<float> grid(MAP_CH * MAP_CELLS);
        for (int w = 0; w < nw; ++w) {{
            build_map_grid(gi->cfg, gi->M(), w, grid.data());
            net.run_map_cnn(grid.data(), wave_flat[w], wave_mean[w]);
        }}
        initialized = true;
    }}

    dart::Action decide(const dart::Obs& o) {{
        ensure_init(dart::info());
        if (!o.me().alive) return dart::Action{{}};

        EncodedStep enc;
        tracker.encode(*gi, o, enc);
        int w = std::clamp(enc.wave_idx, 0, int(wave_flat.size()) - 1);
        Net::Logits lg;
        net.forward(enc, wave_flat[w], wave_mean[w], lg);

        auto argmax = [](const float* arr, int n) {{
            int best = 0;
            for (int i = 1; i < n; ++i) if (arr[i] > arr[best]) best = i;
            return best;
        }};

        auto sample_temp = [&](const float* arr, int n, float inv_t, uint64_t salt) {{
            if (inv_t <= 0.0f) return argmax(arr, n);
            float mx = -1e30f;
            for (int i = 0; i < n; ++i) if (arr[i] > mx) mx = arr[i];
            double w[64], tot = 0.0;
            for (int i = 0; i < n; ++i) {{
                w[i] = (arr[i] < -1e8f) ? 0.0 : std::exp(double(inv_t) * double(arr[i] - mx));
                tot += w[i];
            }}
            uint64_t z = uint64_t(o.t) * 6364136223846793005ULL + uint64_t(o.seat) * 1442695040888963407ULL
                       + salt + uint64_t(gi->spx[0] * 131 + gi->spy[0] * 17);
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            z ^= (z >> 31);
            double u = double(z >> 11) * 0x1.0p-53 * tot;
            int pick = 0;
            for (int i = 0; i < n; ++i) {{ if (w[i] > 0.0) pick = i; if (u < w[i]) return i; u -= w[i]; }}
            return pick;
        }};

        int best_act = sample_temp(lg.act, N_ACT, INV_TEMP, 17ULL);
        int best_mv = enc.move_allowed[best_act] ? sample_temp(lg.mv[best_act], N_MOVE, INV_TEMP, 99ULL) : 0;
        int best_aim = 0;
        if (best_act == dart::A_THROW) best_aim = sample_temp(lg.th, N_THROW, INV_TEMP, 211ULL);
        else if (best_act == dart::A_MELEE) best_aim = sample_temp(lg.ml, N_MELEE, INV_TEMP, 313ULL);
        else if (best_act == dart::A_DASH) best_aim = sample_temp(lg.da, N_DASH, INV_TEMP, 419ULL);

        // 反蹲镖召回拦截：敌方持镖贴近我方落地镖时禁无脑召回 / Avoid trapped recall when foe camps grounded dart
        if (USE_GUARD && best_act == dart::A_RECALL && o.my_dart().st == dart::D_GROUND && enc.foe_known &&
            enc.fdart_est.st == dart::D_HAND &&
            dart::ilen(o.my_dart().x - enc.foe_est.x, o.my_dart().y - enc.foe_est.y) < gi->cfg.slash_reach + 650 &&
            !dart::wall_between(gi->M(), o.my_dart().x, o.my_dart().y, enc.foe_est.x, enc.foe_est.y)) {{
            float alt_act[N_ACT];
            for (int a = 0; a < N_ACT; ++a) alt_act[a] = (a == dart::A_RECALL) ? -1e9f : lg.act[a];
            best_act = argmax(alt_act, N_ACT);
            best_mv = enc.move_allowed[best_act] ? argmax(lg.mv[best_act], N_MOVE) : 0;
            best_aim = (best_act == 1) ? argmax(lg.th, N_THROW) : (best_act == 2 ? argmax(lg.ml, N_MELEE) : (best_act == 3 ? argmax(lg.da, N_DASH) : 0));
        }}

        dart::Action chosen = decode_action(best_act, best_mv, best_aim);

        // Lightweight True-Engine Safety Guard & Sub-Bin Aim Refinement
        if ((USE_GUARD || USE_REFINE) && gi->cfg.mode == 0 && gi->n == 2) {{
            dart::Game g_now = build_present_game(*gi, o, enc);
            dart::Action opp_sc[3]{{}};
            // Scenario 0: foe keeps moving; Scenario 1: foe stops; Scenario 2: close melee/kick if <2.2m else throw/approach
            opp_sc[0].mx = enc.foe_est.vx * 4; opp_sc[0].my = enc.foe_est.vy * 4;
            dart::i64 fdist_now = dart::ilen(o.me().x - enc.foe_est.x, o.me().y - enc.foe_est.y);
            if (fdist_now < 2200 && enc.foe_est.st == dart::S_FREE) {{
                opp_sc[2].act = dart::A_MELEE;
                opp_sc[2].ax = o.me().x - enc.foe_est.x;
                opp_sc[2].ay = o.me().y - enc.foe_est.y;
            }} else if (enc.fdart_est.st == dart::D_HAND && enc.foe_est.st == dart::S_FREE) {{
                opp_sc[2].act = dart::A_THROW;
                opp_sc[2].ax = o.me().x - enc.foe_est.x;
                opp_sc[2].ay = o.me().y - enc.foe_est.y;
            }} else {{
                opp_sc[2].mx = o.me().x - enc.foe_est.x;
                opp_sc[2].my = o.me().y - enc.foe_est.y;
            }}

            RolloutEval ev0 = eval_action_3step(g_now, o.seat, chosen, opp_sc, 4);

            if (USE_GUARD && ev0.deaths >= 2) {{
                // 遇必杀危险时优先测试精确来镖格挡与垂直规避 / Inject exact dart-parry & dodge candidates on lethal threat
                if (enc.act_mask[dart::A_MELEE] && o.my_dart().st == dart::D_HAND && dart::dart_flying(enc.fdart_est.st)) {{
                    dart::i64 px = enc.fdart_est.x + enc.fdart_est.vx * gi->cfg.slash_pre - o.me().x;
                    dart::i64 py = enc.fdart_est.y + enc.fdart_est.vy * gi->cfg.slash_pre - o.me().y;
                    if (dart::ilen(px, py) <= gi->cfg.slash_reach + gi->cfg.dart_r + 350) {{
                        dart::Action parry_a{{0, 0, dart::A_MELEE, px, py, 0}};
                        RolloutEval evp = eval_action_3step(g_now, o.seat, parry_a, opp_sc, 4);
                        if (evp.deaths < ev0.deaths || (evp.deaths == ev0.deaths && evp.blocks > ev0.blocks)) {{
                            chosen = parry_a; best_act = dart::A_MELEE; best_mv = 0; best_aim = quantize_dir(px, py, N_MELEE); ev0 = evp;
                        }}
                    }}
                }}
                if (ev0.deaths > 0) {{
                    struct CandA {{ float score; int a, m, aim; }};
                    std::vector<CandA> alts;
                    alts.reserve(16);
                    for (int a = 0; a < N_ACT; ++a) {{
                        if (!enc.act_mask[a] || lg.act[a] < lg.act[best_act] - 4.5f) continue;
                        int aim = (a == 1) ? argmax(lg.th, N_THROW) : (a == 2 ? argmax(lg.ml, N_MELEE) : (a == 3 ? argmax(lg.da, N_DASH) : 0));
                        if (enc.move_allowed[a]) {{
                            int idx[N_MOVE];
                            for (int i = 0; i < N_MOVE; ++i) idx[i] = i;
                            std::partial_sort(idx, idx + 4, idx + N_MOVE, [&](int u, int v) {{ return lg.mv[a][u] > lg.mv[a][v]; }});
                            for (int k = 0; k < 4; ++k) alts.push_back({{lg.act[a] + lg.mv[a][idx[k]], a, idx[k], aim}});
                        }} else {{
                            alts.push_back({{lg.act[a], a, 0, aim}});
                        }}
                    }}
                    std::sort(alts.begin(), alts.end(), [](const CandA& u, const CandA& v) {{ return u.score > v.score; }});
                    int tried = 0;
                    for (const auto& c : alts) {{
                        if (c.a == best_act && c.m == best_mv && c.aim == best_aim) continue;
                        dart::Action alt_a = decode_action(c.a, c.m, c.aim);
                        RolloutEval ev = eval_action_3step(g_now, o.seat, alt_a, opp_sc, 4);
                        if (ev.deaths < ev0.deaths || (ev.deaths == ev0.deaths && ev.blocks > ev0.blocks)) {{
                            chosen = alt_a; best_act = c.a; best_mv = c.m; best_aim = c.aim; ev0 = ev;
                            if (ev0.deaths == 0) break;
                        }}
                        if (++tried >= 8) break;
                    }}
                }}
            }}

            if (USE_REFINE && (best_act == dart::A_THROW || best_act == dart::A_MELEE || best_act == dart::A_DASH)) {{
                int K = (best_act == dart::A_THROW) ? N_THROW : (best_act == dart::A_MELEE ? N_MELEE : N_DASH);
                static constexpr double OFFSETS[4] = {{-0.25, 0.25, -0.5, 0.5}};
                dart::Action best_ref = chosen;
                RolloutEval best_ev = ev0;
                for (double off : OFFSETS) {{
                    double ang = (double(best_aim) + off) * (2.0 * PI / double(K));
                    dart::Action ca = chosen;
                    ca.ax = dart::i64(std::llround(1000.0 * std::cos(ang)));
                    ca.ay = dart::i64(std::llround(1000.0 * std::sin(ang)));
                    RolloutEval ev = eval_action_3step(g_now, o.seat, ca, opp_sc, 4);
                    bool better = false;
                    if (ev.deaths < best_ev.deaths) better = true;
                    else if (ev.deaths == best_ev.deaths) {{
                        if (ev.kills > best_ev.kills || ev.blocks > best_ev.blocks || ev.kicks > best_ev.kicks) better = true;
                        else if (ev.kills == best_ev.kills && ev.blocks == best_ev.blocks &&
                                 best_act == dart::A_THROW && ev.min_foe_dart_dist + 40.0 < best_ev.min_foe_dart_dist)
                            better = true;
                    }}
                    if (better) {{ best_ref = ca; best_ev = ev; }}
                }}
                chosen = best_ref;
            }}
        }}

        tracker.advance_history(o, enc.foe_est, int(chosen.act));
        return chosen;
    }}
}};

}} // namespace storm_infer

#ifndef DART_NO_MAIN
DART_MAIN(storm_infer::StormBot)
#endif
'''
    out_cpp_path.write_text(cpp_code, encoding="utf-8", newline="\n")
    n_chars = len(cpp_code)
    n_bytes = len(cpp_code.encode("utf-8"))
    print(f"[export] {out_cpp_path.name}: {n_chars:,} chars (limit 262,144), {n_bytes:,} UTF-8 bytes (limit 1,048,576), raw_w={len(raw):,} B", flush=True)
    assert n_chars <= 262144, f"Source chars {n_chars} exceeded 262144!"
    assert n_bytes <= 1048576, f"Source UTF-8 bytes {n_bytes} exceeded 1048576!"
    return n_chars, n_bytes
