# Lathe

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10+-green.svg)](pyproject.toml)
[![C++17](https://img.shields.io/badge/C%2B%2B-17-orange.svg)](cpp/Makefile)

**Lathe** 是一套面向确定性 1v1 竞技环境（[回旋镖大作战 `dartfu-v3`](https://arena.meowllm.top/)）的高吞吐 **C++17 / PyTorch 强化学习与策略吸收训练框架**，并完整开源 **ApexVortex** 全谱系（`v7 → v8 DynGRU → v9 FineDyn → v10 Policy Absorption`）共 **18 份纯模型权重**。

**Lathe** is an open-source (Apache 2.0) high-throughput **C++17 / PyTorch reinforcement learning and offline-to-online policy absorption framework** for deterministic 1v1 arena agents (`dartfu-v3`), shipped together with the complete **ApexVortex** open-weights lineage (**18 stripped float32 checkpoints**, from `v7` through the active live flagship `ApexVortex Kimberlite`).

---

## 核心特性 / Highlights

- **四代渐进式神经策略架构（`lathe/`）**：
  - **`StormNet` (V7)**：`7×24×36` 动态地图 3 层残差卷积（`MapCNN`）+ 四类离散候选动作编码器（Move / Throw / Melee / Dash）+ 240 维残差主干 + 非对称特权 Critic。
  - **`StormNetV8Dyn` (V8 DynGRU)**：零初始化门控残差快 GRU（32 维局内时序记忆 `h_fast`，In-Context RL²）+ 轻量可部署观测价值头 `obs_v` + 训练期对手状态预测辅助头 `aux_opp`。
  - **`StormNetV9FineDyn` (V9 / V9.6 FineDyn)**：双时尺度记忆架构（`Fast Tactical GRU 32d` + `Slow Style GRU 56d`），融合 16 维局内在线对手行为画像，经低秩瓶颈向主干注入零门控风格残差并对 4 个方向头实施逐头 FiLM 调制与状态自适应温度头。
  - **`StormNetV10Absorb` (V10 Policy Absorption)**：在 V9 基础上引入训练期 **8 维连续对手行为指纹头**（`aux_opp_fp`，Smooth-L1 监督增强对未见 OOD 强敌的外推泛化）与**可无损代数折叠的残差自门控风格上下文增强**（RepVGG 风格折叠，`max_abs_diff == 0.0` 且导出 C++17 **零额外字符开销**），配合离线回放高光帧选择性 AWR 策略吸收（`policy_absorption.py`）。
- **OpenMP 向量化 C++17 环境与动态 `.so` 对手插件（`cpp/`）**：
  - `storm_env_v95_break600.cpp` 原生支持多线程自博弈（Self-Play）、历史快照联赛（PFSP）、内置多风格脚本陪练以及 `dlopen(RTLD_LOCAL)` 动态加载任意外部 `dartfu-v3` C++17 对手插件，配套 `expand_v11_plugins.py` 自动执行跨局静态状态零泄漏审计。
  - `replay_to_absorption_v10.cpp` 高速解析公开回放，抽取格挡、踢落坑、取消召回、近战斩杀与穿墙召回击杀等高光帧编译为二进制吸收数据集。
- **确定性单文件 C++17 无损压缩导出与精确物理护栏（`export_v9_finedyn*.py`）**：
  - 自动将 50 万推理侧参数量化压缩并嵌入单一标准库 C++17 源码文件（严格控制在 `<= 262,144` 字符 / `1 MB` 内，Linux 单核实测 `p99 ≈ 0.3–0.4 ms`，远低于 10 ms 限额）。
  - 模块化精确物理战术护栏（`ExactParryDodge` / `AntiSelf-Lockout` / R1–R4），全部从 `info().cfg` 动态读参，零硬编码。
- **两阶段无偏严格 10 ms 评测与 Bradley–Terry 标定（`run_grand_gauntlet.py`）**：
  - 同口径官方编译标志 + 10 ms CPU 限额，支持同盆地 Model Soup 权重融合初筛、全新隔离种子 1,440 局终审、144 局镜像正面对决与配对显著性检验，以及未见外部锚点 BT Elo 求解。

---

## 目录结构 / Repository Structure

```text
Lathe/
├── lathe/                      # 核心模型、PPO/策略吸收训练器、导出器与评测框架
│   ├── storm_model.py          # V7 基础网络 (MapCNN + Candidate Encoders + 240d ResTrunk + Critic)
│   ├── storm_v8_dyn.py         # V8 DynGRU (32d Fast GRU + obs_v + aux_opp)
│   ├── storm_v9_finedyn.py     # V9 FineDyn (56d Slow Style GRU + Per-Head FiLM + Adaptive Temp)
│   ├── storm_v10_absorb.py     # V10 Policy Absorption (8d Opponent Fingerprint + RepVGG Fold)
│   ├── policy_absorption.py    # 离线到在线选择性 AWR 吸收缓冲与对手库注册表
│   ├── accel_backend.py        # 统一 CUDA / TPU (PyTorch/XLA) / CPU 训练后端
│   ├── train_v9_finedyn_ppo.py # V9 FineDyn 双时尺度联赛 PPO 训练器
│   ├── train_v10_absorb_ppo.py # V10 策略吸收 + PFSP + 多插件联赛 PPO 训练器
│   ├── export_v9_finedyn.py    # 确定性单文件 C++17 压缩导出器 (<= 262K chars)
│   ├── export_v9_finedyn_reflex.py # 模块化精确物理护栏导出器
│   ├── build_opponent_library.py   # 8 维连续对手行为指纹自动画像与流派分类引擎
│   ├── harvest_top18_replays.py    # 天梯公开高光回放拉取器
│   ├── expand_v11_plugins.py       # 外部对手 .so 动态插件编译与零状态泄漏审计器
│   ├── eval_elo.py / certify_600_elo.py / run_grand_gauntlet.py # 严格 10ms 无偏评测套件
│   └── colab_rclone_sync.py        # 非交互云端检查点同步工具
├── cpp/                        # C++17 向量化 RL 环境、特征提取与回放编译器
│   ├── storm_feat_v9_finedyn.hpp
│   ├── storm_opp.hpp
│   ├── storm_env_v9_finedyn.cpp
│   ├── storm_env_v95_break600.cpp
│   ├── replay_to_absorption_v10.cpp
│   └── Makefile
├── kit/                        # 官方 dartfu-v3 确定性裁判、地图与陪练 (MIT, chen-006/meow-ai-arena)
├── cache/                      # 预计算 6 地图动态塌陷栅格缓存 (map_grids.bin.gz)
├── scripts/                    # 常用一键命令行工具 (verify_weights / export_bot / build_env)
└── weights/                    # 全系 18 份纯 float32 模型权重 + MANIFEST.json
```

---

## 开源权重清单 / Released Open Weights (18 Models)

全部权重均已**彻底剥离优化器状态与非张量元数据**，为纯 CPU `float32` `OrderedDict[str, Tensor]`，支持 `torch.load(..., weights_only=True)` 安全加载，总计 **48.29 MiB**。完整机器可读清单见 [`weights/MANIFEST.json`](weights/MANIFEST.json)。

| 模型 / Model | 代际 / Arch | 定位 / Role | 参数量（总计 / 推理侧） | 大小 | SHA-256 (前 16 位) |
|---|---|---|---:|---:|---|
| [**ApexVortex Kimberlite**](weights/apexvortex_kimberlite_v10_32m_ema_weights.pt) | V10 `StormNetV10Absorb` | **现役出战旗舰 (`v17`, 32M EMA)** | `717,622` / `503,729` | 2.78 MiB | `f63aa89cea779ce6` |
| [**ApexVortex Andesite**](weights/apexvortex_andesite_v10_36m_weights.pt) | V10 `StormNetV10Absorb` | V10 策略吸收高节奏线 (36M) | `717,622` / `503,729` | 2.77 MiB | `7305ea69f30e4491` |
| [**ApexVortex Phyllite**](weights/apexvortex_phyllite_v10_48m_weights.pt) | V10 `StormNetV10Absorb` | V10 策略吸收均衡线 (48M) | `717,622` / `503,729` | 2.77 MiB | `ed8e5c1f2a90a023` |
| [**ApexVortex Syenite**](weights/apexvortex_syenite_finedyn_24m_ema_weights.pt) | V9.6 `StormNetV9FineDyn` | 前任现役旗舰 (`v16`, 24M EMA) | `712,286` / `500,481` | 2.75 MiB | `6b95eb2989653a6a` |
| [**ApexVortex Slate**](weights/apexvortex_slate_finedyn_24m_weights.pt) | V9.6 `StormNetV9FineDyn` | V9.6 纯 Gabbro 续训精修线 (24M) | `712,286` / `500,481` | 2.75 MiB | `22cd7fae91e03163` |
| [**ApexVortex Gabbro**](weights/apexvortex_gabbro_finedyn_16m_weights.pt) | V9 `StormNetV9FineDyn` | 前任现役旗舰 (`v15`, 16M 基座) | `712,286` / `500,481` | 2.75 MiB | `3c316ee7f8a43d19` |
| [**ApexVortex Eclogite**](weights/apexvortex_eclogite_finedyn_soup_weights.pt) | V9 `StormNetV9FineDyn` | 前任现役旗舰 (`v14`, FineDyn Soup) | `712,286` / `500,481` | 2.75 MiB | `7799719575b97190` |
| [**ApexVortex Rhyolite**](weights/apexvortex_rhyolite_finedyn_weights.pt) | V9 `StormNetV9FineDyn` | 高频自适应变招线 (Route E2) | `712,286` / `500,481` | 2.75 MiB | `7e64f3e7e65502af` |
| [**ApexVortex Granite**](weights/apexvortex_granite_finedyn_soup_weights.pt) | V9 `StormNetV9FineDyn` | Quartzite 底座 FineDyn Soup | `712,286` / `500,481` | 2.75 MiB | `9e7f545409f158d6` |
| [**ApexVortex Basalt**](weights/apexvortex_basalt_finedyn_16m_weights.pt) | V9 `StormNetV9FineDyn` | 高进攻低掉坑 FineDyn (16M) | `712,286` / `500,481` | 2.75 MiB | `d48a02785f210f57` |
| [**ApexVortex Hornfels**](weights/apexvortex_hornfels_dyngru_limitless_weights.pt) | V8 `StormNetV8Dyn` | 前任现役 (Limitless 格挡 Soup) | `675,176` / `464,283` | 2.60 MiB | `895352d8aade1b04` |
| [**ApexVortex Quartzite**](weights/apexvortex_quartzite_dyngru_50m_soup_weights.pt) | V8 `StormNetV8Dyn` | 前任现役 (50M 全分段 DynGRU Soup) | `675,176` / `464,283` | 2.60 MiB | `8cbc8d6aee077e5c` |
| [**ApexVortex Marble**](weights/apexvortex_marble_dyngru_shadow_weights.pt) | V8 `StormNetV8Dyn` | P6 影子分身（高规整格挡） | `675,176` / `464,283` | 2.60 MiB | `6135799951347db8` |
| [**ApexVortex Diorite**](weights/apexvortex_diorite_dyngru_shadow_weights.pt) | V8 `StormNetV8Dyn` | P6 影子分身（全分段均衡） | `675,176` / `464,283` | 2.60 MiB | `e0ead707d0b65dc3` |
| [**ApexVortex Obsidian**](weights/apexvortex_obsidian_dyngru_shadow_weights.pt) | V8 `StormNetV8Dyn` | P6 影子分身（高段假召回） | `675,176` / `464,283` | 2.60 MiB | `c1fdb094943ed152` |
| [**ApexVortex Gneiss**](weights/apexvortex_gneiss_dyngru_shadow_weights.pt) | V8 `StormNetV8Dyn` | P6 影子分身（抗针对反制） | `675,176` / `464,283` | 2.60 MiB | `48916158d995ddad` |
| [**ApexVortex v8 DynGRU**](weights/apexvortex_v8_dyngru_70m_soup_weights.pt) | V8 `StormNetV8Dyn` | 初代 In-Context RL² (70M Soup) | `675,176` / `464,283` | 2.60 MiB | `6c47b514627db22d` |
| [**ApexVortex v7**](weights/apexvortex_v7_45m_weights.pt) | V7 `StormNet` | 原始端到端基座 (45M) | `648,899` / `440,898` | 2.49 MiB | `79b74835066b281b` |

---

## 快速上手 / Quickstart

### 1. 安装依赖并校验全部权重

```bash
pip install -r requirements.txt
python scripts/verify_weights.py
```

### 2. 加载权重（Python）

```python
import torch
from lathe import StormNetV10Absorb

model = StormNetV10Absorb()
sd = torch.load(
    "weights/apexvortex_kimberlite_v10_32m_ema_weights.pt",
    map_location="cpu",
    weights_only=True,
)
model.load_state_dict(sd, strict=True)
model.eval()

# 无损 RepVGG 折叠为 V9 推理模型（零导出开销）
export_model = model.to_v9_export_model()
```

### 3. 一键导出单文件 C++17 Bot 并跑官方体检 / 对打

```bash
# 导出现役旗舰 Kimberlite（含 ExactParryDodge 护栏）并自动跑官方两局 preflight
python scripts/export_bot.py \
  --weights weights/apexvortex_kimberlite_v10_32m_ema_weights.pt \
  --out outputs/av-kimberlite.cpp \
  --parry-dodge \
  --preflight

# 6 地图双座位横扫官方强陪练
python kit/play.py --source outputs/av-kimberlite.cpp --vs strong --sweep
```

### 4. 编译 C++17 向量化训练环境并启动 V10 策略吸收训练（Linux / WSL / Colab）

```bash
# 1. 编译 libstorm_env_v95.so、replay_to_absorption_v10 与 arena
make -C cpp all

# 2. 基于任意现有权重热启动 V10 联赛 PPO 训练（内置自博弈 + PFSP + 脚本陪练 + 可选 .so 外部插件与高光吸收）
python lathe/train_v10_absorb_ppo.py \
  --env-so bin/libstorm_env_v95.so \
  --init-ckpt weights/apexvortex_syenite_finedyn_24m_ema_weights.pt \
  --out-dir runs/lathe_v10_demo \
  --n-envs 128 \
  --total-steps 8000000
```

---

## 致谢与许可证 / Acknowledgments & License

- **Lathe 框架代码、文档与全部 ApexVortex 开源权重** 采用 [Apache License 2.0](LICENSE) 开源（详见 [`NOTICE`](NOTICE)）。
- **`kit/` 目录下的确定性裁判、规则引擎、地图与三档陪练** 来自开源项目 [chen-006/meow-ai-arena](https://github.com/chen-006/meow-ai-arena)，遵循其原始 [MIT License](kit/LICENSE)（详见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)）。
- 完整社区致谢见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。
