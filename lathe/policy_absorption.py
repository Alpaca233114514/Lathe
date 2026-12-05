"""V10 Offline-to-Online Selective Policy Absorption Engine & Unified Opponent Library Registry.
Provides:
  1. OpponentLibraryRegistry: loads benchmarks/opponent_library/opponent_library.json
     (with safe built-in fallback) to map any plugin/anchor/shadow name to (style_class, opp_fp[8])
     with zero hardcoded filename if/else sprawl.
  2. AbsorptionBuffer: zero-copy np.memmap loader for replay_to_absorption_v10 binary chunks,
     slicing contiguous CHUNK_LEN=16 sequences strictly within episode boundaries (ep_start==1)
     with optional highlight-frame stratified oversampling.
  3. compute_absorption_loss & anneal_abs_coef: Selective AWR / Filtered BC loss
     (highlight frames or target_score >= 0.5 & high-advantage frames) + Smooth-L1 opp_fp
     supervision + KL-to-ref anchor preventing catastrophic forgetting.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from storm_model import (
    D_DASH, D_MELEE, D_MOVE, D_THROW, GLOBAL_DIM,
    N_ACT, N_DASH, N_MELEE, N_MOVE, N_THROW,
)
from storm_v8_dyn import DYN_H
from storm_v9_finedyn import OPP_PROF_DIM, STYLE_H, StormNetV9FineDyn
from storm_v10_absorb import (
    FLAG_BLOCK, FLAG_CANCEL, FLAG_CUT, FLAG_KICKHIT, FLAG_RECALL_KO, FLAG_WHIFF_SLASH,
    HIGHLIGHT_MASK, OPP_FP_DIM, OPP_FP_NAMES,
    StormNetV10Absorb, compute_opp_fp_loss,
)

CHUNK_LEN = 16
MAX_WAVES = 24

# 与 replay_to_absorption_v10.cpp 中 AbsSampleV10 严格逐字节对齐（6720 字节）
# Byte-exact numpy dtype matching AbsSampleV10 in replay_to_absorption_v10.cpp (6720 bytes)
ABS_V10_DTYPE = np.dtype([
    ("global_f", np.float32, (GLOBAL_DIM,)),
    ("mv_f", np.float32, (N_MOVE * D_MOVE,)),
    ("th_f", np.float32, (N_THROW * D_THROW,)),
    ("ml_f", np.float32, (N_MELEE * D_MELEE,)),
    ("da_f", np.float32, (N_DASH * D_DASH,)),
    ("opp_prof", np.float32, (OPP_PROF_DIM,)),
    ("opp_fp_target", np.float32, (OPP_FP_DIM,)),
    ("anchor_cell", np.int16, (4,)),
    ("map_id", np.int16),
    ("sym", np.int16),
    ("wave_idx", np.int16),
    ("highlight_flags", np.uint16),
    ("act_mask", np.uint8, (N_ACT,)),
    ("move_allowed", np.uint8, (N_ACT,)),
    ("target_act", np.uint8),
    ("target_mv", np.uint8),
    ("target_aim", np.uint8),
    ("ep_start", np.uint8),
    ("pad", np.uint8, (2,)),
    ("target_score", np.float32),
    ("weight", np.float32),
], align=False)

assert ABS_V10_DTYPE.itemsize == 6720, f"ABS_V10_DTYPE itemsize mismatch: {ABS_V10_DTYPE.itemsize}"


@dataclass(frozen=True)
class OpponentMeta:
    name: str
    style_class: int
    archetype: str
    opp_fp: np.ndarray  # shape (8,), float32
    has_exact_fp: bool = True
    source: str = "builtin"


# 校准至实测口径的 8 维连续行为指纹先验：[throw/100t, slash/100t, blk/sl, cancel/rec, dash/100t, kick/100t, close_ratio, steps/800]
# Measured-scale 8-dim behavioral fingerprint priors aligned with opponent_library.json & replay_to_absorption_v10.cpp
_BUILTIN_OPPONENTS: dict[str, tuple[int, str, list[float]]] = {
    # Shadow v3 / Top-18 archetypes (classes 1..6; exact bucket stats from top18_fingerprints_v3.json)
    "sh3_iron_parry":     (1, "iron_parry",    [0.99, 0.44, 0.45, 0.94, 0.63, 0.15, 0.025, 0.26]),
    "sh3_feint_recall":   (2, "feint_recall",  [1.27, 0.16, 0.44, 0.44, 0.76, 0.21, 0.021, 0.22]),
    "sh3_tempo_sniper":   (3, "tempo_sniper",  [0.73, 0.21, 0.72, 0.71, 0.69, 0.21, 0.020, 0.24]),
    "sh3_allround_rl":    (4, "allround_rl",   [0.83, 0.36, 0.02, 0.34, 1.23, 0.23, 0.018, 0.26]),
    "sh3_gatekeeper_570": (5, "gatekeeper",    [1.05, 0.98, 0.11, 0.38, 1.64, 0.44, 0.030, 0.20]),
    "sh3_brawler_kick":   (6, "brawler_kick",  [1.32, 0.59, 0.10, 0.15, 1.49, 0.60, 0.032, 0.23]),
    # Legacy Shadow v1/v2 aliases
    "sh1_limitless":      (1, "iron_parry",    [0.99, 0.44, 0.45, 0.94, 0.63, 0.15, 0.025, 0.26]),
    "shadow1_parry":      (1, "iron_parry",    [0.99, 0.44, 0.45, 0.94, 0.63, 0.15, 0.025, 0.26]),
    "sh2_amakira":        (2, "feint_recall",  [1.27, 0.16, 0.44, 0.44, 0.76, 0.21, 0.021, 0.22]),
    "shadow2_fake":       (2, "feint_recall",  [1.27, 0.16, 0.44, 0.44, 0.76, 0.21, 0.021, 0.22]),
    "sh3_parry_sniper":   (3, "tempo_sniper",  [0.73, 0.21, 0.72, 0.71, 0.69, 0.21, 0.020, 0.24]),
    "shadow3_rl":         (4, "allround_rl",   [0.83, 0.36, 0.02, 0.34, 1.23, 0.23, 0.018, 0.26]),
    "sh4_tempo_killer":   (4, "allround_rl",   [0.95, 0.45, 0.25, 0.35, 1.35, 0.28, 0.024, 0.24]),
    "shadow4_midparry":   (5, "gatekeeper",    [1.05, 0.98, 0.11, 0.38, 1.64, 0.44, 0.030, 0.20]),
    "sh5_lowdash_kick":   (6, "brawler_kick",  [1.32, 0.59, 0.10, 0.15, 1.49, 0.60, 0.032, 0.23]),
    "shadow5_cheese":     (6, "brawler_kick",  [1.32, 0.59, 0.10, 0.15, 1.49, 0.60, 0.032, 0.23]),
    # Scripted training archetypes (classes 7..11, matching V9.6 opp_mode_to_style_class)
    "scr_aggro":          (7,  "scr_aggro",    [1.45, 0.45, 0.15, 0.05, 1.15, 0.25, 0.045, 0.18]),
    "scr_barrage":        (7,  "scr_barrage",  [1.65, 0.30, 0.10, 0.05, 1.10, 0.18, 0.030, 0.18]),
    "scr_kick":           (8,  "scr_kick",     [1.10, 0.65, 0.25, 0.05, 1.40, 0.65, 0.065, 0.17]),
    "scr_parry":          (9,  "scr_parry",    [1.05, 0.55, 0.55, 0.05, 0.85, 0.20, 0.030, 0.22]),
    "scr_melee":          (10, "scr_melee",    [0.50, 0.95, 0.20, 0.05, 1.55, 0.55, 0.075, 0.16]),
    "scr_recall":         (11, "scr_recall",   [1.25, 0.35, 0.20, 0.15, 0.95, 0.22, 0.035, 0.20]),
    "scr_zerodash":       (11, "scr_zerodash", [1.15, 0.45, 0.45, 0.05, 0.35, 0.15, 0.025, 0.22]),
    # ApexVortex anchors & checkpoints (calibrated from Stage-2 1,440g measured rates)
    "quartzite":          (7, "av_base",       [0.95, 0.95, 0.25, 0.35, 1.85, 0.28, 0.035, 0.22]),
    "granite":            (7, "av_base",       [0.95, 0.95, 0.25, 0.35, 1.85, 0.28, 0.035, 0.22]),
    "live_v6":            (7, "av_base",       [1.00, 0.90, 0.26, 0.32, 1.80, 0.28, 0.035, 0.22]),
    "nvortex":            (7, "av_base",       [1.00, 0.90, 0.26, 0.32, 1.80, 0.28, 0.035, 0.22]),
    "v7_runb45":          (7, "av_base",       [1.00, 0.92, 0.28, 0.32, 1.85, 0.28, 0.035, 0.22]),
    "exp2_fus40":         (7, "av_base",       [1.00, 0.92, 0.28, 0.32, 1.85, 0.28, 0.035, 0.22]),
    "runa_75m":           (7, "av_base",       [0.98, 0.95, 0.26, 0.30, 1.85, 0.28, 0.035, 0.22]),
    "p3b_30m":            (7, "av_base",       [0.98, 0.95, 0.26, 0.30, 1.85, 0.28, 0.035, 0.22]),
    "marble":             (1, "av_parry",      [0.90, 0.90, 0.35, 0.32, 1.55, 0.25, 0.032, 0.24]),
    "obsidian":           (2, "av_feint",      [0.95, 0.85, 0.28, 0.45, 1.75, 0.26, 0.032, 0.23]),
    "diorite":            (4, "av_allround",   [0.95, 0.95, 0.28, 0.36, 1.90, 0.30, 0.036, 0.22]),
    "gneiss":             (5, "av_gatekeeper", [0.92, 0.95, 0.28, 0.35, 1.80, 0.28, 0.035, 0.23]),
    "gabbro":             (8, "av_v9",         [0.98, 1.22, 0.24, 0.40, 2.05, 0.28, 0.036, 0.22]),
    "eclogite":           (8, "av_v9",         [0.95, 1.15, 0.26, 0.40, 1.98, 0.29, 0.036, 0.22]),
    "syenite":            (8, "av_v9",         [0.93, 1.11, 0.27, 0.40, 1.94, 0.30, 0.036, 0.22]),
    "slate":              (8, "av_v9",         [0.94, 1.10, 0.28, 0.38, 1.92, 0.30, 0.036, 0.22]),
    "andesite":           (8, "av_v9",         [0.96, 0.98, 0.29, 0.29, 1.85, 0.36, 0.038, 0.22]),
    "phyllite":           (8, "av_v9",         [0.89, 1.06, 0.35, 0.23, 1.84, 0.30, 0.036, 0.22]),
    "hornfels":           (8, "av_v9",         [0.96, 1.10, 0.25, 0.35, 1.90, 0.28, 0.035, 0.22]),
    "basalt":             (8, "av_v9",         [0.96, 1.10, 0.26, 0.36, 1.90, 0.28, 0.035, 0.22]),
    # External MIT & search bots (measured scale)
    "hyperion_v5":        (3, "ext_hyperion",  [1.67, 0.33, 0.20, 0.00, 1.54, 0.40, 0.043, 0.16]),
    "doubao_v17":         (1, "ext_doubao",    [0.71, 0.59, 0.93, 1.00, 1.50, 0.24, 0.041, 0.26]),
    "orbit_discovery":    (2, "ext_orbit",     [0.70, 0.54, 0.12, 0.75, 1.07, 0.30, 0.043, 0.31]),
    "omnidart":           (12, "ext_omnidart", [0.57, 0.10, 0.00, 0.00, 0.26, 0.21, 0.019, 0.20]),
    "opus_policy_net":    (12, "ext_opusnet",  [0.66, 0.33, 0.88, 0.88, 0.99, 0.54, 0.031, 0.25]),
    "endeavour":          (13, "ext_orbit",    [0.87, 0.50, 0.25, 1.00, 1.31, 0.50, 0.020, 0.17]),
    "duet793":            (11, "rollout_search", [1.15, 0.55, 0.42, 0.45, 1.35, 0.35, 0.038, 0.22]),
    # Official, community & sparring bots (classes 0, 14, 15; measured scale)
    "strong":             (14, "sparring_hi",  [1.78, 0.00, 0.00, 0.70, 2.22, 0.30, 0.090, 0.07]),
    "mid":                (14, "sparring_mid", [2.15, 0.00, 0.00, 0.04, 0.43, 0.00, 0.010, 0.10]),
    "weak":               (0, "sparring_low",  [1.20, 0.00, 0.00, 0.00, 0.20, 0.00, 0.010, 0.08]),
    "astra_t":            (15, "official_top", [1.58, 0.34, 0.60, 0.68, 2.34, 0.55, 0.060, 0.15]),
    "astra12":            (15, "official_top", [1.58, 0.34, 0.60, 0.68, 2.34, 0.55, 0.060, 0.15]),
    "astra11":            (15, "official_top", [1.45, 0.30, 0.40, 0.45, 1.95, 0.40, 0.050, 0.15]),
    "astra507":           (15, "official_top", [1.40, 0.38, 0.45, 0.50, 1.80, 0.40, 0.045, 0.17]),
    "astra":              (15, "official_top", [1.50, 0.32, 0.50, 0.55, 2.10, 0.45, 0.052, 0.15]),
    "ref487":             (15, "official_top", [1.42, 0.36, 0.45, 0.50, 1.85, 0.38, 0.045, 0.17]),
    "fable":              (15, "official_top", [1.40, 0.28, 0.35, 0.35, 1.65, 0.35, 0.045, 0.16]),
    "carbon11":           (14, "official_t0",  [1.35, 0.22, 0.15, 0.15, 1.10, 0.20, 0.035, 0.14]),
    "carbon12":           (14, "official_t1",  [1.40, 0.28, 0.25, 0.25, 1.40, 0.28, 0.040, 0.16]),
    "ds11":               (14, "official_t0",  [1.30, 0.20, 0.15, 0.15, 1.15, 0.20, 0.035, 0.14]),
    "glm11":              (14, "official_t0",  [1.25, 0.22, 0.15, 0.15, 1.05, 0.22, 0.035, 0.14]),
    "glm12":              (14, "official_t1",  [1.35, 0.28, 0.25, 0.25, 1.35, 0.28, 0.040, 0.16]),
    "glm_unt":            (14, "official_t1",  [1.35, 0.28, 0.25, 0.25, 1.35, 0.28, 0.040, 0.16]),
    "grok11":             (14, "official_t0",  [1.30, 0.20, 0.15, 0.15, 1.10, 0.20, 0.035, 0.14]),
    "kimi11":             (14, "official_t0",  [1.30, 0.20, 0.15, 0.15, 1.10, 0.20, 0.035, 0.14]),
    "qwen11":             (14, "official_t0",  [1.30, 0.20, 0.15, 0.15, 1.10, 0.20, 0.035, 0.14]),
    "hydro12":            (14, "official_t1",  [1.38, 0.28, 0.28, 0.25, 1.45, 0.28, 0.040, 0.16]),
    "sol12":              (15, "official_t1",  [1.42, 0.30, 0.32, 0.35, 1.50, 0.30, 0.042, 0.16]),
    "opus12":             (15, "official_t1",  [1.38, 0.32, 0.35, 0.38, 1.48, 0.30, 0.042, 0.17]),
    "doubao11":           (14, "official_t2",  [1.35, 0.30, 0.30, 0.30, 1.45, 0.30, 0.042, 0.16]),
    "hunyuan":            (14, "official_t2",  [1.35, 0.30, 0.30, 0.30, 1.45, 0.30, 0.042, 0.16]),
    "neon_ml":            (15, "community_t2", [1.20, 0.38, 0.35, 0.35, 1.40, 0.32, 0.040, 0.19]),
    "neonboom":           (15, "community_t2", [1.25, 0.36, 0.32, 0.35, 1.45, 0.32, 0.040, 0.18]),
    "retarc_b":           (15, "community_t2", [1.25, 0.38, 0.35, 0.35, 1.40, 0.32, 0.040, 0.19]),
    "spinhunt":           (15, "community_t2", [1.30, 0.35, 0.30, 0.30, 1.50, 0.32, 0.042, 0.18]),
    "undertow":           (15, "community_t2", [1.25, 0.36, 0.32, 0.35, 1.40, 0.32, 0.040, 0.19]),
}


def _norm_key(name: str) -> str:
    s = Path(str(name)).name.lower().strip()
    for suf in (".so", ".dll", ".exe", ".cpp", ".pt", ".bin", ".json"):
        if s.endswith(suf):
            s = s[:-len(suf)]
    for pre in ("opp_", "bot_", "av-", "av_", "shadow_", "t0_", "t1_", "t2_", "t3_"):
        if s.startswith(pre):
            s = s[len(pre):]
    return s.replace("-", "_")


def _parse_fp8(obj) -> np.ndarray | None:
    if obj is None:
        return None
    try:
        if isinstance(obj, (list, tuple)) and len(obj) == OPP_FP_DIM:
            return np.asarray([float(x) for x in obj], dtype=np.float32)
        if isinstance(obj, dict):
            # 支持字典键名直接映射为 8 维有序向量（严格校验值为数值，防止误解析公式说明字典）
            # Support dict-keyed numeric fingerprint payloads while rejecting schema/formula docs
            if all(k in obj and isinstance(obj[k], (int, float)) and not isinstance(obj[k], bool) for k in OPP_FP_NAMES):
                return np.asarray([float(obj[k]) for k in OPP_FP_NAMES], dtype=np.float32)
    except (ValueError, TypeError):
        return None
    return None


class OpponentLibraryRegistry:
    """Unified opponent metadata & 8-dim behavioral fingerprint registry.
    Reads benchmarks/opponent_library/opponent_library.json (and optional top18_fingerprints_v3.json)
    with safe fallback to built-in archetype priors.
    """

    def __init__(
        self,
        library_json: Path | str | None = None,
        top18_json: Path | str | None = None,
    ):
        repo_root = Path(__file__).resolve().parent.parent
        self.library_json = Path(library_json) if library_json is not None else (
            repo_root / "benchmarks/opponent_library/opponent_library.json"
        )
        self.top18_json = Path(top18_json) if top18_json is not None else (
            repo_root / "benchmarks/opponent_library/top18_fingerprints_v3.json"
        )
        self._entries: dict[str, OpponentMeta] = {}
        self._default = OpponentMeta(
            name="default_unknown",
            style_class=-100,
            archetype="generic",
            opp_fp=np.asarray([1.10, 0.45, 0.30, 0.35, 1.35, 0.30, 0.035, 0.22], dtype=np.float32),
            has_exact_fp=False,
            source="default",
        )
        self._load_builtins()
        self._load_json_if_exists(self.top18_json, source="top18_v3")
        self._load_json_if_exists(self.library_json, source="opponent_library")

    def _load_builtins(self) -> None:
        for k, (sc, arch, fp) in _BUILTIN_OPPONENTS.items():
            self._entries[_norm_key(k)] = OpponentMeta(
                name=k,
                style_class=int(sc) % 16,
                archetype=arch,
                opp_fp=np.asarray(fp, dtype=np.float32),
                has_exact_fp=False,
                source="builtin",
            )

    def _ingest_record(self, raw_name: str, rec: dict, source: str) -> None:
        if not isinstance(rec, dict):
            return
        fp = None
        for fk in ("opp_fp_target", "opp_fp", "fingerprint_8d", "fp8", "fingerprint", "fp"):
            fp = _parse_fp8(rec.get(fk))
            if fp is not None:
                break
        if fp is None:
            fp = _parse_fp8(rec)
        if fp is None:
            return
        sc_raw = rec.get("style_class", rec.get("class_id", None))
        arch = str(rec.get("archetype", rec.get("bucket", "library")))
        key = _norm_key(raw_name)
        prev = self._entries.get(key)
        sc = int(sc_raw) % 16 if sc_raw is not None else (prev.style_class if prev is not None else 6)
        meta = OpponentMeta(
            name=raw_name,
            style_class=sc,
            archetype=arch,
            opp_fp=fp.astype(np.float32),
            has_exact_fp=True,
            source=source,
        )
        self._entries[key] = meta
        # 同时索引别名（slug / plugin_name / bot_id / bin_name）避免任何文件名硬编码
        for ak in ("slug", "plugin_name", "bot_id", "id", "alias"):
            av = rec.get(ak)
            if isinstance(av, str) and av.strip():
                self._entries[_norm_key(av)] = meta

    def _load_json_if_exists(self, path: Path, source: str) -> None:
        if not path.is_file():
            return
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return
        if isinstance(data, list):
            for item in data:
                if isinstance(item, dict):
                    nm = str(item.get("name") or item.get("slug") or item.get("id") or "")
                    if nm:
                        self._ingest_record(nm, item, source)
        elif isinstance(data, dict):
            for container_key in ("opponents", "bots", "entries", "buckets", "profiles"):
                sub = data.get(container_key)
                if isinstance(sub, list):
                    for item in sub:
                        if isinstance(item, dict):
                            nm = str(item.get("name") or item.get("slug") or item.get("bucket") or item.get("id") or "")
                            if nm:
                                self._ingest_record(nm, item, source)
                elif isinstance(sub, dict):
                    for k, v in sub.items():
                        if isinstance(v, dict):
                            self._ingest_record(str(k), v, source)
            # Also support flat {bot_name: {style_class, opp_fp, ...}} maps
            for k, v in data.items():
                if k in (
                    "opponents", "bots", "entries", "buckets", "profiles",
                    "meta", "schema", "schema_version", "version",
                    "fp8_formula", "style_class_legend", "ruler", "summary", "total_highlights",
                ):
                    continue
                if isinstance(v, dict):
                    self._ingest_record(str(k), v, source)

    def register(self, name: str, style_class: int, opp_fp: Sequence[float], archetype: str = "custom") -> OpponentMeta:
        fp = np.asarray(opp_fp, dtype=np.float32)
        assert fp.shape == (OPP_FP_DIM,), f"Expected 8-dim fingerprint, got {fp.shape}"
        meta = OpponentMeta(
            name=name,
            style_class=int(style_class) % 16,
            archetype=archetype,
            opp_fp=fp,
            has_exact_fp=True,
            source="runtime",
        )
        self._entries[_norm_key(name)] = meta
        return meta

    def lookup(self, name: str) -> OpponentMeta:
        key = _norm_key(name)
        if key in self._entries:
            return self._entries[key]
        # 按最长键优先做子串匹配（防止短词如 parry 抢占 midparry）
        # Longest-key-first substring fallback so specific names always beat short prefixes
        best_meta = None
        best_len = 0
        for ek, meta in self._entries.items():
            if len(ek) >= 3 and (ek in key or key in ek):
                if len(ek) > best_len:
                    best_len = len(ek)
                    best_meta = meta
        return best_meta if best_meta is not None else self._default

    def get_style_class(self, name: str) -> int:
        return self.lookup(name).style_class

    def get_opp_fp(self, name: str) -> np.ndarray:
        return self.lookup(name).opp_fp.copy()

    def get_batch_targets(self, names: Sequence[str], device: torch.device | str) -> tuple[torch.Tensor, torch.Tensor]:
        metas = [self.lookup(n) for n in names]
        sc = torch.tensor([m.style_class for m in metas], dtype=torch.long, device=device)
        fp = torch.from_numpy(np.stack([m.opp_fp for m in metas], axis=0)).to(device=device, dtype=torch.float32)
        return sc, fp

    def __len__(self) -> int:
        return len(self._entries)


class AbsorptionBuffer:
    """Zero-copy memmap sequence buffer over replay_to_absorption_v10 binary chunk files.
    Preserves strict episode boundaries (ep_start==1) for CHUNK_LEN=16 Dual-GRU BPTT
    and supports highlight-oversampled stratified minibatch sampling.
    """

    def __init__(
        self,
        bin_paths: Path | str | Sequence[Path | str],
        chunk_len: int = CHUNK_LEN,
        stride: int = 8,
        val_ratio: float = 0.10,
        warmup_len: int = CHUNK_LEN,
    ):
        if isinstance(bin_paths, (str, Path)):
            paths = [Path(bin_paths)]
        else:
            paths = [Path(p) for p in bin_paths]
        paths = [p for p in paths if p.is_file() and p.stat().st_size >= ABS_V10_DTYPE.itemsize * chunk_len]
        if not paths:
            raise FileNotFoundError(f"No valid AbsSampleV10 .bin files found in: {bin_paths}")

        self.chunk_len = int(chunk_len)
        self.warmup_len = max(0, int(warmup_len))
        self.stride = max(1, int(stride))
        self.paths = paths
        self._mmaps: list[np.memmap] = []

        # 每个切片索引为 (file_idx, start_offset, ep_start_offset)，用于中盘隐态 warmup 与按桶均衡采样
        # Each chunk stores (file_idx, start_offset, ep_start_offset) for mid-episode GRU warmup & bucket balancing
        tr_idx: list[tuple[int, int, int]] = []
        tr_hi: list[bool] = []
        tr_sc: list[float] = []
        va_idx: list[tuple[int, int, int]] = []
        va_hi: list[bool] = []
        va_sc: list[float] = []

        ep_counter = 0
        total_frames = 0
        val_mod = int(round(1.0 / val_ratio)) if (0.0 < val_ratio < 0.5) else 0

        for fi, bp in enumerate(paths):
            n_rec = bp.stat().st_size // ABS_V10_DTYPE.itemsize
            mm = np.memmap(bp, dtype=ABS_V10_DTYPE, mode="r", shape=(n_rec,))
            self._mmaps.append(mm)
            total_frames += n_rec

            ep_starts = np.nonzero(mm["ep_start"] == 1)[0]
            if len(ep_starts) == 0:
                ep_starts = np.array([0], dtype=np.int64)
            ep_ends = np.append(ep_starts[1:], n_rec)

            for s, e in zip(ep_starts, ep_ends):
                s_i, e_i = int(s), int(e)
                if e_i - s_i < self.chunk_len:
                    continue
                is_val = (val_mod > 0 and (ep_counter % val_mod) == (val_mod - 1))
                ep_counter += 1
                ep_score = float(mm["target_score"][s_i])
                pos = s_i
                added_last = -1
                while pos + self.chunk_len <= e_i:
                    hi = bool((mm["highlight_flags"][pos:pos + self.chunk_len] & HIGHLIGHT_MASK).any())
                    if is_val:
                        va_idx.append((fi, pos, s_i)); va_hi.append(hi); va_sc.append(ep_score)
                    else:
                        tr_idx.append((fi, pos, s_i)); tr_hi.append(hi); tr_sc.append(ep_score)
                    added_last = pos
                    pos += self.stride
                tail = e_i - self.chunk_len
                if tail > added_last:
                    hi = bool((mm["highlight_flags"][tail:e_i] & HIGHLIGHT_MASK).any())
                    if is_val:
                        va_idx.append((fi, tail, s_i)); va_hi.append(hi); va_sc.append(ep_score)
                    else:
                        tr_idx.append((fi, tail, s_i)); tr_hi.append(hi); tr_sc.append(ep_score)

        # 若样本极少导致训练集为空，将验证集并回训练集防空采
        if not tr_idx and va_idx:
            tr_idx, tr_hi, tr_sc = va_idx, va_hi, va_sc
            va_idx, va_hi, va_sc = [], [], []

        self.total_frames = total_frames
        self.total_episodes = ep_counter
        self.train_chunks = np.asarray(tr_idx, dtype=np.int64).reshape(-1, 3)
        self.train_hi = np.asarray(tr_hi, dtype=bool)
        self.train_scores = np.asarray(tr_sc, dtype=np.float32)
        self.val_chunks = np.asarray(va_idx, dtype=np.int64).reshape(-1, 3)
        self.val_hi = np.asarray(va_hi, dtype=bool)
        self.val_scores = np.asarray(va_sc, dtype=np.float32)

        self._train_hi_ids = np.nonzero(self.train_hi)[0]
        self._train_all_ids = np.arange(len(self.train_chunks), dtype=np.int64)

    def close(self) -> None:
        for mm in self._mmaps:
            try:
                mm._mmap.close()
            except Exception:
                pass
        self._mmaps.clear()

    def __enter__(self) -> "AbsorptionBuffer":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _gather_np(self, triples: np.ndarray) -> np.ndarray:
        B = len(triples)
        W = self.warmup_len
        L = self.chunk_len
        out = np.empty((B, W + L), dtype=ABS_V10_DTYPE)
        for i, row in enumerate(triples):
            fi, st, ep_s = int(row[0]), int(row[1]), int(row[2])
            mm = self._mmaps[fi]
            if W <= 0:
                out[i] = mm[st:st + L]
                continue
            pre_avail = max(0, st - ep_s)
            pre_use = min(W, pre_avail)
            pad_n = W - pre_use
            if pad_n > 0:
                # 局首不足 warmup_len 时左填充哑帧并将 ep_start=1 置在真实首帧，保证隐态精确归零
                # Left-pad short prefixes and reset GRU via ep_start=1 at the true episode start
                out[i, :pad_n] = mm[ep_s]
                out[i, :pad_n]["ep_start"] = 1
                out[i, :pad_n]["weight"] = 0.0
                out[i, :pad_n]["highlight_flags"] = 0
            out[i, pad_n:] = mm[st - pre_use:st + L]
            if pad_n > 0:
                out[i, pad_n]["ep_start"] = 1
        return out

    def np_batch_to_tensors(
        self,
        batch_np: np.ndarray,
        device: torch.device | str,
        non_blocking: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Convert [B, L] structured AbsSampleV10 array into time-major [L, B, ...] tensors."""
        B, L = batch_np.shape
        b_lb = np.ascontiguousarray(batch_np.T)  # [L, B]
        return {
            "global_f": torch.from_numpy(np.ascontiguousarray(b_lb["global_f"])).to(device, non_blocking=non_blocking),
            "mv_f": torch.from_numpy(np.ascontiguousarray(b_lb["mv_f"])).view(L, B, N_MOVE, D_MOVE).to(device, non_blocking=non_blocking),
            "th_f": torch.from_numpy(np.ascontiguousarray(b_lb["th_f"])).view(L, B, N_THROW, D_THROW).to(device, non_blocking=non_blocking),
            "ml_f": torch.from_numpy(np.ascontiguousarray(b_lb["ml_f"])).view(L, B, N_MELEE, D_MELEE).to(device, non_blocking=non_blocking),
            "da_f": torch.from_numpy(np.ascontiguousarray(b_lb["da_f"])).view(L, B, N_DASH, D_DASH).to(device, non_blocking=non_blocking),
            "opp_prof": torch.from_numpy(np.ascontiguousarray(b_lb["opp_prof"])).to(device, non_blocking=non_blocking),
            "opp_fp_target": torch.from_numpy(np.ascontiguousarray(b_lb["opp_fp_target"])).to(device, non_blocking=non_blocking),
            "anchor_cell": torch.from_numpy(np.ascontiguousarray(b_lb["anchor_cell"])).long().to(device, non_blocking=non_blocking),
            "map_id": torch.from_numpy(np.ascontiguousarray(b_lb["map_id"])).long().to(device, non_blocking=non_blocking),
            "sym": torch.from_numpy(np.ascontiguousarray(b_lb["sym"])).long().to(device, non_blocking=non_blocking),
            "wave_idx": torch.from_numpy(np.ascontiguousarray(b_lb["wave_idx"])).long().clamp(0, MAX_WAVES - 1).to(device, non_blocking=non_blocking),
            "highlight_flags": torch.from_numpy(np.ascontiguousarray(b_lb["highlight_flags"].astype(np.int32))).to(device, non_blocking=non_blocking),
            "act_mask": torch.from_numpy(np.ascontiguousarray(b_lb["act_mask"])).to(device, non_blocking=non_blocking),
            "move_allowed": torch.from_numpy(np.ascontiguousarray(b_lb["move_allowed"])).to(device, non_blocking=non_blocking),
            "target_act": torch.from_numpy(np.ascontiguousarray(b_lb["target_act"])).long().to(device, non_blocking=non_blocking),
            "target_mv": torch.from_numpy(np.ascontiguousarray(b_lb["target_mv"])).long().to(device, non_blocking=non_blocking),
            "target_aim": torch.from_numpy(np.ascontiguousarray(b_lb["target_aim"])).long().to(device, non_blocking=non_blocking),
            "done_prev": torch.from_numpy(np.ascontiguousarray(b_lb["ep_start"])).float().to(device, non_blocking=non_blocking),
            "target_score": torch.from_numpy(np.ascontiguousarray(b_lb["target_score"])).float().to(device, non_blocking=non_blocking),
            "weight": torch.from_numpy(np.ascontiguousarray(b_lb["weight"])).float().to(device, non_blocking=non_blocking),
        }

    def sample_batch(
        self,
        batch_seqs: int,
        device: torch.device | str,
        rng: np.random.Generator | None = None,
        split: str = "train",
        highlight_oversample: float = 0.15,
        min_score: float | None = None,
        balance_files: bool = True,
        non_blocking: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Sample a minibatch of contiguous [W+L, B] sequences with bucket-balanced & highlight-capped sampling."""
        if rng is None:
            rng = np.random.default_rng()
        chunks = self.train_chunks if split == "train" else self.val_chunks
        hi_mask = self.train_hi if split == "train" else self.val_hi
        scores = self.train_scores if split == "train" else self.val_scores
        if len(chunks) == 0:
            raise ValueError(f"AbsorptionBuffer split='{split}' has 0 chunks")

        if min_score is not None:
            elig = np.nonzero((scores >= min_score) | hi_mask)[0]
            if len(elig) == 0:
                elig = np.arange(len(chunks), dtype=np.int64)
        else:
            elig = np.arange(len(chunks), dtype=np.int64)

        hi_elig = elig[hi_mask[elig]]
        n_hi = int(round(batch_seqs * float(highlight_oversample))) if len(hi_elig) > 0 else 0
        n_hi = min(batch_seqs, max(0, n_hi))
        n_reg = batch_seqs - n_hi

        def _pick_balanced(pool_ids: np.ndarray, count: int) -> np.ndarray:
            if count <= 0:
                return np.empty((0,), dtype=np.int64)
            if (not balance_files) or len(self.paths) <= 1:
                return rng.choice(pool_ids, size=count, replace=True)
            # 按文件/流派桶均匀抽样，避免 99% 胜率的单一桶（如 brawler_kick）压倒全池
            # Sample uniformly across bucket files so high-WR single archetypes cannot dominate
            fids = chunks[pool_ids, 0]
            uniq_f = np.unique(fids)
            if len(uniq_f) <= 1:
                return rng.choice(pool_ids, size=count, replace=True)
            by_f = {int(f): pool_ids[fids == f] for f in uniq_f}
            chosen_f = rng.choice(uniq_f, size=count, replace=True)
            out_ids = np.empty((count,), dtype=np.int64)
            for idx_c, f in enumerate(chosen_f):
                arr = by_f[int(f)]
                out_ids[idx_c] = arr[int(rng.integers(0, len(arr)))]
            return out_ids

        picked = []
        if n_hi > 0:
            picked.append(_pick_balanced(hi_elig, n_hi))
        if n_reg > 0:
            picked.append(_pick_balanced(elig, n_reg))
        sel_ids = np.concatenate(picked, axis=0)
        rng.shuffle(sel_ids)

        batch_np = self._gather_np(chunks[sel_ids])
        return self.np_batch_to_tensors(batch_np, device=device, non_blocking=non_blocking)


def anneal_abs_coef(
    step: int,
    total_steps: int,
    coef_start: float = 0.25,
    coef_end: float = 0.03,
    schedule: str = "cosine",
) -> float:
    """Smoothly anneal offline policy absorption coefficient across PPO training progress.
    随训练进度平滑退火策略吸收权重（前期加速吸收高光微操，后期让位纯在线 RL 突破天花板）。
    """
    if total_steps <= 0:
        return float(coef_end)
    frac = min(1.0, max(0.0, float(step) / float(total_steps)))
    if schedule == "linear":
        w = 1.0 - frac
    else:
        w = 0.5 * (1.0 + math.cos(math.pi * frac))
    return float(coef_end + (coef_start - coef_end) * w)


def _masked_cat_kl(ref_logits: torch.Tensor, new_logits: torch.Tensor) -> torch.Tensor:
    """Exact KL(pi_ref || pi_new) over masked logits where illegal entries are <= -1e8."""
    valid = ref_logits > -1e8
    r_safe = torch.where(valid, ref_logits.float(), torch.full_like(ref_logits.float(), -1e9))
    n_safe = torch.where(valid, new_logits.float(), torch.full_like(new_logits.float(), -1e9))
    log_p_ref = F.log_softmax(r_safe, dim=-1)
    log_p_new = F.log_softmax(n_safe, dim=-1)
    p_ref = torch.where(valid, log_p_ref.exp(), torch.zeros_like(log_p_ref))
    kl = (p_ref * (log_p_ref - log_p_new)).sum(dim=-1)
    return kl.clamp_min(0.0)


@torch.no_grad()
def _forward_ref_logits(
    ref_model: StormNetV9FineDyn,
    map_grids_gpu: torch.Tensor,
    batch: dict[str, torch.Tensor],
    is_xla: bool = False,
    max_waves: int = MAX_WAVES,
    warmup_len: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    gf = batch["global_f"]
    L_tot, B = gf.shape[0], gf.shape[1]
    N_tot = L_tot * B
    gids = ((batch["map_id"] * 4 + batch["sym"]) * max_waves + batch["wave_idx"]).reshape(N_tot)
    ac4 = batch["anchor_cell"].reshape(N_tot, 4)
    if is_xla:
        mf, mm = ref_model.compute_map_bank(map_grids_gpu)
        mctx = ref_model.extract_map_ctx(mf, mm, gids, ac4)
    else:
        ug, inv = torch.unique(gids, return_inverse=True)
        mf, mm = ref_model.compute_map_bank(map_grids_gpu[ug])
        mctx = ref_model.extract_map_ctx(mf, mm, inv, ac4)

    if isinstance(ref_model, StormNetV10Absorb):
        _, _, _, logits, _, _, _, _ = ref_model.forward_sequence_v10(
            gf, mctx.view(L_tot, B, -1), batch["mv_f"], batch["th_f"], batch["ml_f"], batch["da_f"],
            batch["opp_prof"], batch["act_mask"], h0=None, s0=None, done_prev_s=batch["done_prev"],
        )
        if warmup_len > 0:
            w = warmup_len * B
            return tuple(x[w:] for x in logits)  # type: ignore[return-value]
        return logits

    # Pure StormNetV9FineDyn reference forward (full sequence so warmup populates h/s cleanly)
    z_f, e_mv, e_th, e_ml, e_da = ref_model.encode_trunk(
        gf.reshape(N_tot, GLOBAL_DIM), mctx,
        batch["mv_f"].reshape(N_tot, N_MOVE, D_MOVE),
        batch["th_f"].reshape(N_tot, N_THROW, D_THROW),
        batch["ml_f"].reshape(N_tot, N_MELEE, D_MELEE),
        batch["da_f"].reshape(N_tot, N_DASH, D_DASH),
    )
    z_seq = z_f.view(L_tot, B, -1)
    u_seq = F.silu(ref_model.dyn_in(z_seq))
    h = torch.zeros((B, DYN_H), device=u_seq.device, dtype=u_seq.dtype)
    s = torch.zeros((B, STYLE_H), device=u_seq.device, dtype=u_seq.dtype)
    h_outs, s_outs = [], []
    dp = batch["done_prev"]
    prof = batch["opp_prof"]
    for t in range(L_tot):
        if t > 0:
            mk = (1.0 - dp[t]).unsqueeze(-1).to(h.dtype)
            h = h * mk
            s = s * mk
        _, h_n = ref_model.dyn_gru(u_seq[t:t + 1], h.unsqueeze(0))
        h = h_n.squeeze(0)
        sx = torch.cat([h, prof[t].to(h.dtype)], dim=-1)
        su = F.silu(ref_model.style_in(sx)).unsqueeze(0)
        _, s_n = ref_model.style_gru(su, s.unsqueeze(0))
        s = s_n.squeeze(0)
        h_outs.append(h); s_outs.append(s)
    h_seq = torch.stack(h_outs, dim=0)
    s_seq = torch.stack(s_outs, dim=0)
    z_dyn = (z_seq + torch.tanh(ref_model.dyn_gate) * ref_model.dyn_out(h_seq)).reshape(N_tot, -1)
    s_norm = ref_model.style_ln(s_seq.reshape(N_tot, STYLE_H))
    logits = ref_model.heads_from_z_fine(z_dyn, s_norm, e_mv, e_th, e_ml, e_da, batch["act_mask"].reshape(N_tot, N_ACT))
    if warmup_len > 0:
        w = warmup_len * B
        return tuple(x[w:] for x in logits)  # type: ignore[return-value]
    return logits


def compute_absorption_loss(
    model: StormNetV10Absorb,
    map_grids_gpu: torch.Tensor,
    batch: dict[str, torch.Tensor],
    abs_coef: float = 0.025,
    ref_model: StormNetV9FineDyn | None = None,
    kl_coef: float = 0.02,
    fp_coef: float = 0.10,
    ent_coef: float = 0.005,
    min_score: float = 0.5,
    awr_beta: float = 1.0,
    adv_threshold: float = 0.0,
    max_awr_weight: float = 3.0,
    max_waves: int = MAX_WAVES,
    is_xla: bool = False,
    warmup_len: int | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute Selective AWR / Filtered BC Offline-to-Online policy absorption loss with GRU warmup & KL anchor.
    选择性策略吸收损失：先用前序 warmup 帧无梯度预热快慢 GRU 隐态（消除中盘全零隐态污染），
    再按折现口径对齐 obs_val 过滤高光/正优势胜局帧，并叠加连续指纹与 KL-to-ref 锚定。
    """
    gf_all = batch["global_f"]
    L_tot, B = gf_all.shape[0], gf_all.shape[1]
    w_len = max(0, L_tot - CHUNK_LEN) if warmup_len is None else max(0, min(int(warmup_len), L_tot - 1))
    L = L_tot - w_len
    N = L * B
    device = gf_all.device

    gids_all = ((batch["map_id"] * 4 + batch["sym"]) * max_waves + batch["wave_idx"]).reshape(L_tot * B)
    ac4_all = batch["anchor_cell"].reshape(L_tot * B, 4)

    # 1. 无梯度预热前 w_len 帧获取中盘真实 (h0, s0)，彻底消除中盘切片零隐态分布偏移
    # Warm up (h0, s0) over the preceding w_len frames without gradients so mid-match chunks match online GRU states
    h0 = None
    s0 = None
    if w_len > 0:
        with torch.no_grad():
            gids_pre = gids_all[:w_len * B]
            ac4_pre = ac4_all[:w_len * B]
            if is_xla:
                mf_p, mm_p = model.compute_map_bank(map_grids_gpu)
                mctx_p = model.extract_map_ctx(mf_p, mm_p, gids_pre, ac4_pre)
            else:
                ug_p, inv_p = torch.unique(gids_pre, return_inverse=True)
                mf_p, mm_p = model.compute_map_bank(map_grids_gpu[ug_p])
                mctx_p = model.extract_map_ctx(mf_p, mm_p, inv_p, ac4_pre)
            _, _, _, _, _, _, h_warm, s_warm = model.forward_sequence_v10(
                gf_all[:w_len], mctx_p.view(w_len, B, -1),
                batch["mv_f"][:w_len], batch["th_f"][:w_len], batch["ml_f"][:w_len], batch["da_f"][:w_len],
                batch["opp_prof"][:w_len], batch["act_mask"][:w_len],
                h0=None, s0=None, done_prev_s=batch["done_prev"][:w_len],
            )
            mk_t0 = (1.0 - batch["done_prev"][w_len]).unsqueeze(-1)
            h0 = (h_warm * mk_t0.to(h_warm.dtype)).detach()
            s0 = (s_warm * mk_t0.to(s_warm.dtype)).detach()

    # 2. 对训练窗口 [w_len:] 计算带梯度前向
    gf = gf_all[w_len:]
    gids = gids_all[w_len * B:]
    ac4 = ac4_all[w_len * B:]
    if is_xla:
        mf, mm = model.compute_map_bank(map_grids_gpu)
        mctx = model.extract_map_ctx(mf, mm, gids, ac4)
    else:
        ug, inv = torch.unique(gids, return_inverse=True)
        mf, mm = model.compute_map_bank(map_grids_gpu[ug])
        mctx = model.extract_map_ctx(mf, mm, inv, ac4)

    z_dyn, _, _, logits, _, opp_fp_pred, _, _ = model.forward_sequence_v10(
        gf, mctx.view(L, B, -1),
        batch["mv_f"][w_len:], batch["th_f"][w_len:], batch["ml_f"][w_len:], batch["da_f"][w_len:],
        batch["opp_prof"][w_len:], batch["act_mask"][w_len:],
        h0=h0, s0=s0, done_prev_s=batch["done_prev"][w_len:],
    )

    t_score = batch["target_score"][w_len:]
    t_hflags = batch["highlight_flags"][w_len:]
    t_weight = batch["weight"][w_len:]
    t_act = batch["target_act"][w_len:]
    t_mv = batch["target_mv"][w_len:]
    t_aim = batch["target_aim"][w_len:]
    t_ma = batch["move_allowed"][w_len:]
    t_fp = batch["opp_fp_target"][w_len:]

    # 折现口径对齐 obs_val（gamma=0.995 典型中盘回报约 0.65x）+ 收紧阈值防平庸帧全通
    # Align offline return to gamma=0.995 discounted obs_val scale & cap AWR weights to avoid noisy amplification
    with torch.no_grad():
        obs_val = model.obs_v2(F.silu(model.obs_v1(z_dyn.detach()))).squeeze(-1).float()
        ret_disc = 0.65 * (2.0 * t_score.reshape(N).float() - 1.0)
        adv = ret_disc - obs_val
        hflags = t_hflags.reshape(N).long()
        is_hi = (hflags & HIGHLIGHT_MASK) != 0
        score_ok = t_score.reshape(N).float() >= float(min_score)
        adv_ok = adv >= float(adv_threshold)
        raw_w = t_weight.reshape(N).float()
        selected = (raw_w > 0.0) & (is_hi | (score_ok & adv_ok))
        awr_mult = torch.exp((adv / max(1e-3, float(awr_beta))).clamp(-1.5, 1.2)).clamp(0.5, float(max_awr_weight))
        awr_mult = torch.where(is_hi, torch.maximum(awr_mult, torch.ones_like(awr_mult)), awr_mult)
        eff_w = torch.where(selected, raw_w * awr_mult, torch.zeros_like(raw_w))

    bc_total, im_stats = model.imitation_loss(
        logits=logits,
        target_act=t_act,
        target_mv=t_mv,
        target_aim=t_aim,
        move_allowed=t_ma,
        weights=eff_w,
        highlight_flags=t_hflags,
        highlight_boost=None,  # replay_to_absorption_v10 已将高光权重编码进 weight，避免二次叠加
        ent_coef=ent_coef,
        fp_coef=0.0,
    )

    # 全有效帧施加连续 8 维对手行为指纹 Smooth-L1 监督，增强慢 GRU OOD 泛化
    valid_all = (t_weight.reshape(N).float() > 0.0).float()
    fp_loss = compute_opp_fp_loss(
        opp_fp_pred.reshape(N, OPP_FP_DIM),
        t_fp.reshape(N, OPP_FP_DIM),
        valid_mask=valid_all,
    )

    # 可选 KL-to-ref 多头锚定，防止吸收离线回放破坏已有在线高段微操
    kl_ref = torch.zeros((), device=device, dtype=torch.float32)
    if ref_model is not None and kl_coef > 0.0:
        r_act, r_mv, r_th, r_ml, r_da = _forward_ref_logits(
            ref_model, map_grids_gpu, batch, is_xla=is_xla, max_waves=max_waves, warmup_len=w_len,
        )
        n_act, n_mv, n_th, n_ml, n_da = logits
        p_ref_act = F.softmax(torch.where(r_act > -1e8, r_act.float(), torch.full_like(r_act.float(), -1e9)), dim=-1)
        ma = t_ma.reshape(N, N_ACT).float()
        kl_act = _masked_cat_kl(r_act, n_act)
        kl_mv = (p_ref_act * ma * _masked_cat_kl(r_mv, n_mv)).sum(dim=-1)
        kl_th = p_ref_act[:, 1] * _masked_cat_kl(r_th, n_th)
        kl_ml = p_ref_act[:, 2] * _masked_cat_kl(r_ml, n_ml)
        kl_da = p_ref_act[:, 3] * _masked_cat_kl(r_da, n_da)
        kl_per_step = kl_act + 0.5 * kl_mv + 0.7 * (kl_th + kl_ml + kl_da)
        kl_ref = (kl_per_step * valid_all).sum() / valid_all.sum().clamp_min(1.0)

    has_sel = (eff_w.sum() > 0.0).float()
    total_loss = float(abs_coef) * (bc_total * has_sel) + float(fp_coef) * fp_loss + float(kl_coef) * kl_ref

    stats = {
        "total_loss": total_loss.detach(),
        "bc_loss": im_stats["bc_loss"],
        "ent_mean": im_stats["ent_mean"],
        "fp_loss": fp_loss.detach(),
        "kl_ref": kl_ref.detach(),
        "act_acc": im_stats["act_acc"],
        "hi_acc": im_stats["hi_acc"],
        "selected_frac": (selected.float().sum() / valid_all.sum().clamp_min(1.0)).detach(),
        "highlight_frac": (is_hi.float().sum() / valid_all.sum().clamp_min(1.0)).detach(),
    }
    return total_loss, stats
