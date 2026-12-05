"""Lathe: High-throughput C++17/PyTorch RL & Policy Absorption Framework.

Provides unified access to the four-generation neural policy architecture lineage
(v7 -> v8 DynGRU -> v9 FineDyn -> v10 Policy Absorption), offline-to-online
policy absorption utilities, deterministic C++17 single-file exporters, exact-physics
reflex guardrails, and unbiased strict-10ms gauntlet evaluation.
"""
from __future__ import annotations

import sys
from pathlib import Path

_PKG_DIR = str(Path(__file__).resolve().parent)
if _PKG_DIR not in sys.path:
    sys.path.insert(0, _PKG_DIR)

from storm_model import StormNet  # noqa: E402
from storm_v8_dyn import StormNetV8Dyn  # noqa: E402
from storm_v9_finedyn import StormNetV9FineDyn  # noqa: E402
from storm_v10_absorb import StormNetV10Absorb  # noqa: E402

__all__ = [
    "StormNet",
    "StormNetV8Dyn",
    "StormNetV9FineDyn",
    "StormNetV10Absorb",
]
__version__ = "0.1.0"
