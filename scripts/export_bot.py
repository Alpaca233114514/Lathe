"""Export any Lathe V9 FineDyn or V10 Policy Absorption checkpoint to a single-file C++17 bot.

For StormNetV10Absorb weights (119 tensors), automatically performs lossless RepVGG
algebraic folding into the V9 inference graph (zero extra characters, <= 262,144 chars).
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "lathe"))

from export_v9_finedyn_reflex import export_with_reflex  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="Export Lathe V9/V10 PyTorch weights to single-file C++17 bot")
    ap.add_argument("--weights", required=True, help="Path to stripped .pt weight file (or training checkpoint)")
    ap.add_argument("--out", required=True, help="Output single-file .cpp path")
    ap.add_argument("--tag", default="Lathe ApexVortex", help="Banner tag written into generated C++")
    ap.add_argument("--use-ema", action="store_true", help="Prefer 'ema' key when loading full training checkpoints")
    ap.add_argument("--parry-dodge", action="store_true", help="Enable lightweight ExactParryDodge reflex guardrail")
    ap.add_argument("--anti-whiff", action="store_true", help="Enable anti-whiff melee guardrail")
    ap.add_argument("--preflight", action="store_true", help="Run kit/play.py --preflight after export")
    args = ap.parse_args()

    w_path = Path(args.weights)
    if not w_path.is_absolute():
        w_path = REPO_ROOT / w_path
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = REPO_ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n_chars, n_bytes = export_with_reflex(
        w_path,
        out_path,
        use_ema=args.use_ema,
        anti_whiff=args.anti_whiff,
        exact_parry_dodge=args.parry_dodge,
        tag=args.tag,
    )
    print(
        f"Exported {w_path.name} -> {out_path}\n"
        f"  chars={n_chars:,d} / 262,144 | bytes={n_bytes:,d} / 1,048,576"
    )
    assert n_chars <= 262_144 and n_bytes <= 1_048_576, "Exported C++ exceeds dartfu-v3 source limits!"

    if args.preflight:
        rel_out = out_path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
        cmd = [sys.executable, "kit/play.py", "--source", rel_out, "--preflight"]
        print("Running official preflight:", " ".join(cmd))
        r = subprocess.run(cmd, cwd=str(REPO_ROOT))
        return r.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
