"""Build Lathe C++17 vectorized RL environment, absorption compiler, arena, and sparring plugins (Linux/WSL/Colab)."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def run(cmd: list[str]) -> None:
    print("$", " ".join(cmd))
    subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Build Lathe C++17 binaries")
    ap.add_argument("--cxx", default=os.environ.get("CXX", "g++"), help="C++17 compiler")
    ap.add_argument("--arena-only", action="store_true", help="Only build kit/arena executable (Windows/Linux)")
    args = ap.parse_args()

    bin_dir = REPO_ROOT / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    exe = ".exe" if os.name == "nt" else ""

    run([args.cxx, "-std=c++17", "-O2", "-Ikit", "kit/arena.cpp", "-o", f"bin/arena{exe}"])
    run([args.cxx, "-std=c++17", "-O2", "-Ikit", "-Icpp", "cpp/replay_to_absorption_v10.cpp", "-o", f"bin/replay_to_absorption_v10{exe}"])

    if args.arena_only:
        return 0

    if os.name == "nt":
        print("Note: libstorm_env_v95.so uses POSIX dlopen/OpenMP; build it on Linux / WSL / Colab via `make -C cpp`.")
        return 0

    run([
        args.cxx, "-std=c++17", "-O3", "-shared", "-fPIC", "-fopenmp",
        "-Ikit", "-Icpp", "cpp/storm_env_v95_break600.cpp", "-ldl",
        "-o", "bin/libstorm_env_v95.so",
    ])
    print("Build complete: bin/arena, bin/replay_to_absorption_v10, bin/libstorm_env_v95.so")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
