"""Verify integrity, SHA-256, weights_only=True safety, and exact model loading for all Lathe weights."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "lathe"))

from storm_model import StormNet  # noqa: E402
from storm_v8_dyn import StormNetV8Dyn  # noqa: E402
from storm_v9_finedyn import StormNetV9FineDyn  # noqa: E402
from storm_v10_absorb import StormNetV10Absorb  # noqa: E402

ARCH_MAP = {
    "StormNet": StormNet,
    "StormNetV8Dyn": StormNetV8Dyn,
    "StormNetV9FineDyn": StormNetV9FineDyn,
    "StormNetV10Absorb": StormNetV10Absorb,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    manifest_path = REPO_ROOT / "weights" / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = manifest["weights"]
    print(f"Verifying {len(entries)} released weight files from {manifest_path.name}...\n")
    ok_count = 0
    for item in entries:
        fp = REPO_ROOT / "weights" / item["file"]
        assert fp.is_file(), f"Missing weight file: {fp}"
        digest = sha256_file(fp)
        assert digest == item["sha256"], f"SHA-256 mismatch for {item['file']}: got {digest}"
        sd = torch.load(fp, map_location="cpu", weights_only=True)
        assert isinstance(sd, dict), f"Expected state_dict for {item['file']}"
        n_tensors = len(sd)
        n_params = sum(int(t.numel()) for t in sd.values())
        assert n_tensors == item["tensors"], f"{item['file']}: tensors {n_tensors} != {item['tensors']}"
        assert n_params == item["params_total"], f"{item['file']}: params {n_params} != {item['params_total']}"
        for k, t in sd.items():
            assert torch.is_tensor(t), f"{item['file']}: non-tensor key {k}"
            assert torch.isfinite(t).all(), f"{item['file']}: non-finite values in {k}"
        cls = ARCH_MAP[item["arch"]]
        model = cls()
        model.load_state_dict(sd, strict=True)
        ok_count += 1
        print(
            f"  [OK] {item['name']:24s} | {item['arch']:18s} | "
            f"{n_tensors:3d} tensors | {n_params:>7,d} params | {fp.stat().st_size / 1048576:.2f} MiB"
        )
    print(f"\nAll {ok_count}/{len(entries)} weights passed SHA-256, weights_only=True, and strict load checks.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
