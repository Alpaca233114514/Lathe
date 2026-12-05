"""Unified CUDA / Colab TPU (torch_xla) / CPU Accelerator Backend for ApexVortex StormRL.
统一加速器后端：一套代码无缝兼容 AutoDL/Colab CUDA GPU、Colab TPU (v5e-1/v6e-1 via torch_xla) 与纯 CPU。

Key design for TPU RL & BC:
  - BC / Shadow cloning defaults to `tpu_full`: static batch shapes (zero tail recompilation),
    no `torch.unique` dynamic shapes, deferred epoch-end metric sync.
  - Online PPO defaults to `tpu_hybrid` (CPU rollout + TPU update): avoids ~200 Host-TPU syncs
    per update for the tiny 0.71M-param StormNet, uploads the whole rollout buffer once, runs
    static-shape XLA PPO updates, and copies 2.8 MB weights back to CPU once per update.
  - Also supports `tpu_full` for PPO so A/B smoke benchmarking on live v5e-1/v6e-1 is 1 flag away.
"""
from __future__ import annotations

import contextlib
import os
import subprocess
from dataclasses import dataclass
from typing import Any, Iterable

import torch
import torch.nn as nn


def _has_tpu_env() -> bool:
    """Fast check for TPU runtime presence without importing heavy modules unnecessarily."""
    if any(os.environ.get(k) for k in ("TPU_NAME", "COLAB_TPU_ADDR", "XRT_TPU_CONFIG")):
        return True
    if os.environ.get("PJRT_DEVICE", "").upper() == "TPU":
        return True
    for dev in ("/dev/accel0", "/dev/vfio/0"):
        if os.path.exists(dev):
            return True
    return False


def _has_native_tpu() -> bool:
    """Detect modern PyTorch PrivateUse1 TorchTPU backend (torch.accelerator -> device(type='tpu'))."""
    try:
        if hasattr(torch, "accelerator") and torch.accelerator.is_available():
            cur = torch.accelerator.current_accelerator()
            return cur is not None and cur.type == "tpu"
    except Exception:
        pass
    return False


def _try_import_xla():
    try:
        import torch_xla  # type: ignore
        try:
            import torch_xla.core.xla_model as xm  # type: ignore
        except Exception:
            xm = None
        return torch_xla, xm
    except Exception:
        return None, None


def is_tpu_available() -> bool:
    """Return True if either native TorchTPU (PrivateUse1) or legacy torch_xla TPU is active."""
    if _has_native_tpu():
        return True
    if not _has_tpu_env():
        return False
    torch_xla, xm = _try_import_xla()
    if torch_xla is None and xm is None:
        return False
    try:
        dev = torch_xla.device() if hasattr(torch_xla, "device") else xm.xla_device()
        return str(dev).startswith("xla")
    except Exception:
        return False


def state_dict_to_cpu(obj: Any, cast_float: bool = False) -> Any:
    """Recursively move tensors in model/optimizer state dicts to CPU for backend-portable checkpoints.
    递归将模型/优化器状态中的张量迁至 CPU，保证 TPU/CUDA/CPU 之间断点无损互通。
    """
    if isinstance(obj, torch.Tensor):
        t = obj.detach().cpu()
        return t.float().clone() if (cast_float and t.is_floating_point()) else t.clone()
    if isinstance(obj, dict):
        return {k: state_dict_to_cpu(v, cast_float=cast_float) for k, v in obj.items()}
    if isinstance(obj, list):
        return [state_dict_to_cpu(v, cast_float=cast_float) for v in obj]
    if isinstance(obj, tuple):
        return tuple(state_dict_to_cpu(v, cast_float=cast_float) for v in obj)
    return obj


def pad_indices_to_multiple(perm: torch.Tensor, mb_size: int) -> torch.Tensor:
    """Pad a 1D index permutation to an exact multiple of mb_size so XLA never recompiles tail batches.
    将 minibatch 索引补齐为 mb_size 的整数倍，杜绝 XLA 因尾批 shape 变化触发重编译。
    """
    n = int(perm.shape[0])
    if n == 0 or mb_size <= 0:
        return perm
    rem = n % mb_size
    if rem == 0:
        return perm
    need = mb_size - rem
    if need <= n:
        pad = perm[:need]
    else:
        reps = (need + n - 1) // n
        pad = perm.repeat(reps)[:need]
    return torch.cat([perm, pad], dim=0)


def detect_hardware_profile(prefer_tpu_rl_mode: str = "tpu_hybrid") -> dict[str, Any]:
    """Inspect current VM (CUDA GPU / Colab TPU / CPU) and return tuned training hyperparameters."""
    cpus = os.cpu_count() or 8
    ram_gb = 0.0
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for ln in fh:
                if ln.startswith("MemTotal:"):
                    ram_gb = int(ln.split()[1]) / (1024.0 * 1024.0)
                    break
    except Exception:
        pass

    # 1. Check CUDA GPU first (avoid importing/triggering torch_tpu when /dev/vfio/0 or TPU env is present)
    if (not _has_tpu_env()) and torch.cuda.is_available():
        try:
            gpu_name = torch.cuda.get_device_name(0)
        except Exception:
            gpu_name = "CUDA"
        low = gpu_name.lower()
        if any(k in low for k in ("h100", "a100", "4090", "l40")):
            return {
                "hw_type": "cuda", "hw_name": gpu_name, "cpus": cpus, "ram_gb": round(ram_gb, 1),
                "ppo_backend": "cuda", "bc_backend": "cuda",
                "n_envs": 384, "rollout_len": 96, "mb_chunks": 384, "ppo_epochs": 4,
                "bc_batch_seqs": 192, "eval_workers": min(12, cpus), "omp_threads": max(4, min(12, cpus)),
            }
        if any(k in low for k in ("l4", "v100", "a10", "3090", "4080")):
            return {
                "hw_type": "cuda", "hw_name": gpu_name, "cpus": cpus, "ram_gb": round(ram_gb, 1),
                "ppo_backend": "cuda", "bc_backend": "cuda",
                "n_envs": 384, "rollout_len": 96, "mb_chunks": 384, "ppo_epochs": 4,
                "bc_batch_seqs": 160, "eval_workers": min(10, cpus), "omp_threads": max(4, min(10, cpus)),
            }
        return {
            "hw_type": "cuda", "hw_name": gpu_name, "cpus": cpus, "ram_gb": round(ram_gb, 1),
            "ppo_backend": "cuda", "bc_backend": "cuda",
            "n_envs": 256, "rollout_len": 96, "mb_chunks": 256, "ppo_epochs": 4,
            "bc_batch_seqs": 128, "eval_workers": min(8, cpus), "omp_threads": max(2, min(8, cpus)),
        }

    # 2. Check Colab / Cloud TPU
    if _has_tpu_env():
        tpu_tag = os.environ.get("TPU_ACCELERATOR_TYPE", "") or os.environ.get("TPU_NAME", "TPU")
        # Keep n_envs & mb_chunks TPU-MXU friendly (multiples of 128) and sized to host vCPU count
        # TPU VM 宿主机核数越多，并行环境数可开得越大；mb_chunks 取 128 的倍数契合 MXU 阵列
        if cpus >= 32:
            n_envs, mb_chunks, bc_bs = 384, 384, 256
        elif cpus >= 16:
            n_envs, mb_chunks, bc_bs = 256, 256, 256
        else:
            n_envs, mb_chunks, bc_bs = 192, 256, 192
        return {
            "hw_type": "tpu", "hw_name": f"TPU({tpu_tag})", "cpus": cpus, "ram_gb": round(ram_gb, 1),
            "ppo_backend": prefer_tpu_rl_mode, "bc_backend": "tpu_full",
            "n_envs": n_envs, "rollout_len": 96, "mb_chunks": mb_chunks, "ppo_epochs": 4,
            "bc_batch_seqs": bc_bs, "eval_workers": max(2, min(14, cpus)),
            "omp_threads": max(2, min(16, cpus)),
        }

    # 3. Pure CPU fallback
    return {
        "hw_type": "cpu", "hw_name": f"CPU({cpus}c)", "cpus": cpus, "ram_gb": round(ram_gb, 1),
        "ppo_backend": "cpu", "bc_backend": "cpu",
        "n_envs": 128 if cpus >= 8 else 64, "rollout_len": 64, "mb_chunks": 128, "ppo_epochs": 3,
        "bc_batch_seqs": 64, "eval_workers": max(2, cpus // 2), "omp_threads": max(2, cpus),
    }


@dataclass
class AcceleratorBackend:
    mode: str                     # cuda | tpu_hybrid | tpu_full | cpu
    train_device: torch.device
    rollout_device: torch.device
    amp_dtype: torch.dtype
    feat_dtype: torch.dtype
    use_autocast: bool
    use_scaler: bool
    device_label: str
    _torch_xla: Any = None
    _xm: Any = None

    @property
    def is_cuda(self) -> bool:
        return self.train_device.type == "cuda"

    @property
    def is_xla(self) -> bool:
        return self.train_device.type in ("xla", "tpu")

    @property
    def is_tpu_native(self) -> bool:
        return self.train_device.type == "tpu"

    @property
    def is_tpu(self) -> bool:
        return self.train_device.type in ("xla", "tpu")

    @property
    def is_cpu(self) -> bool:
        return self.train_device.type == "cpu"

    @property
    def is_hybrid(self) -> bool:
        return self.rollout_device != self.train_device

    @property
    def non_blocking(self) -> bool:
        return self.is_cuda

    def autocast_train(self):
        if not self.use_autocast:
            return contextlib.nullcontext()
        if self.is_cuda:
            return torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=True)
        if self.is_tpu_native:
            return torch.amp.autocast("tpu", dtype=self.amp_dtype, enabled=True)
        if self.is_xla:
            return torch.amp.autocast("xla", dtype=self.amp_dtype, enabled=True)
        return contextlib.nullcontext()

    def autocast_rollout(self):
        if not self.use_autocast:
            return contextlib.nullcontext()
        if self.rollout_device.type in ("cuda", "tpu", "xla"):
            return torch.amp.autocast(self.rollout_device.type, dtype=self.amp_dtype, enabled=True)
        return contextlib.nullcontext()

    def make_scaler(self) -> torch.amp.GradScaler:
        return torch.amp.GradScaler("cuda", enabled=self.use_scaler)

    def make_adamw(self, param_groups: Iterable[dict[str, Any]], **kwargs) -> torch.optim.AdamW:
        return torch.optim.AdamW(param_groups, fused=self.is_cuda, **kwargs)

    def sync(self) -> None:
        """Flush lazy XLA graph or synchronize TorchTPU stream; no-op on CUDA/CPU."""
        if self.is_tpu_native:
            torch.accelerator.synchronize()
            return
        if not self.is_xla:
            return
        if self._torch_xla is not None and hasattr(self._torch_xla, "sync"):
            self._torch_xla.sync()
        elif self._xm is not None:
            self._xm.mark_step()

    def sync_rollout(self) -> None:
        if self.rollout_device.type in ("xla", "tpu"):
            self.sync()

    def optimizer_step(
        self,
        opt: torch.optim.Optimizer,
        scaler: torch.amp.GradScaler,
        model: nn.Module,
        max_grad_norm: float,
    ) -> None:
        """Backend-safe backward-postprocess: unscale (CUDA fp16), grad clip, step, and TPU/XLA sync."""
        if self.use_scaler:
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            scaler.step(opt)
            scaler.update()
        else:
            nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            opt.step()
            if self.is_tpu:
                self.sync()

    def backward_and_step(
        self,
        loss: torch.Tensor,
        opt: torch.optim.Optimizer,
        scaler: torch.amp.GradScaler,
        model: nn.Module,
        max_grad_norm: float,
    ) -> None:
        opt.zero_grad(set_to_none=True)
        if self.use_scaler:
            scaler.scale(loss).backward()
        else:
            loss.backward()
        self.optimizer_step(opt, scaler, model, max_grad_norm)

    def sync_model_to_rollout(self, train_model: nn.Module, rollout_model: nn.Module) -> None:
        """Copy updated weights from TPU training model to CPU rollout mirror once per PPO update."""
        if not self.is_hybrid:
            return
        self.sync()
        sd_cpu = {k: v.detach().cpu().float() for k, v in train_model.state_dict().items()}
        rollout_model.load_state_dict(sd_cpu, strict=True)
        rollout_model.eval()


def _probe_xla_bf16_gru(xla_dev: torch.device, sync_fn) -> bool:
    """Verify whether torch.amp.autocast('xla', dtype=bfloat16) safely handles nn.Linear + nn.GRU.
    实测当前版本 torch_xla 的 bf16 autocast 是否兼容 nn.GRU；不兼容则回退 FP32 参数（TPU MXU 仍原生 bf16 算力）。
    """
    try:
        lin = nn.Linear(8, 8).to(xla_dev)
        gru = nn.GRU(8, 8, batch_first=False).to(xla_dev)
        x = torch.randn(2, 4, 8, device=xla_dev)
        h = torch.zeros(1, 4, 8, device=xla_dev)
        with torch.amp.autocast("xla", dtype=torch.bfloat16, enabled=True):
            y = torch.nn.functional.silu(lin(x))
            out, _ = gru(y, h)
            loss = out.float().pow(2).mean()
        loss.backward()
        sync_fn()
        return True
    except Exception:
        return False


def create_backend(
    mode: str = "auto",
    default_tpu_mode: str = "tpu_hybrid",
    tpu_autocast: bool = False,
) -> AcceleratorBackend:
    """Create a validated AcceleratorBackend.

    Args:
        mode: 'auto' | 'cuda' | 'tpu_hybrid' | 'tpu_full' | 'cpu'
        default_tpu_mode: mode chosen when mode=='auto' and TPU is detected ('tpu_hybrid' for PPO, 'tpu_full' for BC).
        tpu_autocast: if True, probe and enable torch.amp.autocast('xla', bfloat16) on TPU.
            By default False because Cloud TPU v5e/v6e MXU already runs FP32 matmul/conv in native bf16
            automatically without risking nn.GRU dtype mismatches.
    """
    # Always disable Distribution validation to avoid hidden host syncs on XLA/CUDA
    torch.distributions.Distribution.set_default_validate_args(False)

    req = (mode or "auto").strip().lower()
    if req == "tpu":
        req = default_tpu_mode

    if req == "auto":
        if torch.cuda.is_available():
            req = "cuda"
        elif _has_tpu_env():
            req = default_tpu_mode
        else:
            req = "cpu"

    if req == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Requested --backend cuda, but torch.cuda.is_available() is False.")
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        dev = torch.device("cuda")
        use_bf16 = torch.cuda.get_device_capability()[0] >= 8
        amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
        name = torch.cuda.get_device_name(0)
        return AcceleratorBackend(
            mode="cuda",
            train_device=dev,
            rollout_device=dev,
            amp_dtype=amp_dtype,
            feat_dtype=amp_dtype,
            use_autocast=True,
            use_scaler=(not use_bf16),
            device_label=f"CUDA:{name}({'bf16' if use_bf16 else 'fp16'})",
        )

    if req in ("tpu_hybrid", "tpu_full"):
        # 优先支持新版原生 TorchTPU (PrivateUse1: torch.device('tpu'))，兼容旧版 torch_xla
        # Prefer modern native TorchTPU (PrivateUse1) with seamless fallback to legacy torch_xla
        if _has_native_tpu():
            tpu_dev = torch.accelerator.current_accelerator()
            use_ac = bool(tpu_autocast)
            amp_dt = torch.bfloat16 if use_ac else torch.float32
            rollout_dev = torch.device("cpu") if req == "tpu_hybrid" else tpu_dev
            tpu_tag = os.environ.get("TPU_ACCELERATOR_TYPE", "") or os.environ.get("TPU_NAME", "TorchTPU")
            prec_tag = "autocast-bf16" if use_ac else "fp32+mxu-bf16"
            return AcceleratorBackend(
                mode=req,
                train_device=tpu_dev,
                rollout_device=rollout_dev,
                amp_dtype=amp_dt,
                feat_dtype=amp_dt if use_ac else torch.float32,
                use_autocast=use_ac,
                use_scaler=False,
                device_label=f"{req.upper()}:{tpu_tag}({prec_tag})",
            )

        torch_xla, xm = _try_import_xla()
        if torch_xla is None and xm is None:
            raise RuntimeError(
                f"Requested --backend {req}, but neither native TorchTPU nor torch_xla is available."
            )
        if not os.environ.get("PJRT_DEVICE") and _has_tpu_env():
            os.environ["PJRT_DEVICE"] = "TPU"
        xla_dev = torch_xla.device() if (torch_xla is not None and hasattr(torch_xla, "device")) else xm.xla_device()
        sync_fn = (torch_xla.sync if (torch_xla is not None and hasattr(torch_xla, "sync")) else xm.mark_step)

        use_ac = False
        amp_dt = torch.float32
        if tpu_autocast:
            if _probe_xla_bf16_gru(xla_dev, sync_fn):
                use_ac = True
                amp_dt = torch.bfloat16

        rollout_dev = torch.device("cpu") if req == "tpu_hybrid" else xla_dev
        tpu_tag = os.environ.get("TPU_ACCELERATOR_TYPE", "") or os.environ.get("TPU_NAME", "TPU")
        prec_tag = "autocast-bf16" if use_ac else "fp32+mxu-bf16"
        return AcceleratorBackend(
            mode=req,
            train_device=xla_dev,
            rollout_device=rollout_dev,
            amp_dtype=amp_dt,
            feat_dtype=amp_dt if use_ac else torch.float32,
            use_autocast=use_ac,
            use_scaler=False,
            device_label=f"{req.upper()}:{tpu_tag}({prec_tag})",
            _torch_xla=torch_xla,
            _xm=xm,
        )

    if req == "cpu":
        dev = torch.device("cpu")
        cpus = os.cpu_count() or 4
        return AcceleratorBackend(
            mode="cpu",
            train_device=dev,
            rollout_device=dev,
            amp_dtype=torch.float32,
            feat_dtype=torch.float32,
            use_autocast=False,
            use_scaler=False,
            device_label=f"CPU({cpus}c,fp32)",
        )

    raise ValueError(f"Unknown backend mode: {mode!r} (choose auto|cuda|tpu|tpu_hybrid|tpu_full|cpu)")
