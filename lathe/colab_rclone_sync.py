"""Colab unattended dual-channel checkpoint sync: private-OAuth rclone primary + native Drive fallback.
Colab 无人值守双通道同步器：独享 OAuth rclone 主通道 + 固定原生 Notebook Drive 热备兜底。
"""

from __future__ import annotations

import base64
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable, Optional

RCLONE_COMMON_FLAGS = [
    "--exclude", "*.tmp",
    "--no-traverse",
    "--transfers", "4",
    "--retries", "5",
    "--low-level-retries", "10",
    "--drive-pacer-min-sleep", "200ms",
]


def _is_colab() -> bool:
    try:
        import google.colab  # noqa: F401
        return True
    except ImportError:
        return False


def ensure_rclone_installed() -> None:
    if subprocess.run(["which", "rclone"], capture_output=True).returncode != 0:
        subprocess.run(
            "apt-get -qq update && apt-get -qq install -y rclone",
            shell=True,
            check=True,
        )


def inject_rclone_conf_from_secret(secret_name: str = "RCLONE_CONF_B64") -> Path:
    """Decode base64 rclone.conf from Colab Secrets with 0600 permissions (zero stdout printing).
    从 Colab Secrets 静默解码 rclone.conf 并设 600 权限（严禁打印明文）。
    """
    ensure_rclone_installed()
    from google.colab import userdata

    raw_b64 = userdata.get(secret_name)
    if not raw_b64 or not raw_b64.strip():
        raise RuntimeError(f"Colab Secret '{secret_name}' is empty or notebook access is disabled.")

    conf_path = Path.home() / ".config" / "rclone" / "rclone.conf"
    conf_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = conf_path.with_suffix(".conf.tmp")
    tmp_path.write_bytes(base64.b64decode(raw_b64.strip()))
    os.chmod(tmp_path, 0o600)
    os.replace(tmp_path, conf_path)
    os.chmod(conf_path, 0o600)
    return conf_path


def atomic_copy_file(src: Path, dst: Path) -> None:
    """Copy file atomically via .tmp -> os.replace and verify exact byte size.
    原子拷贝（.tmp -> os.replace）并核验目标与源字节数一致。
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)
    src_size = src.stat().st_size
    dst_size = dst.stat().st_size
    if dst_size != src_size:
        raise IOError(f"Size mismatch after copy: {dst} ({dst_size} != {src_size})")


class DualChannelSyncer:
    """Primary: rclone copy (private OAuth, zero FUSE overhead).
    Fallback: pre-verified native Colab drive.mount('/content/drive') (never force_remount=True).
    主通道用独享 rclone API 零 FUSE 开销同步；备用通道仅在主通道连续失败时原子写入原生挂载盘。
    """

    def __init__(
        self,
        local_dir: str | Path,
        exp_name: str,
        remote_root: str = "gdrive:",
        drive_root_folder_id: str = "1fpY6ZNaG7tCRlU8nLv1WAEJsy3qzsNp1",
        fallback_root: str | Path = "/content/drive/MyDrive/colab_ckpts_fallback",
        enable_drive_fallback: bool = True,
        premount_fallback: bool = True,
    ) -> None:
        self.local_dir = Path(local_dir)
        self.exp_name = exp_name.strip("/")
        rr = remote_root.rstrip("/")
        self.remote_dir = f"{rr}{self.exp_name}" if rr.endswith(":") else f"{rr}/{self.exp_name}"
        self.drive_root_folder_id = (drive_root_folder_id or "").strip()
        self.fallback_dir = Path(fallback_root) / self.exp_name
        self.enable_drive_fallback = enable_drive_fallback
        self.premount_fallback = premount_fallback
        self._drive_mounted = False
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def _root_flags(self) -> list[str]:
        return ["--drive-root-folder-id", self.drive_root_folder_id] if self.drive_root_folder_id else []

    def setup(self, secret_name: str = "RCLONE_CONF_B64") -> None:
        self.local_dir.mkdir(parents=True, exist_ok=True)
        conf_path = Path.home() / ".config" / "rclone" / "rclone.conf"
        ensure_rclone_installed()
        if conf_path.exists() and conf_path.stat().st_size > 0:
            os.chmod(conf_path, 0o600)
        elif _is_colab():
            inject_rclone_conf_from_secret(secret_name=secret_name)
        subprocess.run(
            ["rclone", "mkdir", self.remote_dir, *self._root_flags(), "--retries", "5", "--low-level-retries", "10", "--drive-pacer-min-sleep", "200ms"],
            check=False,
        )
        # Pre-verify native Drive mount while user is present so unattended fallback never blocks on OAuth
        # 启动时预检原生挂载（不加 force_remount=True），确保合盖后若触发兜底不会卡弹窗
        if self.enable_drive_fallback and self.premount_fallback and _is_colab():
            self._ensure_drive_mounted()

    def _ensure_drive_mounted(self) -> bool:
        if not self.enable_drive_fallback or not _is_colab():
            return False
        mount_point = Path("/content/drive")
        if (mount_point / "MyDrive").is_dir():
            self._drive_mounted = True
            return True
        try:
            from google.colab import drive
            # Never pass force_remount=True to preserve native notebook auto-remount eligibility
            # 严禁传 force_remount=True，保留原生笔记本自动重挂资格
            drive.mount("/content/drive")
            self._drive_mounted = (mount_point / "MyDrive").is_dir()
            return self._drive_mounted
        except Exception as exc:
            print(f"[sync] native drive.mount fallback unavailable: {exc}", flush=True)
            return False

    def pull_resume(self) -> dict[str, bool]:
        """Pull latest checkpoints from primary rclone and fallback Drive (newer mtime wins).
        启动前从主通道与备用盘合并拉取断点（按较新 mtime 保留最新版本）。
        """
        status = {"primary": False, "fallback": False}
        res = subprocess.run(
            [
                "rclone", "copy", self.remote_dir, str(self.local_dir),
                *self._root_flags(),
                "--exclude", "*.tmp",
                "--retries", "5",
                "--low-level-retries", "10",
                "--drive-pacer-min-sleep", "200ms",
            ],
            check=False,
        )
        status["primary"] = res.returncode == 0

        if self.enable_drive_fallback and self._ensure_drive_mounted() and self.fallback_dir.is_dir():
            copied = 0
            for src in self.fallback_dir.rglob("*"):
                if not src.is_file() or src.name.endswith(".tmp"):
                    continue
                rel = src.relative_to(self.fallback_dir)
                dst = self.local_dir / rel
                if not dst.exists() or src.stat().st_mtime > dst.stat().st_mtime:
                    atomic_copy_file(src, dst)
                    copied += 1
            status["fallback"] = True
            if copied:
                print(f"[sync] restored {copied} newer file(s) from Drive fallback.", flush=True)
        return status

    def _push_primary(self, attempts: int = 3) -> bool:
        for i in range(1, attempts + 1):
            res = subprocess.run(
                ["rclone", "copy", str(self.local_dir), self.remote_dir, *self._root_flags(), *RCLONE_COMMON_FLAGS],
                check=False,
            )
            if res.returncode == 0:
                return True
            print(f"[sync] rclone push attempt {i}/{attempts} failed (rc={res.returncode})", flush=True)
            if i < attempts:
                time.sleep(5 * i)
        return False

    def _push_fallback(self) -> bool:
        if not self.enable_drive_fallback:
            return False
        if not self._ensure_drive_mounted():
            return False
        try:
            self.fallback_dir.mkdir(parents=True, exist_ok=True)
            copied = 0
            for src in self.local_dir.rglob("*"):
                if not src.is_file() or src.name.endswith(".tmp"):
                    continue
                rel = src.relative_to(self.local_dir)
                dst = self.fallback_dir / rel
                # Skip unchanged files to minimize FUSE writes
                # 跳过大小与 mtime 未变的文件，最大程度减少 FUSE 写入
                if dst.exists():
                    st_s, st_d = src.stat(), dst.stat()
                    if st_s.st_size == st_d.st_size and int(st_s.st_mtime) <= int(st_d.st_mtime):
                        continue
                atomic_copy_file(src, dst)
                copied += 1
            print(f"[sync] fallback Drive atomic copy OK ({copied} file(s) updated).", flush=True)
            return True
        except Exception as exc:
            print(f"[sync] fallback Drive copy FAILED: {exc}", flush=True)
            return False

    def push_once(self, force_mirror_fallback: bool = False) -> dict[str, bool]:
        """Push to primary rclone; trigger Drive fallback automatically if primary fails (or if mirrored).
        默认仅写 rclone 主通道；主通道失败或指定强双写时自动落盘到原生 Drive 兜底。
        """
        with self._lock:
            primary_ok = self._push_primary(attempts=3)
            fallback_ok = False
            if (not primary_ok) or force_mirror_fallback:
                fallback_ok = self._push_fallback()
            return {"primary": primary_ok, "fallback": fallback_ok}

    def start_background(self, interval_sec: int = 900) -> None:
        self._stop_event.clear()

        def _loop() -> None:
            while not self._stop_event.wait(interval_sec):
                self.push_once(force_mirror_fallback=False)

        self._thread = threading.Thread(target=_loop, daemon=True)
        self._thread.start()

    def finalize_and_teardown(self, auto_unassign: bool = True, mirror_fallback_on_final: bool = True) -> dict[str, bool]:
        """Stop background sync, run final primary+fallback sync, flush Drive, and unassign VM.
        停守护线程 → 末次兜底回传 → 刷盘卸载 Drive → 自动销毁运行时止费。
        """
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=60)

        result = self.push_once(force_mirror_fallback=mirror_fallback_on_final)
        print(f"[sync] final sync result: {result}", flush=True)

        if self._drive_mounted and _is_colab():
            try:
                from google.colab import drive
                drive.flush_and_unmount()
                self._drive_mounted = False
                print("[sync] drive.flush_and_unmount() completed.", flush=True)
            except Exception as exc:
                print(f"[sync] drive.flush_and_unmount() warning: {exc}", flush=True)

        if auto_unassign and _is_colab():
            # Unassign unconditionally after final sync attempts to prevent runaway billing
            # 完成末次双通道兜底尝试后自动销卡，避免空转扣费
            from google.colab import runtime
            print("[sync] calling runtime.unassign()...", flush=True)
            runtime.unassign()

        return result


def run_unattended(
    cmd: list[str],
    local_dir: str | Path,
    exp_name: str,
    log_path: str | Path = "/content/train.log",
    sync_interval_sec: int = 900,
    auto_unassign: bool = True,
    pre_hook: Optional[Callable[[], None]] = None,
) -> None:
    """One-call wrapper for single-cell unattended Colab training."""
    syncer = DualChannelSyncer(local_dir=local_dir, exp_name=exp_name)
    syncer.setup()
    syncer.pull_resume()
    syncer.start_background(interval_sec=sync_interval_sec)
    try:
        if pre_hook is not None:
            pre_hook()
        log_file = Path(log_path)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        with log_file.open("a", encoding="utf-8") as lf:
            subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, check=True)
    finally:
        # Copy latest log tail into local_dir before final sync so remote always has logs
        # 末次同步前把训练日志一并拷入 checkpoint 目录回传
        log_file = Path(log_path)
        if log_file.is_file():
            try:
                atomic_copy_file(log_file, Path(local_dir) / log_file.name)
            except Exception:
                pass
        syncer.finalize_and_teardown(
            auto_unassign=auto_unassign,
            mirror_fallback_on_final=True,
        )
