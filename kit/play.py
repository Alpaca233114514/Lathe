"""编译 C++17 Bot 和陪练，打一局（或 --sweep / --preflight），输出结果和回放。"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WINDOWS = os.name == "nt"
MACOS = sys.platform == "darwin"
# 只有 Linux 版裁判会按 --mem-mb / --stack-mb 设 RLIMIT_AS / RLIMIT_STACK 并读 /proc 查内存；Windows、macOS 本地不查
MEMORY_CHECKED = sys.platform.startswith("linux")
EXE = ".exe" if WINDOWS else ""
CACHE = ROOT / "runs" / ".build"

# 与线上评测机 linux_worker.py 完全一致的两局固定体检
PREFLIGHT_FIXTURES = (
    {"map_id": "twinlakes", "seed": 11011, "steps": 160, "retire_seat": None},
    {"map_id": "icefloes", "seed": 17171, "steps": 240, "retire_seat": "1@12"},
)


def _retry_win_access(fn, *, retries: int = 6, label: str = ""):
    """Windows Defender 实时扫描刚生成的 .exe 时常短暂报 WinError 5/32，退避重试几次。"""
    delays = (0.2, 0.4, 0.8, 1.2, 1.6, 2.0)
    last_exc: PermissionError | None = None
    for attempt in range(retries + 1):
        try:
            return fn()
        except PermissionError as exc:
            winerr = getattr(exc, "winerror", None)
            if not WINDOWS or winerr not in (5, 32) or attempt >= retries:
                last_exc = exc
                break
            wait = delays[min(attempt, len(delays) - 1)]
            print(f"[Windows 文件短暂被占用，{wait:.1f}s 后重试 ({attempt + 1}/{retries})]{' ' + label if label else ''}",
                  file=sys.stderr, flush=True)
            time.sleep(wait)
    assert last_exc is not None
    if WINDOWS and getattr(last_exc, "winerror", None) in (5, 32):
        raise PermissionError(
            f"{last_exc}\n"
            "提示：Windows Defender 或安全软件正在扫描刚编译的 .exe，导致拒绝访问（WinError 5）。\n"
            f"解决办法：1) 再运行一次命令；2) 在“Windows 安全中心 → 病毒和威胁防护 → 排除项”里添加文件夹：\n"
            f"   {ROOT / 'runs'}"
        ) from last_exc
    raise last_exc


def bot_command(path: Path) -> str:
    command = [f"./{path.as_posix()}"]
    return subprocess.list2cmdline(command) if WINDOWS else shlex.join(command)


def effective_flags(flags: list[str]) -> list[str]:
    if MACOS:
        return [f for f in flags if f != "-static"]
    return list(flags)


def compile_cpp(gxx: str, flags: list[str], source: Path, dest: Path, display_source: str | None = None) -> None:
    rel_src = str(source.relative_to(ROOT))
    rel_dst = str(dest.relative_to(ROOT))
    proc = subprocess.run(
        [gxx, *effective_flags(flags), "-I", ".", rel_src, "-o", rel_dst],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        err = proc.stderr or proc.stdout or f"编译失败，退出码 {proc.returncode}"
        if display_source:
            err = err.replace(rel_src, display_source).replace(rel_src.replace("\\", "/"), display_source)
        print(err.rstrip(), file=sys.stderr)
        raise subprocess.CalledProcessError(proc.returncode, proc.args)


def cached(gxx: str, flags: list[str], source: Path, name: str) -> Path:
    """The referee and sparring bots never change inside one kit: build them once and reuse."""
    eff = effective_flags(flags)
    key = hashlib.sha256(repr((gxx, eff)).encode() + source.read_bytes() + (ROOT / "dart.hpp").read_bytes()).hexdigest()[:12]
    dest = CACHE / f"{name}-{key}{EXE}"
    if not dest.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(f"{dest.stem}.{os.getpid()}.tmp{EXE}")
        compile_cpp(gxx, eff, source, tmp)
        _retry_win_access(lambda: os.replace(tmp, dest), label=dest.name)
    return dest


def resolve_opponent(vs: str, config: dict, gxx: str, flags: list[str], work: Path) -> tuple[Path, str]:
    if vs in config["levels"]:
        return cached(gxx, flags, ROOT / "sparring" / f"{vs}.cpp", "sparring-" + vs), vs
    opp_path = Path(vs).expanduser().resolve()
    if opp_path.is_file():
        dst_cpp = work / "opponent.cpp"
        shutil.copyfile(opp_path, dst_cpp)
        opp_bin = work / ("opponent" + EXE)
        compile_cpp(gxx, flags, dst_cpp, opp_bin, display_source=opp_path.name)
        return opp_bin, opp_path.stem
    raise ValueError(f"--vs 必须是内建陪练（{', '.join(config['levels'])}）或存在的 .cpp 文件路径，收到：{vs}")


def one_game(config: dict, referee: Path, player: Path, sparring: Path, level: str, map_id: str, seed: int, swap: bool,
             *, steps: int | None = None, retire_seat: str | None = None) -> tuple[dict, Path, int]:
    runs = ROOT / "runs"
    run = Path(tempfile.mkdtemp(prefix="duel-", dir=runs)).relative_to(ROOT)
    replay, result = run / "replay.txt", run / "result.json"
    entrants = [(player, "Player"), (sparring, level)]
    if swap:
        entrants.reverse()
    limits = config["limits"]
    command = [
        str(referee), "--mode", "0", "--map", f"maps/{map_id}.txt", "--seed", str(seed),
        "--step-ms", str(config["local_step_ms"]), "--first-ms", str(limits["first_cpu_ms"]),
        "--match-cpu-ms", str(round(limits["match_cpu_limit_sec"] * 1000)),
        "--match-wall-ms", str(round(limits["match_wall_limit_sec"] * 1000)),
        "--mem-mb", str(limits["mem_mb"]), "--stack-mb", str(limits["stack_mb"]),
        "--replay", str(replay), "--result", str(result),
    ]
    if steps is not None:
        command += ["--steps", str(steps)]
    if retire_seat:
        command += ["--retire-seat", retire_seat]
    for program, name in entrants:
        command += ["--bot", bot_command(program.relative_to(ROOT)), "--name", name]
    _retry_win_access(
        lambda: subprocess.run(command, cwd=ROOT, check=True, timeout=limits["match_wall_limit_sec"] + 20),
        label=referee.name,
    )
    summary = json.loads((ROOT / result).read_text(encoding="utf-8"))
    return summary, ROOT / replay, 1 if swap else 0


def fault_kind(fault) -> str:
    """裁判写的是 [第几步, 类型, 说明]；兼容旧格式 {"kind": ...}。"""
    if isinstance(fault, dict):
        return str(fault.get("kind", ""))
    if isinstance(fault, (list, tuple)) and len(fault) > 1:
        return str(fault[1])
    return ""


def local_check(config: dict) -> dict:
    """写进每份 JSON：本地实际用的时限、和线上差在哪。"""
    online = config["limits"]["step_cpu_ms"]
    used = config["local_step_ms"]
    return {
        "step_cpu_ms": used,
        "online_step_cpu_ms": online,
        "same_step_limit_as_online": used == online,
        "memory_stack_checked": MEMORY_CHECKED,
        "online_mem_mb": config["limits"]["mem_mb"],
        "online_stack_mb": config["limits"]["stack_mb"],
    }


def print_local_check(config: dict) -> None:
    lc = local_check(config)
    if not lc["same_step_limit_as_online"]:
        print(f"注意：本地每步时限是 {lc['step_cpu_ms']} 毫秒（--step-ms 指定），线上是 {lc['online_step_cpu_ms']} 毫秒，本地通过不代表线上通过。")
    if not lc["memory_stack_checked"]:
        print(f"注意：本机不是 Linux，本地未检查内存/栈（线上内存 {lc['online_mem_mb']} MB、栈 {lc['online_stack_mb']} MB，超了直接判负）。")


def describe(summary: dict, me: int) -> str:
    winner = summary["winner"]
    head = "平局" if winner == -1 else ("你赢了" if winner == me else "你输了")
    seat = summary["seats"][me]
    text = (
        f"{head}（{summary['steps']} 步，{summary.get('end_reason', '')}）  "
        f"你：第 0 步 {seat.get('first_cpu_ms', 0):.1f} 毫秒，"
        f"之后最慢 {seat.get('max_step_ms', 0):.1f} / p99 {seat.get('p99_step_ms', 0):.1f} 毫秒"
    )
    if seat.get("faults"):
        text += f"  故障 {json.dumps(seat['faults'], ensure_ascii=False)[:300]}"
    if seat.get("retired"):
        text += f"  被结束：{seat.get('retire_reason')}"
    return text


def run_preflight(config: dict, referee: Path, player: Path, weak: Path, as_json: bool) -> None:
    """与线上一致：两局里没被结束（超时 20 次、崩溃、超内存等）且没有非法动作，就算通过。"""
    results = []
    ok = True
    for fx in PREFLIGHT_FIXTURES:
        summary, replay, me = one_game(
            config, referee, player, weak, "weak",
            fx["map_id"], fx["seed"], False,
            steps=fx["steps"], retire_seat=fx["retire_seat"],
        )
        seat = summary["seats"][me]
        bad_action = any(fault_kind(f) == "bad_action" for f in (seat.get("faults") or []))
        passed = not seat.get("retired") and not bad_action
        ok = ok and passed
        item = {
            "map_id": fx["map_id"],
            "seed": fx["seed"],
            "steps": summary["steps"],
            "passed": passed,
            "retired": bool(seat.get("retired")),
            "retire_reason": seat.get("retire_reason"),
            "faults": seat.get("faults") or [],
            "first_cpu_ms": seat.get("first_cpu_ms", 0),
            "max_step_ms": seat.get("max_step_ms", 0),
            "p99_step_ms": seat.get("p99_step_ms", 0),
            "replay": str(replay.relative_to(ROOT)),
            "stderr_head": (seat.get("stderr") or "")[:1000],
        }
        results.append(item)
        if not as_json:
            tag = "通过" if passed else "未通过"
            print(f"[体检 {tag}] {fx['map_id']} seed={fx['seed']}  {describe(summary, me)}  回放 {item['replay']}", flush=True)
    if as_json:
        print(json.dumps({"ok": ok, "local_check": local_check(config), "fixtures": results}, ensure_ascii=False, indent=2))
    else:
        print("体检全部通过！" if ok else "体检未通过，请根据上面的故障与回放排查后再提交。")
    if not ok:
        raise SystemExit(1)


def play() -> None:
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vs", default="weak", help="陪练强度（weak/mid/strong）或另一份 .cpp 源码路径")
    parser.add_argument("--map", choices=config["maps"], default=config["maps"][0], help="地图")
    parser.add_argument("--seed", type=int, default=1, help="地图种子")
    parser.add_argument("--source", type=Path, default=ROOT / "player.cpp", help="选手的 C++17 源码")
    parser.add_argument("--swap", action="store_true", help="让选手坐 1 号位")
    parser.add_argument("--sweep", action="store_true", help="6 张图 × 两个座位各打一局，打印比分")
    parser.add_argument("--seeds", type=int, default=1, help="与 --sweep 合用：每张图连续跑 N 个种子（默认 1）")
    parser.add_argument("--preflight", action="store_true", help="跑与线上一致的两局固定体检")
    parser.add_argument("--steps", type=int, help="可选：限制单局最大步数")
    parser.add_argument("--retire-seat", help="可选：模拟某座位在第 N 步退场（如 1@12）")
    parser.add_argument("--json", action="store_true", help="输出机器可读 JSON")
    parser.add_argument("--step-ms", type=int, default=config["limits"]["step_cpu_ms"],
                        help=f"每步 CPU 时限（毫秒），默认与线上相同 {config['limits']['step_cpu_ms']}；放宽只用于调试，输出会注明")
    parser.add_argument("--strict", action="store_true", help=argparse.SUPPRESS)  # 旧参数：现在默认就按线上时限
    args = parser.parse_args()

    if not 1 <= args.step_ms <= 1000:
        parser.error("--step-ms 必须在 1 到 1000 之间")
    config["local_step_ms"] = args.step_ms
    if not args.json:
        print_local_check(config)
    if not 1 <= args.seed < (1 << 64):
        parser.error("--seed 必须在 1 到 2^64-1 之间")
    if args.seeds < 1 or args.seeds > 100:
        parser.error("--seeds 必须在 1 到 100 之间")
    gxx = shutil.which("g++")
    if not gxx:
        parser.error("找不到 g++，请按 README.md 安装支持 C++17 的 GCC 并加入 PATH")
    source_path = args.source.resolve()
    if not source_path.is_file():
        parser.error(f"找不到源码 {source_path}")
    chars = len(source_path.read_text(encoding="utf-8"))
    if chars > config["limits"]["max_source_chars"] and not args.json:
        print(f"注意：源码 {chars:,} 个字符，超过线上上限 {config['limits']['max_source_chars']:,}，提交会被拒")

    (ROOT / "runs").mkdir(exist_ok=True)
    flags = config["compile_flags"]
    with tempfile.TemporaryDirectory(prefix="build-", dir=ROOT / "runs", ignore_cleanup_errors=True) as work_dir:
        work = Path(work_dir)
        shutil.copyfile(source_path, work / "player.cpp")
        player = work / ("player" + EXE)
        compile_cpp(gxx, flags, work / "player.cpp", player, display_source=source_path.name)
        referee = cached(gxx, ["-std=c++17", "-O2"], ROOT / "arena.cpp", "arena")

        if args.preflight:
            weak = cached(gxx, flags, ROOT / "sparring" / "weak.cpp", "sparring-weak")
            run_preflight(config, referee, player, weak, args.json)
            return

        try:
            sparring, opp_label = resolve_opponent(args.vs, config, gxx, flags, work)
        except ValueError as exc:
            parser.error(str(exc))

        if not args.sweep:
            summary, replay, me = one_game(
                config, referee, player, sparring, opp_label, args.map, args.seed, args.swap,
                steps=args.steps, retire_seat=args.retire_seat,
            )
            if args.json:
                print(json.dumps({
                    "local_check": local_check(config),
                    "opponent": opp_label, "map_id": args.map, "seed": args.seed, "seat": me,
                    "replay": str(replay.relative_to(ROOT)), "summary": summary,
                }, ensure_ascii=False, indent=2))
                return
            print(describe(summary, me))
            if summary["seats"][me].get("stderr"):
                print("你的 stderr（前 10 行）：\n  " + "\n  ".join(summary["seats"][me]["stderr"].splitlines()[:10]))
            print("回放", replay)
            print("在浏览器打开 viewer.html，选择上面的回放文件。")
            return

        score = 0.0
        total_faults = 0
        worst_step_ms = 0.0
        games_out = []
        for s_off in range(args.seeds):
            cur_seed = args.seed + s_off
            for map_id in config["maps"]:
                for swap in (False, True):
                    summary, replay, me = one_game(
                        config, referee, player, sparring, opp_label, map_id, cur_seed, swap,
                        steps=args.steps, retire_seat=args.retire_seat,
                    )
                    w = summary["winner"]
                    pts = 0.5 if w == -1 else float(w == me)
                    score += pts
                    seat = summary["seats"][me]
                    faults = seat.get("faults") or []
                    total_faults += len(faults)
                    worst_step_ms = max(worst_step_ms, float(seat.get("max_step_ms") or 0.0))
                    games_out.append({
                        "map_id": map_id, "seed": cur_seed, "seat": me,
                        "winner": w, "score": pts, "steps": summary["steps"],
                        "end_reason": summary.get("end_reason", ""),
                        "max_step_ms": seat.get("max_step_ms", 0),
                        "p99_step_ms": seat.get("p99_step_ms", 0),
                        "faults": faults, "retired": bool(seat.get("retired")),
                        "stderr_lines": len((seat.get("stderr") or "").splitlines()),
                        "replay": str(replay.relative_to(ROOT)),
                    })
                    if not args.json:
                        print(f"{map_id:<12} seed={cur_seed} 座位 {me}  {describe(summary, me)}  回放 {replay.relative_to(ROOT)}",
                              flush=True)
        games = 2 * len(config["maps"]) * args.seeds
        if args.json:
            print(json.dumps({
                "local_check": local_check(config),
                "opponent": opp_label, "games": games, "score": score,
                "total_faults": total_faults, "worst_step_ms": round(worst_step_ms, 2),
                "results": games_out,
            }, ensure_ascii=False, indent=2))
        else:
            margin = 0.98 / games ** 0.5  # 95% 误差上限 = 1.96 × √(0.5 × 0.5 / 局数)
            print(f"对 {opp_label} 共 {games} 局，得分 {score:g} / {games}（胜 1、平 0.5），得分率 {score / games:.0%}，"
                  f"95% 误差约 ±{margin:.0%}（两版相差小于这个数就分不出好坏，加 --seeds 多打几轮）；"
                  f"累计故障 {total_faults} 次，最慢单步 {worst_step_ms:.1f} 毫秒")


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    try:
        play()
    except (OSError, subprocess.SubprocessError) as exc:
        raise SystemExit(f"对局未完成。{exc}") from exc
