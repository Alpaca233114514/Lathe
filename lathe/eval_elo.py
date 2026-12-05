"""Strict 10ms Official-Arena Unseen-Seed Evaluator + Maximum-Likelihood Bradley-Terry Elo Estimator.
Anchored to verified live ladder ratings: duet793=793.2, live_v6=537.8, astra507=507.5, ref487=487.0, deepseek425=425.2, astra_t=390.0."""
import argparse
import glob
import json
import math
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ANCHOR_ELOS = {
    "duet793": 793.2,
    "live_v6": 537.8,
    "astra507": 507.5,
    "ref487": 487.0,
    "deepseek425": 425.2,
    "astra_t": 390.0,
    "astra11": 180.0,
    "strong": 80.0,
}


def estimate_bt_elo(results_by_opp):
    """Solve 1D Bradley-Terry MLE + Fisher 95% CI against fixed anchor opponents (400 Elo = 10:1 odds)."""
    scale = math.log(10.0) / 400.0
    pairs = []
    for opp, d in results_by_opp.items():
        if opp in ANCHOR_ELOS and d["n"] > 0:
            pairs.append((ANCHOR_ELOS[opp], d["score"], d["n"]))
    if not pairs:
        return 0.0, 999.0

    # Add 1 weak virtual draw against 500 Elo to prevent divergence on 100%/0%
    r = 550.0
    for _ in range(50):
        grad = 0.0
        hess = 0.0
        for ro, s, n in pairs + [(500.0, 0.5, 1)]:
            p = 1.0 / (1.0 + math.exp(-scale * (r - ro)))
            grad += scale * (s - n * p)
            hess += (scale * scale) * n * p * (1.0 - p)
        if hess < 1e-12:
            break
        step = max(-150.0, min(150.0, grad / hess))
        r += step
        if abs(step) < 1e-4:
            break
    se = 1.0 / math.sqrt(max(1e-12, hess))
    return r, 1.96 * se


def compile_candidate(cpp_path: Path, wd: Path) -> Path:
    exe = cpp_path.with_suffix(".eval.bin")
    cmd = (
        f"g++ -std=c++17 -O2 -static -s -ftemplate-depth=128 -fconstexpr-depth=128 "
        f"-fconstexpr-ops-limit=10000000 -fmax-errors=20 -fno-diagnostics-show-caret "
        f"-Werror=return-type -I{wd}/kit {cpp_path} -o {exe}"
    )
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if r.returncode != 0:
        # Fallback without -static if system lacks static libc
        cmd2 = cmd.replace("-static ", "")
        r2 = subprocess.run(cmd2, shell=True, capture_output=True, text=True)
        if r2.returncode != 0:
            raise RuntimeError(f"Compile failed for {cpp_path}:\n{r2.stderr[:1500]}")
    return exe


def eval_bot_strict(label: str, cpp_path: Path, wd: Path, opps, seeds=(901, 902), step_ms=10, workers=None):
    exe = compile_candidate(cpp_path, wd)
    arena = wd / "bin/arena"
    maps = sorted(glob.glob(str(wd / "kit/maps/*.txt")))
    if workers is None:
        # Leave 2 cores headroom so strict 10ms CPU timer is super clean!
        workers = max(2, min(8, (os.cpu_count() or 4) - 2))

    tasks = []
    for opp in opps:
        opp_bin = wd / f"bin/bot_{opp}"
        if not opp_bin.exists():
            continue
        for mp in maps:
            mname = Path(mp).stem
            for sd in seeds:
                tasks.append((opp, mname, mp, sd, 0, str(exe), str(opp_bin)))
                tasks.append((opp, mname, mp, sd, 1, str(opp_bin), str(exe)))

    def _run(t):
        import shutil, tempfile
        opp, mname, mp, sd, seat, b0, b1 = t
        td = tempfile.mkdtemp(prefix="seval_")
        res_path = os.path.join(td, "result.json")
        rep_path = os.path.join(td, "replay.txt")
        try:
            cmd = [
                str(arena), "--mode", "0", "--map", mp, "--seed", str(sd),
                "--step-ms", str(step_ms), "--first-ms", "1000",
                "--match-cpu-ms", "10000", "--match-wall-ms", "35000",
                "--mem-mb", "512", "--stack-mb", "64",
                "--replay", rep_path, "--result", res_path,
                "--bot", b0, "--name", "p0",
                "--bot", b1, "--name", "p1",
            ]
            subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=True)
            data = json.loads(Path(res_path).read_text(encoding="utf-8"))
            winner = int(data.get("winner", -1))
            sc = 1.0 if winner == seat else (0.5 if winner == -1 else 0.0)
            pinfo = data["seats"][seat]
            faults = len(pinfo.get("faults", []))
            max_ms = float(pinfo.get("max_step_ms", 0.0))
            p99_ms = float(pinfo.get("p99_step_ms", 0.0))
            my_cause = 0
            my_blk = 0
            my_rec = 0
            with open(rep_path, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if line.startswith("RESULT "):
                        parts = line.split()
                        if len(parts) >= 5 and int(parts[1]) == seat:
                            my_cause = int(parts[4])
                    elif line.startswith("E "):
                        parts = line.split()
                        if len(parts) >= 4 and int(parts[3]) == seat:
                            if parts[2] == "BLOCK":
                                my_blk += 1
                            elif parts[2] == "RECALL":
                                my_rec += 1
            fall = 1 if (winner != seat and winner != -1 and my_cause == 3) else 0
            return opp, mname, sc, faults, fall, max_ms, p99_ms, my_blk, my_rec
        finally:
            shutil.rmtree(td, ignore_errors=True)

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(_run, tasks))
    dt = time.time() - t0

    by_opp = {}
    by_map = {}
    tot_sc = 0.0
    tot_n = len(rows)
    tot_faults = 0
    tot_falls = 0
    tot_blk = 0
    tot_rec = 0
    worst_ms = 0.0
    for opp, mname, sc, flt, fall, mms, p99, blk, rec in rows:
        tot_sc += sc; tot_faults += flt; tot_falls += fall; tot_blk += blk; tot_rec += rec
        worst_ms = max(worst_ms, mms)
        d = by_opp.setdefault(opp, {"score": 0.0, "n": 0, "falls": 0, "faults": 0})
        d["score"] += sc; d["n"] += 1; d["falls"] += fall; d["faults"] += flt
        dm = by_map.setdefault(mname, {"score": 0.0, "n": 0})
        dm["score"] += sc; dm["n"] += 1

    est_elo, ci95 = estimate_bt_elo(by_opp)
    opp_str = " ".join(f"{o}:{by_opp[o]['score']:.1f}/{by_opp[o]['n']}({100*by_opp[o]['score']/by_opp[o]['n']:.0f}%)" for o in opps if o in by_opp)
    map_str = " ".join(f"{m[:4]}:{100*by_map[m]['score']/by_map[m]['n']:.0f}%" for m in sorted(by_map))
    print(
        f"[eval:{label}] Elo≈{est_elo:.1f}±{ci95:.1f} | {tot_sc:.1f}/{tot_n} ({100*tot_sc/max(1,tot_n):.1f}%) | "
        f"falls={tot_falls} blk={tot_blk} rec={tot_rec} faults={tot_faults} max_ms={worst_ms:.2f} | {dt:.1f}s\n"
        f"  opps: {opp_str}\n"
        f"  maps: {map_str}",
        flush=True,
    )
    return {
        "label": label,
        "elo": est_elo,
        "ci95": ci95,
        "score": tot_sc,
        "n": tot_n,
        "pct": 100.0 * tot_sc / max(1, tot_n),
        "falls": tot_falls,
        "blk": tot_blk,
        "rec": tot_rec,
        "faults": tot_faults,
        "max_ms": worst_ms,
        "by_opp": by_opp,
        "by_map": by_map,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cpp")
    ap.add_argument("--label", default="cand")
    ap.add_argument("--wd", default="/content/storm")
    ap.add_argument("--seeds", default="901,902")
    ap.add_argument("--opps", default="duet793,live_v6,astra507,ref487,deepseek425,astra_t")
    ap.add_argument("--step-ms", type=int, default=10)
    args = ap.parse_args()
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    opps = [x.strip() for x in args.opps.split(",") if x.strip()]
    eval_bot_strict(args.label, Path(args.cpp), Path(args.wd), opps, seeds=seeds, step_ms=args.step_ms)


if __name__ == "__main__":
    main()
