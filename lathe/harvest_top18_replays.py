"""Resumable Top-18 Live Replay Harvester & 8-Dim Behavioral Fingerprint Builder (V10 / Shadow v3).

Features:
  - Strictly resumable & atomic: skips existing replays on disk and atomically flushes
    `manifest_v3.json` + `top18_fingerprints_v3.json` after EVERY single bot, so stopping
    at any second preserves 100% of completed work.
  - Uses the exact same 8-dim behavioral fingerprint schema as `build_opponent_library.py`,
    `replay_to_absorption_v10.cpp`, and `storm_v10_absorb.py`.
  - Respects API rate limits (User-Agent: meow-agent/1, polite delay, retry on transient errors).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

from build_opponent_library import OPP_FP_NAMES, parse_replay_metrics  # noqa: E402

BASE_URL = "https://arena.meowllm.top"
HEADERS = {"User-Agent": "meow-agent/1", "Accept": "application/json, text/plain, */*"}
SELF_BOT_ID = "b_e3fbd0609c87"

# 6 个 Shadow v3 顶流原型桶先验映射（未命中则按实测 8 维指纹自动归桶）
# Prior bucket hints for known Top-18 archetypes; unseen bots fall back to data-driven assignment
BUCKET_HINTS: list[tuple[str, tuple[str, ...]]] = [
    ("sh3_iron_parry",     ("陪练", "我已启动")),
    ("sh3_feint_recall",   ("amakira", "maxiaovivi")),
    ("sh3_tempo_sniper",   ("重铸sol", "weiyi0749", "geminitwins")),
    ("sh3_allround_rl",    ("lite0812", "atlantis", "claude dots", "喵")),
    ("sh3_gatekeeper_570", ("linxin77", "三家姓炉", "redstonemanl", "盘古", "chth1z", "neon-rl", "purrstar", "sariabell", "氖")),
]


def atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(obj, ensure_ascii=False, indent=2).encode("utf-8")
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = text.encode("utf-8")
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def http_get(url: str, timeout: float = 20.0, retries: int = 3) -> bytes:
    last_err: Exception | None = None
    for attempt in range(retries):
        req = urllib.request.Request(url, headers=HEADERS)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            last_err = e
            if e.code == 429:
                wait_s = min(15.0, float(e.headers.get("Retry-After", "5")))
                print(f"  [rate-limit 429] sleeping {wait_s:.1f}s ...", flush=True)
                time.sleep(wait_s)
            elif e.code in (404, 403):
                raise
            else:
                time.sleep(1.5 * (attempt + 1))
        except Exception as e:
            last_err = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"GET failed after {retries} attempts: {url} ({last_err})")


def http_get_json(url: str, timeout: float = 20.0) -> Any:
    return json.loads(http_get(url, timeout=timeout).decode("utf-8"))


def slugify(name: str, bot_id: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9]+", "_", name.lower()).strip("_")
    suffix = bot_id.replace("b_", "")[:6]
    return f"{clean[:18]}_{suffix}" if clean else f"bot_{suffix}"


def assign_initial_bucket(name: str, rank: int) -> str:
    nl = name.lower()
    for bname, pats in BUCKET_HINTS:
        if any(p in nl for p in pats):
            return bname
    return "sh3_allround_rl" if rank <= 11 else "sh3_gatekeeper_570"


def aggregate_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Pool raw replay metrics into exact V10 8-dim behavioral fingerprint and highlight counts.
    汇总原始回放指标为 V10 精确 8 维连续行为指纹与高光微操统计。
    """
    n = len(rows)
    if n == 0:
        return {"games": 0, "fp8": [0.0] * 8, "highlights": {}}
    tot_live = sum(r["live_ticks"] for r in rows)
    tot_close = sum(r["close_ticks"] for r in rows)
    tot_steps = sum(r["ticks"] for r in rows)
    tot_thr = sum(r["throw"] for r in rows)
    tot_sl = sum(r["slash"] for r in rows)
    tot_blk = sum(r["block"] for r in rows)
    tot_cut = sum(r["cut"] for r in rows)
    tot_kk = sum(r["kick"] for r in rows)
    tot_kh = sum(r["kickhit"] for r in rows)
    tot_dsh = sum(r["dash"] for r in rows)
    tot_rec = sum(r["recall"] for r in rows)
    tot_can = sum(r["cancel_int"] for r in rows)
    tot_rko = sum(r["recall_ko"] for r in rows)
    tot_score = sum(float(r.get("score", 0.5)) for r in rows)

    inv100 = 100.0 / max(25.0, float(tot_steps))
    fp8 = [
        round(min(10.0, tot_thr * inv100), 4),
        round(min(10.0, tot_sl * inv100), 4),
        round(min(2.0, tot_blk / max(1.0, float(tot_sl))), 4),
        round(min(2.0, tot_can / max(1.0, float(tot_rec))), 4),
        round(min(10.0, tot_dsh * inv100), 4),
        round(min(10.0, tot_kk * inv100), 4),
        round(min(1.0, tot_close / max(1.0, float(tot_live))), 4),
        round(min(1.0, (tot_steps / max(1, n)) / 800.0), 4),
    ]
    return {
        "games": n,
        "win_rate": round(100.0 * tot_score / n, 1),
        "avg_steps": round(tot_steps / n, 1),
        "fp8": fp8,
        "fp8_dict": {k: v for k, v in zip(OPP_FP_NAMES, fp8)},
        "per_game": {
            "throw": round(tot_thr / n, 3),
            "slash": round(tot_sl / n, 3),
            "block": round(tot_blk / n, 3),
            "cut": round(tot_cut / n, 3),
            "kick": round(tot_kk / n, 3),
            "kickhit": round(tot_kh / n, 3),
            "dash": round(tot_dsh / n, 3),
            "recall": round(tot_rec / n, 3),
            "cancel_int": round(tot_can / n, 3),
            "recall_ko": round(tot_rko / n, 3),
        },
        "highlights": {
            "BLOCK": tot_blk,
            "CANCEL": tot_can,
            "KICKHIT": tot_kh,
            "CUT": tot_cut,
            "RECALL_KO": tot_rko,
            "total": tot_blk + tot_can + tot_kh + tot_cut + tot_rko,
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Resumable Top-18 live replay harvester & V10 fingerprint builder.")
    ap.add_argument("--top-n", type=int, default=18, help="Number of top ladder bots to harvest")
    ap.add_argument("--per-bot", type=int, default=20, help="Target replays per bot")
    ap.add_argument("--out-dir", default="benchmarks/top15_replays_v3", help="Replay output directory")
    ap.add_argument("--fp-out", default="benchmarks/opponent_library/top18_fingerprints_v3.json", help="Fingerprints JSON")
    ap.add_argument("--delay", type=float, default=0.22, help="Polite delay between replay HTTP requests (sec)")
    args = ap.parse_args()

    out_dir = (REPO_ROOT / args.out_dir) if not Path(args.out_dir).is_absolute() else Path(args.out_dir)
    fp_out = (REPO_ROOT / args.fp_out) if not Path(args.fp_out).is_absolute() else Path(args.fp_out)
    manifest_p = out_dir / "manifest_v3.json"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load existing manifest for seamless resume
    existing_entries: dict[str, dict[str, Any]] = {}
    if manifest_p.is_file():
        try:
            old = json.loads(manifest_p.read_text(encoding="utf-8"))
            for item in old.get("replays", []):
                key = f"{item['bot_id']}:{item['match_id']}"
                if (REPO_ROOT / item["path"]).is_file():
                    existing_entries[key] = item
        except Exception as e:
            print(f"[warn] Could not load existing manifest: {e}", flush=True)

    lb = http_get_json(f"{BASE_URL}/api/rank/leaderboard?page_size={max(30, args.top_n + 5)}")
    targets = []
    for e in lb.get("entries", []):
        bid = e.get("bot_id", "")
        if not bid or bid == SELF_BOT_ID:
            continue
        targets.append({
            "rank": int(e.get("rank", 999)),
            "bot_id": bid,
            "name": str(e.get("name", bid)),
            "rating": float(e.get("rating", 0.0)),
            "version_id": str(e.get("active_version_id") or ""),
        })
        if len(targets) >= args.top_n:
            break

    print(f"[harvest] Selected {len(targets)} ladder bots (target {args.per_bot} replays/bot, existing={len(existing_entries)})", flush=True)

    bot_rows: dict[str, list[dict[str, Any]]] = {}
    bot_meta: dict[str, dict[str, Any]] = {}

    def flush_outputs() -> None:
        all_replays = sorted(existing_entries.values(), key=lambda x: (x["bucket"], x["rank"], x["match_id"]))
        # Also create virtual sh3_brawler_kick view referencing highest kick/cut win replays
        brawler_refs = [
            it for it in all_replays
            if it.get("score", 0.0) >= 0.5 and (it.get("kickhit", 0) >= 1 or it.get("cut", 0) >= 1)
        ]
        manifest_obj = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "schema": "top15_replays_v3",
            "total_replays": len(all_replays),
            "brawler_kick_highlight_count": len(brawler_refs),
            "replays": all_replays,
            "brawler_kick_refs": [it["path"] for it in brawler_refs],
        }
        atomic_write_json(manifest_p, manifest_obj)

        # Aggregate per-bot and per-bucket fingerprints
        buckets_rows: dict[str, list[dict[str, Any]]] = {}
        bots_out: dict[str, Any] = {}
        for bid, rows in bot_rows.items():
            bm = bot_meta[bid]
            agg = aggregate_metrics(rows)
            bots_out[bm["slug"]] = {
                "bot_id": bid,
                "name": bm["name"],
                "rank": bm["rank"],
                "rating": bm["rating"],
                "bucket": bm["bucket"],
                **agg,
            }
            buckets_rows.setdefault(bm["bucket"], []).extend(rows)

        # Build sh3_brawler_kick bucket stats from high kick/cut frames across top-18
        brawler_rows = [r for rows in bot_rows.values() for r in rows if r.get("score", 0.0) >= 0.5 and (r["kickhit"] >= 1 or r["cut"] >= 1)]
        if brawler_rows:
            buckets_rows["sh3_brawler_kick"] = brawler_rows

        buckets_out = {bk: aggregate_metrics(rs) for bk, rs in sorted(buckets_rows.items())}
        total_hl = {
            k: sum(v.get("highlights", {}).get(k, 0) for v in bots_out.values())
            for k in ("BLOCK", "CANCEL", "KICKHIT", "CUT", "RECALL_KO", "total")
        }
        fp_obj = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "schema": "v10_opp_fp_8dim",
            "fp_names": list(OPP_FP_NAMES),
            "total_bots": len(bots_out),
            "total_replays": len(all_replays),
            "total_highlights": total_hl,
            "buckets": buckets_out,
            "bots": bots_out,
        }
        atomic_write_json(fp_out, fp_obj)

    for idx, t in enumerate(targets, 1):
        bid = t["bot_id"]
        slug = slugify(t["name"], bid)
        bucket = assign_initial_bucket(t["name"], t["rank"])
        bot_meta[bid] = {**t, "slug": slug, "bucket": bucket}
        bdir = out_dir / bucket / slug
        bdir.mkdir(parents=True, exist_ok=True)

        # Collect already-downloaded replays for this bot
        have_for_bot = [v for k, v in existing_entries.items() if v["bot_id"] == bid and (REPO_ROOT / v["path"]).is_file()]
        seen_mids = {v["match_id"] for v in have_for_bot}
        rows_for_bot: list[dict[str, Any]] = []
        for it in have_for_bot:
            pm = parse_replay_metrics(REPO_ROOT / it["path"], int(it["target_seat"]))
            pm["score"] = float(it.get("score", 0.5))
            rows_for_bot.append(pm)

        need = max(0, args.per_bot - len(have_for_bot))
        downloaded = 0
        if need > 0:
            try:
                ms = http_get_json(f"{BASE_URL}/api/rank/matches?bot_id={bid}&page=1&page_size={min(50, max(30, args.per_bot * 2))}")
                items = ms.get("matches") or ms.get("items") or ms.get("entries") or []
            except Exception as e:
                print(f"  [{idx}/{len(targets)}] WARN matches fetch failed for {t['name']}: {e}", flush=True)
                items = []

            for m in items:
                if downloaded >= need:
                    break
                mid = m.get("match_id")
                if not mid or mid in seen_mids or not m.get("replay_available", True):
                    continue
                seats = m.get("seats") or []
                tseat = None
                tscore = 0.5
                for s_idx, s_info in enumerate(seats):
                    if s_info.get("bot_id") == bid:
                        tseat = int(s_info.get("seat", s_idx))
                        tscore = float(s_info.get("score", 0.5))
                        break
                if tseat is None:
                    continue
                rep_path = bdir / f"{mid}.txt"
                if not rep_path.is_file():
                    try:
                        raw_txt = http_get(f"{BASE_URL}/api/rank/matches/{mid}/replay", timeout=20.0).decode("utf-8", errors="ignore")
                        if "DART-REPLAY" not in raw_txt[:120]:
                            continue
                        atomic_write_text(rep_path, raw_txt)
                        time.sleep(args.delay)
                    except Exception:
                        continue
                pm = parse_replay_metrics(rep_path, tseat)
                pm["score"] = tscore
                rows_for_bot.append(pm)
                rel_p = rep_path.relative_to(REPO_ROOT).as_posix()
                existing_entries[f"{bid}:{mid}"] = {
                    "match_id": mid,
                    "bucket": bucket,
                    "slug": slug,
                    "bot_id": bid,
                    "name": t["name"],
                    "rank": t["rank"],
                    "rating": t["rating"],
                    "target_seat": tseat,
                    "score": tscore,
                    "map_id": str(m.get("map_id", "")),
                    "path": rel_p,
                    "block": pm["block"],
                    "cancel_int": pm["cancel_int"],
                    "kickhit": pm["kickhit"],
                    "cut": pm["cut"],
                    "recall_ko": pm["recall_ko"],
                }
                seen_mids.add(mid)
                downloaded += 1

        bot_rows[bid] = rows_for_bot
        flush_outputs()
        agg = aggregate_metrics(rows_for_bot)
        fp = agg["fp8"]
        hl = agg["highlights"]
        print(
            f"  [{idx:2d}/{len(targets)}] #{t['rank']:2d} {t['name'][:16]:16s} ({t['rating']:5.1f}) [{bucket:18s}] "
            f"n={agg['games']:2d} (+{downloaded:2d}) WR={agg['win_rate']:4.1f}% | "
            f"BLK/SL={fp[2]:.2f} CAN/REC={fp[3]:.2f} DSH={fp[4]:.2f} KK={fp[5]:.2f} | "
            f"HL(B={hl.get('BLOCK',0)} C={hl.get('CANCEL',0)} K={hl.get('KICKHIT',0)} X={hl.get('CUT',0)} R={hl.get('RECALL_KO',0)})",
            flush=True,
        )

    print(f"[harvest] COMPLETE! manifest={manifest_p} fingerprints={fp_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
