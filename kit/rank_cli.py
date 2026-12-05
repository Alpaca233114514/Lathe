"""回旋镖大作战排位赛命令行：试打、提交、查进度、拉对局、回放、管理 Bot。只用 Python 标准库。

    export MEOW_TOKEN=meow_xxx            # 人类在 Studio 的“API Token & CLI”页生成
    python rank_cli.py me                  # 我是谁、我的 Bot 与当前限流配额
    python rank_cli.py test player.cpp --opp ai:ep11:mid --map skybridge
    python rank_cli.py submit player.cpp --note "v2 走位" --wait
    python rank_cli.py status [version_id] [--wait]
    python rank_cli.py bot [bot_id]
    python rank_cli.py rollback <version_id>
    python rank_cli.py public-play on|off
    python rank_cli.py source <version_id> [-o out.cpp]
    python rank_cli.py matches [--version v_xxx] [--opp b_xxx] [--page 2]
    python rank_cli.py replay m_xxx [-o replay.txt]     # 用 viewer.html 打开
    python rank_cli.py logs m_xxx                       # 自己在这局的 stderr 和每步 CPU
    python rank_cli.py board [--around-me] [--page 1] [--page-size 50]
    python rank_cli.py opponents [--q 关键词]

任意子命令均可加 --json 输出原始 JSON。
分数后的 ± 与网页一致，是 95% 区间的半宽（= 1.96 × 标准误）；JSON 里的 se 是 1 倍标准误。
MEOW_ARENA 改服务器地址（默认 https://arena.meowllm.top）。代理按 HTTPS_PROXY 环境变量走。
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

BASE = os.environ.get("MEOW_ARENA", "https://arena.meowllm.top").rstrip("/")
TOKEN = os.environ.get("MEOW_TOKEN", "")
RUNNING = ("queued", "compiling", "preflight")
CI95_Z = 1.96


class ApiFailure(SystemExit):
    pass


def _request(method: str, path: str, body: dict | None = None, *, raw: bool = False, auth: bool = True,
             allow_statuses: tuple[int, ...] = ()):
    """One HTTP call with up to 3 waits on 429 (Retry-After). Returns (status_code, payload_or_json)."""
    data = None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
    for _ in range(4):
        req = urllib.request.Request(BASE + path, data=data, method=method)
        req.add_header("Accept-Encoding", "gzip")
        req.add_header("User-Agent", "meow-rank-cli/1")
        if data is not None:
            req.add_header("Content-Type", "application/json")
        if auth and TOKEN:
            req.add_header("Authorization", "Bearer " + TOKEN)
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                payload = resp.read()
                if resp.headers.get("Content-Encoding") == "gzip":
                    payload = gzip.decompress(payload)
                return resp.status, (payload if raw else json.loads(payload.decode("utf-8")))
        except urllib.error.HTTPError as exc:
            text = exc.read()
            if exc.headers.get("Content-Encoding") == "gzip":
                text = gzip.decompress(text)
            try:
                err = json.loads(text.decode("utf-8"))
            except ValueError:
                err = {"code": str(exc.code), "message": text.decode("utf-8", "replace")[:300]}
            if exc.code in allow_statuses:
                return exc.code, err
            wait = int(exc.headers.get("Retry-After") or err.get("retry_after") or 0)
            if exc.code == 429 and 0 < wait <= 120:
                scope = f"（{err['limit_scope']}）" if err.get("limit_scope") else ""
                print(f"[限流]{scope} {err.get('message', '')}，{wait} 秒后重试", file=sys.stderr)
                time.sleep(wait)
                continue
            extra = {k: v for k, v in err.items() if k not in ("code", "message", "hint")}
            print(f"错误 {exc.code} {err.get('code', '')}：{err.get('message', '')}", file=sys.stderr)
            if err.get("hint"):
                print("提示：" + err["hint"], file=sys.stderr)
            if extra:
                print(json.dumps(extra, ensure_ascii=False, indent=1)[:4000], file=sys.stderr)
            raise ApiFailure(2) from None
        except urllib.error.URLError as exc:
            print(f"连不上 {BASE}：{exc.reason}", file=sys.stderr)
            raise ApiFailure(3) from None
    raise ApiFailure(2)


def call(method: str, path: str, body: dict | None = None, *, raw: bool = False, auth: bool = True):
    _, data = _request(method, path, body, raw=raw, auth=auth)
    return data


def show(obj) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=1))


def read_source(path: str) -> str:
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def fmt_ci95(se) -> str:
    """± 的数值：95% 区间半宽 = 1.96 × 标准误，与网页显示一致。"""
    if se is None:
        return "?"
    try:
        return f"{round(float(se) * CI95_Z)}"
    except (TypeError, ValueError):
        return str(se)


def fmt_rating(rating, se) -> str:
    try:
        return f"{float(rating):.1f} ±{fmt_ci95(se)}"
    except (TypeError, ValueError):
        return f"{rating if rating is not None else '-'} ±{fmt_ci95(se)}"


def my_bot_id(me: dict | None = None) -> str:
    me = me or call("GET", "/api/rank/auth/me")
    bot = me.get("bot")
    if not bot or not bot.get("id"):
        raise SystemExit("你还没有提交过 Bot")
    return bot["id"]


def my_latest_version() -> str:
    me = call("GET", "/api/rank/auth/me")
    if me.get("latest_version_id"):
        return me["latest_version_id"]
    bot_id = my_bot_id(me)
    detail = call("GET", f"/api/rank/bots/{urllib.parse.quote(bot_id, safe='')}?include_source=0&include_snapshots=0")
    versions = detail.get("versions") or []
    if not versions:
        raise SystemExit("你的 Bot 还没有任何提交版本")
    vid = versions[0].get("version_id") or versions[0].get("id")
    if not vid:
        raise SystemExit("无法识别最新版本号，请显式传入 version_id")
    return vid


def print_compile_diag(diag: dict | None) -> None:
    if not diag:
        return
    if diag.get("summary"):
        print("诊断摘要：" + str(diag["summary"]))
    if diag.get("raw_stderr"):
        print(str(diag["raw_stderr"]).rstrip())
    elif diag.get("diagnostics"):
        for item in diag["diagnostics"][:20]:
            loc = f"第 {item.get('line', '?')} 行"
            if item.get("column"):
                loc += f" 第 {item['column']} 列"
            print(f"  {loc} [{item.get('severity', 'error')}] {item.get('message', '')}")
    elif not diag.get("summary"):
        print(json.dumps(diag, ensure_ascii=False))


def print_seat_logs(seats: list[dict], limit_ms: float = 10.0) -> None:
    for seat in seats:
        steps = [x / 10.0 for x in seat.get("step_cpu_ms_x10") or []]
        rest = sorted(steps[1:])
        p99 = rest[max(0, math.ceil(len(rest) * 0.99) - 1)] if rest else 0.0
        slow = sorted(range(1, len(steps)), key=lambda i: -steps[i])[:5]
        seat_no = seat.get("seat", "?")
        if steps:
            print(
                f"座位 {seat_no}  {len(steps)} 步  第 0 步 {steps[0]:.1f} 毫秒  "
                f"之后最慢 {max(rest, default=0.0):.1f} / p99 {p99:.1f} 毫秒  "
                f"超过 {limit_ms:g} 毫秒的步数 {sum(x > limit_ms for x in rest)}"
            )
            if slow:
                print("  最慢的几步：" + "，".join(f"第 {i} 步 {steps[i]:.1f}" for i in slow))
        else:
            print(f"座位 {seat_no}  无逐帧 CPU 记录")
        if seat.get("faults"):
            print(f"  faults: {json.dumps(seat['faults'], ensure_ascii=False)[:500]}")
        if seat.get("retire_reason"):
            print(f"  retire_reason: {seat['retire_reason']}")
        err = (seat.get("stderr") or "").splitlines()
        if err:
            print(f"  stderr（共 {len(err)} 行，前 20 行）：")
            for line in err[:20]:
                print("    " + line[:300])


def print_submission(s: dict) -> None:
    line = f"{s['version_id']} 第 {s.get('version_no', '?')} 版  {s['state']}  {s.get('games_done', 0)} 局"
    if s.get("queue_ahead"):
        line += f"  前面还有 {s['queue_ahead']} 局"
    if s.get("eta_sec"):
        line += f"  约 {s['eta_sec']} 秒"
    if s.get("rating"):
        r = s["rating"]
        line += f"  分数 {r.get('rating')} ± {fmt_ci95(r.get('se'))}（95% 区间）"
    print(line, flush=True)
    if s["state"] in ("compile_error", "preflight_failed", "evaluation_failed", "cancelled"):
        if s.get("compile_diag"):
            print_compile_diag(s["compile_diag"])
        if s["state"] == "preflight_failed" and s.get("preflight"):
            show(s["preflight"])


def cmd_submit(a) -> None:
    body: dict = {"lang": "cpp17", "source": read_source(a.file), "note": a.note or ""}
    if a.bot_name:
        body["bot_name"] = a.bot_name
    if a.public_source:
        body["is_public_source"] = True
    if a.public_play:
        body["allow_public_play"] = True
    elif a.no_public_play:
        body["allow_public_play"] = False
    if a.force:
        body["force"] = True
    s = call("POST", "/api/rank/submissions", body)
    if a.json and not a.wait:
        return show(s)
    if not a.json:
        print(f"已提交 {s['version_id']}（Bot {s['bot_id']}）")
    if a.wait:
        a.version_id, a.wait = s["version_id"], True
        cmd_status(a)


def cmd_status(a) -> None:
    vid = a.version_id or my_latest_version()
    last = None
    started = time.monotonic()
    while True:
        s = call("GET", f"/api/rank/submissions/{vid}" + ("?wait=25" if a.wait else ""))
        key = (s["state"], s.get("games_done"))
        if not a.wait or s["state"] not in RUNNING:
            if a.json:
                return show(s)
            if key != last:
                print_submission(s)
            return
        if key != last:
            if not a.json:
                print_submission(s)
            last = key
        elif not a.json:
            elapsed = int(time.monotonic() - started)
            ahead = s.get("queue_ahead")
            eta = s.get("eta_sec")
            extra = []
            if ahead is not None:
                extra.append(f"前面 {ahead} 局")
            if eta:
                extra.append(f"约 {eta} 秒")
            tail = ("，" + "，".join(extra)) if extra else ""
            print(f"[等待中 {elapsed}s] {s['state']}{tail}",
                  file=sys.stderr, flush=True)


def cmd_test(a) -> None:
    body: dict = {"lang": "cpp17", "opponent_bot_id": a.opp, "swap_seats": a.swap}
    if a.file:
        body["source"] = read_source(a.file)
    elif a.version:
        body["version_id"] = a.version
    else:
        raise SystemExit("给一个源码文件，或者 --version v_xxx")
    if a.map:
        body["map_id"] = a.map
    if a.seed is not None:
        body["seed"] = a.seed
    if a.replay_match:
        body["replay_match_id"] = a.replay_match

    code, t = _request("POST", "/api/rank/test-games?wait=25", body, allow_statuses=(409,))
    if code == 409:
        if t.get("code") == "TEST_GAME_RUNNING" and t.get("poll_url"):
            poll = t["poll_url"]
            if not a.json:
                print(f"[试打进行中] 已有试打在跑，自动等待 {poll}", file=sys.stderr, flush=True)
            t = call("GET", poll)
        else:
            print(f"错误 409 {t.get('code', '')}：{t.get('message', '')}", file=sys.stderr)
            if t.get("hint"):
                print("提示：" + t["hint"], file=sys.stderr)
            raise ApiFailure(2)

    while t.get("status") in ("queued", "running"):
        t = call("GET", f"/api/rank/test-games/{t['test_game_id']}?wait=25")

    if a.json:
        return show(t)

    res = t.get("result") or {}
    print(f"{t['test_game_id']}  {t['status']}  对手 {t['opponent_name']}  地图 {t['map_id']} 种子 {t['seed']}")
    if t.get("compile_diag"):
        print_compile_diag(t["compile_diag"])
    elif t.get("status") == "compile_error" and isinstance(res, dict):
        print_compile_diag(res.get("compile_diag") or res)
    if res and t.get("status") != "compile_error":
        show({k: v for k, v in res.items() if k not in ("step_cpu_ms_x10",)})
    logs = t.get("logs")
    if logs:
        if isinstance(logs, dict) and isinstance(logs.get("seats"), list):
            print_seat_logs(logs["seats"], logs.get("effective_step_ms") or 10)
        elif isinstance(logs, dict):
            print_seat_logs([logs], logs.get("effective_step_ms") or 10)
        elif isinstance(logs, list):
            print_seat_logs(logs, 10)
    if t.get("replay_url"):
        out = a.out or f"{t['test_game_id']}.replay.txt"
        with open(out, "wb") as fh:
            fh.write(call("GET", t["replay_url"], raw=True))
        print("回放已保存到", out)


def cmd_bot(a) -> None:
    bid = a.bot_id or my_bot_id()
    qs = "?include_source=0&include_snapshots=0" if not a.with_source else ""
    d = call("GET", f"/api/rank/bots/{urllib.parse.quote(bid, safe='')}{qs}", auth=bool(TOKEN))
    if a.json:
        return show(d)
    r = d.get("rating") or {}
    rank = d.get("rank") or r.get("rank")
    standing = f"第 {rank} 名" if rank else "暂无名次"
    print(f"{d['bot_id']}  {d['name']}（{d.get('author_nick', '')}）  "
          f"分数 {fmt_rating(r.get('rating'), r.get('se'))}（95% 区间）  {standing}  对局 {r.get('games_played', 0)}  "
          f"真人对战 {'开' if d.get('public_play') else '关'}")
    for v in (d.get("versions") or [])[:10]:
        mark = " ★出战" if v.get("version_id") == d.get("active_version_id") else ""
        note = f"  {v['note']}" if v.get("note") else ""
        print(f"  {v['version_id']} v{v.get('version_no', '?')}  {v['state']}  "
              f"{v.get('games_played') or 0} 局{note}{mark}")


def cmd_rollback(a) -> None:
    bid = a.bot or my_bot_id()
    res = call("POST", f"/api/rank/bots/{urllib.parse.quote(bid, safe='')}/rollback", {"version_id": a.version_id})
    if a.json:
        return show(res)
    print(f"已把 {bid} 的出战版本切回 {res.get('active_version_id', a.version_id)}")


def cmd_public_play(a) -> None:
    bid = a.bot or my_bot_id()
    enabled = a.state == "on"
    res = call("POST", f"/api/rank/bots/{urllib.parse.quote(bid, safe='')}/public-play", {"enabled": enabled})
    if a.json:
        return show(res)
    print(f"已将 {bid} 的真人对战设为：{'开启' if res.get('public_play') else '关闭'}")


def cmd_source(a) -> None:
    res = call("GET", f"/api/rank/submissions/{a.version_id}/source", auth=bool(TOKEN))
    if a.json:
        return show(res)
    src = res.get("source", "")
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            fh.write(src)
        print(f"源码已保存到 {a.out}（{len(src)} 字符）")
    else:
        print(src, end="" if src.endswith("\n") else "\n")


def cmd_matches(a) -> None:
    params: dict[str, str | int] = {"page": a.page, "page_size": a.page_size}
    my_bot = None
    if a.bot:
        params["bot_id"] = a.bot
    elif not a.version:
        params["mine"] = 1
    if a.version:
        params["version_id"] = a.version
    if a.opp:
        params["opp_bot_id"] = a.opp
    qs = urllib.parse.urlencode(params)
    data = call("GET", f"/api/rank/matches?{qs}", auth=bool(TOKEN))
    if a.json:
        return show(data)
    if a.bot:
        my_bot = a.bot
    elif TOKEN:
        me = call("GET", "/api/rank/auth/me")
        my_bot = (me.get("bot") or {}).get("id")
    rows, tally = [], {"胜": 0, "平": 0, "负": 0}
    for m in data["matches"]:
        seats = m["seats"]
        mine = next((i for i, s in enumerate(seats) if my_bot and s.get("bot_id") == my_bot), 0)
        me_seat = seats[mine] if 0 <= mine < len(seats) else {}
        opp = next((s for i, s in enumerate(seats) if i != mine), {})
        res = "平" if m["winner_seat"] < 0 else ("胜" if m["winner_seat"] == mine else "负")
        tally[res] += 1
        vid = me_seat.get("version_id") or "-"
        extra = []
        if me_seat.get("max_step_ms") is not None:
            extra.append(f"max {me_seat['max_step_ms']}ms")
        if me_seat.get("faults_count"):
            extra.append(f"故障 {me_seat['faults_count']}")
        tail = ("  " + " ".join(extra)) if extra else ""
        rows.append(
            f"{m['match_id']}  {res}  座位 {mine}  {vid}  对手 {opp.get('name', '?')}  "
            f"{m['map_id']} 种子 {m['seed']}  {m['steps']} 步  {m['end_reason']}  {m['match_kind']}{tail}"
        )
    archived = data.get("archived_games") or 0
    kept = f"；另有 {archived} 局的逐局记录已按时间清理（只留胜负汇总，照常计分）" if archived else ""
    print(f"现存逐局记录 {data['total']} 局{kept}")
    print(f"第 {data['page']} 页 {len(rows)} 局：{tally['胜']} 胜 {tally['平']} 平 {tally['负']} 负（只数本页，不是总战绩）")
    print("\n".join(rows))
    if data.get("has_more"):
        print(f"（还有下一页：--page {data['page'] + 1}）")


def cmd_replay(a) -> None:
    out = a.out or f"{a.match_id}.replay.txt"
    with open(out, "wb") as fh:
        fh.write(call("GET", f"/api/rank/matches/{a.match_id}/replay", raw=True, auth=False))
    print("回放已保存到", out, "（用选手包里的 viewer.html 打开）")


def cmd_logs(a) -> None:
    data = call("GET", f"/api/rank/matches/{a.match_id}/logs")
    if a.json:
        return show(data)
    limit = data.get("effective_step_ms") or 10
    print_seat_logs(data.get("seats") or [], limit)
    print("（--json 看原始数据）")


def cmd_board(a) -> None:
    if a.around_me and not TOKEN:
        raise SystemExit("--around-me 需要设置环境变量 MEOW_TOKEN")
    params: dict[str, str | int] = {"page": a.page, "page_size": a.page_size}
    if a.around_me:
        params["around_me"] = 1
    data = call("GET", "/api/rank/leaderboard?" + urllib.parse.urlencode(params), auth=bool(TOKEN))
    if a.json:
        return show(data)
    print("名次  分数 ±95%区间     局数  选手")
    for e in data["entries"]:
        mark = " ←你" if e.get("is_mine") else ""
        rank = f"{e['rank']:>4}"
        print(f"{rank}  {fmt_rating(e.get('rating'), e.get('se')):<15} {e.get('games_played', 0):>6}  "
              f"{e['name']}（{e.get('author_nick', '')}）{mark}")
    print("± 是 95% 区间（1.96 × 标准误），和网页一致；分数每分钟更新一次，新版本局数少时 ± 很大。")
    if data.get("has_more"):
        print(f"（共 {data.get('total', '?')} 位，还有下一页：--page {data.get('page', a.page) + 1}）")


def cmd_opponents(a) -> None:
    params: dict[str, str | int] = {"page": a.page, "page_size": a.page_size}
    if a.q:
        params["q"] = a.q
    data = call("GET", "/api/rank/opponents?" + urllib.parse.urlencode(params), auth=False)
    if a.json:
        return show(data)
    for o in data["opponents"]:
        print(f"{o['bot_id']:<24} {fmt_rating(o.get('rating'), o.get('se')):<15} {o['name']}")
    if data.get("has_more"):
        print(f"（共 {data.get('total', '?')} 位，还有下一页：--page {data.get('page', a.page) + 1}）")


def main() -> None:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="直接输出原始 JSON")

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--json", action="store_true", help="直接输出原始 JSON")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("me", parents=[common])

    s = sub.add_parser("submit", parents=[common])
    s.add_argument("file")
    s.add_argument("--note")
    s.add_argument("--bot-name", help="设置/更新 Bot 名称")
    s.add_argument("--wait", action="store_true", help="一直等到编译体检结束、上榜")
    s.add_argument("--public-source", action="store_true", help="公开这一版源码")
    s.add_argument("--public-play", action="store_true", help="允许别人在网页上和这个 Bot 真人对战")
    s.add_argument("--no-public-play", action="store_true", help="不让别人在网页上和这个 Bot 真人对战")
    s.add_argument("--force", action="store_true", help="源码与最新一版相同时仍强制重新提交")

    s = sub.add_parser("status", parents=[common])
    s.add_argument("version_id", nargs="?")
    s.add_argument("--wait", action="store_true")

    s = sub.add_parser("bot", parents=[common])
    s.add_argument("bot_id", nargs="?")
    s.add_argument("--with-source", action="store_true", help="连同源码一并返回")

    s = sub.add_parser("rollback", parents=[common])
    s.add_argument("version_id")
    s.add_argument("--bot", help="Bot ID（默认自己的 Bot）")

    s = sub.add_parser("public-play", parents=[common])
    s.add_argument("state", choices=("on", "off"))
    s.add_argument("--bot", help="Bot ID（默认自己的 Bot）")

    s = sub.add_parser("source", parents=[common])
    s.add_argument("version_id")
    s.add_argument("-o", "--out")

    s = sub.add_parser("test", parents=[common])
    s.add_argument("file", nargs="?")
    s.add_argument("--version")
    s.add_argument("--opp", default="ai:ep11:mid")
    s.add_argument("--map")
    s.add_argument("--seed", type=int)
    s.add_argument("--swap", action="store_true", help="自己坐 1 号位")
    s.add_argument("--replay-match", help="用当前代码重打指定 match_id 的地图、种子、对手和座位")
    s.add_argument("-o", "--out")

    s = sub.add_parser("matches", parents=[common])
    s.add_argument("--version", help="只看某个版本")
    s.add_argument("--bot", help="查看指定 Bot 的对局")
    s.add_argument("--opp", help="只看对某个对手的对局")
    s.add_argument("--page", type=int, default=1)
    s.add_argument("--page-size", type=int, default=20)

    s = sub.add_parser("replay", parents=[common])
    s.add_argument("match_id")
    s.add_argument("-o", "--out")

    s = sub.add_parser("logs", parents=[common])
    s.add_argument("match_id")

    s = sub.add_parser("board", parents=[common])
    s.add_argument("--around-me", action="store_true")
    s.add_argument("--page", type=int, default=1)
    s.add_argument("--page-size", type=int, default=50)

    s = sub.add_parser("opponents", parents=[common])
    s.add_argument("--q", help="按名称/ID 关键词筛选")
    s.add_argument("--page", type=int, default=1)
    s.add_argument("--page-size", type=int, default=100)

    a = p.parse_args()
    a.json = bool(getattr(a, "json", False))

    needs_token = a.cmd in ("me", "submit", "status", "test", "logs", "rollback", "public-play")
    if a.cmd == "bot" and not a.bot_id:
        needs_token = True
    if a.cmd == "matches" and not a.bot and not a.version:
        needs_token = True
    if needs_token and not TOKEN:
        raise SystemExit("先设置环境变量 MEOW_TOKEN（人类在网站 Studio 的“API Token & CLI”页生成）")

    if a.cmd == "me":
        show(call("GET", "/api/rank/auth/me"))
    elif a.cmd == "submit":
        cmd_submit(a)
    elif a.cmd == "status":
        cmd_status(a)
    elif a.cmd == "bot":
        cmd_bot(a)
    elif a.cmd == "rollback":
        cmd_rollback(a)
    elif a.cmd == "public-play":
        cmd_public_play(a)
    elif a.cmd == "source":
        cmd_source(a)
    elif a.cmd == "test":
        cmd_test(a)
    elif a.cmd == "matches":
        cmd_matches(a)
    elif a.cmd == "replay":
        cmd_replay(a)
    elif a.cmd == "logs":
        cmd_logs(a)
    elif a.cmd == "board":
        cmd_board(a)
    elif a.cmd == "opponents":
        cmd_opponents(a)


if __name__ == "__main__":
    # Agents read our output through a pipe; on Chinese Windows that would otherwise be GBK.
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
