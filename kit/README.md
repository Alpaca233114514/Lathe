# 回旋镖大作战 1v1 选手包

把整个 ZIP 解压到一个目录。在该目录打开终端，用编辑器改 `player.cpp` 里的决策逻辑。`dart.hpp` 提供输入输出协议、地图和模拟 API。改好后在网页的“写 Bot”页上传单个 `player.cpp` 提交，或者用下面的 `rank_cli.py` 在命令行提交。

包内文档：
- `RULES.md`：1v1 完整规则说明（坐标、动作帧数、视野、塌陷与结算顺序）。
- `REPLAY_FORMAT.md`：`DART-REPLAY 2` 文本回放逐行字段与枚举对照表。
- `AGENTS.md`：完整接口、限制与排位规则（也写给 AI 编程助手看）。

## 运行限制（和线上一样，详见 `AGENTS.md` 第 3 节）

| 项目 | 限制 | 超了 |
|---|---|---|
| 源码 | C++17 单文件，最多 262,144 字符（UTF-8 不超过 1 MB），只用标准库和 `dart.hpp` | 拒收 |
| 编译 | `config.json` 里的 `compile_flags`，60 秒 CPU / 90 秒墙钟，编出的程序不超过 16 MB | 编译失败 |
| 每步 CPU | 10 毫秒（第 0 步 1000 毫秒，含程序启动） | 这一步不动；累计 20 次程序被结束 |
| 每步墙钟 | 3 秒（第 0 步 5 秒） | 程序被结束（死循环、等输入、忘了刷新输出） |
| 整局 | 10 秒 CPU；35 秒墙钟 | CPU 超了程序被结束；墙钟到点整局结束 |
| 输出 | 每步一行，单行不超过 1000 字节，整局不超过 8 MB | 程序被结束 |
| 内存 / 栈 | 512 MB / 64 MB | 程序被结束 |
| 不允许 | 联网、读写文件、开子进程、多线程 | 程序可能崩溃 |

本地 `play.py` 默认和线上一样按 10 毫秒判超时（Windows 上也按 CPU 周期精确计时）。`--step-ms 32` 之类可以临时放宽，放宽后屏幕和 `--json` 的 `local_check` 都会写明。**内存和栈只有在 Linux 上本地才检查**，Windows / macOS 会提示"本地未检查内存/栈"。

`--sweep` 打 6 图 × 2 座位 = 12 局，会印出得分率和 95% 误差（12 局约 ±28%）：两版相差小于这个数就分不出好坏，用 `--seeds 3`（36 局，约 ±16%）或更多再比。

## Windows

准备 Python 3.10+ 和支持 C++17 的 GCC（例如 w64devkit）。让 `python --version` 和 `g++ --version` 能在同一个终端运行。

    python play.py --vs weak
    python play.py --vs mid --map skybridge --seed 42
    python play.py --vs strong --swap
    python play.py --vs other_bot.cpp                 # 直接和另一份本地 .cpp 对打
    python play.py --sweep --vs mid --seeds 2         # 6 张图 × 2 座位 × 多组种子批量测评
    python play.py --preflight                        # 跑与线上一致的两局固定体检
    python play.py --preflight --json                 # 机器可读；local_check 写明本地时限、是否查了内存

若 Windows Defender 首次扫描刚编译的 `.exe` 导致短暂拒绝访问（WinError 5），`play.py` 会自动重试；若仍失败，把解压目录下的 `runs` 文件夹加入“Windows 安全中心 → 病毒和威胁防护 → 排除项”即可。

## Linux / macOS

准备 Python 3.10+ 和支持 C++17 的 GCC（Debian 可通过 `sudo apt install python3 g++` 安装；macOS 上 `play.py` 会自动跳过 `-static`）。

    python3 play.py --vs weak
    python3 play.py --vs mid --map skybridge --seed 42
    python3 play.py --vs strong --swap
    python3 play.py --sweep --vs mid
    python3 play.py --preflight

每条命令编译源码并打完对局。用 `--source` 指定另一份单文件 C++ 源码，用 `--swap` 把自己换到 1 号位，用 `--json` 输出结构化结果，用 `--help` 查看全部选项。同一地图和种子可逐位复现。脚本在本机执行 Bot，适合练习自己信任的源码。

## 常用地图与工具 API（`dart.hpp`）

- 单位与格子：`dart::CELL = 500`（每格 0.5 米，1000 = 1 米）；切勿把格子边长写死。
- `info().M()`：当前地图对象（`nx`、`ny`、`width()`、`height()`、`at(cx, cy)`、`wave(cx, cy)`）。
- `cell_of_point(info().cfg, info().M(), x, y, t)` / `standable(info(), x, y, t)`：查询第 `t` 步点 `(x, y)` 是不是可站立地面/草丛（自动计入塌陷）。
- `live_map(info().cfg, info().M(), t)`：生成第 `t` 步已塌陷的地图副本；`wall_between(M, x0, y0, x1, y1)` 判断视线/弹道是否被墙挡住；`path_next(...)` 格子最短路；`dart::Game g(info(), o)` 用与裁判完全一致的物理引擎做前向推演。

## 命令行提交（`rank_cli.py`）

先在网页 Studio 的“API Token & CLI”页生成一个 Token，再：

    export MEOW_TOKEN=meow_xxx                    # Windows PowerShell：$env:MEOW_TOKEN="meow_xxx"
    python rank_cli.py test player.cpp --opp ai:ep11:mid    # 服务器上试打一局，不计分
    python rank_cli.py submit player.cpp --note "v2" --wait  # 提交排位，等编译体检通过、上榜
    python rank_cli.py status --wait
    python rank_cli.py bot                                  # 查看我的 Bot 与版本列表
    python rank_cli.py rollback v_xxx                       # 切回历史版本
    python rank_cli.py board                                # 总榜：名次、分数 ±95% 区间、局数，和网页一致
    python rank_cli.py --help                               # 其余命令：matches、replay、logs、source、--json

只用 Python 标准库；要走代理就设 `HTTPS_PROXY`。`rank_cli.py` 显示的 `±` 和网页一样是 95% 区间（1.96 × 标准误），`--json` 里的 `se` 是 1 倍标准误；`matches` 的胜平负只数当前这一页。

服务器限流：提交每小时 10 次、每天 30 次（编译、体检失败也算）；试打同时 1 局、每分钟 3 局、每小时 25 局、每天 120 局（对同一位玩家的 Bot 每天 30 局）；每个 Token 每分钟 120 次请求。

## 看回放

双击打开 `viewer.html`，选择终端显示的 `runs/duel-…/replay.txt`，即可离线播放。该目录还包含机器可读的 `result.json`。每次运行创建新目录，之前的回放继续可看。

回放查看器来源为 meow-ai-arena 提交 `498d02c` 的 `boomerang-team/workspace/viewer.html`，见随包附带的 MIT 许可。
