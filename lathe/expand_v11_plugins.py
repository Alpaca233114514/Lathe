"""Compile & zero-leakage-audit extra V11 external C++17 opponent bots into RTLD_LOCAL .so plugins on Linux/Colab.
V11 外部对手库扩军构建器（Linux/Colab 端 12 核秒编）：
- 将 av_v11_extra_opps.tgz.bin 解出的全新合法 MIT 外部 Bot 自动封装为 DynWrap (.so)；
- 逐一运行 bin/audit_plugin_state 实测跨局无静态状态泄漏与单局耗时（自动隔离 DIRTY/超时/超慢插件）；
- 从 T3 中剔除自家远古旧版 t3_live_v6（响应“防打自己过拟合”），将通过审计的新外部强敌按实测梯队并入 plugin_manifest_v6.json；
- 同步将新外部对手的 8 维连续行为指纹与 style_class 合并入 opponent_library.json，供 V10/V11 style_gru 精准监督。
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REMOVE_SELF_PLUGINS = {"t3_live_v6"}
MAX_AUDIT_MS = 1200.0  # Reject ultra-slow plugins (>1.2s per 5-map audit) that stall rollout FPS
# 基础包可能仅保留 .so 而裁剪了源码，预置已知基础插件 SHA256 作为去重兜底 / Fallback SHA256s for base plugins whose .cpp may be stripped in bundles.
KNOWN_BASE_SHA256 = {
    "t3_orbit_discovery": "5259e26caff4f2ae3f437937c8f20604b65ead02ba2774fea62d2ca774c3bd90",
}


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _collect_existing_sha256(wd: Path, plg_dir: Path, clean_entries: list[dict]) -> dict[str, str]:
    """Collect SHA256 -> plugin_name for all existing base plugins to prevent duplicate registration."""
    seen: dict[str, str] = {}
    train_dir = wd / "benchmarks/ext_mit_bots/train"
    train_cpps = list(train_dir.glob("*.cpp")) if train_dir.is_dir() else []
    for entry in clean_entries:
        nm = str(entry.get("name", ""))
        if not nm:
            continue
        if entry.get("sha256"):
            seen[str(entry["sha256"])] = nm
        if nm in KNOWN_BASE_SHA256:
            seen.setdefault(KNOWN_BASE_SHA256[nm], nm)
        wrap_cpp = plg_dir / f"wrap_{nm}.cpp"
        if wrap_cpp.is_file():
            wtxt = wrap_cpp.read_text(encoding="utf-8", errors="ignore")
            for inc_m in re.finditer(r'#include\s+"([^"]+\.cpp)"', wtxt):
                raw_p = inc_m.group(1)
                for cand in (
                    Path(raw_p),
                    Path(raw_p.replace("/root/autodl-tmp/av_hornfels_limitless", str(wd)).replace("/root/av_v10", str(wd))),
                ):
                    if cand.is_file():
                        seen.setdefault(_file_sha256(cand), nm)
                        break
        # Match stripped tier prefix (e.g., t3_orbit_discovery -> orbit_discovery.cpp)
        stem_no_tier = re.sub(r"^t\d+_", "", nm)
        for tc in train_cpps:
            if tc.stem == nm or tc.stem == stem_no_tier:
                seen.setdefault(_file_sha256(tc), nm)
    return seen


def detect_bot_class(src_path: Path) -> str:
    txt = src_path.read_text(encoding="utf-8", errors="ignore")
    m = re.search(r"DART_MAIN\s*\(([^)]+)\)", txt)
    if m:
        return m.group(1).strip()
    m2 = re.search(r"run_bot\s*<([^>]+)>", txt)
    if m2:
        return m2.group(1).strip()
    return "Bot"


def ensure_audit_binary(wd: Path) -> Path:
    harness_bin = wd / "bin/audit_plugin_state"
    if harness_bin.is_file():
        return harness_bin
    harness_cpp = wd / "bin/audit_plugin_state.cpp"
    harness_cpp.parent.mkdir(parents=True, exist_ok=True)
    harness_cpp.write_text(
        r'''
#include "dart.hpp"
#include "storm_opp.hpp"
#include <dlfcn.h>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <vector>

using CreateFn = storm_opp::OppBot* (*)();

static std::shared_ptr<const dart::Map> load_m(const std::string& p) {
    std::ifstream ifs(p); std::stringstream ss; ss << ifs.rdbuf();
    auto m = std::make_shared<dart::Map>();
    dart::parse_map(ss.str(), *m);
    return m;
}

static uint64_t run_ep(CreateFn fn, const std::shared_ptr<const dart::Map>& m, uint64_t seed, int steps) {
    dart::Config cf;
    dart::Game g(cf, m, false, seed);
    dart::GameInfo gi0 = g.info_for(0, 10, 1000);
    std::unique_ptr<storm_opp::OppBot> bot(fn());
    bot->init(gi0);
    uint64_t h = 1469598103934665603ULL;
    for (int t = 0; t < steps && !g.over; ++t) {
        dart::Action acts[dart::MAXP]{};
        dart::Obs o0 = g.observe(0);
        acts[0] = bot->decide(o0);
        dart::Obs o1 = g.observe(1);
        acts[1].mx = (o0.p[0].x - o1.p[1].x);
        acts[1].my = (o0.p[0].y - o1.p[1].y);
        if (t % 25 == 5 && o1.d[1].st == dart::D_HAND) {
            acts[1].act = dart::A_THROW; acts[1].ax = acts[1].mx; acts[1].ay = acts[1].my;
        }
        uint64_t vals[5] = {uint64_t(acts[0].mx), uint64_t(acts[0].my), uint64_t(acts[0].act), uint64_t(acts[0].ax), uint64_t(acts[0].ay)};
        for (auto v : vals) { h ^= v; h *= 1099511628211ULL; }
        g.step(acts);
    }
    return h;
}

int main(int argc, char** argv) {
    if (argc < 4) return 2;
    void* dl = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!dl) { std::cerr << "dlopen: " << dlerror() << "\n"; return 3; }
    auto fn = reinterpret_cast<CreateFn>(dlsym(dl, "storm_create_opp"));
    if (!fn) return 4;
    std::vector<std::shared_ptr<const dart::Map>> ms;
    for (int i = 2; i < argc; ++i) ms.push_back(load_m(argv[i]));
    uint64_t h1 = run_ep(fn, ms[0], 777, 120);
    for (size_t k = 0; k < ms.size(); ++k) run_ep(fn, ms[k], 1000 + k * 37, 150);
    uint64_t h2 = run_ep(fn, ms[0], 777, 120);
    dlclose(dl);
    if (h1 != h2) {
        std::cout << "DIRTY " << std::hex << h1 << " != " << h2 << "\n";
        return 10;
    }
    std::cout << "CLEAN " << std::hex << h1 << "\n";
    return 0;
}
''',
        encoding="utf-8",
    )
    cmd = f"g++ -std=c++17 -O2 -I{wd}/kit -I{wd}/cpp {harness_cpp} -ldl -o {harness_bin}"
    subprocess.run(cmd, shell=True, check=True, timeout=45)
    return harness_bin


def expand_plugins(wd: Path, extra_manifest: Path) -> dict:
    """Compile, audit, and merge extra MIT external opponents into bin/plugins_v6/plugin_manifest_v6.json."""
    t0 = time.time()
    spec = json.loads(extra_manifest.read_text(encoding="utf-8"))
    plg_dir = wd / "bin/plugins_v6"
    extra_dir = wd / "bin/plugins_v11_extra"
    extra_dir.mkdir(parents=True, exist_ok=True)
    inc = f"-I{wd}/kit -I{wd}/cpp"

    def _compile_one(item: dict):
        name = item["name"]
        tier = int(item["tier"])
        src = wd / item["rel_cpp"]
        if not src.is_file():
            return name, tier, None, f"missing {src}"
        cls = detect_bot_class(src)
        wrap_cpp = extra_dir / f"wrap_{name}.cpp"
        out_so = extra_dir / f"opp_{name}.so"
        wrap_code = (
            "#define DART_NO_MAIN\n"
            '#include "storm_opp.hpp"\n'
            f'#include "{src.resolve()}"\n'
            "namespace {\n"
            "struct DynWrap : storm_opp::OppBot {\n"
            f"    std::unique_ptr<{cls}> b;\n"
            "    dart::GameInfo gi_copy;\n"
            "    void init(const dart::GameInfo& gi) override {\n"
            "        gi_copy = gi;\n"
            "        dart::current_info() = &gi_copy;\n"
            f"        b = std::make_unique<{cls}>();\n"
            "        dart::call_init(*b, gi_copy, 0);\n"
            "    }\n"
            "    dart::Action decide(const dart::Obs& o) override {\n"
            "        dart::current_info() = &gi_copy;\n"
            "        return b->decide(o);\n"
            "    }\n"
            "};\n"
            "}\n"
            'extern "C" storm_opp::OppBot* storm_create_opp() { return new DynWrap(); }\n'
        )
        need = (not out_so.is_file()) or (out_so.stat().st_mtime < src.stat().st_mtime)
        if not wrap_cpp.is_file() or wrap_cpp.read_text(encoding="utf-8") != wrap_code:
            wrap_cpp.write_text(wrap_code, encoding="utf-8")
            need = True
        if need:
            cmd = f"g++ -std=c++17 -O2 -fPIC -shared {inc} {wrap_cpp} -o {out_so}"
            rr = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=90)
            if rr.returncode != 0:
                err_l = (rr.stderr or "compile fail").splitlines()[0][:140]
                return name, tier, None, err_l
        return name, tier, str(out_so), "ok"

    mf_path = plg_dir / "plugin_manifest_v6.json"
    mf = json.loads(mf_path.read_text(encoding="utf-8"))
    # Strip self-lineage legacy plugins & any previous entries with same names
    raw_bots = spec.get("bots", [])
    new_names = {b["name"] for b in raw_bots}
    clean = [x for x in mf.get("clean", []) if x["name"] not in REMOVE_SELF_PLUGINS and x["name"] not in new_names]
    dirty = [x for x in mf.get("dirty", []) if x.get("name") not in new_names]

    # 按源码 SHA256 去重（防止 t3_orbit_disc 与已有 t3_orbit_discovery 双重注册）/ Deduplicate by source SHA256 against base & peer plugins.
    seen_sha256 = _collect_existing_sha256(wd, plg_dir, clean)
    bots = []
    sha_by_name: dict[str, str] = {}
    dedup_skipped = 0
    for item in raw_bots:
        nm = item["name"]
        tier = int(item["tier"])
        src = wd / item["rel_cpp"]
        if src.is_file():
            sha = _file_sha256(src)
            if sha in seen_sha256:
                dup_of = seen_sha256[sha]
                print(f"  [V11-DEDUP] T{tier} {nm:26s} duplicate sha256={sha[:12]} of {dup_of}", flush=True)
                dirty.append({"name": nm, "tier": tier, "rc": -3, "out": f"DUPLICATE_SHA256({dup_of})"})
                dedup_skipped += 1
                continue
            seen_sha256[sha] = nm
            sha_by_name[nm] = sha
        bots.append(item)

    with ThreadPoolExecutor(max_workers=min(12, os.cpu_count() or 8)) as ex:
        built = list(ex.map(_compile_one, bots))

    harness = ensure_audit_binary(wd)
    maps = sorted(glob.glob(str(wd / "kit/maps/*.txt")))[:5]

    added_clean, added_dirty = 0, dedup_skipped
    for name, tier, so_p, st in built:
        if not so_p:
            print(f"  [V11-SKIP] {name}: {st}", flush=True)
            dirty.append({"name": name, "tier": tier, "rc": -2, "out": st})
            added_dirty += 1
            continue
        ts = time.time()
        try:
            rr = subprocess.run([str(harness), so_p] + maps, capture_output=True, text=True, timeout=12)
            ms = (time.time() - ts) * 1000.0
            if rr.returncode == 0 and ms <= MAX_AUDIT_MS:
                rec = {"name": name, "tier": tier, "so": so_p, "ms": round(ms, 1)}
                if name in sha_by_name:
                    rec["sha256"] = sha_by_name[name]
                clean.append(rec)
                added_clean += 1
                print(f"  [V11-CLEAN] T{tier} {name:26s} ({ms:6.1f}ms)", flush=True)
            else:
                reason = f"SLOW({ms:.0f}ms)" if rr.returncode == 0 else (rr.stdout or rr.stderr).strip()[:100]
                dirty.append({"name": name, "tier": tier, "so": so_p, "rc": rr.returncode, "out": reason})
                added_dirty += 1
                print(f"  [V11-QUARANTINE] T{tier} {name:26s} {reason}", flush=True)
        except subprocess.TimeoutExpired:
            dirty.append({"name": name, "tier": tier, "so": so_p, "rc": -1, "out": "TIMEOUT"})
            added_dirty += 1
            print(f"  [V11-TIMEOUT] T{tier} {name:26s}", flush=True)

    mf["clean"] = clean
    mf["dirty"] = dirty
    tmp = mf_path.with_name(mf_path.name + ".tmp")
    tmp.write_text(json.dumps(mf, indent=2), encoding="utf-8")
    os.replace(tmp, mf_path)

    # Merge any pre-measured opp_fp entries into opponent_library.json (supports list[dict] or dict schema)
    fp_extra = spec.get("opponent_fp", {})
    lib_path = wd / "benchmarks/opponent_library/opponent_library.json"
    if fp_extra and lib_path.is_file():
        lib = json.loads(lib_path.read_text(encoding="utf-8"))
        opps = lib.get("opponents")
        if isinstance(opps, list):
            by_key = {str(it.get("plugin_name") or it.get("name") or it.get("id") or ""): i for i, it in enumerate(opps) if isinstance(it, dict)}
            for k, v in fp_extra.items():
                rec = dict(v)
                rec.setdefault("id", k)
                rec.setdefault("name", k)
                rec.setdefault("slug", k)
                rec.setdefault("plugin_name", k)
                rec.setdefault("alias", k)
                rec.setdefault("status", "ok")
                if k in by_key:
                    opps[by_key[k]] = rec
                else:
                    by_key[k] = len(opps)
                    opps.append(rec)
        elif isinstance(opps, dict):
            for k, v in fp_extra.items():
                opps[k] = v
        else:
            lib["opponents"] = [dict(v, id=k, name=k, plugin_name=k, status="ok") for k, v in fp_extra.items()]
        ltmp = lib_path.with_name(lib_path.name + ".tmp")
        ltmp.write_text(json.dumps(lib, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(ltmp, lib_path)

    print(
        f"[expand_v11] DONE in {time.time()-t0:.1f}s: total_clean={len(clean)} "
        f"(+{added_clean} new external, quarantined={added_dirty}, removed_self={sorted(REMOVE_SELF_PLUGINS)})",
        flush=True,
    )
    return {"total_clean": len(clean), "added_clean": added_clean, "added_dirty": added_dirty}


if __name__ == "__main__":
    wd_arg = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/content/av_v11_boost")
    mf_arg = Path(sys.argv[2]) if len(sys.argv) > 2 else (wd_arg / "benchmarks/ext_v11_pool/v11_extra_manifest.json")
    expand_plugins(wd_arg, mf_arg)
