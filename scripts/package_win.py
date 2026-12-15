#!/usr/bin/env python3
"""Pack a Windows backend version into the files the desktop app installs, after scripts\\build_win.py (the Windows
counterpart of scripts/package.sh):

    korat-backend-<version>-windows-<arch>.zip        the trunk: the same for every GPU, one per OS
      korat-backend-<version>\\
        korat-serve.exe  korat-engine.exe  manifest.json  data\\<tokenizers>
        msvcp140.dll vcruntime140*.dll ...            the C++ runtime of the engine, its module and the HIP runtime
    korat-module-<id>-<version>-windows-<arch>.zip    a GPU module: one per GPU family (this build's: GPU_ARCH)
      korat-module-<id>-<version>\\
        module.json  lib\\ (korat-gpu.dll and the HIP runtime it was built against: amdhip64_*.dll, amd_comgr.dll and
                           what they load)  licenses\\ (the license files the HIP runtime ships)

Both also hold LICENSE (GPL-3.0), THIRD-PARTY-NOTICES.md and THIRD-PARTY-LICENSES.md.

A module is per OS too: besides the kernels' code objects (the same on every OS) it holds host code (launchers, launch
plans, device branches) and the OS's GPU runtime. The engine loads korat-gpu.dll from KORAT_GPU_MODULE (the backend
sets it to lib\\ of the machine's module) with that folder first in the DLL search, so the HIP runtime the AMD driver
puts in System32 is never used. A machine needs nothing installed but its GPU driver.

    py scripts\\package_win.py [out dir (default: dist\\)] [--build DIR] [--serve FILE]
KORAT_COMMIT names the source in the manifests (default: git describe of this tree).

On Linux it packs a cross build (scripts/build_win_cross.sh: engine/build-win, and korat-serve.exe in
target/x86_64-pc-windows-msvc/release): the Visual C++ runtime and the HIP runtime's version come from the sysroot the
build used (scripts/win_sysroot.py), the version and API from the backend's source.
"""
import datetime
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile

# a module id -> the device (architecture) it is built for, as the app shows it, and the version of Korat's code for it
# (engine/src/device/modules.json)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_win  # noqa: E402

ROOT = build_win.ROOT
with open(os.path.join(ROOT, "engine", "src", "device", "modules.json"), encoding="utf-8") as _f:
    MODULES = {k: v for k, v in json.load(_f).items() if not k.startswith("_")}
TOKENIZERS = {
    "qwen3vl_tokenizer.json": "https://huggingface.co/Qwen/Qwen-Image-2.1/resolve/main/processor/tokenizer.json",
    "qwen35_tokenizer.json": "https://huggingface.co/unsloth/MOSS-Image-SFT-FP8/resolve/main/tokenizer/tokenizer.json",
}
# Windows' own DLLs (and the UCRT, part of Windows 10 / 11): never packed
SYSTEM_DLL = re.compile(r"^(api-ms-win-.*|ext-ms-.*|kernel32|user32|gdi32|advapi32|shell32|ole32|oleaut32|ws2_32|"
                        r"bcrypt|crypt32|dxgi|d3d11|d3d12|dxcore|setupapi|cfgmgr32|version|shlwapi|ntdll|winmm|"
                        r"psapi|dbghelp|secur32|userenv|iphlpapi|powrprof|wintrust|imagehlp|comctl32|comdlg32|"
                        r"rpcrt4|sechost|msvcrt|ucrtbase|dwmapi|mscoree|netapi32|wtsapi32|ncrypt)\.dll$", re.I)
VC_RUNTIME = re.compile(r"^(msvcp140.*|vcruntime140.*|concrt140|vccorlib140)\.dll$", re.I)


def die(msg):
    sys.exit("package_win.py: " + msg)


def imports(readobj, f):
    out = subprocess.run([readobj, "--coff-imports", f], capture_output=True, text=True, check=True).stdout
    return re.findall(r"^\s*Name: (\S+\.dll)\s*$", out, re.M | re.I)


def cache(build, key):
    try:
        for line in open(os.path.join(build, "CMakeCache.txt"), encoding="utf-8"):
            if line.startswith(key + ":"):
                return line.split("=", 1)[1].strip()
    except OSError:
        pass
    return ""


def zipdir(out, stage, name):
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for d, _, files in os.walk(os.path.join(stage, name)):
            for f in sorted(files):
                p = os.path.join(d, f)
                z.write(p, os.path.relpath(p, stage).replace("\\", "/"))


def legal(d, doc=None):
    """Korat's license and notices into package folder d; with doc (the HIP runtime's share/doc), the license files
    there into d/licenses (<component>-LICENSE.txt)."""
    for f in ("LICENSE", "THIRD-PARTY-NOTICES.md", "THIRD-PARTY-LICENSES.md"):
        if not os.path.exists(os.path.join(ROOT, f)):
            die("missing %s (scripts/third-party-licenses.py writes THIRD-PARTY-LICENSES.md)" % f)
        shutil.copy2(os.path.join(ROOT, f), d)
    if doc is None:
        return
    found = []
    for comp in sorted(os.listdir(doc)) if os.path.isdir(doc) else []:
        for f in sorted(os.listdir(os.path.join(doc, comp))):
            if re.match(r"(licen[cs]e|copying|notice)", f, re.I):
                os.makedirs(os.path.join(d, "licenses"), exist_ok=True)
                shutil.copy2(os.path.join(doc, comp, f), os.path.join(d, "licenses", "%s-%s" % (comp, f)))
                found.append(comp)
    if "amd_comgr" not in found:
        die("no amd_comgr license in %s (scripts/win_sysroot.py copies the HIP runtime's share/doc)" % doc)


def source_version():
    """korat-serve's version and API as its source defines them (a cross build's korat-serve.exe does not run here)"""
    cargo = open(os.path.join(ROOT, "backend", "Cargo.toml"), encoding="utf-8").read()
    home = open(os.path.join(ROOT, "backend", "src", "home.rs"), encoding="utf-8").read()
    v = re.search(r'^version = "([^"]+)"', cargo, re.M)
    a = re.search(r"^pub const API: u32 = (\d+);", home, re.M)
    if not v or not a:
        die("no version / API in backend/Cargo.toml, backend/src/home.rs")
    return v.group(1), int(a.group(1))


def main():
    cross = os.name != "nt"
    out = os.path.join(ROOT, "dist")
    build = os.path.join(ROOT, "engine", "build-win" if cross else "build")
    serve = os.path.join(ROOT, "target", *(["x86_64-pc-windows-msvc"] if cross else []), "release", "korat-serve.exe")
    args = sys.argv[1:]
    while args:
        a = args.pop(0)
        if a in ("--build", "--serve") and args:
            v = os.path.abspath(args.pop(0))
            build, serve = (v, serve) if a == "--build" else (build, v)
        elif a.startswith("-"):
            die("unknown option " + a)
        else:
            out = a
    engine = os.path.join(build, "korat-engine.exe")
    module = os.path.join(build, "korat-gpu.dll")
    for f in (serve, engine, module):
        if not os.path.exists(f):
            die("missing %s: run scripts\\%s first" % (f, "build_win_cross.sh" if cross else "build_win.py"))
    # (a cross build's compiler comes from its toolchain file, which caches LLVM_BIN instead)
    llvm = cache(build, "LLVM_BIN") or os.path.dirname(cache(build, "CMAKE_CXX_COMPILER"))
    readobj = os.path.join(llvm, "llvm-readobj" + (".exe" if os.name == "nt" else ""))
    if cross:
        sysroot = cache(build, "WIN_SYSROOT")
        if not os.path.isdir(sysroot):
            die("%s: no WIN_SYSROOT in its CMake cache" % build)
        crt = os.path.join(sysroot, "redist")
        version, api = source_version()
    else:
        rocm = cache(build, "ROCM_PATH")
        crt = os.path.join(build_win.vs_env().get("VCTOOLSREDISTDIR", ""), "x64", "Microsoft.VC143.CRT")
        ver = json.loads(subprocess.run([serve, "version"], capture_output=True, text=True, check=True).stdout)
        version, api = ver["version"], ver["api"]
    gfx = cache(build, "GPU_ARCH") or "gfx12-generic"
    # the module is named after its targets and lists the processors it runs on (gfx12-generic: all RDNA4)
    mid = gfx.replace(";", "-").replace("gfx12-generic", "rdna4")
    gfx_list = gfx.replace("gfx12-generic", "gfx1200;gfx1201").split(";")
    arch = "x86_64"
    commit = os.environ.get("KORAT_COMMIT") or subprocess.run(
        ["git", "-C", ROOT, "describe", "--always", "--dirty"], capture_output=True, text=True).stdout.strip() or "unknown"
    built = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    os.makedirs(out, exist_ok=True)
    stage = tempfile.mkdtemp()
    try:
        # ---- GPU module: korat-gpu.dll and every DLL it loads, transitively, that its build folder holds (the HIP
        # runtime CMake copied there from the HIP SDK), plus the assembly manifests next to them (amd_comgr's)
        mname = "korat-module-%s-%s" % (mid, version)
        m = os.path.join(stage, mname, "lib")
        os.makedirs(m)
        have = {f.lower(): f for f in os.listdir(build)}
        todo, seen, vc = ["korat-gpu.dll"], set(), set()
        while todo:
            d = todo.pop()
            if d.lower() in seen:
                continue
            seen.add(d.lower())
            shutil.copy2(os.path.join(build, have[d.lower()]), m)
            for i in imports(readobj, os.path.join(build, have[d.lower()])):
                if VC_RUNTIME.match(i):
                    vc.add(i.lower())
                elif i.lower() in have and i.lower() != "korat-gpu.dll":
                    todo.append(i)
                elif not SYSTEM_DLL.match(i) and i.lower() not in have:
                    print("note: %s imports %s (not packed: from the driver / Windows)" % (d, i))
        for f in os.listdir(build):
            if f.lower().endswith(".manifest") and f.lower() != "korat-gpu.dll.manifest":
                shutil.copy2(os.path.join(build, f), m)
        hipver = ""
        hipconfig = "" if cross else os.path.join(rocm, "bin", "hipconfig.exe")
        if cross and os.path.exists(os.path.join(sysroot, "hip", "version")):
            hipver = open(os.path.join(sysroot, "hip", "version")).read().strip()
        elif os.path.exists(hipconfig):
            v = subprocess.run([hipconfig, "--version"], capture_output=True, text=True).stdout.strip()
            mm = re.match(r"(\d+\.\d+)", v)
            hipver = mm.group(1) if mm else ""
        libs = sorted(os.listdir(m))
        legal(os.path.join(stage, mname), os.path.join(sysroot, "hip", "share", "doc") if cross else os.path.join(rocm, "share", "doc"))
        # (what the app calls it: its device, the architecture it is built for, then what it runs on)
        device = MODULES.get(mid, {}).get("device", mid)
        korat = MODULES.get(mid, {}).get("korat", "1.0")
        label = "%s Korat%s+HIP%s" % (device, korat, hipver)
        with open(os.path.join(stage, mname, "module.json"), "w", encoding="utf-8") as o:
            json.dump({"name": "korat-module", "id": mid, "version": version, "os": "windows", "arch": arch,
                       "vendor": "amd", "gfx": gfx_list, "device": device, "label": label, "kernels": "korat",
                       "korat": korat, "runtime": "HIP " + hipver, "libs": libs, "about": label, "commit": commit, "built": built},
                      o, ensure_ascii=False)
        mfile = os.path.join(out, "%s-windows-%s.zip" % (mname, arch))

        # ---- trunk: the programs, their C++ runtime (the module's and the HIP runtime's too: one per process, next
        # to the programs), tokenizers
        name = "korat-backend-" + version
        d = os.path.join(stage, name)
        os.makedirs(os.path.join(d, "data"))
        shutil.copy2(serve, d)
        shutil.copy2(engine, d)
        # (korat-llm, when the build made it)
        llm = os.path.join(build, "korat-llm.exe")
        progs = [engine] + ([llm] if os.path.exists(llm) else [])
        if len(progs) > 1:
            shutil.copy2(llm, d)
        for i in [i for p in progs for i in imports(readobj, p)]:
            if VC_RUNTIME.match(i):
                vc.add(i.lower())
        if not os.path.isdir(crt):
            die("no Visual C++ redistributable folder (%s)" % crt)
        avail = {f.lower(): f for f in os.listdir(crt)}
        # vcruntime140_1 (x64 exception handling) goes with vcruntime140
        if "vcruntime140.dll" in vc:
            vc.add("vcruntime140_1.dll")
        for f in sorted(vc):
            if f not in avail:
                die("%s is not in %s" % (f, crt))
            shutil.copy2(os.path.join(crt, avail[f]), d)
        kd = os.path.join(os.path.expanduser("~"), "Korat-data")
        for t, url in TOKENIZERS.items():
            dst = os.path.join(d, "data", t)
            if os.path.exists(os.path.join(kd, t)):
                shutil.copy2(os.path.join(kd, t), dst)
            else:
                with open(dst, "wb") as o:
                    o.write(urllib.request.urlopen(url, timeout=120).read())
        legal(d)
        with open(os.path.join(d, "manifest.json"), "w", encoding="utf-8") as o:
            json.dump({"name": "korat-backend", "version": version, "api": api, "os": "windows", "arch": arch,
                       "gpu_modules": True, "modules": [mid], "commit": commit, "built": built}, o)
        trunk = os.path.join(out, "%s-windows-%s.zip" % (name, arch))
        zipdir(trunk, stage, name)
        print("%s (%.1f MB, trunk; C++ runtime: %s)" % (trunk, os.path.getsize(trunk) / 1e6, ", ".join(sorted(vc))))
        zipdir(mfile, stage, mname)
        print("%s (%.1f MB, GPU module %s: %s, HIP %s)" % (mfile, os.path.getsize(mfile) / 1e6, mid, ", ".join(libs),
                                                            hipver))
    finally:
        shutil.rmtree(stage, ignore_errors=True)


if __name__ == "__main__":
    main()
