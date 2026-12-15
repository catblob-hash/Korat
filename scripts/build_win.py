#!/usr/bin/env python3
"""Build the Korat backend on Windows: the engine (trunk programs + the GPU module korat-gpu.dll) and korat-serve.

    py scripts\\build_win.py                 # engine + korat-serve
    py scripts\\build_win.py engine          # only the engine (engine\\build)
    py scripts\\build_win.py serve           # only korat-serve (target\\release)
    options: --rocm DIR (else ROCM_PATH), --gpu-arch LIST (else GPU_ARCH, default gfx12-generic)

Needs Visual Studio 2022 or its Build Tools with the C++ workload (MSVC, Windows SDK, CMake, Ninja), the HIP SDK (the
folder with bin\\amdhip64_*.dll, lib\\amdhip64.lib, include\\hip and lib\\llvm\\bin\\clang++.exe: the AMD HIP SDK, or
TheRock's rocm-sdk-core wheel, _rocm_sdk_core), Rust with the MSVC toolchain and Python 3. The engine is built with the
HIP SDK's clang++ (MSVC ABI, the DLL C runtime) in the Visual Studio environment; korat-serve links its C runtime
statically. nlohmann/json (the one header) is fetched into engine\\build\\_deps, checked against its SHA-256.

For development on Windows. Releases are cross-built on Linux (scripts/build_win_cross.sh): the HIP SDK's clang is
another compiler than the Linux build's, so this build's GPU code, and its results, differ from Linux's.
"""
import hashlib
import os
import shutil
import subprocess
import sys
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JSON_URL = "https://github.com/nlohmann/json/releases/download/v3.11.3/json.hpp"
JSON_SHA256 = "9bea4c8066ef4a1c206b2be5a36302f8926f7fdc6087af5d20b417d0cf103ea6"


def die(msg):
    sys.exit("build_win.py: " + msg)


def vs_env():
    """The environment of the newest Visual Studio with the x64 C++ tools (vcvars64.bat)."""
    pf86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
    vswhere = os.path.join(pf86, "Microsoft Visual Studio", "Installer", "vswhere.exe")
    if not os.path.exists(vswhere):
        die("no Visual Studio (vswhere.exe): install Visual Studio 2022 Build Tools with the C++ workload")
    vs = subprocess.run([vswhere, "-latest", "-products", "*", "-requires",
                         "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"],
                        capture_output=True, text=True).stdout.strip().splitlines()
    if not vs:
        die("Visual Studio has no x64 C++ tools: add the C++ workload")
    bat = os.path.join(vs[0], "VC", "Auxiliary", "Build", "vcvars64.bat")
    out = subprocess.run('call "%s" >nul && set' % bat, shell=True, capture_output=True, text=True).stdout
    env = {}
    for line in out.splitlines():
        k, sep, v = line.partition("=")
        if sep and k:
            env[k.upper()] = v  # (names are case-insensitive on Windows: "Path")
    if "VCTOOLSINSTALLDIR" not in env:
        die("vcvars64.bat failed")
    # CMake and Ninja come with the C++ workload
    ide = os.path.join(vs[0], "Common7", "IDE", "CommonExtensions", "Microsoft", "CMake")
    env["PATH"] = os.pathsep.join([os.path.join(ide, "CMake", "bin"), os.path.join(ide, "Ninja"), env.get("PATH", "")])
    return env


def json_header():
    d = os.path.join(ROOT, "engine", "build", "_deps", "nlohmann")
    f = os.path.join(d, "json.hpp")
    if not os.path.exists(f):
        os.makedirs(d, exist_ok=True)
        print("fetching", JSON_URL)
        data = urllib.request.urlopen(JSON_URL, timeout=60).read()
        if hashlib.sha256(data).hexdigest() != JSON_SHA256:
            die("json.hpp: SHA-256 mismatch")
        with open(f, "wb") as o:
            o.write(data)
    return os.path.dirname(d)


def engine(env, rocm, gpu_arch):
    clang = os.path.join(rocm, "lib", "llvm", "bin", "clang++.exe")
    if not os.path.exists(clang):
        die("%s: no lib\\llvm\\bin\\clang++.exe (--rocm / ROCM_PATH = the HIP SDK folder)" % rocm)
    env = dict(env, ROCM_PATH=rocm)
    build = os.path.join(ROOT, "engine", "build")
    inc = json_header()
    # (a program is looked up in the caller's PATH, not the environment given: resolve it in the VS one)
    cmake = shutil.which("cmake", path=env["PATH"]) or die("no cmake in the Visual Studio environment")
    ninja = shutil.which("ninja", path=env["PATH"]) or die("no ninja in the Visual Studio environment")
    subprocess.run([cmake, "-S", os.path.join(ROOT, "engine"), "-B", build, "-G", "Ninja",
                    "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_CXX_COMPILER=" + clang.replace("\\", "/"),
                    "-DROCM_PATH=" + rocm.replace("\\", "/"), "-DJSON_INCLUDE=" + inc.replace("\\", "/"),
                    "-DGPU_ARCH=" + gpu_arch, "-DPython3_EXECUTABLE=" + sys.executable.replace("\\", "/")],
                   env=env, check=True)
    subprocess.run([ninja, "-C", build], env=env, check=True)


def serve(env):
    cargo = shutil.which("cargo", path=env.get("PATH")) or os.path.join(os.path.expanduser("~"), ".cargo", "bin",
                                                                         "cargo.exe")
    # the server needs no C runtime installed (it starts before any engine; its package carries none for it)
    env = dict(env, RUSTFLAGS=(env.get("RUSTFLAGS", "") + " -C target-feature=+crt-static").strip())
    subprocess.run([cargo, "build", "--release", "-p", "korat-serve"], cwd=ROOT, env=env, check=True)


def main():
    what, rocm, gpu_arch = "all", os.environ.get("ROCM_PATH", ""), os.environ.get("GPU_ARCH", "gfx12-generic")
    args = sys.argv[1:]
    while args:
        a = args.pop(0)
        if a == "--rocm":
            rocm = args.pop(0)
        elif a == "--gpu-arch":
            gpu_arch = args.pop(0)
        elif a in ("all", "engine", "serve"):
            what = a
        else:
            die("unknown argument " + a)
    if os.name != "nt":
        die("this is the Windows build (Linux: scripts/build.sh)")
    env = vs_env()
    if what in ("all", "engine"):
        if not rocm:
            die("where is the HIP SDK? --rocm DIR or ROCM_PATH")
        engine(env, os.path.abspath(rocm), gpu_arch)
    if what in ("all", "serve"):
        serve(env)
    print("build ok")


if __name__ == "__main__":
    main()
