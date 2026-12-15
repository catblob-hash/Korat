#!/usr/bin/env python3
"""The Windows sysroot for cross-building the Windows backend on Linux (scripts/build_win_cross.sh).

    win_sysroot.py <windows root> <out dir> [--llvm DIR]

<windows root> is a Windows system drive (mounted, read-only is enough) with Visual Studio 2022 (Build Tools) and the
Windows 10/11 SDK installed, and a HIP runtime for Windows (TheRock's _rocm_sdk_core, or $HIP_WIN_RUNTIME): the files
come from the user's own installs, nothing is downloaded. <out dir> gets
    VC/Tools/MSVC/<v>/{include,lib/x64}, Windows Kits/10/{Include,Lib}/<v>/...   (clang's -Xmicrosoft-windows-sys-root)
    redist/       the Visual C++ runtime DLLs shipped with the trunk
    hip/bin/      amdhip64_*.dll and what it loads (shipped in the GPU module)
    hip/share/doc/  their license files (shipped in the GPU module)
    hip/lib/      amdhip64.lib (import library made from the DLL), clang_rt.builtins-x86_64.lib (host helpers)
    hip/version   the runtime's HIP version (major.minor, for the module's manifest)
Linux file names are case-sensitive: every #include spelling the headers use and every library name in lower case get a
symlink to the file as it is named.
"""
import os
import re
import shutil
import subprocess
import sys


def die(msg):
    sys.exit("win_sysroot.py: " + msg)


def newest(d):
    vs = sorted(v for v in os.listdir(d) if re.match(r"^[0-9.]+$", v))
    if not vs:
        die("nothing versioned in " + d)
    return vs[-1]


def copytree(src, dst, skip=()):
    if not os.path.isdir(src):
        die("missing " + src)
    shutil.copytree(src, dst, dirs_exist_ok=True,
                    ignore=lambda d, names: [n for n in names if n in skip or n.endswith(".pdb")])


INC = re.compile(rb'^\s*#\s*include\s*[<"]([^>"]+)[>"]', re.M)


def fix_includes(roots):
    """symlinks for #include spellings that differ only in case from the file on disk"""
    lower = {}  # root -> {lower relpath: relpath}
    for r in roots:
        m = {}
        for d, _, files in os.walk(r):
            for f in files:
                rel = os.path.relpath(os.path.join(d, f), r)
                m.setdefault(rel.lower(), rel)
        lower[r] = m
    made = 0
    for r in roots:
        for d, _, files in os.walk(r):
            for f in files:
                try:
                    text = open(os.path.join(d, f), "rb").read()
                except OSError:
                    continue
                for name in INC.findall(text):
                    name = name.decode("latin-1").replace("\\", "/")
                    if name.startswith("/") or ".." in name:
                        continue
                    # next to the including file, then the include roots
                    cands = [(d, os.path.relpath(d, r))] + [(x, "") for x in roots]
                    if any(os.path.exists(os.path.join(base, name)) for base, _ in cands):
                        continue
                    for base, sub in cands:
                        m = lower[r if base == d else base]
                        key = os.path.normpath(os.path.join(sub, name)).lower() if base == d else name.lower()
                        real = m.get(key)
                        if not real:
                            continue
                        root = r if base == d else base
                        link = os.path.join(base, name)
                        os.makedirs(os.path.dirname(link), exist_ok=True)
                        if not os.path.lexists(link):
                            os.symlink(os.path.relpath(os.path.join(root, real), os.path.dirname(link)), link)
                            made += 1
                        break
    return made


def fix_libs(dirs):
    made = 0
    for d in dirs:
        for f in os.listdir(d):
            lo = f.lower()
            if lo.endswith(".lib") and lo != f and not os.path.lexists(os.path.join(d, lo)):
                os.symlink(f, os.path.join(d, lo))
                made += 1
    return made


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    llvm = "/usr/lib/llvm-21/bin"
    if "--llvm" in sys.argv:
        llvm = sys.argv[sys.argv.index("--llvm") + 1]
        args.remove(llvm)
    if len(args) != 2:
        die("usage: win_sysroot.py <windows root> <out dir> [--llvm DIR]")
    win, out = args
    vs = os.path.join(win, "Program Files (x86)", "Microsoft Visual Studio", "2022", "BuildTools", "VC")
    if not os.path.isdir(vs):
        for ed in ("Community", "Professional", "Enterprise"):
            p = os.path.join(win, "Program Files", "Microsoft Visual Studio", "2022", ed, "VC")
            if os.path.isdir(p):
                vs = p
    msvc = newest(os.path.join(vs, "Tools", "MSVC"))
    kits = os.path.join(win, "Program Files (x86)", "Windows Kits", "10")
    sdk = newest(os.path.join(kits, "Include"))
    o_msvc = os.path.join(out, "VC", "Tools", "MSVC", msvc)
    o_inc = os.path.join(out, "Windows Kits", "10", "Include", sdk)
    o_lib = os.path.join(out, "Windows Kits", "10", "Lib", sdk)
    copytree(os.path.join(vs, "Tools", "MSVC", msvc, "include"), os.path.join(o_msvc, "include"))
    copytree(os.path.join(vs, "Tools", "MSVC", msvc, "lib", "x64"), os.path.join(o_msvc, "lib", "x64"),
             skip=("store", "uwp", "onecore", "enclave", "spectre"))
    for d in ("ucrt", "um", "shared", "winrt"):
        copytree(os.path.join(kits, "Include", sdk, d), os.path.join(o_inc, d))
    for d in ("ucrt", "um"):
        copytree(os.path.join(kits, "Lib", sdk, d, "x64"), os.path.join(o_lib, d, "x64"))
    red = os.path.join(vs, "Redist", "MSVC")
    crt = os.path.join(red, newest(red), "x64", "Microsoft.VC143.CRT")
    os.makedirs(os.path.join(out, "redist"), exist_ok=True)
    for f in os.listdir(crt):
        if f.lower().endswith(".dll"):
            shutil.copy2(os.path.join(crt, f), os.path.join(out, "redist", f))
    # the HIP runtime for Windows
    hip = os.environ.get("HIP_WIN_RUNTIME") or os.path.join(win, "ROCm10", "pyenv", "Lib", "site-packages", "_rocm_sdk_core")
    hb, hl = os.path.join(out, "hip", "bin"), os.path.join(out, "hip", "lib")
    os.makedirs(hb, exist_ok=True)
    os.makedirs(hl, exist_ok=True)
    dll = None
    for f in os.listdir(os.path.join(hip, "bin")):
        lo = f.lower()
        if re.match(r"^(amdhip64_\d+|amd_comgr.*|rocm_kpack.*)\.dll$", lo) or lo.endswith(".manifest"):
            shutil.copy2(os.path.join(hip, "bin", f), os.path.join(hb, f))
            if lo.startswith("amdhip64_"):
                dll = f
    if not dll:
        die("no amdhip64_*.dll in " + os.path.join(hip, "bin"))
    # its license files (share/doc/<component>/LICENSE.txt), which the GPU module ships
    doc = os.path.join(hip, "share", "doc")
    for comp in os.listdir(doc) if os.path.isdir(doc) else []:
        for f in os.listdir(os.path.join(doc, comp)):
            if re.match(r"(licen[cs]e|copying|notice)", f, re.I):
                os.makedirs(os.path.join(out, "hip", "share", "doc", comp), exist_ok=True)
                shutil.copy2(os.path.join(doc, comp, f), os.path.join(out, "hip", "share", "doc", comp, f))
    rt = None
    for d, _, files in os.walk(os.path.join(hip, "lib", "llvm", "lib", "clang")):
        if "clang_rt.builtins-x86_64.lib" in files:
            rt = os.path.join(d, "clang_rt.builtins-x86_64.lib")
    if not rt:
        die("no clang_rt.builtins-x86_64.lib under the HIP runtime's lib/llvm")
    shutil.copy2(rt, hl)
    hv = os.path.join(hip, "include", "hip", "hip_version.h")
    if os.path.exists(hv):
        t = open(hv, encoding="latin-1").read()
        mj = re.search(r"#define HIP_VERSION_MAJOR (\d+)", t)
        mn = re.search(r"#define HIP_VERSION_MINOR (\d+)", t)
        if mj and mn:
            with open(os.path.join(out, "hip", "version"), "w") as f:
                f.write("%s.%s\n" % (mj.group(1), mn.group(1)))
    # import library of the runtime DLL (the module links it; check_trunk.py keeps the trunk off it)
    ex = subprocess.run([os.path.join(llvm, "llvm-readobj"), "--coff-exports", os.path.join(hb, dll)],
                        capture_output=True, text=True, check=True).stdout
    names = re.findall(r"^\s*Name: (\S+)$", ex, re.M)
    with open(os.path.join(hl, "amdhip64.def"), "w") as f:
        f.write("LIBRARY %s\nEXPORTS\n%s\n" % (dll, "\n".join(names)))
    subprocess.run([os.path.join(llvm, "llvm-dlltool"), "-m", "i386:x86-64", "-d", os.path.join(hl, "amdhip64.def"),
                    "-l", os.path.join(hl, "amdhip64.lib")], check=True)
    n_inc = fix_includes([os.path.join(o_msvc, "include")] + [os.path.join(o_inc, d) for d in ("ucrt", "um", "shared", "winrt")])
    n_lib = fix_libs([os.path.join(o_msvc, "lib", "x64"), os.path.join(o_lib, "ucrt", "x64"), os.path.join(o_lib, "um", "x64")])
    print("%s: MSVC %s, Windows SDK %s, %s (%d exports); %d include and %d library case links"
          % (out, msvc, sdk, dll, len(names), n_inc, n_lib))


if __name__ == "__main__":
    main()
