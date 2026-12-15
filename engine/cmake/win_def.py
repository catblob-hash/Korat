#!/usr/bin/env python3
# korat-gpu.def (Windows): the GPU module's exports.
#   - every external function the module's libraries define (llvm-nm type T), under its decorated name;
#   - every export of the HIP runtime DLL the module carries, forwarded to it (hipMalloc = amdhip64_7.hipMalloc),
#     so a trunk program imports only from korat-gpu.dll and binds to whichever runtime its module brings.
# Data symbols are not exported: the trunk uses none of the module's (checked on Linux: its undefined objects are
# all C / C++ runtime ones).
# usage: win_def.py LLVM_BIN OUT.def DLLNAME HIP_RUNTIME.dll LIB...
import os, subprocess, sys


def tool(bin_dir, name):
    for n in (name + ".exe", name):
        p = os.path.join(bin_dir, n)
        if os.path.exists(p):
            return p
    return name


def main():
    bin_dir, out, dll, hip_dll, libs = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:]
    nm = tool(bin_dir, "llvm-nm")
    readobj = tool(bin_dir, "llvm-readobj")
    own = set()
    for lib in libs:
        r = subprocess.run([nm, "--defined-only", "--extern-only", "--no-sort", "--format=posix", lib],
                           capture_output=True, text=True, check=True)
        for line in r.stdout.splitlines():
            f = line.split()
            # posix format: "name type value size"; archive member headers end with ':'
            # (not the compiler's deleting destructors, ??_G / ??_E: never called across a DLL by name)
            if len(f) >= 2 and f[1] == "T" and not f[0].endswith(":") and not f[0].startswith(("??_G", "??_E")):
                own.add(f[0])
    r = subprocess.run([readobj, "--coff-exports", hip_dll], capture_output=True, text=True, check=True)
    fwd = []
    for line in r.stdout.splitlines():
        line = line.strip()
        if line.startswith("Name: "):
            n = line[6:].strip()
            if n and n not in own:
                fwd.append(n)
    target = os.path.splitext(os.path.basename(hip_dll))[0]
    if not own or not fwd:
        sys.exit("win_def.py: no %s" % ("module functions" if not own else "HIP runtime exports"))
    lines = ["LIBRARY %s" % dll, "EXPORTS"]
    lines += ['  "%s"' % n for n in sorted(own)]
    lines += ['  %s=%s.%s' % (n, target, n) for n in sorted(set(fwd))]
    text = "\n".join(lines) + "\n"
    try:
        if open(out).read() == text:
            return
    except OSError:
        pass
    open(out, "w").write(text)
    print("win_def.py: %d module functions, %d forwarded to %s" % (len(own), len(set(fwd)), target))


main()
