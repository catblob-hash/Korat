#!/usr/bin/env python3
# A trunk program on Windows: no GPU code, no GPU runtime of its own, and the GPU module loaded late.
#   - no fat binary section (.hip_fat): nothing of it was compiled for a GPU target;
#   - no import of a HIP runtime or code-object compiler DLL (amdhip64*, amd_comgr*, hiprtc*): its HIP calls bind to
#     korat-gpu.dll's forwarders, i.e. the runtime its module carries;
#   - korat-gpu.dll is delay-loaded (core/os.cpp loads it from KORAT_GPU_MODULE first), never a load-time import.
# usage: check_trunk.py LLVM_BIN PROGRAM.exe
import os, re, subprocess, sys


def tool(bin_dir, name):
    for n in (name + ".exe", name):
        p = os.path.join(bin_dir, n)
        if os.path.exists(p):
            return p
    return name


bin_dir, exe = sys.argv[1], sys.argv[2]
readobj = tool(bin_dir, "llvm-readobj")
sec = subprocess.run([readobj, "--sections", exe], capture_output=True, text=True, check=True).stdout
imp = subprocess.run([readobj, "--coff-imports", exe], capture_output=True, text=True, check=True).stdout
bad = []
names = re.findall(r"^\s*Name: (\S+)", sec, re.M)
if any("hip" in n.lower() for n in names):
    bad.append("GPU code (sections %s)" % ", ".join(n for n in names if "hip" in n.lower()))
static, delayed, cur = [], [], None
for line in imp.splitlines():
    s = line.strip()
    if s.startswith("Import {"):
        cur = static
    elif s.startswith("DelayImport {"):
        cur = delayed
    elif s.startswith("Name: ") and cur is not None:
        cur.append(s[6:].strip())
        cur = None
for d in static + delayed:
    if re.match(r"(amdhip64|amd_comgr|hiprtc|rocm_kpack)", d, re.I):
        bad.append("imports the GPU runtime itself (%s)" % d)
if any(d.lower() == "korat-gpu.dll" for d in static):
    bad.append("korat-gpu.dll is a load-time import, not delay-loaded")
if not any(d.lower() == "korat-gpu.dll" for d in delayed):
    bad.append("does not delay-load korat-gpu.dll")
if bad:
    sys.exit("check_trunk.py: %s: %s" % (os.path.basename(exe), "; ".join(bad)))
