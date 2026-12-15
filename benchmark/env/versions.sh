#!/usr/bin/env bash
# Writes the test conditions as this machine has them (hardware, OS, GPU state, every implementation's exact version)
# to stdout as JSON: versions.sh > results/env.json
. "$(dirname "$0")/common.sh"
B=$BENCH_ROOT
card=$(for d in /sys/class/drm/card*/device; do [ -f "$d/mem_info_vram_total" ] && echo "$(cat "$d/mem_info_vram_total") $d"; done | sort -n | tail -1 | cut -d' ' -f2)
pyver() {  # venv, packages...
  local v=$1; shift
  [ -x "$B/venv/$v/bin/python" ] || { echo '{}'; return; }
  "$B/venv/$v/bin/python" - "$@" <<'PY'
import importlib.metadata as m, json, sys
out = {}
for p in sys.argv[1:]:
    try:
        out[p] = m.version(p)
    except m.PackageNotFoundError:
        pass
print(json.dumps(out))
PY
}
gpu_name=$("$B/venv/rocm/bin/python" -c "import torch; p = torch.cuda.get_device_properties(0); print(p.name + ' (' + p.gcnArchName.split(':')[0] + ')')" 2>/dev/null)
git_of() { [ -d "$1/.git" ] && git -C "$1" log -1 --format='{"commit": "%H", "date": "%cI"}' || echo '{}'; }
python3 - "$card" <<PY
import json, os, platform, subprocess, sys
card = sys.argv[1]
def rd(p):
    try:
        return open(p).read().strip()
    except OSError:
        return None
def sh(c):
    try:
        return subprocess.run(c, shell=True, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception:
        return None
hw = os.path.realpath(card + "/hwmon/" + (os.listdir(card + "/hwmon")[0] if os.path.isdir(card + "/hwmon") else ""))
cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), None)
mem = int(next(l.split()[1] for l in open("/proc/meminfo") if l.startswith("MemTotal"))) * 1024
env = {
    "machine": {
        "gpu": "$gpu_name" or sh("lspci -d 1002: | grep -i vga | head -1"),
        "gpu_pci_id": rd(card + "/device"), "vram_bytes": int(rd(card + "/mem_info_vram_total") or 0),
        "pcie": "%s x%s" % (rd(card + "/current_link_speed"), rd(card + "/current_link_width")),
        "power_cap_w": int(rd(hw + "/power1_cap") or 0) / 1e6, "power_cap_default_w": int(rd(hw + "/power1_cap_default") or 0) / 1e6,
        "perf_level": rd(card + "/power_dpm_force_performance_level"),
        "sclk_levels": rd(card + "/pp_dpm_sclk"), "mclk_levels": rd(card + "/pp_dpm_mclk"),
        "cpu": cpu, "cpus": os.cpu_count(), "ram_bytes": mem,
        "os": sh(". /etc/os-release; echo \$PRETTY_NAME"), "kernel": platform.release(),
        "amdgpu": "in-tree" if not os.path.exists("/sys/module/amdgpu/version") else rd("/sys/module/amdgpu/version"),
        "disk": sh("lsblk -dno MODEL /dev/nvme0n1 2>/dev/null"),
    },
    "korat": json.loads(open("$B/korat/manifest.json").read()) if os.path.exists("$B/korat/manifest.json") else {},
    "korat_module": json.loads(open("$B/korat/modules/rdna4/module.json").read()) if os.path.exists("$B/korat/modules/rdna4/module.json") else {},
    "comfyui": {**json.loads('''$(git_of "$B/ComfyUI")'''), "ref": "$COMFY_REF",
                "ComfyUI-GGUF": json.loads('''$(git_of "$B/ComfyUI/custom_nodes/ComfyUI-GGUF")'''),
                "calcuis-gguf": json.loads('''$(git_of "$B/ComfyUI/custom_nodes/gguf")''')},
    "rocm_venv": json.loads('''$(pyver rocm torch torchvision torchaudio triton rocm rocm-sdk-core comfy-kitchen comfyui-frontend-package)'''),
    "vllm": {**json.loads('''$(git_of "$B/src/vllm")'''), "ref": "$VLLM_REF",
             "venv": json.loads('''$(pyver vllm-main vllm torch triton flash_attn amd-aiter rocm-sdk-core)''')},
    "sglang": {**json.loads('''$(git_of "$B/src/sglang-main")'''), "ref": "$SGLANG_REF",
               "venv": json.loads('''$(pyver sglang-main sglang torch triton amd-aiter rocm-sdk-core)''')},
    "python": "$PY",
}
print(json.dumps(env, indent=1))
PY
