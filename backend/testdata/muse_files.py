"""Makes muse_files.json: what the published repositories of Muse Glimmer 1.5 30B say of themselves, for src/muse_tests.rs. No weights: the headers of their safetensors files (a layer stands for all
of its kind, which are checked to be alike), their config.json, generation_config.json and processor_config.json.

    python muse_files.py OUT.json            (reads huggingface.co)"""
import json
import re
import struct
import sys
import urllib.request

REVISION = {"Muse-Glimmer-1.5-30B": "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa", "Muse-Glimmer-1.5-30B-INT4": "a40eef960bfbb0afd41ced4ba1fc168f46d968bf", "Muse-Glimmer-1.5-30B-NVFP4": "10be8b0abc62ea899ac715f7d9ad29517b203604"}


def get(repo, name, first=None, last=None):
    r = urllib.request.Request(f"https://huggingface.co/meta-models/{repo}/resolve/{REVISION[repo]}/{name}", headers={} if first is None else {"Range": f"bytes={first}-{last}"})
    with urllib.request.urlopen(r) as f:
        return f.read()


def header(repo):
    out = {}
    for name in sorted(set(json.loads(get(repo, "model.safetensors.index.json"))["weight_map"].values())):
        n = struct.unpack("<Q", get(repo, name, 0, 7))[0]
        h = json.loads(get(repo, name, 8, 7 + n))
        out.update({k: [v["dtype"], v["shape"]] for k, v in h.items() if k != "__metadata__"})
    return out


def folded(h):
    """{name with the layer's number as {}: [type, shape]}"""
    out, count = {}, {}
    for k, v in h.items():
        name = re.sub(r"\.layers\.\d+\.", ".layers.{}.", k)
        assert out.setdefault(name, v) == v, k
        count[name] = count.get(name, 0) + 1
    assert set(count.values()) <= {1, 50, 52}, count
    return out


def main(to):
    of = {}
    for repo in REVISION:
        c = json.loads(get(repo, "config.json"))
        of[repo] = {"config": {k: v for k, v in c.items() if k != "quantization_config"} if repo.endswith("30B") else {"quantization_config": {k: v for k, v in c["quantization_config"].items() if k != "quantized_layers"}}, "header": folded(header(repo))}
        for f in ("generation_config.json", "processor_config.json"):
            of[repo][f] = json.loads(get(repo, f))
    with open(to, "w") as f:
        json.dump(of, f, separators=(",", ":"))


main(sys.argv[1])
