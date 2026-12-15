#!/usr/bin/env python3
"""Korat's release index: the backend versions and the app builds the desktop app installs, on Cloudflare R2.

    https://korat.mewrk.dev/index.json                    every release of every part (the app reads only this)
    https://korat.mewrk.dev/backend/v<v>/<package>         korat-backend-<v>-<os>-<arch>.<ext> (the trunk) and
                                                           korat-module-<id>-<v>-<os>-<arch>.<ext> (GPU modules)
                                                           (linux: .tar.gz, scripts/package.sh; windows: .zip,
                                                           scripts/package_win.py)
    https://korat.mewrk.dev/app/v<v>/<file>                Korat-<v>-macos-<arch>.dmg, Korat-<v>-windows-<arch>-setup.exe
    .../SHA256SUMS                                         beside every release's files

A backend version is a trunk (host code, the same for every GPU: one per OS) and GPU modules (everything built for one
GPU family, with the GPU runtime it needs bundled; module.json says which GPUs). Both are per OS: a module holds host
code too (launchers, launch plans) and the OS's GPU runtime. The app installs the trunk and the modules for the
machine's OS and GPUs (scripts/package.sh, scripts/package_win.py).

A version is published once and its files never change; what changes is its channel: beta when it goes up,
stable once it has proven itself, withdrawn to hide it from new installs (machines that have it keep it).
The app installs the newest stable backend by default and offers the rest. rm deletes a release for good (machines that
installed it keep it); its version stays in the index's "removed" list and is not published again unless asked to
(--reuse: then its files go to a folder of their own, <part>/v<v>/<commit>/, as the old ones were served as immutable
and caches may still hold them under the old addresses).

    scripts/release.py backend <trunk and module packages of one version>... [--channel beta|stable] [--notes TEXT] [--commit ID] [--reuse]
    scripts/release.py app <Korat-<v>-<os>-<arch>.dmg|-setup.exe>... [--channel beta|stable] [--notes TEXT] [--commit ID] [--reuse]
    scripts/release.py channel backend|app <version> beta|stable|withdrawn
    scripts/release.py rm backend|app <version>            delete a release: out of the index, its files off R2
    scripts/release.py relabel backend <version>           name its modules again in the index (device + Korat + runtime)
    scripts/release.py ls                                  the index as it is
    scripts/release.py check                               every file of the index is there with its size

Needs CLOUDFLARE_API_TOKEN (R2 edit) and CLOUDFLARE_ACCOUNT_ID. KORAT_BUCKET / KORAT_ORIGIN override the bucket and
its public address (a test bucket, say).
"""
import datetime
import hashlib
import json
import os
import re
import subprocess
import sys
import tarfile
import urllib.error
import urllib.parse
import urllib.request
import zipfile

BUCKET = os.environ.get("KORAT_BUCKET", "korat-releases")
ORIGIN = os.environ.get("KORAT_ORIGIN", "https://korat.mewrk.dev")
CHANNELS = ("beta", "stable", "withdrawn")
SCHEMA = 1


def die(msg):
    print(f"release: {msg}", file=sys.stderr)
    sys.exit(1)


def api(method, key, body=None, content_type=None, cache=None):
    token = os.environ.get("CLOUDFLARE_API_TOKEN")
    account = os.environ.get("CLOUDFLARE_ACCOUNT_ID")
    if not token or not account:
        die("CLOUDFLARE_API_TOKEN and CLOUDFLARE_ACCOUNT_ID must be set")
    url = f"https://api.cloudflare.com/client/v4/accounts/{account}/r2/buckets/{BUCKET}/objects/{urllib.parse.quote(key)}"
    req = urllib.request.Request(url, data=body, method=method)
    req.add_header("Authorization", f"Bearer {token}")
    if content_type:
        req.add_header("Content-Type", content_type)
    if cache:
        req.add_header("Cache-Control", cache)
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def get(key):
    status, data = api("GET", key)
    if status == 404:
        return None
    if status != 200:
        die(f"reading {key}: HTTP {status} {data[:300]!r}")
    return data


def put(key, data, content_type, cache):
    status, out = api("PUT", key, data, content_type, cache)
    if status != 200:
        die(f"uploading {key}: HTTP {status} {out[:300]!r}")


def put_file(key, path, content_type):
    size = os.path.getsize(path)
    print(f"  {key} ({size / 1048576:.1f} MB)", flush=True)
    with open(path, "rb") as f:
        put(key, f.read(), content_type, "public, max-age=31536000, immutable")


def load_index():
    raw = get("index.json")
    if raw is None:
        return {"schema": SCHEMA, "origin": ORIGIN, "backend": [], "app": []}
    idx = json.loads(raw)
    if idx.get("schema") != SCHEMA:
        die(f"index.json has schema {idx.get('schema')}, this script writes {SCHEMA}")
    return idx


def save_index(idx):
    idx["updated"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    for part in ("backend", "app"):
        idx[part].sort(key=lambda r: version_key(r["version"]), reverse=True)
    # (no-cache: the app sees a release the moment it is published)
    put("index.json", json.dumps(idx, ensure_ascii=False, indent=1).encode(), "application/json", "no-cache")


def version_key(v):
    return [int(p) if p.isdigit() else 0 for p in re.split(r"[.+-]", v)]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        return subprocess.run(["git", "-C", root, "describe", "--always", "--dirty"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def options(args):
    opts = {"channel": "beta", "notes": "", "commit": None, "reuse": False}
    files = []
    it = iter(args)
    for a in it:
        if a == "--reuse":
            opts["reuse"] = True
        elif a in ("--channel", "--notes", "--commit"):
            opts[a[2:]] = next(it, None)
            if opts[a[2:]] is None:
                die(f"{a} needs a value")
        elif a.startswith("-"):
            die(f"unknown option {a}")
        else:
            files.append(a)
    if opts["channel"] not in ("beta", "stable"):
        die("a new release is beta or stable")
    return opts, files


# backend packages: linux .tar.gz, windows .zip
PKG_TAIL = r"-(?P<os>linux|windows)-(?P<arch>[A-Za-z0-9_]+)\.(?P<ext>tar\.gz|zip)$"
BACKEND_NAME = re.compile(r"^korat-backend-(?P<v>[0-9][0-9A-Za-z.+-]*)" + PKG_TAIL)
# (the id's parts start with a letter, the version with a digit: korat-module-gfx1201-0.5.0-linux-x86_64.tar.gz)
MODULE_NAME = re.compile(r"^korat-module-(?P<id>[a-z][a-z0-9.+]*(?:-[a-z][a-z0-9.+]*)*)-(?P<v>[0-9][0-9A-Za-z.+-]*)" + PKG_TAIL)


def package_ok(m):
    return m and (m["ext"] == "zip") == (m["os"] == "windows")
APP_NAME = re.compile(r"^Korat-(?P<v>[0-9][0-9A-Za-z.+-]*)-(?P<os>macos|windows|linux)-(?P<arch>[A-Za-z0-9_]+)(?:-setup)?\.(?P<ext>dmg|zip|exe|msi|AppImage|tar\.gz)$")


def package_json(path, name="manifest.json"):
    if path.endswith(".zip"):
        with zipfile.ZipFile(path) as z:
            for n in z.namelist():
                if n.endswith("/" + name) and n.count("/") == 1:
                    return json.loads(z.read(n))
        die(f"{path}: no {name} in the package")
    with tarfile.open(path, "r:gz") as t:
        for m in t.getmembers():
            if m.name.endswith("/" + name) and m.name.count("/") == 1:
                return json.load(t.extractfile(m))
    die(f"{path}: no {name} in the package")


# a module id -> the device (architecture) it is built for and the version of Korat's code for it, for modules whose
# module.json does not say (engine/src/device/modules.json; a module published before the version was kept is 1.0)
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "engine", "src", "device", "modules.json"), encoding="utf-8") as _f:
    MODULES = {k: v for k, v in json.load(_f).items() if not k.startswith("_")}


def module_label(mod):
    """What the app calls a module: its device, then what it runs on ("RDNA 4 Korat1.0+HIP7.1.0")."""
    known = MODULES.get(mod.get("id"), {})
    device = mod.get("device") or known.get("device") or mod.get("id")
    deps = (mod.get("runtime") or "").replace(" ", "")
    if mod.get("kernels") == "korat":
        korat = "Korat" + (mod.get("korat") or "1.0")
        deps = korat + "+" + deps if deps else korat
    return device, f"{device} {deps}".strip()


def module_entry(mod):
    """A module.json as the index keeps it."""
    e = {k: mod.get(k) for k in ("id", "vendor", "gfx", "kernels", "runtime")}
    e["korat"] = mod.get("korat") or ("1.0" if mod.get("kernels") == "korat" else None)
    e["device"], e["label"] = module_label(mod)
    # (apps before device / label show about)
    e["about"] = e["label"]
    return e


def relabel(args):
    """relabel backend <version>: the index's module entries of a release named again by module_label (the files stay)."""
    if len(args) != 2 or args[0] != "backend":
        die("relabel backend <version>")
    idx = load_index()
    rel = next((r for r in idx["backend"] if r["version"] == args[1]), None)
    if rel is None:
        die(f"no backend {args[1]} in the index")
    for f in rel["files"]:
        if f.get("kind") == "module" and f.get("module"):
            f["module"] = module_entry(f["module"])
            print(f"{f['name']}: {f['module']['label']}")
    save_index(idx)


def publish(part, args):
    opts, files = options(args)
    if not files:
        die(f"{part}: which files?")
    entries = []
    version = None
    meta = {}
    for f in files:
        name = os.path.basename(f)
        if part == "backend" and name.startswith("korat-module-"):
            m = MODULE_NAME.match(name)
            if not package_ok(m):
                die(f"{name} is not a GPU module package name (korat-module-<id>-<v>-linux-<arch>.tar.gz, "
                    "-windows-<arch>.zip)")
            mod = package_json(f, "module.json")
            if mod.get("version") != m["v"] or mod.get("id") != m["id"] or mod.get("os", "linux") != m["os"]:
                die(f"{name}: module.json says {mod.get('id')} {mod.get('version')} {mod.get('os')}")
            e = {"name": name, "kind": "module", "os": m["os"], "arch": m["arch"],
                 "module": module_entry(mod)}
        elif part == "backend":
            m = BACKEND_NAME.match(name)
            if not package_ok(m):
                die(f"{name} is not a backend package name (korat-backend-<v>-linux-<arch>.tar.gz, "
                    "-windows-<arch>.zip, or korat-module-...)")
            man = package_json(f)
            if man.get("version") != m["v"] or man.get("os", "linux") != m["os"]:
                die(f"{name}: the manifest says version {man.get('version')} {man.get('os')}")
            if not man.get("gpu_modules"):
                die(f"{name}: not a trunk that runs on GPU modules (scripts/package.sh of 0.5.0 on)")
            e = {"name": name, "kind": "trunk", "os": m["os"], "arch": m["arch"]}
            meta = {"api": man.get("api"), "commit": opts["commit"] or man.get("commit") or git_commit()}
        else:
            m = APP_NAME.match(name)
            if not m:
                die(f"{name} is not an app file name (Korat-<v>-<os>-<arch>.dmg / -setup.exe)")
            e = {"name": name, "os": m["os"], "arch": m["arch"]}
            meta = {"commit": opts["commit"] or git_commit()}
        if version and m["v"] != version:
            die("all files of one release have one version")
        version = m["v"]
        e["sha256"] = sha256(f)
        e["bytes"] = os.path.getsize(f)
        entries.append((f, e))
    if part == "backend":
        kinds = [e["kind"] for _, e in entries]
        if "trunk" not in kinds or "module" not in kinds:
            die("a backend release is its trunk and at least one GPU module")
    idx = load_index()
    if any(r["version"] == version for r in idx[part]):
        die(f"{part} {version} is published already: a version's files never change (publish {part} with a new version)")
    reused = version in idx.get("removed", {}).get(part, [])
    if reused and not opts["reuse"]:
        die(f"{part} {version} was published and removed: its number is not used again (publish {part} with a new "
            "version, or --reuse)")
    folder = f"{part}/v{version}"
    if reused:
        tag = re.sub(r"[^0-9A-Za-z.-]", "-", meta.get("commit") or "")
        if not tag or tag == "unknown" or tag.endswith("-dirty"):
            die(f"--reuse puts the files under {folder}/<commit>/: give a clean --commit")
        folder += "/" + tag
    for _, e in entries:
        e["path"] = f"{folder}/{e['name']}"
    print(f"{part} {version} -> {BUCKET} ({opts['channel']})")
    for f, e in entries:
        put_file(e["path"], f, "application/gzip" if f.endswith(".gz") else "application/octet-stream")
    sums = "".join(f"{e['sha256']}  {e['name']}\n" for _, e in entries)
    put(os.path.dirname(entries[0][1]["path"]) + "/SHA256SUMS", sums.encode(), "text/plain; charset=utf-8", "public, max-age=31536000, immutable")
    rel = {"version": version, "channel": opts["channel"], "date": datetime.date.today().isoformat(), "notes": opts["notes"], **meta,
           "files": [e for _, e in entries]}
    idx = load_index()
    idx[part].append(rel)
    if reused:
        idx["removed"][part].remove(version)
    save_index(idx)
    print(f"published {part} {version} ({opts['channel']}): {ORIGIN}/index.json")


def channel(args):
    if len(args) != 3 or args[0] not in ("backend", "app") or args[2] not in CHANNELS:
        die("channel backend|app <version> beta|stable|withdrawn")
    part, version, ch = args
    idx = load_index()
    for r in idx[part]:
        if r["version"] == version:
            old = r["channel"]
            r["channel"] = ch
            save_index(idx)
            print(f"{part} {version}: {old} -> {ch}")
            return
    die(f"no {part} {version} in the index")


def rm(args):
    if len(args) != 2 or args[0] not in ("backend", "app"):
        die("rm backend|app <version>")
    part, version = args
    idx = load_index()
    rel = next((r for r in idx[part] if r["version"] == version), None)
    if rel is None:
        die(f"no {part} {version} in the index")
    # (the index first: the app never offers a release whose files are gone)
    idx[part] = [r for r in idx[part] if r["version"] != version]
    removed = idx.setdefault("removed", {}).setdefault(part, [])
    if version not in removed:
        removed.append(version)
    save_index(idx)
    print(f"{part} {version} ({rel['channel']}) out of the index")
    keys = [f["path"] for f in rel["files"]]
    keys += sorted({os.path.dirname(k) + "/SHA256SUMS" for k in keys})
    for k in keys:
        status, out = api("DELETE", k)
        # (HTTP 200 either way: the body says whether it went; 10007 = no such key, gone already)
        try:
            body = json.loads(out) if out else {"success": True}
        except ValueError:
            body = {}
        codes = [e.get("code") for e in body.get("errors") or []]
        if status not in (200, 204, 404) or not (body.get("success") or codes == [10007]):
            die(f"deleting {k}: HTTP {status} {out[:300]!r}")
        print(f"  {'deleted' if body.get('success') else 'not there'} {k}")


def ls():
    idx = load_index()
    print(f"{ORIGIN}/index.json  (updated {idx.get('updated', '-')})")
    for part in ("backend", "app"):
        print(f"{part}:")
        for r in idx[part]:
            files = ", ".join(f"{f['name']} {f['bytes'] / 1048576:.0f} MB" for f in r["files"])
            print(f"  {r['version']:<10} {r['channel']:<9} {r['date']}  {r.get('commit', '')}  {files}")


def check():
    idx = load_index()
    bad = 0
    for part in ("backend", "app"):
        for r in idx[part]:
            for f in r["files"]:
                req = urllib.request.Request(f"{ORIGIN}/{f['path']}", method="HEAD", headers={"User-Agent": "korat-release"})
                try:
                    with urllib.request.urlopen(req, timeout=30) as resp:
                        size = int(resp.headers.get("Content-Length", -1))
                except urllib.error.URLError as e:
                    size, err = -1, e
                ok = size == f["bytes"]
                bad += not ok
                print(f"  {'ok ' if ok else 'BAD'} {f['path']} ({size} / {f['bytes']})")
    sys.exit(1 if bad else 0)


def main():
    a = sys.argv[1:]
    if not a or a[0] in ("-h", "--help"):
        print(__doc__)
        return
    if a[0] in ("backend", "app"):
        publish(a[0], a[1:])
    elif a[0] == "channel":
        channel(a[1:])
    elif a[0] == "rm":
        rm(a[1:])
    elif a[0] == "relabel":
        relabel(a[1:])
    elif a[0] == "ls":
        ls()
    elif a[0] == "check":
        check()
    else:
        die(f"unknown command {a[0]}")


if __name__ == "__main__":
    main()
