#!/usr/bin/env python3
"""Build the Korat catalog from public repositories. See docs/registration.md."""
import argparse
from copy import deepcopy
import datetime as dt
import hashlib
import http.client
import ipaddress
import json
import os
from pathlib import Path
import re
import runpy
from functools import lru_cache
import socket
import subprocess
import tempfile
import time
import unicodedata
import urllib.parse

INDEX = Path(__file__).resolve().parents[1] / "plugins/catalog.json"
LIMIT = 256 << 20
NAME = r"[a-z0-9][a-z0-9-]{0,39}"
PART = r"[A-Za-z0-9_+.-]{1,120}"
VERSION = r"(?:0|[1-9][0-9]{0,9})(?:\.(?:0|[1-9][0-9]{0,9})){2}"
SHA = r"[a-f0-9]{64}"

# Release URLs and redirect domains follow plugins/host/src/source.rs.
HOSTS = {
    "github": ("github.com", "/releases/download/", r"github\.com|[a-z0-9-]+\.githubusercontent\.com"),
    "gitlab": ("gitlab.com", "/-/releases/{tag}/downloads/", r"gitlab\.com|storage\.googleapis\.com|[a-z0-9-]+\.gitlab-static\.net"),
    "codeberg": ("codeberg.org", "/releases/download/", r"(?:[a-z0-9-]+\.)?codeberg\.org"),
    "korat": ("getkorat.com", "/", r"getkorat\.com"),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def parse(text):
    def unique(pairs):
        result = dict(pairs)
        require(len(pairs) == len(result), "duplicate JSON key")
        return result

    return json.loads(text, object_pairs_hook=unique, parse_constant=lambda _: require(False, "invalid JSON number"))


def fields(obj, required, optional=()):
    require(type(obj) is dict and set(required) <= obj.keys() <= set(required) | set(optional), "expected fields " + ", ".join(required))


def matches(pattern, value):
    return isinstance(value, str) and re.fullmatch(pattern, value) is not None


def clean(text, limit, key):
    require(isinstance(text, str) and 0 < len(text) <= limit and text == text.strip()
            and not any(unicodedata.category(c) in ("Cf", "Cc", "Cs") for c in text), "invalid " + key)
    return text


def location(source, file):
    fields(source, ("platform", "repo", "tag"), ("downloads",))
    platform, repo, tag = (source[k] for k in ("platform", "repo", "tag"))
    require(isinstance(platform, str) and platform in HOSTS, "unknown platform")
    require(matches(r"[a-zA-Z0-9_-]{1,100}/[a-zA-Z0-9._-]{1,100}", repo) and repo.split("/")[1].strip("."), "invalid repository")
    require(matches(PART, tag) and tag.strip("."), "invalid tag")
    require(matches(PART, file) and not file.startswith("."), "invalid filename")
    host, path, _ = HOSTS[platform]
    base = f"https://{host}/" + ("plugins/" if platform == "korat" else "") + repo
    suffix = path.format(tag=tag) if "{tag}" in path else path + tag + "/"
    return base + suffix + file


def destination(platform, url):
    require(url.isascii() and "\\" not in url and not re.search(r"[\s\x00-\x1f\x7f]", url), "unsafe URL")
    target = urllib.parse.urlsplit(url)
    require(target.scheme == "https" and matches(HOSTS[platform][2], target.netloc), "unexpected release redirect")
    return target


def public_socket(address, timeout, source_address=None):
    # Connect to the very address that was checked. TLS still verifies the hostname.
    for family, kind, proto, _, addr in socket.getaddrinfo(*address, type=socket.SOCK_STREAM):
        ip = ipaddress.ip_address(addr[0])
        if not ip.is_global or ip.is_multicast:
            continue
        sock = socket.socket(family, kind, proto)
        try:
            sock.settimeout(timeout)
            sock.connect(addr)
            return sock
        except OSError:
            sock.close()
    raise OSError("cannot connect to public release host")


@lru_cache(maxsize=1)
def review():
    return runpy.run_path(str(Path(__file__).with_name("registry_review.py")))


class Missing(ValueError):
    """Confirmed absence. Network and quota errors remain inconclusive."""


class Budget:
    def __init__(self, requests, seconds):
        self.left = requests
        self.bytes = 512 << 20
        self.deadline = time.monotonic() + seconds

    def take(self):
        if self.left <= 0 or time.monotonic() >= self.deadline or self.bytes <= 0:
            raise TimeoutError("request budget exceeded")
        self.left -= 1


budget = Budget(600, 900)


def fetch(url, limit, platform=None, optional=False):
    """Metadata never follows redirects. A release redirect stays within its public host family."""
    for _ in range(6):
        budget.take()
        if platform:
            target = destination(platform, url)
        else:
            target = urllib.parse.urlsplit(url)
            require(target.scheme == "https" and target.netloc in ("api.github.com", "gitlab.com", "codeberg.org"),
                    "invalid catalog API")
        conn = http.client.HTTPSConnection(target.netloc, timeout=15)
        conn._create_connection = public_socket
        try:
            resource = urllib.parse.urlunsplit(("", "", target.path or "/", target.query, ""))
            headers = {"User-Agent": "Korat-registry/2", "Accept-Encoding": "identity"}
            if not platform and target.netloc == "api.github.com":
                if "/contents/" in target.path:
                    headers["Accept"] = "application/vnd.github.raw+json"
                if os.environ.get("GH_TOKEN"):
                    headers["Authorization"] = "Bearer " + os.environ["GH_TOKEN"]
            conn.request("GET", resource, headers=headers)
            with conn.getresponse() as response:
                if platform and response.status in (301, 302, 303, 307, 308):
                    redirect = response.getheader("Location")
                    require(redirect, "missing redirect")
                    url = urllib.parse.urljoin(url, redirect)
                    continue
                if response.status in (404, 410):
                    if optional:
                        return None
                    raise Missing(f"HTTP {response.status} from {target.netloc}")
                if response.status != 200:
                    raise OSError(f"HTTP {response.status} from {target.netloc}")
                maximum = min(limit, budget.bytes)
                size = int(response.getheader("Content-Length", "0"))
                if size > budget.bytes:
                    raise TimeoutError("transfer budget exhausted")
                require(0 <= size <= maximum, "file exceeds limit")
                data = bytearray()
                while len(data) <= maximum:
                    if time.monotonic() >= budget.deadline:
                        raise TimeoutError("time limit exceeded")
                    chunk = response.read(min(maximum + 1 - len(data), 65536))
                    if not chunk:
                        break
                    data.extend(chunk)
                    budget.bytes -= len(chunk)
                if budget.bytes < 0 or (size and len(data) != size):
                    raise OSError("incomplete response or transfer limit")
                require(len(data) <= maximum, "oversized response")
                return bytes(data)
        finally:
            conn.close()
    raise ValueError("too many redirects")


def download(source, item):
    size = item.get("bytes", LIMIT)
    require(type(size) is int and 0 < size <= LIMIT, "invalid file size")
    return fetch(location(source, item["file"]), size, source["platform"])


def manifest(data):
    """Read exactly one korat.plugin custom section. Never instantiate the module."""
    def leb(at, end):
        value = 0
        for shift in range(0, 35, 7):
            require(at < end, "truncated section size")
            b, at = data[at], at + 1
            value |= (b & 127) << shift
            if b < 128 and value < 2**32:
                return value, at
        raise ValueError("bad section size")

    require(data[:8] == b"\0asm\1\0\0\0", "invalid WebAssembly header")
    at, found = 8, None
    while at < len(data):
        kind = data[at]
        size, start = leb(at + 1, len(data))
        at = start + size
        require(at <= len(data), "truncated module")
        if kind == 0:
            length, pos = leb(start, at)
            require(pos + length <= at, "bad custom section")
            if data[pos:pos + length] == b"korat.plugin":
                require(found is None and at - pos <= 4 << 20, "duplicate or oversized manifest")
                found = parse(data[pos + length:at].decode())
                require(type(found) is dict, "manifest must be an object")
    require(found is not None, "missing korat.plugin")
    # Validate code and types without loading imports or running a start function.
    validator = "if(!WebAssembly.validate(require('fs').readFileSync(0))) process.exit(1)"
    check = subprocess.run(["node", "-e", validator], input=data, timeout=30, env={"PATH": os.environ["PATH"]})
    require(check.returncode == 0, "invalid WebAssembly")
    # Only the exact binaries shipped before the ID change have an alias.
    if isinstance(found.get("name"), str) and found["name"] in RETIRED:
        alias = historic_modules().get(hashlib.sha256(data).hexdigest())
        if alias:
            found["name"], found["title"] = alias
    return found


def english(value):
    return isinstance(value, str) and bool(value.strip()) and all(
        (not c.isalpha() or "LATIN" in unicodedata.name(c, "")) and
        (c == "\t" or unicodedata.category(c) not in ("Cf", "Cc", "Cs")) for c in value)


def label(info, key, limit):
    source = info.get(key)
    translated = info.get("words", {}).get("en", {}).get(source)
    for text in (translated, source):
        if english(text) and len(text) <= limit:
            return text.strip()
    return ""


def workflow_key(plugin, key):
    require(matches(NAME, key), "invalid node key")
    slug = OFFICIAL.get(plugin, plugin)
    plugin = PREFIX.get(slug, slug)
    short = plugin == "pictures" or (plugin == "language" and key in ("load-llm", "text-gen", "llm-serve"))
    return key if short else f"{plugin}.{key}"


def node_list(says, source=None):
    """Only ID-matched translations may replace a verified release's node titles."""
    plugin = says["name"]
    nodes = says.get("nodes")
    require(type(nodes) is list and nodes, "missing nodes")
    seen, result = set(), []
    for node in nodes:
        require(type(node) is dict, "invalid node")
        key = workflow_key(plugin, node.get("key"))
        require(key not in seen, "duplicate node key")
        seen.add(key)
        title = clean(node.get("title"), 256, "node title")
        text = label({"title": title, "words": says.get("words", {})}, "title", 256) or node["key"]
        result.append({"key": key, "title": text, "en": text})
    return translate_nodes(result, source) if source else result


def translate_nodes(nodes, source):
    translations = {}
    for node in source.get("nodes", []):
        key = workflow_key(source["name"], node["key"])
        require(key not in translations, "duplicate source key")
        translations[key] = label({"title": node.get("title"), "words": source.get("words", {})}, "title", 256)
    result = []
    for node in nodes:
        key = node["key"]
        title = translations.get(key) or next((node[k] for k in ("en", "title") if english(node.get(k))), key.split(".")[-1])
        result.append({"key": key, "title": title, "en": title})
    return result


def sites(says):
    def many(value):
        return value if type(value) is list else ([] if value is None else [value])

    urls = []
    for node in says["nodes"]:
        for run in many(node.get("run")):
            if type(run) is dict:
                urls.extend(many(run.get("net")))
        for option in many(node.get("options")):
            if option.get("kind") == "link":
                urls.append(option["url"])
    # Include recognized sites too, so a host policy change cannot hide a request.
    for url in urls:
        require(clean(url, 2048, "site").startswith("https://"), "plugin sites must use HTTPS")
    return list(dict.fromkeys(urls))


def check_needs(needs):
    if needs is None:
        return
    require(type(needs) is dict and needs and needs.keys() <= {"ops", "kernels", "network", "dialogue"}, "unknown requirements")
    for key in ("network", "dialogue"):
        require(type(needs.get(key, 1)) is int and needs.get(key, 1) == 1, "unsupported " + key)
    if "ops" in needs or "kernels" in needs:
        ops = needs.get("ops", {})
        require(type(ops) is dict and all(type(n) is int and 0 < n < 2**64 for n in [needs.get("kernels"), *ops.values()]),
                "invalid kernel requirements")


def file_list(files):
    require(type(files) is list and 1 <= len(files) <= 12, "select 1–12 release files")
    names, total, wasm = set(), 0, []
    for item in files:
        fields(item, ("file", "bytes", "sha256"))
        file = item["file"]
        require(matches(PART, file) and not file.startswith(".") and file.lower() not in names, "invalid or duplicate file")
        names.add(file.lower())
        if file.lower().endswith(".wasm"):
            wasm.append(item)
        require(type(item["bytes"]) is int and item["bytes"] > 0 and matches(SHA, item["sha256"]), "bad length or SHA-256")
        total += item["bytes"]
    require(total <= LIMIT and len(wasm) == 1 and wasm[0]["file"].endswith(".wasm"), "expected one .wasm and at most 256 MiB total")
    return wasm[0]


def verify(name, version, files, sources, official=False, fetch=download):
    wasm = file_list(files)
    require(type(sources) is list and 1 <= len(sources) <= 12, "expected 1–12 sources")
    urls = {location(s, wasm["file"]) for s in sources}
    require(len(urls) == len(sources), "duplicate source")
    require(official or all(s["platform"] != "korat" for s in sources), "reserved source")
    for item in files:
        first = None
        for source in sources:
            content = fetch(source, item)
            require(len(content) == item["bytes"] and hashlib.sha256(content).hexdigest() == item["sha256"]
                    and (first is None or first == content), f"{source['platform']} {item['file']} length or SHA-256 mismatch")
            first = content
        if item == wasm:
            says = manifest(first)
            check_needs(says.get("needs"))
            review()["definition"](says)
            require(says.get("name") == name and says.get("version") == version, "embedded name or version differs")
    return says


def version_key(version):
    require(matches(VERSION, version) and all(int(x) < 2**32 for x in version.split(".")), "invalid version")
    return tuple(map(int, version.split(".")))


def audit(index, name=None, fetch=download):
    require(index["schema"] == 2, "expected registry schema 2")
    seen = set()
    for entry in index["plugins"]:
        plugin = entry["name"]
        if name and plugin != name:
            continue
        require(matches(NAME, plugin) and plugin not in seen and entry["versions"], "invalid or duplicate plugin")
        seen.add(plugin)
        versions = set()
        for release in entry["versions"]:
            version = release["version"]
            version_key(version)
            require(version not in versions, "duplicate version")
            versions.add(version)
            wasm = {k: release[k] for k in ("file", "bytes", "sha256")}
            files = release.get("files", [wasm])
            require(file_list(files) == wasm, "wrong primary file")
            says = verify(plugin, version, files, release["sources"], entry["official"], fetch)
            require(release.get("needs") == says.get("needs"), "needs mismatch")
            nodes = release.get("nodes")
            require(type(nodes) is list and [n["key"] for n in nodes] == [n["key"] for n in node_list(says)], "node index differs from manifest")
            require(all(english(n["title"]) and n["title"] == n["en"] for n in nodes), "node titles must be English")
            print(f"Verified {plugin} {version} across {len(release['sources'])} sources")
    require(seen, "no matching plugins")


# Repository slugs and public node prefixes outlive a plugin ID.
PREFIX = {"picture-and-video": "pictures", "language-models": "language", "drama-3": "drama3", "qwen3-tts": "qwen-tts"}
OFFICIAL = {slug.removesuffix("-models") + "-model-executor": slug for slug in (
    *PREFIX, "chatterbox", "voxcpm", "kokoro", "omnivoice", "ace-music", "yue2")}
RETIRED = frozenset((*OFFICIAL.values(), *PREFIX.values()))
OWNER = 376560853
MAX_VERSIONS = 100


@lru_cache(maxsize=1)
def historic_modules():
    # A provider-local review job has no bundled catalog and cannot grant aliases.
    if not INDEX.is_file():
        return {}
    return {v["sha256"]: (p["name"], p["title"])
            for p in parse(INDEX.read_bytes())["plugins"] if p.get("official") and p["name"] in OFFICIAL
            for v in p["versions"] if v["version"] in ("1.0.0", "1.0.1") and v["file"] != p["name"] + ".wasm"}


def historic_labels(meta, identity):
    """A host can still be serving the pre-rename README and manifest."""
    if identity["platform"] != "github" or identity["owner_id"] != OWNER or meta.get("version") not in ("1.0.0", "1.0.1"):
        return meta
    slug = identity["repo"].removeprefix("korat-org/korat-plugin-")
    name = slug.removesuffix("-models") + "-model-executor"
    if identity["repo"] != f"korat-org/korat-plugin-{slug}" or name not in OFFICIAL or meta.get("name") not in (slug, PREFIX.get(slug, slug)):
        return meta
    current = next((title for current_id, title in historic_modules().values() if current_id == name), None)
    return dict(meta, name=name, title=current) if current else meta


def project_url(text):
    require(type(text) is str, "expected one HTTPS repository URL")
    url = re.fullmatch(r"https://(github\.com|gitlab\.com|codeberg\.org)/([a-zA-Z0-9_-]{1,100}/[a-zA-Z0-9_.-]{1,100})/?", text.strip())
    require(url, "expected one HTTPS repository URL")
    repo = url[2].removesuffix(".git")
    platform = next(k for k, v in HOSTS.items() if v[0] == url[1])
    location({"platform": platform, "repo": repo, "tag": "x"}, "x.wasm")
    return platform, repo


def home(platform, repo):
    return f"https://{HOSTS[platform][0]}/{repo}"


def natural(value):
    return type(value) is int and 0 <= value < 2**53


def topics(values):
    tags = {}
    for item in values or []:
        tag = item.get("name") if isinstance(item, dict) else item
        if isinstance(tag, str):
            tag = tag.strip().lower()
        if matches(r"[\w+.# -]{1,48}", tag) and tag not in ("official", "korat-official"):
            tags[tag] = None
    return list(tags)


def release_assets(platform, release):
    """Trust the platform for names and counters only. Construct URLs independently."""
    if platform == "gitlab":
        assets = release.get("assets", {}).get("links", [])
    else:
        assets = release.get("assets", [])
    items = []
    for asset in assets:
        name = asset.get("name")
        if platform == "gitlab":
            name = asset.get("direct_asset_url", "").rsplit("/", 1)[-1] or name
        require(matches(PART, name) and not name.startswith("."), "invalid release filename")
        item = {"file": name}
        if natural(asset.get("size")) and asset["size"]:
            item["bytes"] = asset["size"]
        digest = asset.get("digest")
        if matches(r"sha256:" + SHA, digest):
            item["sha256"] = digest[7:]
        count = asset.get("download_count")
        if platform in ("github", "codeberg") and natural(count):
            item["downloads"] = count
        items.append(item)
    return sorted(items, key=lambda i: i["file"])


def api_for(platform, repo):
    # State and issue fields never become URLs without passing the path grammar.
    location({"platform": platform, "repo": repo, "tag": "x"}, "x.wasm")
    return {
        "github": "https://api.github.com/repos/" + repo,
        "gitlab": "https://gitlab.com/api/v4/projects/" + repo.replace("/", "%2F"),
        "codeberg": "https://codeberg.org/api/v1/repos/" + repo,
    }[platform]


def repository(url):
    platform, requested = project_url(url)
    api = api_for(platform, requested)
    meta = parse(fetch(api, 1 << 20))
    repo = meta.get("path_with_namespace" if platform == "gitlab" else "full_name", "")
    require(repo.lower() == requested.lower() and repo.isascii(), "the repository moved")
    account = meta.get("owner")
    official_org = (platform == "github" and type(account) is dict and account.get("type") == "Organization"
                    and account.get("id") == OWNER and repo in {f"korat-org/korat-plugin-{name}" for name in OFFICIAL.values()})
    if platform == "gitlab":
        require(meta.get("visibility") == "public" and meta.get("namespace", {}).get("kind") == "user",
                "expected a user-owned public project")
    else:
        require(meta.get("private") is False and meta.get("visibility", "public") == "public"
                and (official_org or not meta.get("organization")) and not meta.get("internal"), "expected a user-owned public repository")
    require(official_org or (type(account) is dict and str(account.get("type", "User")).lower() == "user"
            and not account.get("bot") and not account.get("is_organization")), "expected an individual account")
    require(natural(account.get("id")) and account["id"] and natural(meta.get("id")) and meta["id"], "missing project identity")
    identity = {"platform": platform, "repo": repo, "repo_id": meta["id"], "owner_id": account["id"]}
    return api, meta, identity


class Project:
    """Only public, canonical repositories can assert a plugin identity."""
    def __init__(self, url, info=None):
        self.api, meta, self.identity = info or repository(url)
        self.platform = platform = self.identity["platform"]
        self.repo = self.identity["repo"]
        self.home = home(platform, self.repo)
        self.branch = meta.get("default_branch") or "main"
        require(matches(PART, self.branch) and self.branch.strip("."), "unsupported default branch")
        self.description = meta.get("description") or ""
        self.avatar = meta["owner"].get("avatar_url") or ""
        self.stars = meta.get({"github": "stargazers_count", "gitlab": "star_count", "codeberg": "stars_count"}[platform])
        self.forks = meta.get("forks_count")
        listed = meta.get("topics", meta.get("project_labels"))
        if platform == "codeberg" and listed is None:
            listed = parse(fetch(self.api + "/topics", 65536)).get("topics", [])
        self.tags = topics(listed)
        suffix = "?limit=100" if platform == "codeberg" else "?per_page=100"
        releases = parse(fetch(self.api + "/releases" + suffix, 4 << 20))
        require(isinstance(releases, list), "invalid release list")
        self.releases = {}
        for release in releases[:MAX_VERSIONS]:
            if release.get("draft") or release.get("upcoming_release"):
                continue
            tag = release.get("tag_name", "")
            version = tag.removeprefix("v")
            if not matches(VERSION, version):
                continue
            version_key(version)
            items = release_assets(platform, release)
            if not any(i["file"].endswith(".wasm") for i in items):
                continue
            require(version not in self.releases and len(items) <= 12 and sum(i["file"].endswith(".wasm") for i in items) == 1,
                    "ambiguous or oversized release")
            date = str(release.get("published_at") or release.get("released_at") or release.get("created_at") or "")[:10]
            self.releases[version] = {"tag": tag, "items": items, "channel": "beta" if release.get("prerelease") else "stable",
                                      "date": date if matches(r"\d{4}-\d\d-\d\d", date) else ""}
        self.truncated = len(releases) >= MAX_VERSIONS
        if not self.releases and not self.truncated:
            raise Missing("no versioned Wasm release")
        require(self.releases, "no recent versioned release")
        self.source = self.metadata(self.branch)
        raw = self.raw("README.md", self.branch, 256 << 10)
        self.readme = raw.decode("utf-8-sig") if raw else ""
        self.readme_url = {
            "github": f"{self.home}/blob/{self.branch}/README.md",
            "gitlab": f"{self.home}/-/blob/{self.branch}/README.md",
            "codeberg": f"{self.home}/src/branch/{self.branch}/README.md",
        }[platform] if raw else ""

    def public(self, url, limit):
        # Attachments and owner avatars never receive API credentials.
        return fetch(url, limit, platform=self.platform, optional=True)

    def raw(self, file, ref, limit):
        parts = file.split("/")
        require(len(parts) <= 8 and all(matches(PART, part) and part.strip(".") for part in parts)
                and matches(PART, ref) and ref.strip("."), "invalid repository path")
        if self.platform == "gitlab":
            encoded = urllib.parse.quote(file, safe="")
            url = f"{self.api}/repository/files/{encoded}/raw?ref={ref}"
        elif self.platform == "codeberg":
            url = f"{self.api}/raw/{file}?ref={ref}"
        else:
            url = f"{self.api}/contents/{file}?ref={ref}"
        return fetch(url, limit, optional=True)

    def metadata(self, ref):
        data = self.raw("plugin.json", ref, 4 << 20)
        meta = parse(data) if data else {}
        require(type(meta) is dict, "plugin.json must be an object")
        return historic_labels(meta, self.identity)

    def labels(self, name, version):
        info = self.source if self.source.get("version") == version else self.metadata(self.releases[version]["tag"])
        if info:
            require(info.get("name") == name and info.get("version") == version, "source and release disagree")
        return info

    def check_ci(self, version, files):
        verify_ci = runpy.run_path(str(Path(__file__).with_name("repository_ci.py")))["verify"]
        require(verify_ci(self, version, files, fetch) is not False, "release checks failed")

    def source_for(self, version):
        return {"platform": self.platform, "repo": self.repo, "tag": self.releases[version]["tag"]}

    def allows(self, mirror):
        mirrors = self.source.get("mirrors", [])
        if isinstance(mirrors, list) and mirror.home in mirrors:
            return True
        return bool(re.search(r"(?<![A-Za-z0-9_/.])" + re.escape(mirror.home) + r"/?(?=$|[\s)>\]])", self.readme))


def compare(item, record):
    return all(k not in item or item[k] == record[k] for k in ("file", "bytes", "sha256"))


def retrieve(project, version, existing=None):
    """Fetch every published asset, without following URLs supplied in release descriptions."""
    items = project.releases[version]["items"]
    known = sorted(existing["files"], key=lambda f: f["file"]) if existing else []
    if existing:
        require(len(known) == len(items) and all(compare(i, k) for i, k in zip(items, known)), "published release changed")
    files, size = [], 0
    for item in items:
        data = download(project.source_for(version), item)
        size += len(data)
        require(size <= LIMIT, "release exceeds 256 MiB")
        actual = {"file": item["file"], "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        require(compare(item, actual), "asset does not match host digest or size")
        files.append(actual)
        if item["file"].endswith(".wasm"):
            blob = data
    require(not existing or files == known, "different bytes across repositories")
    wasm = file_list(files)
    says = manifest(blob)
    require(matches(NAME, says.get("name")) and says.get("version") == version, "embedded ID or version mismatch")
    check_needs(says.get("needs"))
    review()["definition"](says)
    return says, files, wasm


def get_release(project, version, now, existing=None):
    says, files, wasm = retrieve(project, version, existing)
    meta = project.releases[version]
    api = says.get("api", 7)
    require(type(api) is int and 6 <= api < 2**32, "invalid service API")
    release = {**wasm, "version": version, "files": files, "api": api, "sites": sites(says),
               "nodes": node_list(says), "channel": meta["channel"], "date": meta["date"] or now[:10],
               "sources": [project.source_for(version)]}
    licence = label(says, "licence", 96)
    if licence:
        release["licence"] = licence
    if "needs" in says:
        release["needs"] = says["needs"]
    return says, release


def summarize(target, rows):
    counts = [r["downloads"] for r in rows if "downloads" in r]
    if counts:
        target["downloads"] = sum(counts)
    else:
        target.pop("downloads", None)
    target["downloads_partial"] = len(counts) != len(rows)


def totals(entry, projects, now):
    # Retain a verified peer's last topics during an outage. An explicit empty list clears them.
    tags = {(r["platform"], r["repo"]): r["tags"] for r in entry.get("repositories", []) if "tags" in r}
    tags.update({(p.platform, p.repo): p.tags for p in projects})
    grouped, all_sources = {}, []
    for v in entry["versions"]:
        for source in v["sources"]:
            grouped.setdefault((source["platform"], source["repo"]), []).append(source)
            all_sources.append(source)
        summarize(v, v["sources"])
    entry["repositories"] = []
    for (platform, repo), rows in grouped.items():
        item = {"platform": platform, "repo": repo}
        if (platform, repo) in tags:
            item["tags"] = tags[platform, repo]
        summarize(item, rows)
        entry["repositories"].append(item)
    summarize(entry, all_sources)
    entry["tags"] = topics(tag for r in entry["repositories"] for tag in r.get("tags", []))
    entry["stats_updated"] = now


def recount(release, project):
    version = release["version"]
    for source in release["sources"]:
        if source["platform"] != project.platform or source["repo"] != project.repo:
            continue
        source.pop("downloads", None)
        if version not in project.releases:
            continue
        meta = project.releases[version]
        files = sorted(release["files"], key=lambda f: f["file"])
        items = meta["items"]
        require(source["tag"] == meta["tag"] and len(files) == len(items) and all(compare(i, f) for i, f in zip(items, files)),
                "published file list or digest changed")
        for item in items:
            if item["file"] == release["file"] and "downloads" in item:
                source["downloads"] = item["downloads"]


def bound(entry, address):
    return next((p for p in active_owners(entry) if home(p["platform"], p["repo"]) == address), None)


def carries(release, project):
    return any(s["platform"] == project.platform and s["repo"] == project.repo for s in release["sources"])


def official_metadata(info, name):
    """Only verified Korat repositories have this naming and licensing policy."""
    title = clean(info.get("title"), 96, "official title")
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    require(name in OFFICIAL and info.get("name") == name == slug, "official ID must match the lower-case hyphenated title")
    require(info.get("licence") == "Apache-2.0", "expected Apache-2.0 for an official plugin")


def official_anchor(entry):
    name = entry["name"]
    anchor = entry["project"]
    require(name in OFFICIAL and anchor["platform"] == "github" and anchor["repo"] == f"korat-org/korat-plugin-{OFFICIAL[name]}"
            and anchor["owner_id"] == OWNER, "invalid official repository")
    return anchor


def sync_project(entry, project, now, first=None):
    """Every authorized repository can originate a version. Existing versions retain their exact file set."""
    name = entry["name"]
    require(project.identity == bound(entry, project.home), "repository ownership changed")
    require(project.source.get("name", name) == name, "project changed plugin ID")
    if entry.get("official"):
        official_anchor(entry)
        official_metadata(project.source, name)
    else:
        require(name not in OFFICIAL and name not in RETIRED and name not in ("korat", "disabled") and not name.startswith("korat-"), "reserved plugin ID")
    known = {v["version"]: v for v in entry["versions"]}
    imported, matched = {}, False
    for version in sorted(project.releases, key=version_key, reverse=True):
        release = known.get(version)
        if version in entry.get("blocked", []) or (release and release["channel"] == "withdrawn"):
            continue
        if not release or not carries(release, project):
            if len(imported) >= 8:
                continue
            if first and first[1]["version"] == version:
                says, candidate = first
            else:
                says, candidate = get_release(project, version, now, release)
            require(says["name"] == name and not (not entry["official"] and (says.get("official") or "pictures" in says)),
                    "reserved metadata or inconsistent plugin ID")
            if entry["official"]:
                official_metadata(says, name)
            if release:
                require(len(release["sources"]) < 12, "too many sources")
                require(candidate["files"] == sorted(release["files"], key=lambda f: f["file"]),
                        "different bytes or changed file list across repositories")
            project.check_ci(version, candidate["files"])
            imported[version] = says
            if release:
                release["sources"].append(project.source_for(version))
            else:
                release = candidate
                entry["versions"].append(release)
        recount(release, project)
        matched = True
    require(matched, "no current release")
    return imported


def display(entry, project, source, embedded):
    readme = "\n".join(line for line in project.readme.splitlines() if not line.strip() or english(line)).strip()
    desc = next((line for line in readme.splitlines() if line and line[0].isalpha() and len(line) < 600), "")
    # A previous description can be reused only for the same repository.
    previous = entry if project.home == entry.get("home") else {}
    entry.pop("words", None)
    for key, limit, default in [("title", 96, entry["name"]), ("about", 600, desc), ("licence", 96, ""), ("author", 96, project.repo.split("/")[0])]:
        value = label(source, key, limit) or label(embedded, key, limit)
        if key == "about" and not value:
            value = label({"about": project.description}, key, limit) or desc
        value = value or label(previous, key, limit) or default
        if key == "author" and not entry["official"]:
            value = project.repo.split("/")[0]
        entry[key] = value
    homepage = home("github", official_anchor(entry)["repo"]) if entry["official"] else project.home
    entry.update(home=homepage, readme=readme, readme_url=project.readme_url)


def now_utc():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


FAILURES = (ValueError, KeyError, TypeError, AttributeError, OSError, http.client.HTTPException, subprocess.TimeoutExpired)


def synchronize(index, url, factory=Project, preview=None):
    """Stage changes privately. An offline peer cannot block a release from another owner."""
    require(index["schema"] == 2, "expected catalog schema 2")
    project_url(url)
    project = factory(url)
    old = next((p for p in index["plugins"] if bound(p, project.home)), None)
    now = now_utc()
    first = None
    if not old:
        name = project.source.get("name")
        if not name:
            first = get_release(project, max(project.releases, key=version_key), now)
            name = first[0]["name"]
        require(matches(NAME, name), "invalid plugin ID")
        old = next((p for p in index["plugins"] if p["name"] == name), None)
    entry = deepcopy(old) if old else {"name": name, "versions": [], "official": False, "project": project.identity}
    peers = []
    for identity in active_owners(entry):
        address = home(identity["platform"], identity["repo"])
        if address == project.home:
            continue
        try:
            peer = factory(address)
            if peer.identity == identity:
                peers.append(peer)
        except FAILURES:
            continue
    if not bound(entry, project.home):
        issuers = [p for p in peers if p.identity == official_anchor(entry)] if entry["official"] else peers
        require(any(p.allows(project) for p in issuers), "repository is not listed by a verified peer")
        require(len(active_owners(entry)) < 11, "too many repositories")
        entry.setdefault("mirrors", []).append(project.identity)
    for release in entry["versions"]:
        for source in release["sources"]:
            source.pop("downloads", None)
    imported = {project.home: sync_project(entry, project, now, first)}
    projects = [project]
    for peer in peers:
        staged = deepcopy(entry)
        try:
            imported[peer.home] = sync_project(staged, peer, now)
            entry = staged
            projects.append(peer)
        except FAILURES:
            continue

    projects.sort(key=lambda p: (("github", "gitlab", "codeberg").index(p.platform), p.repo))
    entry["versions"].sort(key=lambda v: (v["channel"] == "stable", version_key(v["version"])), reverse=True)
    active = [v for v in entry["versions"] if v["channel"] != "withdrawn" and v["version"] not in entry.get("blocked", [])]
    # The project description and artwork belong to the plugin, even if another
    # host is first to publish its next version. Node labels remain version-specific.
    primary = projects[0]
    featured = max((v for v in active if carries(v, primary) and v["version"] in primary.releases),
                   key=lambda v: version_key(v["version"]))
    newest = max(active, key=lambda v: version_key(v["version"]))
    for release in active:
        version = release["version"]
        if release is not featured and release is not newest and not any(version in additions for additions in imported.values()):
            continue
        publisher = next((p for p in projects if version in p.releases and carries(release, p)), None)
        if not publisher:
            continue
        info = publisher.labels(entry["name"], version)
        release["nodes"] = translate_nodes(release["nodes"], info)
        if release is featured:
            display(entry, publisher, info, imported[publisher.home].get(version, {}))
            if preview is None:
                preview = runpy.run_path(str(Path(__file__).with_name("registry_previews.py")))["preview"]
            preview(entry, projects)
    totals(entry, projects, now)
    if old:
        if dict(entry, stats_updated=old.get("stats_updated")) == old:
            return False
        index["plugins"][index["plugins"].index(old)] = entry
    else:
        index["plugins"].append(entry)
    index["updated"] = now
    return True


def write(index, path):
    data = (json.dumps(index, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()
    require(len(data) <= 16 << 20, "index exceeds the client's limit")
    for output in ([INDEX, INDEX.with_name("index.json"), INDEX.parents[1] / "docs/plugins.json"] if path.resolve() == INDEX else [path]):
        with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as tmp:
            tmp.write(data)
        os.replace(tmp.name, output)


def assets(index):
    for plugin in index["plugins"]:
        if "readme_sha256" in plugin:
            yield plugin["readme_sha256"], plugin["readme_bytes"], "txt"
        preview = plugin.get("preview")
        if preview:
            require(preview.get("source") in ("readme", "owner") and "path" not in preview, "expected repository preview")
            require(natural(preview["bytes"]) and 0 < preview["bytes"] <= 36 << 10, "invalid preview size")
            yield preview["sha256"], preview["bytes"], "webp"
            if "dark_sha256" in preview or "dark_bytes" in preview:
                require(preview["source"] == "readme" and natural(preview["dark_bytes"])
                        and 0 < preview["dark_bytes"] <= 36 << 10, "invalid dark preview")
                yield preview["dark_sha256"], preview["dark_bytes"], "webp"


def transfer(stage, publish=False, index_path=INDEX):
    """Cross the CI job boundary with one catalog and only referenced, content-addressed files."""
    docs = index_path.parents[1] / "docs"
    require(not stage.is_symlink() and not docs.is_symlink(), "unsafe catalog root")
    stage.mkdir(exist_ok=True)
    src, dest = (stage, docs) if publish else (docs, stage)
    data = src / ("index.json" if publish else "plugins.json")
    require(data.is_file() and not data.is_symlink() and data.stat().st_size <= 16 << 20, "invalid index file")
    payload = data.read_bytes()
    index = parse(payload)
    require(index.get("schema") == 2 and type(index["plugins"]) is list, "invalid catalog")
    if not publish:
        require(payload == index_path.read_bytes(), "catalog copies differ")
    require(not (src / "catalog").is_symlink() and not (dest / "catalog").is_symlink(), "unsafe asset directory")
    (dest / "catalog").mkdir(exist_ok=True)
    for digest, size, suffix in assets(index):
        require(matches(SHA, digest) and natural(size) and 0 < size <= 4 << 20, "invalid content address")
        filename = digest + "." + suffix
        source = src / "catalog" / filename
        output = dest / "catalog" / filename
        require(source.is_file() and not source.is_symlink() and source.stat().st_size == size, "unsafe asset")
        content = source.read_bytes()
        require(hashlib.sha256(content).hexdigest() == digest, "asset hash mismatch")
        if suffix == "webp":
            require(content.startswith(b"RIFF") and content[8:12] == b"WEBP", "expected WebP")
        else:
            content.decode("utf-8")
        require(not output.is_symlink(), "unsafe asset destination")
        if output.exists():
            require(output.is_file() and output.read_bytes() == content, "asset cannot be replaced")
        else:
            with output.open("xb") as handle:
                handle.write(content)
    state_path = index_path.with_name("registry-state.json")
    if publish:
        require((stage / "state.json").is_file(), "missing registry state")
        state = read_state(stage / "state.json")
        save_state(state_path, state)
        write(index, index_path)
    else:
        save_state(stage / "state.json", read_state(state_path))
        with (stage / "index.json").open("xb") as handle:
            handle.write(payload)



def read_proof(identity, identifier):
    api = api_for(identity["platform"], identity["repo"])
    return parse(fetch(f"{api}/issues/{identifier}", 256 << 10))


class Projects:
    """Share host responses between incremental refresh, owner checks and inspection."""
    def __init__(self):
        self.metadata = {}
        self.cache = {}

    def info(self, url):
        if url not in self.metadata:
            self.metadata[url] = repository(url)
        return self.metadata[url]

    def __call__(self, url):
        if url not in self.cache:
            try:
                self.cache[url] = Project(url, self.info(url))
            except FAILURES as exc:
                self.cache[url] = exc
        result = self.cache[url]
        if isinstance(result, Exception):
            raise result
        return result


def active_owners(entry):
    return [entry["project"], *entry.get("mirrors", [])]


def empty_state():
    return {"schema": 1, "unlisted": []}


def read_state(path):
    if not path.exists():
        return empty_state()
    require(path.is_file() and not path.is_symlink() and path.stat().st_size <= 16 << 20, "invalid registry state")
    state = parse(path.read_bytes())
    require(state["schema"] == 1 and type(state["unlisted"]) is list, "invalid registry state")
    return state


def save_state(path, state):
    data = (json.dumps(state, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()
    require(len(data) <= 16 << 20 and not path.is_symlink(), "unsafe registry state")
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(data)
    os.replace(tmp.name, path)


def process_event(index, state, event, now, runner_actor=None, preview=None):
    """Validate the whole operation before changing either catalog or replay state."""
    req = review()["request"](event, parse, project_url, now, runner_actor)
    target = req["target"]
    projects = Projects()
    catalog, ledger = deepcopy(index), deepcopy(state)
    stamp = dt.datetime.fromtimestamp(now, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    restoring = None
    if req["action"] == "register":
        identity = projects.info(target)[2]
        address = home(identity["platform"], identity["repo"])
        restoring = next((p for p in ledger["unlisted"] if bound(p, address)), None)
        owners = active_owners(restoring) if restoring else [identity]
    else:
        entry = next((p for p in catalog["plugins"] if p["name"] == target), None)
        require(entry, "no listed plugin with that ID")
        owners = active_owners(entry)
    require(1 <= len(owners) <= 11, "invalid owner list")
    for owner in owners:
        require(projects.info(home(owner["platform"], owner["repo"]))[2] == owner,
                "repository owner or identity changed")
    review()["authorize"](req, owners, read_proof, now)
    ledger["used"] = review()["replay_guard"](req, ledger, now)
    if req["action"] == "unlist":
        review()["hide"](catalog, ledger, entry, "author", stamp)
    else:
        if restoring:
            ledger["unlisted"].remove(restoring)
            restoring.pop("reason")
            restoring.pop("unlisted_at")
            catalog["plugins"].append(restoring)
            catalog["updated"] = stamp
        active = next((p for p in catalog["plugins"] if bound(p, address)), None)
        if active:
            project = projects(address)
            for release in active["versions"]:
                version = release["version"]
                key = active["name"] + "@" + version
                if version in project.releases and key in ledger.get("withdrawn", {}):
                    says, _, _ = retrieve(project, version, release)
                    require(says["name"] == active["name"], "restored plugin ID changed")
                    release["channel"] = ledger["withdrawn"].pop(key)
                if version in project.releases:
                    ledger.get("failures", {}).pop(key, None)
        synchronize(catalog, address, factory=projects, preview=preview)
        reserved = {p["name"] for p in ledger["unlisted"]}
        require(not any(p["name"] in reserved for p in catalog["plugins"]), "plugin ID is reserved by an unlisted project")
    if catalog != index:
        catalog["updated"] = stamp
    index.update(catalog)
    state.update(ledger)


def check_source(entry, version, source, projects):
    """Return True, False or None for available, conclusively invalid or indeterminate."""
    try:
        project = projects(home(source["platform"], source["repo"]))
        if project.identity not in active_owners(entry):
            return False
        release = project.releases.get(version["version"])
        if release is None and not project.truncated:
            return False
        if release:
            files = sorted(version["files"], key=lambda f: f["file"])
            items = release["items"]
            if (source["tag"] != release["tag"] or len(items) != len(files)
                    or not all(compare(i, record) for i, record in zip(items, files))):
                return False
            if project.source.get("version") == version["version"] and "nodes" in project.source:
                if project.source.get("name") != entry["name"]:
                    return False
                review()["definition"](project.source)
            # Pinned assets with a host-supplied digest were validated on registration.
            if all(i.get("sha256") and i.get("bytes") for i in items):
                return True
        # A truncated release page is not evidence of deletion. Check the pinned files.
        verify(entry["name"], version["version"], version["files"], [source])
        return True
    except Missing:
        return False
    except (OSError, http.client.HTTPException, subprocess.TimeoutExpired, json.JSONDecodeError, UnicodeError):
        return None
    except ValueError:
        return False
    except (TypeError, KeyError, AttributeError):
        return None


def refresh(index, state, names=(), scheduled=False, preview=None):
    projects = Projects()
    selected = [p for p in index["plugins"] if not names or p["name"] in names]
    require(not names or len(selected) == len(set(names)), "unknown plugin")
    if scheduled and len(selected) > 24:
        start = state.get("next_project", 0) % len(selected)
        state["next_project"] = (start + 24) % len(selected)
        selected = (selected[start:] + selected[:start])[:24]
    found = 0
    for entry in selected:
        for identity in active_owners(entry):
            try:
                synchronize(index, home(identity["platform"], identity["repo"]), factory=projects, preview=preview)
                print("Checked", entry["name"])
                found += 1
                break
            except FAILURES as exc:
                error = exc
        else:
            if names:
                raise error
            print("Skipped", entry["name"], type(error).__name__)
    if scheduled:
        review()["inspect"](index, state, lambda p, v, s: check_source(p, v, s, projects), now_utc())
    else:
        require(found, "no matching repositories refreshed")


def main():
    global budget
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=INDEX)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("audit").add_argument("name", nargs="?")
    commands.add_parser("register").add_argument("event", type=Path, help="GitHub issues.opened event payload")
    update = commands.add_parser("refresh")
    update.add_argument("names", nargs="*")
    update.add_argument("--scheduled", action="store_true", help="also inspect a bounded sample of active releases")
    for action in ("stage", "publish"):
        commands.add_parser(action).add_argument("stage", type=Path)
    args = parser.parse_args()
    if args.command in ("stage", "publish"):
        return transfer(args.stage, args.command == "publish")
    index = parse(args.index.read_text(encoding="utf-8"))
    if args.command == "audit":
        return audit(index, args.name)
    state_path = args.index.with_name("registry-state.json")
    state = read_state(state_path)
    before = deepcopy(index), deepcopy(state)
    if args.command == "register":
        budget = Budget(80, 180)
        actor = None
        if os.environ.get("GITHUB_ACTIONS") == "true":
            actor = os.environ["GITHUB_ACTOR_ID"]
            require(os.environ["GITHUB_EVENT_NAME"] == "issues" and args.event.resolve() == Path(os.environ["GITHUB_EVENT_PATH"]).resolve(),
                    "invalid GitHub event")
        process_event(index, state, parse(args.event.read_bytes()), time.time(), actor)
    else:
        refresh(index, state, args.names, args.scheduled)
    if index != before[0]:
        write(index, args.index)
    if state != before[1]:
        save_state(state_path, state)


if __name__ == "__main__":
    main()
