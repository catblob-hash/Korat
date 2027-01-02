#!/usr/bin/env python3
"""Read-only Korat plugin checks, account proofs and scheduled availability policy."""
import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import re
import runpy
import urllib.parse

NAME = r"[a-z0-9][a-z0-9-]{0,39}"
LIFETIME = 30 * 60
PLATFORMS = ("github", "gitlab", "codeberg")
TYPES = frozenset("image mask text number bool audio video mesh rig splat motion midi file llm gateway".split())
KINDS = frozenset("text int float choice toggle color seed file link loras".split())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(value):
    return type(value) is int and 0 < value < 2**53


def matches(pattern, value):
    return type(value) is str and re.fullmatch(pattern, value) is not None


def https(url):
    require(type(url) is str and len(url) <= 2048 and re.fullmatch(r"https://[^\s\\\x00-\x1f\x7f]+", url), "unsafe web address")
    host = urllib.parse.urlsplit(url).netloc
    require(matches(r"(?:[a-zA-Z0-9-]{1,63}\.)+[a-zA-Z]{2,63}", host), "invalid web host")
    require(not host.lower().endswith((".local", ".localhost", ".internal")), "local web host")


def definition(info):
    """Check the declarative contract. No Wasm functions or links are invoked."""
    require(type(info) is dict and matches(NAME, info.get("name")) and info["name"] != "disabled", "invalid plugin ID")
    require(matches(r"(?:0|[1-9]\d{0,9})(?:\.(?:0|[1-9]\d{0,9})){2}", info.get("version"))
            and all(int(part) < 2**32 for part in info["version"].split(".")), "invalid version")
    require(number(info.get("api", 7)) and 6 <= info.get("api", 7) < 2**32, "invalid service API")
    require(type(info.get("nodes")) is list and 1 <= len(info["nodes"]) <= 1024, "expected 1–1024 nodes")
    keys = set()
    for node in info["nodes"]:
        require(type(node) is dict and matches(NAME, node.get("key")) and node["key"] not in keys, "invalid or duplicate node ID")
        keys.add(node["key"])
        title = node.get("title")
        require(type(title) is str and title.strip() and len(title) <= 256, "invalid node title")
        for side in ("in", "out", "between", "options"):
            rows = node.get(side, [])
            require(type(rows) is list and len(rows) <= 512 and all(type(row) is dict for row in rows), "invalid node fields")
            if info["name"] in ("pictures", "picture-and-video", "picture-and-video-model-executor"):
                continue
            for row in rows:
                if side == "options":
                    require(row.get("kind") in KINDS, "unknown option")
                    if row["kind"] == "link":
                        https(row.get("url"))
                else:
                    types = row.get("type")
                    types = types if isinstance(types, list) else [types]
                    require(types and all(type(t) is str and t in TYPES for t in types), "invalid node slot")
        run = node.get("run") or {"plugin": node["key"]}
        steps = run if isinstance(run, list) else [run]
        require(1 <= len(steps) <= 64, "invalid step list")
        for step in steps:
            require(type(step) is dict and any(type(step.get(k)) is str and step[k] for k in
                    ("plugin", "app", "language", "service", "pictures")), "invalid node step")
            if "pictures" in step:
                require(info["name"] in ("pictures", "picture-and-video", "picture-and-video-model-executor"), "reserved pictures contract")
            if "net" in step:
                urls = step["net"] if type(step["net"]) is list else [step["net"]]
                require(1 <= len(urls) <= 64 and len(steps) == 1 and not node.get("in") and not node.get("written")
                        and step.get("on") != "backend" and not step.get("reads") and "bands" not in step,
                        "network nodes cannot use inputs, local files or multiple steps")
                for option in node.get("options", []):
                    require(option.get("kind") != "file" and not option.get("from") and not option.get("socket"),
                            "network nodes cannot read file options")
                for url in urls:
                    https(url)
    return len(keys)


def epoch(value):
    require(type(value) is str and len(value) <= 40, "missing timestamp")
    stamp = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    require(stamp.tzinfo is not None, "expected timezone")
    return stamp.timestamp()


def fresh(issue, now):
    require(type(issue) is dict and not issue.get("pull_request") and not issue.get("performed_via_github_app")
            and issue.get("state") in ("open", "opened"), "expected an open user issue")
    created = epoch(issue.get("created_at"))
    require(0 <= now - created <= LIFETIME, "expired or future issue")
    require(not issue.get("edited_at") and not issue.get("last_edited_at")
            and epoch(issue.get("updated_at")) == created, "edited issue")
    return created


def request(event, parse, project_url, now, runner_actor=None):
    """Read only the original issues.opened payload, never a later mutable issue body."""
    require(event.get("action") == "opened" and event.get("repository", {}).get("full_name") == "korat-org/Korat",
            "unexpected issue event")
    issue = event["issue"]
    created = fresh(issue, now)
    user, sender = issue["user"], event["sender"]
    actor = user.get("id")
    require(number(actor) and number(sender.get("id")) and actor == sender["id"] and user.get("type") == sender.get("type") == "User"
            and (runner_actor is None or str(actor) == runner_actor), "issue sender must be its author")
    require(number(issue.get("number")), "invalid issue number")
    body = issue.get("body")
    require(type(body) is str and 0 < len(body.encode()) <= 8192, "invalid request size")
    lines = body.replace("\r\n", "\n").removesuffix("\n").split("\n")
    if len(lines) == 1:
        require(project_url(lines[0])[0] == "github", "use the account proof format for this host")
        data = {"action": "register", "target": lines[0], "nonce": "", "proofs": []}
    else:
        require(len(lines) == 2 and lines[0] == "Korat request v1", "unexpected request format")
        data = parse(lines[1])
        require(type(data) is dict and set(data) == {"action", "target", "nonce", "proofs"}
                and data["action"] in ("register", "unlist") and matches(r"[a-f0-9]{32}", data["nonce"])
                and type(data["proofs"]) is list and len(data["proofs"]) <= 11, "invalid proof request")
    target = data["target"]
    if data["action"] == "register":
        require(type(target) is str and target.strip() == target, "invalid repository")
        project_url(target)
    else:
        require(matches(NAME, target), "invalid plugin ID")
    return {**data, "actor": actor, "issue": issue["number"], "created": created}


def authorize(req, identities, read_issue, now):
    """One proof for each distinct platform account. The issuing GitHub user proves their own ID."""
    actor = req["actor"]
    owners = {(p["platform"], p["owner_id"]) for p in identities}
    require(owners and all(platform in PLATFORMS and number(uid) for platform, uid in owners), "invalid owners")
    owners.discard(("github", actor))
    require(len(owners) == len(req["proofs"]), "missing or extraneous owner proofs")
    statement = f"Korat proof v1 {req['action']} {req['target']} {actor}:{req['nonce']}"
    for proof in req["proofs"]:
        require(type(proof) is dict and set(proof) == {"platform", "repo", "issue"}, "invalid proof fields")
        platform, repo, identifier = proof["platform"], proof["repo"], proof["issue"]
        identity = next((p for p in identities if p["platform"] == platform and p["repo"] == repo), None)
        require(identity and (platform, identity["owner_id"]) in owners, "unexpected or duplicate owner proof")
        require(type(identifier) in (int, str) and matches(r"[1-9][0-9]{0,18}",
                str(identifier)), "invalid proof issue number")
        issue = read_issue(identity, str(identifier))
        require(fresh(issue, now) <= req["created"], "proof must precede request")
        gitlab = platform == "gitlab"
        author = issue["author" if gitlab else "user"]
        require(number(author.get("id")) and author["id"] == identity["owner_id"] and not author.get("bot")
                and str(author.get("type", "user")).lower() == "user", "wrong proof author")
        require(str(issue["iid" if gitlab else "number"]) == str(identifier), "wrong proof issue")
        if gitlab:
            require(issue.get("project_id") == identity["repo_id"], "wrong proof project")
        require(issue.get("description" if gitlab else "body") == statement, "proof statement mismatch")
        owners.remove((platform, identity["owner_id"]))
    require(not owners, "unproven account")


def replay_guard(req, state, now):
    used = {k: expiry for k, expiry in state.get("used", {}).items() if expiry >= now}
    keys = ["issue:" + str(req["issue"])]
    if req["nonce"]:
        keys.append(f"{req['actor']}:{req['nonce']}")
    for proof in req["proofs"]:
        keys.append(f"proof:{proof['platform']}:{proof['repo']}:{proof['issue']}")
    require(not any(key in used for key in keys), "request already consumed")
    for key in keys:
        used[key] = req["created"] + LIFETIME
    return used


def hide(index, state, entry, reason, stamp):
    require(not any(p["name"] == entry["name"] for p in state["unlisted"]), "already unlisted")
    index["plugins"].remove(entry)
    state["unlisted"].append({**entry, "reason": reason, "unlisted_at": stamp})
    index["updated"] = stamp


def inspect(index, state, check, stamp, limit=24):
    """Walk a bounded window. Only repeated, conclusive failures of every source count."""
    now = epoch(stamp)
    candidates = [(p, v) for p in index["plugins"] for v in p["versions"]
                  if v["channel"] != "withdrawn" and v["version"] not in p.get("blocked", [])]
    if not candidates:
        return False
    failures = state.setdefault("failures", {})
    start = state.get("cursor", 0) % len(candidates)
    window = (candidates[start:] + candidates[:start])[:limit]
    state["cursor"] = (start + len(window)) % len(candidates)
    changed = False
    for entry, version in window:
        key = entry["name"] + "@" + version["version"]
        results = []
        for source in version["sources"]:
            if source.get("platform") == "korat":
                continue
            results.append(check(entry, version, source))
            if results[-1] is True:
                break
        if True in results:
            failures.pop(key, None)
            continue
        if not results or any(ok is not False for ok in results):
            continue
        previous = failures.get(key)
        if previous and now - epoch(previous["last"]) < 5 * 3600:
            continue
        count = previous["count"] + 1 if previous else 1
        if count < 3:
            failures[key] = {"count": count, "last": stamp}
            continue
        failures.pop(key, None)
        state.setdefault("withdrawn", {})[key] = version["channel"]
        version["channel"] = "withdrawn"
        if not any(v["channel"] != "withdrawn" and v["version"] not in entry.get("blocked", []) for v in entry["versions"]):
            hide(index, state, entry, "unavailable", stamp)
        index["updated"] = stamp
        changed = True
    return changed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()
    registry = runpy.run_path(str(Path(__file__).with_name("registry.py")))
    for path in args.files:
        require(path.is_file() and path.stat().st_size <= registry["LIMIT"], "invalid size")
        content = path.read_bytes()
        says = registry["manifest"](content)
        registry["version_key"](says["version"])
        registry["check_needs"](says.get("needs"))
        registry["node_list"](says)
        registry["sites"](says)
        print(json.dumps({"name": says["name"], "version": says["version"], "nodes": definition(says),
                          "sha256": hashlib.sha256(content).hexdigest()}))


if __name__ == "__main__":
    main()
