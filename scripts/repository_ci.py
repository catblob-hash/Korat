#!/usr/bin/env python3
"""Run a provider-local release check, or verify its result before catalog import."""
import argparse
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import runpy
import shutil

HERE = Path(__file__).resolve().parent
TARGETS = {"github": ".github/workflows/korat-review.yml", "gitlab": ".gitlab-ci.yml",
           "codeberg": ".forgejo/workflows/korat-review.yml"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def commit(project, tag, fetch):
    """Resolve the exact release tag without relying on a similarly named branch."""
    api = project.api
    if project.platform == "github":
        ref = json.loads(fetch(f"{api}/git/ref/tags/{tag}", 65536))
        require(ref["ref"] == "refs/tags/" + tag, "incorrect tag")
        obj = ref["object"]
        if obj["type"] == "tag":
            require(re.fullmatch("[0-9a-f]{40}", obj["sha"]), "invalid tag object")
            obj = json.loads(fetch(f"{api}/git/tags/{obj['sha']}", 65536))["object"]
        require(obj["type"] == "commit", "expected a commit tag")
        sha = obj["sha"]
    else:
        path = "repository/tags" if project.platform == "gitlab" else "tags"
        ref = json.loads(fetch(f"{api}/{path}/{tag}", 2 << 20))
        require(ref["name"] == tag, "tag mismatch")
        sha = ref["commit"]["id" if project.platform == "gitlab" else "sha"]
    require(re.fullmatch(r"[0-9a-f]{40}", sha), "invalid commit")
    return sha


def report(project, version, files, revision):
    values = {"schema": 1, "platform": project.platform, "repo": project.repo, "commit": revision,
              "tag": project.releases[version]["tag"], "version": version,
              "files": sorted(files, key=lambda f: f["file"])}
    return hashlib.sha256(json.dumps(values, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def verify(project, version, files, fetch):
    """The registry always verifies the bytes and contract independently, even with a green CI job."""
    platform, api = project.platform, project.api
    require(platform in TARGETS, "unsupported review host")
    tag = project.releases[version]["tag"]
    revision = commit(project, tag, fetch)
    pin = report(project, version, files, revision)
    if platform == "gitlab":
        # This endpoint resolves an artifact of the latest successful pipeline for the tag.
        url = f"{api}/jobs/artifacts/{tag}/raw/korat-review.json?job=korat-review"
        result = json.loads(fetch(url, 2048, "gitlab"))
        require(result == {"sha256": pin}, "missing or mismatched GitLab review artifact")
    else:
        rows = json.loads(fetch(f"{api}/commits/{revision}/status", 2 << 20))
        require(rows["sha"] == revision, "status is for a different commit")
        matching = [item for item in rows["statuses"] if item.get("context") == "korat/review/" + tag]
        require(len(matching) == 1 and matching[0].get("state", matching[0].get("status")) == "success"
                and matching[0].get("description") == "sha256:" + pin, "missing or mismatched repository review")
    return True


def install(platform, directory):
    root = directory.resolve(strict=True)
    require(root.is_dir(), "expected a plugin repository")
    destinations = [(HERE / n, root / ".korat" / n)
                    for n in ("registry.py", "registry_review.py", "repository_ci.py")]
    destinations.append((HERE / "review_templates" / (platform + ".yml"), root / TARGETS[platform]))
    for src, dest in destinations:
        require(src.is_file() and dest.resolve().is_relative_to(root) and not dest.is_symlink(), "invalid template path")
        require(not dest.exists() or src.read_bytes() == dest.read_bytes(), f"merge the existing file manually: {dest}")
    for src, dest in destinations:
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            shutil.copyfile(src, dest)
        print(dest.relative_to(root))


def check(platform, repo, tag, revision):
    registry = runpy.run_path(str(HERE / "registry.py"))
    version = tag.removeprefix("v")
    registry["version_key"](version)
    address = registry["home"](platform, repo)
    project = registry["Project"](address)
    require(project.repo == repo and project.platform == platform and project.releases[version]["tag"] == tag,
            "expected a published release at this tag")
    require(commit(project, tag, registry["fetch"]) == revision, "run the review on the release tag commit")
    info, release = registry["get_release"](project, version, registry["now_utc"]())
    require(project.source.get("name", info["name"]) == info["name"], "repository and Wasm identify different plugins")
    if platform == "github" and repo.startswith("korat-org/korat-plugin-") and project.identity["owner_id"] == registry["OWNER"]:
        name = info["name"]
        registry["official_anchor"]({"name": name, "project": project.identity})
        for data in (project.source, info):
            registry["official_metadata"](data, name)
    pin = report(project, version, release["files"], revision)
    result = json.dumps({"sha256": pin})
    print(info["name"], version, len(release["nodes"]), "nodes", result)
    if platform == "gitlab":
        with open("korat-review.json", "x", encoding="utf-8") as artifact:
            artifact.write(result + "\n")
    elif platform == "github":
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="ascii") as out:
            out.write("digest=" + pin + "\n")
    else:
        # Forgejo accepts commit statuses for the repository that issued this job token.
        conn = http.client.HTTPSConnection("codeberg.org", timeout=15)
        try:
            body = {"state": "success", "context": "korat/review/" + tag, "description": "sha256:" + pin}
            conn.request("POST", f"/api/v1/repos/{repo}/statuses/{revision}", json.dumps(body),
                         {"Authorization": "token " + os.environ["FORGEJO_TOKEN"], "Content-Type": "application/json"})
            with conn.getresponse() as response:
                require(response.status == 201, "could not publish the Codeberg review")
        finally:
            conn.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    create = modes.add_parser("install")
    create.add_argument("platform", choices=TARGETS)
    create.add_argument("directory", type=Path)
    run = modes.add_parser("check")
    run.add_argument("platform", choices=TARGETS)
    for key in ("repo", "tag", "revision"):
        run.add_argument(key)
    args = parser.parse_args()
    if args.mode == "install":
        install(args.platform, args.directory)
    else:
        check(args.platform, args.repo, args.tag, args.revision)
