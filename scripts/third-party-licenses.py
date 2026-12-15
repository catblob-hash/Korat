#!/usr/bin/env python3
"""Writes THIRD-PARTY-LICENSES.md: the Rust crates Korat's distributed programs link, from Cargo.lock and
app/Cargo.lock, with the license texts those crates publish.

    korat-serve (backend/)  Linux and Windows   the backend trunk (scripts/package.sh, scripts/package_win.py)
    korat (app/)            macOS and Windows   the desktop app (scripts/release-app.sh)

Only normal dependency edges count: build and dev dependencies are not distributed. Proc-macros reached through normal
edges are listed though they only run at compile time, which errs on the side of saying too much. It stops on a crate
with no declared license, or a license the list below has not accepted as compatible with GPL-3.0-or-later, so a new
dependency cannot bring one in unnoticed. What is not a crate (the engine's C++ dependencies, the GPU runtime a module
carries, the C++ runtime, tokenizers) is in THIRD-PARTY-NOTICES.md.

    python3 scripts/third-party-licenses.py
"""
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# (workspace folder, package, targets it is distributed for)
PROGRAMS = [
    (ROOT, "korat-serve", ["x86_64-unknown-linux-gnu", "x86_64-pc-windows-msvc"]),
    (ROOT / "app", "korat-app", ["aarch64-apple-darwin", "x86_64-pc-windows-msvc"]),
]
# What an expression may offer. An OR needs only one of these; an AND needs all of them.
COMPATIBLE = {
    "0BSD", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "BSL-1.0", "CC0-1.0", "CDLA-Permissive-2.0", "IJG", "ISC",
    "LLVM-exception", "MIT", "MIT-0", "MPL-2.0", "Unicode-3.0", "Unicode-DFS-2016", "Unlicense", "Zlib", "bzip2-1.0.6",
    "GPL-3.0-or-later",
}
LICENSE_FILE = re.compile(r"^(licen[cs]e|copying|unlicense|notice)($|[._-])", re.IGNORECASE)


def run(cwd, *args):
    return subprocess.run(args, cwd=cwd, check=True, capture_output=True, encoding="utf-8").stdout


def linked_crates(cwd, package, targets):
    """(name, version) of every registry crate the package links; workspace and path crates print a path after it."""
    found = set()
    for target in targets:
        tree = run(cwd, "cargo", "tree", "-p", package, "-e", "normal", "--target", target, "--prefix", "none", "--format", "{p}")
        for line in tree.splitlines():
            match = re.fullmatch(r"(\S+) v(\S+)(?: \(\*\))?", line.strip())
            if match:
                found.add(match.groups())
    return found


def is_compatible(expression):
    """Whether the expression, read as SPDX with AND binding tighter than OR, leaves a way through COMPATIBLE."""
    tokens = re.findall(r"[()]|[^\s()/]+", expression.replace("/", " OR "))
    position = 0

    def alternatives():
        nonlocal position
        result = conjunction()
        while position < len(tokens) and tokens[position] == "OR":
            position += 1
            right = conjunction()
            result = result or right
        return result

    def conjunction():
        nonlocal position
        result = term()
        while position < len(tokens) and tokens[position] == "AND":
            position += 1
            right = term()
            result = result and right
        return result

    def term():
        nonlocal position
        token = tokens[position]
        position += 1
        if token == "(":
            result = alternatives()
            position += 1
            return result
        result = token.removesuffix("+") in COMPATIBLE
        if position < len(tokens) and tokens[position] == "WITH":
            result = result and tokens[position + 1] in COMPATIBLE
            position += 2
        return result

    return alternatives()


def license_texts(package):
    directory = Path(package["manifest_path"]).parent
    names = [path.name for path in directory.iterdir() if path.is_file() and LICENSE_FILE.match(path.name)]
    if package.get("license_file"):
        names.append(package["license_file"])
    texts = []
    for name in sorted(set(names)):
        path = directory / name
        if path.is_file():
            texts.append(path.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n").strip())
    return texts


def main():
    packages = {}
    used_by = {}
    for cwd, package, targets in PROGRAMS:
        wanted = linked_crates(cwd, package, targets)
        metadata = json.loads(run(cwd, "cargo", "metadata", "--format-version", "1", "--locked"))
        found = {(p["name"], p["version"]): p for p in metadata["packages"] if (p["name"], p["version"]) in wanted and p["source"]}
        # (path crates such as the app's UI toolkit print no source: they are not third-party)
        local = {(p["name"], p["version"]) for p in metadata["packages"] if not p["source"]}
        missing = wanted - set(found) - local
        if missing:
            sys.exit(f"not in cargo metadata of {cwd}: {sorted(missing)}")
        for key, p in found.items():
            packages.setdefault(key, p)
            used_by.setdefault(key, set()).add("korat" if package == "korat-app" else package)

    rows, by_text, without_text, refused = [], {}, [], []
    for key in sorted(packages):
        package = packages[key]
        identity = f'{package["name"]} {package["version"]}'
        # Older crates write `MIT/Apache-2.0`, which means OR.
        expression = package.get("license") or ""
        if not expression or not is_compatible(expression):
            refused.append(f"{identity}: {expression or 'no declared license'}")
        users = ", ".join(sorted(used_by[key]))
        rows.append(f"| {package['name']} | {package['version']} | {expression.replace('|', '/')} | {users} |")
        texts = license_texts(package)
        if not texts:
            without_text.append(identity)
        for text in texts:
            by_text.setdefault(text, []).append(identity)
    if refused:
        sys.exit("needs a decision before release:\n  " + "\n  ".join(refused))

    out = [
        "# Third-party licenses",
        "",
        "Generated by `scripts/third-party-licenses.py` from `Cargo.lock` and `app/Cargo.lock`. It lists the Rust crates that the backend",
        "(`korat-serve`, Linux and Windows) and the desktop app (`korat`, macOS and Windows) link, with the license texts those crates publish.",
        "Identical texts are listed once. Where a crate offers a choice of licenses, the choice is not narrowed here; every crate below offers at",
        "least one that is compatible with Korat's GPL-3.0-or-later. What is not a Rust crate (the engine's C++ dependencies, the GPU runtime a",
        "device module carries, the C++ runtime, the tokenizers) is in [`THIRD-PARTY-NOTICES.md`](THIRD-PARTY-NOTICES.md).",
        "",
        f"{len(packages)} crates, {len(by_text)} distinct license texts.",
        "",
        "## Crates",
        "",
        "| Crate | Version | License | Linked by |",
        "|---|---|---|---|",
        *rows,
    ]
    if without_text:
        out += ["", "These crates declare a license above but publish no license file in their package:", "", *[f"- {identity}" for identity in without_text]]
    out += ["", "## License texts"]
    for text, identities in sorted(by_text.items(), key=lambda item: item[1][0]):
        out += ["", f"### {', '.join(identities)}", "", "````text", text, "````"]
    with open(ROOT / "THIRD-PARTY-LICENSES.md", "w", encoding="utf-8", newline="\n") as file:
        file.write("\n".join(out) + "\n")
    print(f"THIRD-PARTY-LICENSES.md: {len(packages)} crates, {len(by_text)} texts, {len(without_text)} crates with no license file")


main()
