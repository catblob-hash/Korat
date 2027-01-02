"""Run with python3 -IB scripts/test_registry.py from the project root."""
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import unittest
from unittest.mock import patch
import tempfile
import os

spec = importlib.util.spec_from_file_location("registry", Path(__file__).with_name("registry.py"))
registry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(registry)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def leb(n):
    return bytes([n]) if n < 128 else bytes([128 | (n & 127)]) + leb(n >> 7)


def wasm(version="1.0.0", **extra):
    info = {"name": "grain", "version": version, "title": "颗粒", "words": {"en": {"颗粒": "Grain"}},
            "nodes": [{"key": "grain", "title": "颗粒", "run": {"plugin": "grain", "net": ["https://example.org/images/"]}}], **extra}
    section = b"\x0ckorat.plugin" + json.dumps(info).encode()
    return b"\0asm\1\0\0\0\0" + leb(len(section)) + section


class ModelExecutors(unittest.TestCase):
    def test_only_official_ids_keep_their_pre_rename_workflow_keys(self):
        self.assertEqual(registry.workflow_key("picture-and-video-model-executor", "load-model"), "load-model")
        self.assertEqual(registry.workflow_key("language-model-executor", "text-gen"), "text-gen")
        self.assertEqual(registry.workflow_key("qwen3-tts-model-executor", "speak"), "qwen-tts.speak")
        self.assertEqual(registry.workflow_key("kokoro-model-executor", "speak"), "kokoro.speak")
        self.assertEqual(registry.workflow_key("other-model-executor", "speak"), "other-model-executor.speak")

    def test_pre_rename_labels_are_scoped_to_the_original_project(self):
        identity = {"platform": "github", "owner_id": registry.OWNER, "repo": "korat-org/korat-plugin-kokoro"}
        old = {"name": "kokoro", "version": "1.0.1", "title": "Kokoro"}
        canonical = dict(old, name="kokoro-model-executor", title="Kokoro Model Executor")
        self.assertEqual(registry.historic_labels(old, identity), old)
        with patch.object(registry, "historic_modules", return_value={"0" * 64: (canonical["name"], canonical["title"])}):
            self.assertEqual(registry.historic_labels(old, identity), canonical)
            for change in ({"owner_id": 1}, {"repo": "another/korat-plugin-kokoro"}, {"platform": "gitlab"}):
                self.assertEqual(registry.historic_labels(old, dict(identity, **change)), old)
        self.assertEqual(registry.manifest(wasm(name="kokoro"))["name"], "kokoro")


class Registration(unittest.TestCase):
    def setUp(self):
        self.index = {"schema": 2, "plugins": []}
        self.files = {"grain.wasm": wasm(), "LICENSE.txt": b"license text"}
        self.api = {}
        self.assets = {}
        self.calls = []
        self.author = "https://github.com/alice/grain"
        self.mirror = "https://codeberg.org/alice/grain"
        self.source = {"name": "grain", "version": "1.0.0", "title": "Film Grain", "about": "Adds film grain.",
                       "author": "Alice", "licence": "MIT", "nodes": [{"key": "grain", "title": "颗粒"}],
                       "words": {"en": {"颗粒": "Film Noise"}}}
        self.repository(self.author)
        mocked = patch.object(registry, "fetch", self.get)
        mocked.start()
        self.addCleanup(mocked.stop)
        ci = patch.object(registry.Project, "check_ci", autospec=True)
        self.ci = ci.start()
        self.addCleanup(ci.stop)

    def get(self, url, limit, platform=None, optional=False):
        if platform:
            self.calls.append(url)
            return self.assets[url]
        self.assertTrue(url.startswith(("https://api.github.com/", "https://codeberg.org/api/v1/",
                                       "https://gitlab.com/api/v4/")))
        if optional and url not in self.api:
            return None
        value = self.api[url]
        return value if isinstance(value, bytes) else json.dumps(value).encode()

    def repository(self, url, version="1.0.0", files=None, downloads=7, repo_id=410, owner=123,
                   source=None, mirrors=(), readme="# Film Grain\n\nAdd film grain.\n\n中文介绍"):
        provider, repo = registry.project_url(url)
        base = {"github": "https://api.github.com/repos/" + repo, "codeberg": "https://codeberg.org/api/v1/repos/" + repo,
                "gitlab": "https://gitlab.com/api/v4/projects/" + repo.replace("/", "%2F")}[provider]
        metadata = {"id": repo_id, "owner": {"id": owner}, "full_name": repo, "private": False, "default_branch": "main",
                    "topics": ["image", "colors", "official", "图像"]}
        if provider == "gitlab":
            metadata.update(path_with_namespace=repo, visibility="public", namespace={"id": owner + 100, "kind": "user"}, owner={"id": owner})
        self.api[base] = metadata
        source = dict(self.source if source is None else source, version=version, mirrors=list(mirrors))
        for file, data in (("plugin.json", source), ("README.md", readme.encode())):
            raw = {"github": f"{base}/contents/{file}?ref=main", "codeberg": f"{base}/raw/{file}?ref=main",
                   "gitlab": f"{base}/repository/files/{file}/raw?ref=main"}[provider]
            self.api[raw] = data
        releases = self.api.setdefault(base + "/releases" + ("?limit=100" if provider == "codeberg" else "?per_page=100"), [])
        releases[:] = [r for r in releases if r["tag_name"] != "v" + version]
        items = []
        for name, content in (files or self.files).items():
            item = {"name": name, "size": len(content)}
            if provider in ("github", "codeberg"):
                item["download_count"] = downloads if name.endswith(".wasm") else 999
            if provider == "github":
                item["digest"] = "sha256:" + sha(content)
            asset_url = registry.location({"platform": provider, "repo": repo, "tag": "v" + version}, name)
            if provider == "gitlab":
                item["direct_asset_url"] = asset_url
            self.assets[asset_url] = content
            items.append(item)
        releases.append({"tag_name": "v" + version, "assets": {"links": items} if provider == "gitlab" else items})

    def register(self, url=None):
        def preview(entry, projects):
            self.projects = [p.home for p in projects]
            self.readme = entry.pop("readme", "")
        return registry.synchronize(self.index, url or self.author, preview=preview)

    @property
    def entry(self):
        return self.index["plugins"][0]

    def test_registration_and_recount(self):
        self.register()
        p = self.entry
        self.assertFalse(p["official"])
        self.assertEqual(p["title"], "Film Grain")
        self.assertEqual(p["about"], "Adds film grain.")
        self.assertEqual(p["tags"], ["image", "colors", "图像"])
        self.assertNotIn("中文", self.readme)
        self.assertNotIn("words", p)
        self.assertEqual(p["project"]["repo_id"], 410)
        self.assertEqual(len(self.calls), 2)
        release, = p["versions"]
        self.assertEqual(release["sites"], ["https://example.org/images/"])
        self.assertEqual(release["nodes"], [{"key": "grain.grain", "title": "Film Noise", "en": "Film Noise"}])
        self.assertEqual(release["sha256"], sha(self.files["grain.wasm"]))
        self.assertEqual(p["downloads"], 7)
        self.assertFalse(self.register())
        self.repository(self.author, downloads=19)
        self.register()
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(self.entry["downloads"], 19)

    def test_each_source_each_file(self):
        urls = [self.mirror, "https://gitlab.com/alice/grain"]
        self.repository(self.author, mirrors=urls)
        self.register()
        for url in urls:
            self.repository(url, downloads=5)
            self.register(url)
        self.assertCountEqual(self.calls, self.assets)
        self.assertCountEqual(self.projects, [self.author, *urls])
        p = self.entry
        self.assertEqual(p["downloads"], 12)
        self.assertTrue(p["downloads_partial"])
        self.assertEqual([r.get("downloads") for r in p["repositories"]], [7, 5, None])
        self.assertEqual(len(p["versions"][0]["sources"]), 3)

    def test_description_and_tags_across_different_releases(self):
        gitlab = "https://gitlab.com/alice/grain"
        self.repository(self.author, mirrors=[gitlab, self.mirror])
        self.register()
        self.repository(self.mirror, version="2.0.0", files={"grain.wasm": wasm("2.0.0")},
                        source=dict(self.source, about="On Codeberg."), readme="Codeberg readme.")
        self.api["https://codeberg.org/api/v1/repos/alice/grain"]["topics"] = ["Image", "video", "video"]
        self.register(self.mirror)
        self.repository(gitlab, source=dict(self.source, about="On GitLab."), readme="GitLab readme.")
        key = "https://gitlab.com/api/v4/projects/alice%2Fgrain"
        self.api[key]["topics"] = [" COLORs ", "filter", "VIDEO"]
        self.register(gitlab)
        self.assertEqual(self.entry["versions"][0]["version"], "2.0.0")
        self.assertEqual(self.entry["about"], self.source["about"])
        self.assertIn("Add film grain.", self.readme)
        self.assertEqual(self.entry["home"], self.author)
        self.assertCountEqual(self.entry["tags"], ["image", "colors", "图像", "filter", "video"])
        self.api["https://api.github.com/repos/alice/grain/releases?per_page=100"].clear()
        self.api[key]["topics"] = ["video"]
        self.register(gitlab)
        self.assertEqual(self.entry["about"], "On GitLab.")
        self.assertEqual(self.readme, "GitLab readme.")
        self.assertCountEqual(self.entry["tags"], ["image", "colors", "图像", "video"])

    def test_mirror_must_be_declared(self):
        self.register()
        self.repository(self.mirror)
        with self.assertRaisesRegex(ValueError, "not listed"):
            self.register(self.mirror)
        self.repository(self.author, readme=f"Mirror at [Codeberg]({self.mirror})")
        self.register(self.mirror)
        self.assertEqual(len(self.entry["repositories"]), 2)

    def test_mismatch_blocks_whole_submission(self):
        self.repository(self.author, mirrors=[self.mirror])
        self.register()
        expected = deepcopy(self.index)
        for file in self.files:
            content = self.files[file]
            self.repository(self.mirror, files={**self.files, file: content[:-1] + b"?"})
            with self.assertRaisesRegex(ValueError, "different bytes"):
                self.register(self.mirror)
            self.assertEqual(self.index, expected)
        self.repository(self.mirror, files={"grain.wasm": self.files["grain.wasm"]})
        with self.assertRaisesRegex(ValueError, "changed"):
            self.register(self.mirror)

    def test_new_version_independent_sources_and_nodes(self):
        self.repository(self.author, mirrors=[self.mirror])
        self.register()
        self.repository(self.mirror, downloads=0)
        self.register(self.mirror)
        self.assertEqual(self.entry["repositories"][1]["downloads"], 0)
        new = wasm("1.1.0", nodes=[{"key": "noise", "title": "Noise"}])
        self.repository(self.author, version="1.1.0", files={"grain.wasm": new}, mirrors=[self.mirror], downloads=9)
        self.register()
        newer, older = self.entry["versions"]
        self.assertEqual((len(newer["sources"]), len(older["sources"])), (1, 2))
        self.assertNotEqual(newer["sha256"], older["sha256"])
        self.assertEqual(newer["nodes"], [{"key": "grain.noise", "title": "Noise", "en": "Noise"}])
        self.assertEqual(self.entry["downloads"], 16)
        self.assertEqual(len(self.entry["repositories"]), 2)

    def test_missing_english_metadata(self):
        self.repository(self.author, source={"name": "grain", "title": "胶片", "about": "简介"}, readme="简介")
        self.register()
        self.assertEqual(self.entry["title"], "Grain")
        self.assertEqual(self.entry["about"], "")
        self.assertEqual(self.entry["versions"][0]["nodes"][0]["title"], "Grain")
        self.assertEqual(registry.node_list({"name": "grain", "nodes": [{"key": "noise", "title": "噪声"}]})[0]["title"], "noise")

    def test_peer_can_originate_a_version_while_other_host_is_offline(self):
        self.repository(self.author, mirrors=[self.mirror])
        self.register()
        self.repository(self.mirror)
        self.register(self.mirror)
        self.assertEqual(self.ci.call_count, 2)
        self.api["https://api.github.com/repos/alice/grain/releases?per_page=100"].clear()
        self.repository(self.mirror, version="2.0.0", files={"grain.wasm": wasm("2.0.0")},
                        source=dict(self.source, title="New Grain"))
        registry.refresh(self.index, registry.empty_state(), scheduled=True, preview=lambda p, repos: p.pop("readme"))
        newer, older = self.entry["versions"]
        self.assertEqual(self.entry["home"], self.mirror)
        self.assertEqual(self.entry["title"], "New Grain")
        self.assertEqual((len(newer["sources"]), len(older["sources"])), (1, 2))
        self.assertEqual(self.ci.call_count, 3)
        self.register(self.mirror)
        self.assertEqual(self.ci.call_count, 3)

    def test_additional_repository_authorized_by_any_joined_account(self):
        self.repository(self.author, mirrors=[self.mirror])
        self.register()
        third = "https://gitlab.com/alice/grain"
        self.repository(self.mirror, mirrors=[third])
        self.register(self.mirror)
        self.api["https://api.github.com/repos/alice/grain/releases?per_page=100"].clear()
        self.repository(third)
        self.register(third)
        self.assertEqual(len(self.entry["repositories"]), 3)

    def test_only_the_pinned_organization_can_own_an_official_repository(self):
        official = "https://github.com/korat-org/korat-plugin-kokoro"
        self.repository(official, owner=registry.OWNER)
        meta = self.api[registry.api_for(*registry.project_url(official))]
        meta["owner"]["type"] = "Organization"
        meta["organization"] = meta["owner"]
        self.assertEqual(registry.repository(official)[2]["owner_id"], registry.OWNER)
        meta["owner"]["id"] += 1
        with self.assertRaisesRegex(ValueError, "user-owned"):
            registry.repository(official)

    def test_official_additional_host_requires_pinned_github_authorization(self):
        official = "https://github.com/korat-org/korat-plugin-kokoro"
        metadata = dict(self.source, name="kokoro-model-executor", title="Kokoro Model Executor", licence="Apache-2.0")
        files = {"kokoro.wasm": wasm(name="kokoro-model-executor", title="Kokoro Model Executor", licence="Apache-2.0")}
        self.repository(official, files=files, owner=registry.OWNER, source=metadata, mirrors=[self.mirror])
        self.repository(self.mirror, files=files, source=metadata)
        identity = registry.repository(official)[2]
        self.index["plugins"] = [{"name": "kokoro-model-executor", "official": True, "versions": [], "project": identity}]
        self.register(official)
        self.register(self.mirror)
        self.assertEqual(self.entry["project"], identity)
        self.assertEqual(self.entry["home"], official)
        self.assertEqual(len(self.entry["mirrors"]), 1)
        third = "https://gitlab.com/alice/grain"
        self.repository(self.mirror, files=files, source=metadata, mirrors=[third])
        self.repository(third, files=files, source=metadata)
        with self.assertRaisesRegex(ValueError, "not listed"):
            self.register(third)
        self.entry["project"]["owner_id"] = 123
        with self.assertRaisesRegex(ValueError, "official"):
            self.register(self.mirror)

    def test_pending_check_leaves_existing_versions_intact(self):
        self.repository(self.author, mirrors=[self.mirror])
        self.register()
        saved = deepcopy(self.entry)
        self.ci.side_effect = ValueError("check pending")
        self.repository(self.mirror)
        with self.assertRaisesRegex(ValueError, "check pending"):
            self.register(self.mirror)
        self.assertEqual(self.entry, saved)
        self.repository(self.author, version="1.1.0", files={"grain.wasm": wasm("1.1.0")})
        with self.assertRaisesRegex(ValueError, "check pending"):
            self.register()
        self.assertEqual(self.entry, saved)

    def test_release_and_project_pins(self):
        self.register()
        expected = deepcopy(self.index)
        for change in ({"owner": 42}, {"repo_id": 411}, {"files": {"grain.wasm": self.files["grain.wasm"]}},
                       {"files": {**self.files, "LICENSE.txt": b"LICENSE text"}}):
            self.repository(self.author, **change)
            with self.assertRaisesRegex(ValueError, "changed"):
                self.register()
            self.assertEqual(self.index, expected)

    def test_no_untrusted_official_flag(self):
        for info in [{"name": "pictures"}, {"name": "korat-fake"}, {"name": "disabled"}]:
            self.repository(self.author, source=info)
            with self.assertRaisesRegex(ValueError, "reserved"):
                self.register()
        self.repository(self.author, files={"grain.wasm": wasm(official=True)})
        with self.assertRaisesRegex(ValueError, "reserved"):
            self.register()
        self.assertFalse(self.index["plugins"])

    def test_invalid_structures(self):
        data = wasm()
        for bad in [data[:-1], data + data[8:], data + b"\0\x80", data + b"\x04\x01\xff",
                    wasm("9.0.0"), wasm(nodes=[]), wasm(nodes=[{"key": "sample"}]),
                    wasm(nodes=[{"key": "x.y", "title": "X"}]), wasm(nodes=[{"key": "x", "title": "X"}]*2)]:
            self.repository(self.author, files={"grain.wasm": bad})
            with self.assertRaises(ValueError):
                self.register()
            self.assertFalse(self.index["plugins"])

    def test_workflow_keys(self):
        def keys(plugin, ids):
            return [registry.workflow_key(plugin, key) for key in ids]
        self.assertEqual(keys("pictures", ["sample", "load-model"]), ["sample", "load-model"])
        self.assertEqual(keys("language", ["text-gen", "load-llm", "llm-serve", "other"]),
                         ["text-gen", "load-llm", "llm-serve", "language.other"])
        self.assertEqual(keys("other", ["text-gen", "sample"]), ["other.text-gen", "other.sample"])

    def test_official_contract(self):
        correct = dict(name="picture-and-video-model-executor", title="Picture and Video Model Executor", licence="Apache-2.0")
        registry.official_metadata(correct, correct["name"])
        for change in [dict(title="Pictures and Video"), dict(name="pictures"), dict(licence="MIT")]:
            with self.assertRaises(ValueError):
                registry.official_metadata(dict(correct, **change), correct["name"])
        self.repository(self.author, source=dict(self.source, title="Not the ID", licence="MIT"))
        self.register()
        self.assertEqual(self.entry["name"], "grain")

    def test_organization_exception_is_scoped(self):
        addr = "https://github.com/korat-org/korat-plugin-kokoro"
        self.repository(addr, owner=registry.OWNER)
        meta = self.api["https://api.github.com/repos/korat-org/korat-plugin-kokoro"]
        meta["owner"]["type"] = "Organization"
        meta["organization"] = meta["owner"]
        self.assertEqual(registry.repository(addr)[2]["owner_id"], registry.OWNER)
        meta["owner"]["id"] += 1
        with self.assertRaises(ValueError):
            registry.repository(addr)

    def test_input_validation(self):
        self.assertEqual(registry.project_url(self.author + ".git/"), ("github", "alice/grain"))
        for bad in ["http://github.com/a/b", "https://github.com@evil.org/a/b", "https://github.com/a/b/releases",
                    self.author + "\n" + self.mirror, self.author + "?a=b", "https://gitlab.com/a/..", "file:///x", "https://127.0.0.1/a/b"]:
            with self.assertRaises(ValueError):
                registry.project_url(bad)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            registry.parse('{"name":"a","name":"b"}')

    def test_redirects_and_credentials(self):
        registry.destination("github", "https://release-assets.githubusercontent.com/a?file=x")
        for url in ["https://127.0.0.1/", "https://github.com:443/x", "http://github.com/",
                    "https://github.com.evil.io/", "https://a.github.com/", "https://github.com@evil.org/",
                    "https://github.com\\@evil.org/", "https://github.com/\n", "file:///tmp/a"]:
            with self.assertRaises(ValueError):
                registry.destination("github", url)
        with patch("socket.getaddrinfo", return_value=[(2, 1, 6, "", ("127.0.0.1", 443))]):
            with self.assertRaises(OSError):
                registry.public_socket(("github.com", 443), 1)

    def test_untrusted_assets_cannot_write_other_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for folder in ("plugins", "docs/catalog"):
                (root / folder).mkdir(parents=True)
            index = root / "plugins/catalog.json"
            content = b"An English README"
            name = sha(content)
            asset = root / "docs/catalog" / (name + ".txt")
            asset.write_bytes(content)
            entry = {"name": "grain", "readme_sha256": name, "readme_bytes": len(content)}
            self.index["plugins"].append(entry)
            index.write_text(json.dumps(self.index))
            (root / "docs/plugins.json").write_bytes(index.read_bytes())
            stage = root / "stage"
            registry.transfer(stage, index_path=index)
            asset.unlink()
            registry.transfer(stage, publish=True, index_path=index)
            self.assertEqual(asset.read_bytes(), content)
            (stage / "catalog" / asset.name).write_bytes(b"?" * len(content))
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                registry.transfer(stage, publish=True, index_path=index)
            entry["readme_sha256"] = "../../escape"
            (stage / "index.json").write_text(json.dumps(self.index))
            with self.assertRaisesRegex(ValueError, "content address"):
                registry.transfer(stage, publish=True, index_path=index)


if __name__ == "__main__":
    unittest.main()
