"""Run inside the virtual environment described in docs/registration.md."""
import hashlib
import importlib.util
import io
from pathlib import Path
import tempfile
import unittest
from PIL import Image

spec = importlib.util.spec_from_file_location("previews", Path(__file__).with_name("registry_previews.py"))
previews = importlib.util.module_from_spec(spec)
spec.loader.exec_module(previews)


class Project:
    def __init__(self, platform, version, data=None):
        self.platform, self.repo = platform, "team/project"
        host = {"github": "github.com", "gitlab": "gitlab.com", "codeberg": "codeberg.org"}[platform]
        self.home = f"https://{host}/{self.repo}"
        self.releases = {version: {"tag": "v" + version}}
        self.identity = {"owner_id": 42}
        self.avatar = {"github": "https://avatars.githubusercontent.com/u/42?v=4",
                       "gitlab": "https://gitlab.com/uploads/-/system/user/avatar/42/profile.png",
                       "codeberg": "https://codeberg.org/avatars/abcd"}[platform]
        self.branch = "trunk"
        self.readme = "![Preview](./docs/art.png)\n\n# Plugin" if data else "# Plugin"
        self.files = {"docs/art.png": data}
        self.calls = []
        self.avatar_bytes = None
        self.stars, self.forks = 0, 18

    def raw(self, path, branch, limit):
        assert branch == self.branch and limit == previews.MAX_INPUT
        self.calls.append(path)
        data = self.files.get(path)
        if isinstance(data, Exception):
            raise data
        return data

    def public(self, url, limit):
        assert url == self.avatar and limit == previews.MAX_INPUT
        self.calls.append(url)
        return self.avatar_bytes


def release(version, *sources):
    return dict(version=version, channel="stable", sources=[
        dict(platform=p.platform, repo=p.repo, tag="v" + version) for p in sources
    ])


class PreviewTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        previews.OUTPUT = Path(directory.name)
        self.out = previews.OUTPUT
        pic = io.BytesIO()
        Image.new("RGBA", (600, 210), (50, 200, 60, 90)).save(pic, "PNG")
        self.png = pic.getvalue()

    def check_image(self, image, size):
        file = self.out / (image["sha256"] + ".webp")
        self.assertNotIn("path", image)
        self.assertEqual(hashlib.sha256(file.read_bytes()).hexdigest(), image["sha256"])
        self.assertEqual(file.stat().st_size, image["bytes"])
        self.assertLessEqual(image["bytes"], 36 << 10)
        with Image.open(file) as im:
            self.assertEqual(im.size, size)
            self.assertEqual(im.getchannel("A").getextrema(), (90, 90))

    def test_github_first_even_if_a_peer_published_a_newer_version(self):
        a = Project("gitlab", "2.0.0", self.png)
        b = Project("github", "1.0.0", self.png)
        pack = {"versions": [release("1.0.0", b), release("2.0.0", a)]}
        previews.preview(pack, [a,b])
        self.assertEqual("github", pack["preview"]["platform"])
        self.assertEqual("1.0.0", pack["preview"]["version"])
        self.assertEqual("readme", pack["preview"]["source"])
        self.assertFalse(a.calls)
        self.check_image(pack["preview"], (600, 210))

    def test_all_readmes_come_before_avatars_and_blocked_versions_are_skipped(self):
        a = Project("github", "2.0.0", b"broken")
        a.avatar_bytes = self.png
        b = Project("codeberg", "2.0.0", self.png)
        c = Project("gitlab", "1.0.0", self.png)
        entry = {"versions":[release("2.0.0", a,b), release("1.0.0", c)]}
        previews.preview(entry, [a,b,c])
        self.assertEqual(entry["preview"]["platform"], "gitlab")
        self.assertNotIn("preview_unavailable", entry)
        entry["blocked"] = ["1.0.0"]
        c.calls.clear()
        previews.preview(entry, [a,b,c])
        self.assertEqual(entry["preview"]["platform"], "codeberg")
        self.assertFalse(c.calls)
        self.assertNotIn(a.avatar, a.calls)

    def test_markdown_html_and_references_use_the_first_real_illustration(self):
        for link in ['[![Test][art]](https://example.com)\n\n[art]: docs/art.png "Cover"',
                     '<div><img alt="预览" src="docs/art.png"></div>',
                     '![预览](https://raw.githubusercontent.com/team/project/trunk/docs/art.png?raw=1)',
                     '![Preview](https://github.com/team/project/blob/trunk/docs/art.png)']:
            p = Project("github", "1.0.0", self.png)
            p.readme = ('`![x](code.png)`\n\n<!-- ![x](hidden.png) -->\n\n'
                        '![Build](badge.png)\n\n' + link + '\n\n![Second](later.png)')
            data, dark = previews.repository_image(p)
            self.assertTrue(data, link)
            self.assertIsNone(dark)
            self.assertEqual(p.calls, ["docs/art.png"])

    def test_no_guessed_files_external_images_or_path_traversal(self):
        p = Project("github", "1.0.0")
        p.source = {"preview": "photo.png"}
        p.readme = "\n".join("![test]("+url+")" for url in (
            "https://outside.example/p.png", "https://github.com/other/project/blob/trunk/cover.png",
            "../escape.png", "%2e%2e/escape.png", "//host/file.png", "data:image/png;base64,1"))
        p.avatar_bytes = self.png
        entry = {"readme": "abcé" * 7000, "versions": [release("1.0.0", p)], "preview": {"path": "old.jpg"}}
        previews.preview(entry, [p])
        self.assertEqual(p.calls, [p.avatar])
        self.assertEqual(entry["preview"]["source"], "owner")
        self.assertEqual((entry["preview"]["stars"], entry["preview"]["forks"]), (0,18))
        self.check_image(entry["preview"], (128,128))
        self.assertNotIn("readme", entry)
        file = self.out / (entry["readme_sha256"] + ".txt")
        self.assertLessEqual(len(file.read_bytes()), 16 << 10)
        self.assertTrue(file.read_text(encoding="utf-8").startswith("abcé"))

    def test_picture_preserves_day_and_night_and_rejects_external_svg_resources(self):
        p = Project("github", "1.0.0")
        p.readme = ('<picture>\n<source media="(prefers-color-scheme: dark)" srcset="dark.svg">\n'
                    '<img src="light.svg" alt="Project">\n</picture>')
        svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 300"><path fill="{}" d="M0 0H600V200H0Z"/></svg>'
        p.files = {name+".svg":svg.format(color).encode() for name,color in [("dark", "white"), ("light", "black")]}
        entry = {"versions":[release("1.0.0",p)]}
        previews.preview(entry,[p])
        self.assertNotEqual(entry["preview"]["dark_sha256"],entry["preview"]["sha256"])
        self.assertIsNone(previews.thumbnail(b'<svg viewBox="0 0 500 200"><image href="file:///tmp/x"/></svg>',svg=True))

    def test_unavailable_and_recovery(self):
        p = Project("github", "1.0.0", self.png)
        q = Project("gitlab", "1.0.0")
        entry = {"versions": [release("1.0.0", p, q)]}
        p.files["docs/art.png"] = TimeoutError()
        p.avatar = "https://avatars.githubusercontent.com/u/999"
        previews.preview(entry, [q,p])
        self.assertTrue(entry["preview_unavailable"])
        self.assertNotIn("preview", entry)
        self.assertNotIn(p.avatar, p.calls)
        q.avatar_bytes = self.png
        previews.preview(entry,[q,p])
        self.assertEqual(entry["preview"]["platform"],"gitlab")
        self.assertNotIn("preview_unavailable",entry)
        p.files["docs/art.png"] = self.png
        previews.preview(entry,[q,p])
        self.assertEqual(entry["preview"]["source"],"readme")
        self.assertNotIn("stars",entry["preview"])


if __name__ == "__main__":
    unittest.main()
