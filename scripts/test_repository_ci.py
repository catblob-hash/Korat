"""End-to-end provider protocol fixtures, no credentials or live requests."""
from copy import deepcopy
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

ci = runpy.run_path(str(Path(__file__).with_name("repository_ci.py")))
FILES = [{"file":"grain.wasm","sha256":"f"*64,"bytes":99},{"file":"sample.txt","sha256":"1"*64,"bytes":20}]
REV = "a"*40


def project(platform):
    return SimpleNamespace(platform=platform, api="https://api.example.org/project", repo="alice/grain",
                           releases={"1.0.0":{"tag":"v1.0.0"}})


def provider(p, state="success"):
    pin = ci["report"](p,"1.0.0",FILES,REV)

    def get(url, limit, host=None):
        path = url.removeprefix(p.api)
        if path == "/git/ref/tags/v1.0.0":
            data = {"ref":"refs/tags/v1.0.0","object":{"type":"tag","sha":"c"*40}}
        elif path == "/git/tags/" + "c"*40:
            data = {"object":{"type":"commit","sha":REV}}
        elif path == "/repository/tags/v1.0.0":
            data = {"name":"v1.0.0","commit":{"id":REV}}
        elif path == "/tags/v1.0.0":
            data = {"name":"v1.0.0","commit":{"sha":REV}}
        elif path == "/commits/" + REV + "/status" and p.platform in ("github","codeberg"):
            k = "state" if p.platform == "github" else "status"
            data = {"sha":REV,"statuses":[{"context":"korat/review/v1.0.0",k:state,"description":"sha256:"+pin}]}
        elif path == "/jobs/artifacts/v1.0.0/raw/korat-review.json?job=korat-review" and host == "gitlab":
            data = {"sha256":pin if state == "success" else ""}
        else:
            raise AssertionError(path)
        return json.dumps(data).encode()
    return get


class Protocol(unittest.TestCase):
    def test_all_providers_and_changed_assets(self):
        for platform in ci["TARGETS"]:
            p = project(platform)
            check = ci["verify"]
            self.assertTrue(check(p,"1.0.0",FILES[::-1],provider(p)))
            for files in [FILES[:1], [FILES[0],dict(FILES[1],bytes=2)], [dict(FILES[0],sha256="0"*64),FILES[1]]]:
                with self.assertRaises(ValueError):
                    check(p,"1.0.0",files,provider(p))
            with self.assertRaises(ValueError):
                check(p,"1.0.0",FILES,provider(p,"failed"))

    def test_report_is_bound_to_repository_tag_and_revision(self):
        p = project("github")
        get = provider(p)
        p.repo = "someone/grain"
        with self.assertRaises(ValueError):
            ci["verify"](p,"1.0.0",FILES,get)
        signature = ci["report"](p,"1.0.0",FILES,REV)
        self.assertNotEqual(signature, ci["report"](p,"1.0.0",FILES,"b"*40))
        other = deepcopy(p)
        other.releases["1.0.0"]["tag"] = "1.0.0"
        self.assertNotEqual(signature,ci["report"](other,"1.0.0",FILES,REV))

    def test_installer_refuses_existing_workflow(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            config = path / ".gitlab-ci.yml"
            config.write_text("existing")
            with self.assertRaises(ValueError):
                ci["install"]("gitlab",path)
            self.assertEqual(config.read_text(),"existing")
            self.assertFalse((path / ".korat").exists())


if __name__ == "__main__":
    unittest.main()
