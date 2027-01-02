"""Owner proof, reservation and availability tests. No network access."""
from copy import deepcopy
import datetime as dt
import json
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch

fixtures = runpy.run_path(str(Path(__file__).with_name("test_registry.py")))
registry = fixtures["registry"]
review = registry.review()
BASE = dt.datetime(2027, 1, 1, 1, 0, tzinfo=dt.timezone.utc).timestamp()


def stamp(seconds):
    return dt.datetime.fromtimestamp(seconds, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def issue_event(body, number=1, actor=123, when=BASE):
    user = {"id": actor, "type": "User"}
    issue = {"number": number, "user": user, "body": body, "state": "open",
             "created_at": stamp(when), "updated_at": stamp(when)}
    return {"action": "opened", "repository": {"full_name": "korat-org/Korat"}, "issue": issue, "sender": dict(user)}


def command(action, target, proofs=(), nonce="a" * 32):
    return "Korat request v1\n" + json.dumps({"action": action, "target": target, "proofs": list(proofs), "nonce": nonce})


class AuthorFlow(unittest.TestCase):
    def setUp(self):
        self.f = fixtures["Registration"]("test_registration_and_recount")
        self.f.setUp()
        self.addCleanup(self.f.doCleanups)
        self.state = registry.empty_state()
        self.url = self.f.author
        self.other = "https://gitlab.com/bob/grain"

    def apply(self, event, actor=None, when=BASE):
        registry.process_event(self.f.index, self.state, event, when, actor, lambda p, projects: p.pop("readme", None))

    def proof(self, host="gitlab", repo="bob/grain", owner=234, action="register", target=None,
              identifier="7", actor=123, nonce="a"*32):
        record = {"platform": host, "repo": repo, "issue": identifier}
        issue = {"state": "opened" if host == "gitlab" else "open",
                 "created_at": stamp(BASE - 60), "updated_at": stamp(BASE - 60)}
        proof = f"Korat proof v1 {action} {target or self.other} {actor}:{nonce}"
        if host == "gitlab":
            issue.update(project_id=410, iid=int(identifier), author={"id": owner}, description=proof)
        else:
            issue.update(number=int(identifier), user={"id": owner}, body=proof)
        self.f.api[registry.api_for(host, repo) + "/issues/" + identifier] = issue
        return record, issue

    def test_only_original_human_owner(self):
        for change in ("sender", "edit", "forward", "pr", "bot", "expired", "owner"):
            event = issue_event(self.url)
            if change == "sender":
                event["sender"]["id"] = 22
            elif change == "edit":
                event["action"] = "edited"
            elif change == "forward":
                event["repository"]["full_name"] = "somewhere/else"
            elif change == "pr":
                event["issue"]["pull_request"] = {"url": "https://example.com"}
            elif change == "bot":
                event["issue"]["user"]["type"] = "Bot"
            elif change == "expired":
                event = issue_event(self.url, when=BASE-1801)
            elif change == "owner":
                event = issue_event(self.url, actor=122)
            with self.assertRaises(ValueError, msg=change):
                self.apply(event)
        with self.assertRaises(ValueError):
            self.apply(issue_event(self.url), "999")
        self.apply(issue_event(self.url), "123")
        with self.assertRaisesRegex(ValueError, "already consumed"):
            self.apply(issue_event(self.url))
        self.assertEqual(self.f.entry["project"]["owner_id"], 123)

    def test_gitlab_and_codeberg_primaries_require_owner_proofs(self):
        for host, url in (("gitlab", self.other), ("codeberg", "https://codeberg.org/bob/grain")):
            self.f.index = {"schema": 2, "plugins": []}
            self.state = registry.empty_state()
            self.f.repository(url, owner=234)
            with self.assertRaisesRegex(ValueError, "proof format"):
                self.apply(issue_event(url))
            proof, _ = self.proof(host=host, target=url)
            self.apply(issue_event(command("register", url, [proof])))
            self.assertEqual(self.f.entry["project"]["platform"], host)
            self.assertEqual(self.f.entry["project"]["owner_id"], 234)
            self.assertEqual(self.f.entry["home"], url)

    def test_gitee_registration_disabled(self):
        url = "https://gitee.com/bob/grain"
        with self.assertRaises(ValueError):
            self.apply(issue_event(command("register", url)))
        with self.assertRaises(ValueError):
            self.f.register(url)

    def test_personal_accounts_only(self):
        self.f.api["https://api.github.com/repos/alice/grain"]["owner"]["type"] = "Organization"
        with self.assertRaisesRegex(ValueError, "individual"):
            self.apply(issue_event(self.url))
        self.f.repository(self.other, owner=234)
        self.f.api["https://gitlab.com/api/v4/projects/bob%2Fgrain"]["namespace"]["kind"] = "group"
        with self.assertRaisesRegex(ValueError, "user-owned"):
            self.apply(issue_event(command("register", self.other)))

    def test_proof_must_be_new_authentic_and_bound_to_request(self):
        self.f.repository(self.url, mirrors=[self.other])
        self.apply(issue_event(self.url))
        self.f.repository(self.other, owner=234)
        bad = [{"author": {"id": 334}}, {"author": {"id": 234, "bot": True}}, {"updated_at": stamp(BASE - 10)},
               {"last_edited_at": stamp(BASE-55)}, {"project_id": 411}, {"iid": 8}, {"description": "other"},
               {"created_at": stamp(BASE-2000), "updated_at": stamp(BASE-2000)}]
        for change in bad:
            proof, issue = self.proof()
            issue.update(change)
            with self.assertRaises(ValueError, msg=change):
                self.apply(issue_event(command("register", self.other, [proof]), 2))
        proof, _ = self.proof()
        with self.assertRaisesRegex(ValueError, "mismatch"):
            self.apply(issue_event(command("register", self.other, [proof]), 2, actor=124))
        self.apply(issue_event(command("register", self.other, [proof]), 2))
        self.assertEqual(self.f.entry["mirrors"][0]["owner_id"], 234)
        with self.assertRaisesRegex(ValueError, "already consumed"):
            self.apply(issue_event(command("register", self.other, [proof]), 3))

    def test_two_account_unlist_and_restore(self):
        github = "https://github.com/bob/grain"
        self.f.repository(self.url, mirrors=[github])
        self.apply(issue_event(self.url))
        self.f.repository(github, owner=234, repo_id=999)
        self.apply(issue_event(github, 2, actor=234))
        with self.assertRaisesRegex(ValueError, "missing"):
            self.apply(issue_event(command("unlist", "grain"), 3))
        proof, _ = self.proof(host="github", action="unlist", target="grain")
        self.apply(issue_event(command("unlist", "grain", [proof]), 3))
        self.assertEqual(self.f.index["plugins"], [])
        saved = self.state["unlisted"][0]
        self.assertEqual(saved["reason"], "author")
        self.assertEqual(saved["home"], self.url)
        with self.assertRaisesRegex(ValueError, "missing"):
            self.apply(issue_event(github, 4, actor=234))
        with self.assertRaisesRegex(ValueError, "missing"):
            self.apply(issue_event(self.url, 4))
        new_proof, _ = self.proof(host="github", target=github, identifier="8", nonce="b"*32)
        self.apply(issue_event(command("register", github, [new_proof], "b"*32), 4))
        self.assertEqual(self.state["unlisted"], [])
        self.assertEqual(self.f.entry["versions"], saved["versions"])

    def test_transferred_mirror_cannot_coauthorize(self):
        self.f.repository(self.url, mirrors=[self.other])
        self.apply(issue_event(self.url))
        self.f.repository(self.other, owner=234)
        proof, _ = self.proof()
        self.apply(issue_event(command("register", self.other, [proof]), 2))
        self.f.repository(self.other, owner=235)
        with self.assertRaisesRegex(ValueError, "ownership|identity changed"):
            self.apply(issue_event(command("unlist", "grain", nonce="b"*32), 3))

    def test_automatic_removal_keeps_identity_and_history(self):
        self.apply(issue_event(self.url))
        original = deepcopy(self.f.entry)
        releases = self.f.api["https://api.github.com/repos/alice/grain/releases?per_page=100"]
        releases.clear()
        for interval in (0, 1, 6, 12):
            with patch.object(registry, "now_utc", return_value=stamp(BASE + interval*3600)):
                registry.refresh(self.f.index, self.state, scheduled=True, preview=lambda p, repos: p.pop("readme", None))
            if interval < 12:
                self.assertEqual(self.f.entry, original)
        self.assertEqual(self.f.index["plugins"], [])
        hidden = self.state["unlisted"][0]
        self.assertEqual(hidden["reason"], "unavailable")
        self.assertEqual(hidden["versions"][0]["sha256"], original["versions"][0]["sha256"])
        self.f.repository(self.url, repo_id=413)
        with self.assertRaises(ValueError):
            self.apply(issue_event(self.url, 2))
        self.f.repository(self.url)
        self.apply(issue_event(self.url, 2))
        self.assertEqual(self.f.entry["versions"], original["versions"])

    def test_one_healthy_mirror_prevents_removal(self):
        self.f.repository(self.url, mirrors=[self.f.mirror])
        self.f.register()
        self.f.repository(self.f.mirror)
        self.f.register(self.f.mirror)
        self.f.api["https://api.github.com/repos/alice/grain/releases?per_page=100"].clear()
        for i in range(4):
            with patch.object(registry, "now_utc", return_value=stamp(BASE+i*21600)):
                registry.refresh(self.f.index, self.state, scheduled=True, preview=lambda p, repos: p.pop("readme", None))
        self.assertTrue(self.f.index["plugins"])
        self.assertFalse(self.state["failures"])

    def test_transient_and_rate_limit_errors_do_not_count(self):
        self.apply(issue_event(self.url))
        for failure in (TimeoutError(), OSError("HTTP 429"), OSError("HTTP 503"), json.JSONDecodeError("unexpected", "", 0)):
            with patch.object(registry, "fetch", side_effect=failure):
                registry.refresh(self.f.index, self.state, scheduled=True, preview=lambda p, repos: p.pop("readme", None))
        self.assertFalse(self.state["failures"])

    def test_withdraw_one_release_without_losing_others(self):
        self.apply(issue_event(self.url))
        older = self.f.entry["versions"][0]
        newer = deepcopy(older)
        newer["version"] = "1.1.0"
        self.f.entry["versions"].insert(0, newer)
        for i in range(3):
            review["inspect"](self.f.index, self.state, lambda p, v, s: v is older, stamp(BASE+i*21600))
        self.assertEqual(newer["channel"], "withdrawn")
        self.assertEqual(older["channel"], "stable")
        self.assertEqual(self.f.entry["name"], "grain")

    def test_inspection_window_is_bounded(self):
        self.apply(issue_event(self.url))
        entries = self.f.index["plugins"]
        for i in range(40):
            entries.append(dict(deepcopy(entries[0]), name="other-" + str(i)))
        checked = []
        for i in range(2):
            review["inspect"](self.f.index, self.state, lambda p, v, s: checked.append(p["name"]), stamp(BASE+i*21600))
        self.assertEqual(len(checked), 48)
        self.assertEqual(len(set(checked)), 41)

    def test_contract_validation(self):
        info = registry.manifest(self.f.files["grain.wasm"])
        self.assertEqual(review["definition"](info), 1)
        for change in ({"in": [{"key": "x", "type": "text"}]}, {"run": {"plugin": "x", "net": "http://localhost/"}},
                       {"run": {"plugin": "x", "net": "https://127.0.0.1/"}}, {"run": {"pictures": "sample"}},
                       {"options": [{"kind": "file"}]}, {"out": [{"type": "bogus"}]}):
            node = dict(info["nodes"][0], **change)
            with self.assertRaises(ValueError):
                review["definition"](dict(info, nodes=[node]))


if __name__ == "__main__":
    unittest.main()
