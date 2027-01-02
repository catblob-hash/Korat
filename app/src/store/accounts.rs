//! Author account operations. Call these blocking functions on a worker thread.
//! Credentials belong to a single provider and live only in the desktop process.
use std::sync::Arc;

#[derive(Clone)]
pub struct Account {
    pub platform: String,
    pub id: u64,
    pub login: String,
    token: Arc<Token>,
}

struct Token {
    platform: &'static str,
    value: Vec<u8>,
}

impl Drop for Token {
    fn drop(&mut self) {
        self.value.fill(0);
        std::hint::black_box(&mut self.value);
    }
}

#[derive(Clone)]
pub struct Listing {
    pub name: String,
    pub title: String,
    pub home: String,
    pub owners: Vec<(String, u64, String)>,
    pub unlisted: bool,
}

#[cfg(all(feature = "desktop", not(target_family = "wasm")))]
pub use desktop::{listings, login, submit};

#[cfg(not(all(feature = "desktop", not(target_family = "wasm"))))]
mod unavailable {
    use super::*;
    const MESSAGE: &str = "Plugin accounts require the desktop app.";
    pub fn login(_: &str, _: String) -> Result<Account, String> {
        Err(MESSAGE.into())
    }
    pub fn listings() -> Result<Vec<Listing>, String> {
        Err(MESSAGE.into())
    }
    pub fn submit(_: &[Account], _: &str, _: &str) -> Result<String, String> {
        Err(MESSAGE.into())
    }
}

#[cfg(not(all(feature = "desktop", not(target_family = "wasm"))))]
pub use unavailable::{listings, login, submit};

#[cfg(all(feature = "desktop", not(target_family = "wasm")))]
mod desktop {
    use super::*;
    use serde_json::{Value, json};
    use std::time::Duration;

    type Reply<T> = Result<T, String>;
    const INDEX: &str = "https://raw.githubusercontent.com/korat-org/Korat/main/plugins/catalog.json";
    const STATE: &str = "https://raw.githubusercontent.com/korat-org/Korat/main/plugins/registry-state.json";
    const INBOX: &str = "https://api.github.com/repos/korat-org/Korat/issues";
    const INVALID: &str = "Invalid or incomplete plugin registry. Refresh and try again.";
    const NO_IDENTITY: &str = "Cannot confirm the account or repository owner.";
    const INVALID_REPO: &str = "Enter a public HTTPS repository URL with one owner and one repository.";
    const PROVIDERS: [(&str, &str, &str); 3] = [
        ("github", "https://github.com/", "https://api.github.com"),
        ("gitlab", "https://gitlab.com/", "https://gitlab.com/api/v4"),
        ("codeberg", "https://codeberg.org/", "https://codeberg.org/api/v1"),
    ];

    fn provider(platform: &str) -> Reply<(&'static str, &'static str, &'static str)> {
        PROVIDERS
            .iter()
            .copied()
            .find(|p| p.0 == platform)
            .ok_or_else(|| "Unsupported repository platform.".into())
    }

    fn id(value: &Value) -> Reply<u64> {
        value.as_u64().filter(|id| *id > 0 && *id < 1 << 53).ok_or_else(|| NO_IDENTITY.into())
    }

    fn name(value: &str) -> bool {
        (1..=40).contains(&value.len()) && !value.starts_with('-') && value.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
    }

    fn text(value: &Value) -> Reply<&str> {
        value.as_str().filter(|v| !v.is_empty()).ok_or_else(|| INVALID.into())
    }

    /// No credentials, alternate ports, subgroups, escapes, query or fragment.
    fn repository(url: &str) -> Reply<(&'static str, &str)> {
        let (platform, repo) = PROVIDERS
            .iter()
            .find_map(|(p, base, _)| url.strip_prefix(base).map(|r| (*p, r)))
            .ok_or(INVALID_REPO)?;
        let repo = repo.strip_suffix('/').unwrap_or(repo);
        let repo = repo.strip_suffix(".git").unwrap_or(repo);
        if !korat_plugin_host::source::repo(repo) {
            return Err(INVALID_REPO.into());
        }
        Ok((platform, repo))
    }

    fn check_origin(account: &Account, url: &str) -> Reply<()> {
        let (platform, _, api) = provider(&account.platform)?;
        if platform != account.token.platform || !url.strip_prefix(api).is_some_and(|s| s.starts_with('/')) {
            return Err("Account and API host do not match.".into());
        }
        Ok(())
    }

    // Tests replace the transport to exercise all write paths without creating issues.
    type Request<'a> = dyn Fn(&str, Option<&Account>, Option<Value>) -> Reply<Value> + 'a;

    fn transport() -> impl Fn(&str, Option<&Account>, Option<Value>) -> Reply<Value> {
        // agent_to uses the system-independent TLS roots and never follows redirects.
        let agent = crate::net::agent_to(Duration::from_secs(12));
        move |url, account, post| {
            let mut req = ureq::http::Request::builder()
                .uri(url)
                .header("user-agent", concat!("Korat/", env!("CARGO_PKG_VERSION")))
                .header("accept", "application/json")
                .header("cache-control", "no-cache");
            if let Some(a) = account {
                check_origin(a, url)?;
                let (header, prefix) = match a.token.platform {
                    "github" => ("authorization", "Bearer "),
                    "gitlab" => ("private-token", ""),
                    "codeberg" => ("authorization", "token "),
                    _ => return Err(NO_IDENTITY.into()),
                };
                let mut bytes = prefix.as_bytes().to_vec();
                bytes.extend_from_slice(&a.token.value);
                let mut secret = ureq::http::HeaderValue::from_bytes(&bytes).map_err(|_| NO_IDENTITY)?;
                bytes.fill(0);
                secret.set_sensitive(true);
                req = req.header(header, secret);
            }
            let sending = post.is_some();
            let response = if let Some(payload) = post {
                if account.is_none() {
                    return Err(NO_IDENTITY.into());
                }
                let body = serde_json::to_vec(&payload).map_err(|_| INVALID)?;
                agent.run(
                    req.method("POST")
                        .header("content-type", "application/json")
                        .body(body)
                        .map_err(|_| INVALID)?,
                )
            } else {
                agent.run(req.method("GET").body(()).map_err(|_| INVALID)?)
            };
            // Neither a request error nor a host-provided error body belongs in the UI.
            let mut response = response.map_err(|_| {
                if sending {
                    "Issue submission could not be confirmed. Check the repository before retrying."
                } else {
                    "Could not reach the repository service."
                }
            })?;
            match response.status().as_u16() {
                404 if url == STATE && !sending => return Ok(json!({"schema":1,"unlisted":[]})),
                200 if !sending => {}
                201 if sending => {}
                301..=399 => return Err("Repository redirect refused.".into()),
                401 | 403 => return Err("Access denied. Check the signed-in account and token permissions.".into()),
                code => return Err(format!("Repository service returned HTTP {code}.")),
            }
            let limit = if url == INDEX || url == STATE { 16 << 20 } else { 1 << 20 };
            let bytes = response
                .body_mut()
                .with_config()
                .limit(limit)
                .read_to_vec()
                .map_err(|_| "Could not read the repository response.")?;
            serde_json::from_slice(&bytes).map_err(|_| "Invalid repository response.".into())
        }
    }

    // Forgejo redacts public account status to false. The authenticated /user
    // response and matching owner ID are the proof of access.
    fn personal(user: &Value) -> bool {
        user["bot"] != true
            && user["is_organization"] != true
            && user
                .get("type")
                .is_none_or(|kind| kind.as_str().is_some_and(|s| s.eq_ignore_ascii_case("user")))
    }

    fn profile(request: &Request<'_>, account: &Account) -> Reply<(u64, String)> {
        let (platform, _, api) = provider(&account.platform)?;
        if platform != account.token.platform {
            return Err(NO_IDENTITY.into());
        }
        let result = request(&format!("{api}/user"), Some(account), None)?;
        let login = text(&result[if platform == "gitlab" { "username" } else { "login" }])?;
        if !personal(&result) || (platform == "github" && result["type"] != "User") || !korat_plugin_host::source::repo(&format!("{login}/project")) {
            return Err(NO_IDENTITY.into());
        }
        Ok((id(&result["id"])?, login.to_owned()))
    }

    pub fn login(platform: &str, token: String) -> Reply<Account> {
        let (platform, _, _) = provider(platform)?;
        let token = Arc::new(Token {
            platform,
            value: token.into_bytes(),
        });
        if token.value.is_empty() || token.value.len() > 4096 || !token.value.iter().all(u8::is_ascii_graphic) {
            return Err("Enter a valid personal access token.".into());
        }
        let mut account = Account {
            platform: platform.into(),
            id: 0,
            login: String::new(),
            token,
        };
        (account.id, account.login) = profile(&transport(), &account)?;
        Ok(account)
    }

    #[derive(Clone, PartialEq, Eq)]
    struct Project {
        platform: &'static str,
        repo: String,
        repo_id: u64,
        owner_id: u64,
    }

    impl Project {
        fn recorded(row: &Value) -> Reply<Self> {
            let platform = provider(text(&row["platform"])?)?.0;
            let repo = text(&row["repo"])?;
            if !korat_plugin_host::source::repo(repo) {
                return Err(INVALID.into());
            }
            Ok(Self {
                platform,
                repo: repo.into(),
                repo_id: id(&row["repo_id"])?,
                owner_id: id(&row["owner_id"])?,
            })
        }

        fn fetch(request: &Request<'_>, platform: &'static str, repo: &str) -> Reply<Self> {
            if !korat_plugin_host::source::repo(repo) {
                return Err(INVALID_REPO.into());
            }
            let api = provider(platform)?.2;
            let gitlab = platform == "gitlab";
            let endpoint = if gitlab {
                format!("{api}/projects/{}", repo.replace('/', "%2F"))
            } else {
                format!("{api}/repos/{repo}")
            };
            let meta = request(&endpoint, None, None)?;
            let canonical = text(&meta[if gitlab { "path_with_namespace" } else { "full_name" }])?;
            let public = if gitlab {
                meta["visibility"] == "public" && meta["namespace"]["kind"] == "user"
            } else {
                meta["private"] == false
                    && meta["internal"] != true
                    && meta.get("visibility").is_none_or(|v| v == "public")
                    && meta["organization"].is_null()
            };
            if !public || !personal(&meta["owner"]) || !canonical.eq_ignore_ascii_case(repo) {
                return Err(NO_IDENTITY.into());
            }
            Ok(Self {
                platform,
                repo: canonical.into(),
                repo_id: id(&meta["id"])?,
                owner_id: id(&meta["owner"]["id"])?,
            })
        }

        fn owned_by(&self, account: &Account) -> bool {
            account.platform == self.platform && account.id == self.owner_id
        }

        fn home(&self) -> String {
            format!("{}{}", provider(self.platform).unwrap().1, self.repo)
        }

        fn owner(&self) -> &str {
            self.repo.split_once('/').unwrap().0
        }
    }

    struct Entry {
        listing: Listing,
        projects: Vec<Project>,
    }

    fn catalogue(request: &Request<'_>) -> Reply<Vec<Entry>> {
        let index = request(INDEX, None, None)?;
        let state = request(STATE, None, None)?;
        if index["schema"] != 2 || state["schema"] != 1 {
            return Err(INVALID.into());
        }
        let mut entries = Vec::new();
        let mut names = std::collections::HashSet::new();
        for (rows, unlisted) in [(&index["plugins"], false), (&state["unlisted"], true)] {
            for row in rows.as_array().ok_or(INVALID)? {
                let name_id = text(&row["name"])?;
                if !name(name_id) || !names.insert(name_id) {
                    return Err(INVALID.into());
                }
                // Both legacy fields describe peers. The display link may change between releases.
                let mut projects = vec![Project::recorded(&row["project"])?];
                if let Some(mirrors) = row.get("mirrors") {
                    for m in mirrors.as_array().filter(|v| v.len() <= 10).ok_or(INVALID)? {
                        projects.push(Project::recorded(m)?);
                    }
                }
                let home = match row.get("home") {
                    Some(value) => {
                        let home = text(value)?;
                        projects.iter().find(|p| p.home().eq_ignore_ascii_case(home)).ok_or(INVALID)?.home()
                    }
                    None => projects[0].home(),
                };
                let mut seen = std::collections::HashSet::new();
                let owners = projects
                    .iter()
                    .filter(|p| seen.insert((p.platform, p.owner_id)))
                    .map(|p| (p.platform.to_owned(), p.owner_id, p.owner().to_owned()))
                    .collect();
                let title = row["title"].as_str().unwrap_or(name_id).to_owned();
                let listing = Listing {
                    name: name_id.into(),
                    title,
                    home,
                    owners,
                    unlisted,
                };
                entries.push(Entry { listing, projects });
            }
        }
        Ok(entries)
    }

    pub fn listings() -> Reply<Vec<Listing>> {
        Ok(catalogue(&transport())?.into_iter().map(|entry| entry.listing).collect())
    }

    /// A direct registration proves one repository. Restoring or unlisting
    /// a project requires the independent consent of every registered owner.
    fn required(request: &Request<'_>, action: &str, target: &str) -> Reply<(String, Vec<Project>)> {
        let (normalized, initial) = match action {
            "register" => {
                let (platform, repo) = repository(target)?;
                let project = Project::fetch(request, platform, repo)?;
                (project.home(), Some(project))
            }
            "unlist" if name(target) => (target.to_owned(), None),
            _ => return Err("Invalid plugin request.".into()),
        };
        let entries = catalogue(request)?;
        let projects = if let Some(project) = &initial {
            let known = entries
                .iter()
                .find(|e| e.projects.iter().any(|p| p.home().eq_ignore_ascii_case(&normalized)));
            match known {
                Some(entry) if !entry.projects.contains(project) => return Err(NO_IDENTITY.into()),
                Some(entry) if entry.listing.unlisted => entry.projects.clone(),
                _ => vec![project.clone()],
            }
        } else {
            entries
                .into_iter()
                .find(|e| !e.listing.unlisted && e.listing.name == normalized)
                .ok_or("This plugin is no longer listed.")?
                .projects
        };
        for project in &projects {
            if initial.as_ref() != Some(project) && Project::fetch(request, project.platform, &project.repo)? != *project {
                return Err(NO_IDENTITY.into());
            }
        }
        Ok((normalized, projects))
    }

    fn issue(request: &Request<'_>, owner: &Account, project: Option<&Project>, title: &str, body: &str) -> Reply<u64> {
        let gitlab = owner.platform == "gitlab";
        let endpoint = if let Some(project) = project {
            if !project.owned_by(owner) {
                return Err(NO_IDENTITY.into());
            }
            let api = provider(project.platform)?.2;
            if gitlab {
                format!("{api}/projects/{}/issues", project.repo_id)
            } else {
                format!("{api}/repos/{}/issues", project.repo)
            }
        } else {
            INBOX.to_owned()
        };
        check_origin(owner, &endpoint)?;
        let payload = if gitlab {
            json!({"title":title, "description":body, "confidential":false})
        } else {
            json!({"title":title, "body":body})
        };
        let result = request(&endpoint, Some(owner), Some(payload))?;
        let (field, author, number) = if gitlab {
            ("description", "author", "iid")
        } else {
            ("body", "user", "number")
        };
        if result[author]["id"] != owner.id
            || !personal(&result[author])
            || result[field] != body
            || !result["pull_request"].is_null()
            || result["confidential"] == true
            || !matches!(result["state"].as_str(), Some("open" | "opened"))
            || (gitlab && project.is_none_or(|p| result["project_id"] != p.repo_id))
        {
            return Err("The issue was sent but its public owner proof could not be confirmed.".into());
        }
        id(&result[number])
    }

    fn submit_with(request: &Request<'_>, accounts: &[Account], action: &str, target: &str) -> Reply<String> {
        let github = || accounts.iter().filter(|a| a.platform == "github");
        let fallback = github().next().ok_or("Sign in to GitHub to submit a request.")?;
        let (target, projects) = required(request, action, target)?;
        let actor = github().find(|a| projects.iter().any(|p| p.owned_by(a))).unwrap_or(fallback);
        let mut pending = Vec::new();
        let mut seen = std::collections::HashSet::from([("github", actor.id)]);
        for project in &projects {
            if seen.insert((project.platform, project.owner_id)) {
                let owner = accounts
                    .iter()
                    .find(|a| project.owned_by(a))
                    .ok_or_else(|| format!("Sign in to {} as {} to continue.", project.platform, project.owner()))?;
                pending.push((owner, project));
            }
        }
        // Check every selected PAT again before the first public side effect.
        for account in std::iter::once(actor).chain(pending.iter().map(|(a, _)| *a)) {
            let (uid, username) = profile(request, account)?;
            if account.id != uid
                || !account.login.eq_ignore_ascii_case(&username)
                || projects.iter().any(|p| p.owned_by(account) && !p.owner().eq_ignore_ascii_case(&username))
            {
                return Err(NO_IDENTITY.into());
            }
        }
        let simple = action == "register" && pending.is_empty() && projects.len() == 1 && projects[0].platform == "github";
        let body = if simple {
            target
        } else {
            let mut random = [0u8; 16];
            getrandom::fill(&mut random).map_err(|_| "Failed to create a request identifier.")?;
            let nonce = format!("{:032x}", u128::from_be_bytes(random));
            let statement = format!("Korat proof v1 {action} {target} {}:{nonce}", actor.id);
            let mut proofs = Vec::new();
            for (owner, project) in pending {
                let number = issue(request, owner, Some(project), "Korat plugin ownership proof", &statement)?;
                proofs.push(json!({"platform":project.platform, "repo":project.repo, "issue":number.to_string()}));
            }
            let payload = json!({"action":action, "target":target, "nonce":nonce, "proofs":proofs});
            format!("Korat request v1\n{payload}")
        };
        let title = if action == "register" { "Register plugin" } else { "Unlist plugin" };
        let number = issue(request, actor, None, title, &body)?;
        Ok(format!("https://github.com/korat-org/Korat/issues/{number}"))
    }

    pub fn submit(accounts: &[Account], action: &str, target: &str) -> Reply<String> {
        submit_with(&transport(), accounts, action, target.trim())
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use std::cell::RefCell;

        fn account(platform: &'static str, id: u64, login: &str) -> Account {
            Account {
                platform: platform.into(),
                id,
                login: login.into(),
                token: Arc::new(Token {
                    platform,
                    value: b"mock-private-credential".to_vec(),
                }),
            }
        }

        fn entry() -> Value {
            json!({"name":"grain","title":"Grain","home":"https://github.com/me/project",
            "project":{"platform":"github","repo":"me/project","repo_id":70,"owner_id":7},
            "mirrors":[
                {"platform":"gitlab","repo":"alice/one","repo_id":80,"owner_id":8},
                {"platform":"gitlab","repo":"alice/two","repo_id":81,"owner_id":8},
                {"platform":"codeberg","repo":"sam/mirror","repo_id":90,"owner_id":9}
            ]})
        }

        type Writes = RefCell<Vec<(String, u64, Value)>>;
        fn mock(writes: &Writes, removed: bool) -> impl Fn(&str, Option<&Account>, Option<Value>) -> Reply<Value> + '_ {
            move |url, auth, data| {
                if let Some(body) = data {
                    let user = auth.unwrap();
                    assert!(!body.to_string().contains("mock-private-credential"));
                    writes.borrow_mut().push((url.into(), user.id, body.clone()));
                    return Ok(match url {
                        "https://gitlab.com/api/v4/projects/80/issues" => {
                            json!({"description":body["description"],"state":"opened","author":{"id":8},"project_id":80,"iid":41})
                        }
                        "https://codeberg.org/api/v1/repos/sam/mirror/issues" => {
                            json!({"body":body["body"],"state":"open","user":{"id":9},"number":42})
                        }
                        INBOX => json!({"body":body["body"],"state":"open","user":{"id":7},"number":43}),
                        _ => panic!("unexpected issue target"),
                    });
                }
                if let Some(a) = auth {
                    check_origin(a, url)?;
                    assert!(url.ends_with("/user"));
                    return Ok(json!({"type":"User","login":a.login,"username":a.login,"id":a.id}));
                }
                Ok(match url {
                    INDEX => json!({"schema":2,"plugins":if removed {vec![]} else {vec![entry()]}}),
                    STATE => json!({"schema":1,"unlisted":if removed {vec![entry()]} else {vec![]}}),
                    "https://api.github.com/repos/me/project" => {
                        json!({"id":70,"owner":{"id":7,"type":"User"},"full_name":"me/project","private":false})
                    }
                    "https://gitlab.com/api/v4/projects/alice%2Fone" | "https://gitlab.com/api/v4/projects/alice%2Ftwo" => {
                        let one = url.ends_with("one");
                        json!({"id":if one {80} else {81},"owner":{"id":8},"namespace":{"kind":"user","id":101},
                            "path_with_namespace":if one {"alice/one"} else {"alice/two"},"visibility":"public"})
                    }
                    "https://codeberg.org/api/v1/repos/sam/mirror" => {
                        json!({"id":90,"owner":{"id":9,"active":false},"full_name":"sam/mirror","private":false})
                    }
                    _ => panic!("unexpected API target"),
                })
            }
        }

        #[test]
        fn no_untrusted_origin_or_disabled_provider() {
            for url in [
                "http://github.com/org/proj",
                "https://github.com@redirect.example/who/project",
                "https://codeberg.org/me/project?access_token=bad",
                "https://github.com/org/..",
                "https://gitlab.com/p/a%2Fb",
                "https://github.com/foo/bar/extra",
            ] {
                assert!(repository(url).is_err());
            }
            let mut user = account("github", 7, "me");
            assert!(check_origin(&user, "https://api.github.com.example/user").is_err());
            user.platform = "gitlab".into();
            assert!(check_origin(&user, "https://gitlab.com/api/v4/user").is_err());
            assert!(login("gitee", "test".into()).is_err());
            let mut bad = entry();
            bad["home"] = json!("https://gitee.com/me/project");
            bad["project"]["platform"] = json!("gitee");
            assert!(
                catalogue(&|url, _, _| Ok(if url == INDEX {
                    json!({"schema":2,"plugins":[bad]})
                } else {
                    json!({"schema":1,"unlisted":[]})
                }))
                .is_err()
            );
        }

        #[test]
        fn legacy_fields_represent_equal_repositories() {
            let mut row = entry();
            let gh = row["project"].clone();
            row["project"] = row["mirrors"][0].take();
            row["mirrors"][0] = gh;
            row["home"] = json!("https://codeberg.org/sam/mirror");
            let entries = catalogue(&|url, _, _| {
                Ok(if url == INDEX {
                    json!({"schema":2,"plugins":[row]})
                } else {
                    json!({"schema":1,"unlisted":[]})
                })
            })
            .unwrap();
            assert_eq!(entries[0].listing.home, "https://codeberg.org/sam/mirror");
            assert_eq!(entries[0].listing.owners.len(), 3);
        }

        #[test]
        fn all_accounts_must_be_valid_before_any_issue_is_created() {
            let writes = Writes::default();
            let accounts = [
                account("github", 7, "me"),
                account("gitlab", 8, "alice"),
                account("codeberg", 9, "not-sam"),
            ];
            for (action, target, removed) in [
                ("unlist", "grain", false),
                ("register", "https://github.com/me/project", true),
                ("register", "https://gitlab.com/alice/two", true),
                ("register", "https://codeberg.org/sam/mirror", true),
            ] {
                for n in 0..=accounts.len() {
                    assert!(submit_with(&mock(&writes, removed), &accounts[..n], action, target).is_err());
                }
            }
            assert!(writes.borrow().is_empty());
        }

        #[test]
        fn owner_proofs_are_deduplicated_and_bound_to_one_request() {
            let accounts = [
                account("github", 10, "other"),
                account("github", 7, "me"),
                account("gitlab", 8, "alice"),
                account("codeberg", 9, "sam"),
            ];
            for (action, target, removed) in [
                ("unlist", "grain", false),
                ("register", "https://github.com/me/project", true),
                ("register", "https://gitlab.com/alice/two", true),
                ("register", "https://codeberg.org/sam/mirror", true),
            ] {
                let writes = Writes::default();
                let request = mock(&writes, removed);
                assert_eq!(catalogue(&request).unwrap()[0].listing.owners.len(), 3);
                assert_eq!(
                    submit_with(&request, &accounts, action, target).unwrap(),
                    "https://github.com/korat-org/Korat/issues/43"
                );
                let posted = writes.borrow();
                assert_eq!(posted.iter().map(|p| p.1).collect::<Vec<_>>(), [8, 9, 7]);
                let payload: Value = serde_json::from_str(posted[2].2["body"].as_str().unwrap().strip_prefix("Korat request v1\n").unwrap()).unwrap();
                let nonce = payload["nonce"].as_str().unwrap();
                assert_eq!(nonce.len(), 32);
                assert_eq!(
                    payload["proofs"],
                    json!([{"platform":"gitlab","repo":"alice/one","issue":"41"},
                    {"platform":"codeberg","repo":"sam/mirror","issue":"42"}])
                );
                let proof = format!("Korat proof v1 {action} {target} 7:{nonce}");
                assert_eq!(posted[0].2["description"], proof);
                assert_eq!(posted[1].2["body"], proof);
            }
        }

        #[test]
        fn public_repositories_must_still_belong_to_the_recorded_individual() {
            let writes = Writes::default();
            let request = mock(&writes, false);
            for owner in [
                json!({"id":9,"is_organization":true}),
                json!({"id":9,"type":"Organization"}),
                json!({"id":10}),
            ] {
                let mutated = |url: &str, auth: Option<&Account>, data: Option<Value>| {
                    let mut row = request(url, auth, data)?;
                    if url.ends_with("/repos/sam/mirror") {
                        row["owner"] = owner.clone();
                    }
                    Ok(row)
                };
                assert!(required(&mutated, "unlist", "grain").is_err());
            }
            assert!(writes.borrow().is_empty());
        }

        #[test]
        fn individual_gitlab_and_codeberg_registrations_use_a_single_proof() {
            for (url, account_to_prove) in [
                ("https://gitlab.com/alice/one", account("gitlab", 8, "alice")),
                ("https://codeberg.org/sam/mirror", account("codeberg", 9, "sam")),
            ] {
                let writes = Writes::default();
                let request = mock(&writes, false);
                let identity = account_to_prove.id;
                submit_with(&request, &[account("github", 7, "me"), account_to_prove], "register", url).unwrap();
                let posted = writes.borrow();
                assert_eq!(posted.iter().map(|p| p.1).collect::<Vec<_>>(), [identity, 7]);
                let payload: Value = serde_json::from_str(posted[1].2["body"].as_str().unwrap().strip_prefix("Korat request v1\n").unwrap()).unwrap();
                assert_eq!(payload["target"], url);
                assert_eq!(payload["proofs"].as_array().unwrap().len(), 1);
            }
        }

        #[test]
        fn github_registration_only_needs_the_repository_owner() {
            let writes = Writes::default();
            let url = "https://github.com/me/project";
            let request = mock(&writes, false);
            submit_with(&request, &[account("github", 7, "me")], "register", url).unwrap();
            assert_eq!(writes.borrow().len(), 1);
            assert_eq!(writes.borrow()[0].2["body"], url);
        }
    }
}
