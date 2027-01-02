//! The server picker's logic: the rows, the body state, and `usePreviewServers`, from upstream's
//! `PreviewPane.tsx`, as a state machine with no host in it.

use std::collections::HashSet;

use agent_client::{t, tf};

use crate::preview::*;

/// One row of the server picker: a configuration, joined to the process answering it if any.
#[derive(Clone, Debug, PartialEq)]
pub struct PreviewServerRow {
    pub name: String,
    pub port: u32,
    pub url: Option<String>,
    pub server: Option<PreviewServerSnapshot>,
    pub running: bool,
    pub starting: bool,
    /// A `url` with no command: nothing to run or stop, because the server is somebody else's.
    pub attach: bool,
}

/// Joins `.korat/launch.json` to the running processes, configurations first and in file order, then
/// any running server the file no longer describes.
pub fn preview_server_rows(configurations: &[PreviewConfiguredServer], servers: &[PreviewServerSnapshot]) -> Vec<PreviewServerRow> {
    let mut claimed: HashSet<&str> = HashSet::new();
    let mut rows = Vec::with_capacity(configurations.len());
    for configuration in configurations {
        let server = servers
            .iter()
            .filter(|server| server.name == configuration.name && !claimed.contains(server.handle.as_str()))
            .find(|server| matches!(server.status, PreviewServerStatus::Running | PreviewServerStatus::Starting));
        if let Some(server) = server {
            claimed.insert(&server.handle);
        }
        let status = server.map(|server| server.status);
        rows.push(PreviewServerRow {
            name: configuration.name.clone(),
            port: server.map_or(configuration.port, |server| server.port),
            url: configuration.url.clone(),
            server: server.cloned(),
            running: status == Some(PreviewServerStatus::Running),
            starting: status == Some(PreviewServerStatus::Starting),
            attach: configuration.command.as_deref().is_none_or(str::is_empty) && configuration.url.as_deref().is_some_and(|url| !url.is_empty()),
        });
    }
    for server in servers {
        if claimed.contains(server.handle.as_str()) {
            continue;
        }
        if !matches!(server.status, PreviewServerStatus::Running | PreviewServerStatus::Starting) {
            continue;
        }
        rows.push(PreviewServerRow {
            name: server.name.clone(),
            port: server.port,
            url: None,
            server: Some(server.clone()),
            running: server.status == PreviewServerStatus::Running,
            starting: server.status == PreviewServerStatus::Starting,
            attach: false,
        });
    }
    rows
}

/// Whether the pane can point its page at the row right now.
pub fn preview_row_openable(row: &PreviewServerRow) -> bool {
    row.running || row.attach
}

/// `name:port` for a dev server; one that names no port is its name.
pub fn preview_server_label(name: &str, port: u32) -> String {
    if port > 0 { format!("{name}:{port}") } else { name.to_owned() }
}

/// What a row shows beside its name.
pub fn preview_row_detail(row: &PreviewServerRow) -> String {
    if !row.attach {
        return match row.server.as_ref().and_then(|server| server.machine.as_deref()) {
            Some(machine) => format!("{machine} :{}", row.port),
            None => format!(":{}", row.port),
        };
    }
    let address = preview_server_address(row.port, row.url.as_deref());
    match url::Url::parse(&address) {
        Ok(parsed) => match (parsed.host_str(), parsed.port()) {
            (Some(host), Some(port)) => format!("{host}:{port}"),
            (Some(host), None) => host.to_owned(),
            _ => address,
        },
        Err(_) => address,
    }
}

/// Whether the page on screen came from this row's server.
pub fn preview_row_is_open(row: &PreviewServerRow, url: Option<&str>) -> bool {
    preview_url_is_served_at(url, &preview_server_address(row.port, row.url.as_deref()))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreviewStartError {
    pub name: String,
    pub message: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreviewStopped {
    pub label: String,
    pub name: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PreviewBodyState {
    Page,
    Reading,
    NoConfig,
    StartPage,
    Starting,
    StartFailed { name: String, message: String },
    Stopped { label: String },
}

/// Which of the source's body states the pane is in. A live page wins over the start page but not over
/// a failure or a start in flight: those are about what the user just did. `configuration_count` is
/// `None` until the file has been read, when "no dev server" would be a claim the list contradicts.
pub fn preview_body_state(url: &str, configuration_count: Option<usize>, rows: &[PreviewServerRow], pending_name: Option<&str>, start_error: Option<&PreviewStartError>, stopped: Option<&PreviewStopped>) -> PreviewBodyState {
    if let Some(error) = start_error {
        return PreviewBodyState::StartFailed { name: error.name.clone(), message: error.message.clone() };
    }
    if pending_name.is_some() || rows.iter().any(|row| row.starting) {
        return PreviewBodyState::Starting;
    }
    if !url.is_empty() && url != "about:blank" {
        // A page that outlived its server was showing something else, so the card is what says it went.
        return match stopped {
            None => PreviewBodyState::Page,
            Some(stopped) => PreviewBodyState::Stopped { label: stopped.label.clone() },
        };
    }
    match configuration_count {
        None => PreviewBodyState::Reading,
        Some(0) => PreviewBodyState::NoConfig,
        Some(_) => PreviewBodyState::StartPage,
    }
}

/// The server whose page the pane is showing.
#[derive(Clone, Debug, PartialEq, Eq)]
struct ActiveServer {
    handle: String,
    name: String,
    port: u32,
}

fn attach_row(attached: &PreviewAttachment) -> PreviewServerRow {
    PreviewServerRow { name: attached.name.clone(), port: attached.port, url: Some(attached.url.clone()), server: None, running: false, starting: false, attach: true }
}

/// `.korat/launch.json`, the running-server list, and every start and stop the pane makes.
#[derive(Default)]
pub struct ServersCore {
    pub configurations: Option<PreviewConfigurationList>,
    pub servers: Vec<PreviewServerSnapshot>,
    /// Why the last read failed: for a workspace on another machine, usually the machine itself.
    pub unreachable: Option<String>,
    pub pending_name: Option<String>,
    pub start_error: Option<PreviewStartError>,
    pub stopped: Option<PreviewStopped>,
    active: Option<ActiveServer>,
    /// A server on another machine this pane started, whose page opens once the host says it answers.
    pending_open: Option<PreviewServerRow>,
    target_key: Option<String>,
}

impl ServersCore {
    /// Another workspace's answers are not this one's, not even for the tick it takes to replace them.
    pub fn set_target(&mut self, target: Option<&PreviewTarget>) {
        let key = target.map(preview_target_key);
        if key != self.target_key {
            *self = ServersCore { target_key: key, ..ServersCore::default() };
        }
    }

    pub fn rows(&self) -> Vec<PreviewServerRow> {
        let empty = Vec::new();
        preview_server_rows(self.configurations.as_ref().map_or(&empty, |list| &list.servers), &self.servers)
    }

    /// One poll's answers. Returns the row whose page should open now, if a start was waiting for it.
    pub fn poll_answered(&mut self, listed: PreviewConfigurationList, running: Vec<PreviewServerSnapshot>) -> Option<PreviewServerRow> {
        self.configurations = Some(listed);
        self.unreachable = None;
        let mut ready = None;
        if let Some(pending) = self.pending_open.clone() {
            let handle = pending.server.as_ref().map(|server| server.handle.clone());
            let now = running.iter().find(|server| Some(&server.handle) == handle.as_ref());
            if now.is_none_or(|server| server.status == PreviewServerStatus::Running) {
                self.pending_open = None;
                // Gone before it answered: the stopped card says so, and there is nothing to open.
                if let Some(now) = now {
                    ready = Some(PreviewServerRow { server: Some(now.clone()), running: true, starting: false, ..pending });
                }
            }
        }
        if let Some(active) = self.active.take_if(|active| !running.iter().any(|server| server.handle == active.handle)) {
            self.stopped = Some(PreviewStopped { label: preview_server_label(&active.name, active.port), name: active.name });
        }
        self.servers = running;
        ready
    }

    /// A workspace that has gone away answers again on the next tick; the pane keeps what it has.
    pub fn poll_failed(&mut self, reason: String) {
        self.unreachable = Some(reason);
    }

    pub fn begin_run(&mut self, name: &str) {
        self.start_error = None;
        self.stopped = None;
        // Starting an entry replaces the row the pane was following for it, and the poll would read the
        // missing handle as that server going away, over the page the start is about to open.
        if self.active.as_ref().is_some_and(|active| active.name == name) {
            self.active = None;
        }
        self.pending_name = Some(name.to_owned());
    }

    /// A start's answer. Returns the row whose page should open now.
    pub fn run_answered(&mut self, name: &str, outcome: Result<PreviewStartOutcome, String>) -> Option<PreviewServerRow> {
        self.pending_name = None;
        let outcome = match outcome {
            Ok(outcome) => outcome,
            Err(message) => {
                self.start_error = Some(PreviewStartError { name: name.to_owned(), message });
                return None;
            }
        };
        let server = match outcome {
            // Nothing was started, so there is no process to claim.
            PreviewStartOutcome::Attached { attached } => return Some(attach_row(&attached)),
            PreviewStartOutcome::Started { server, .. } => server,
        };
        self.active = Some(ActiveServer { handle: server.handle.clone(), name: server.name.clone(), port: server.port });
        self.servers.retain(|known| known.handle != server.handle);
        self.servers.push(server.clone());
        let configured = self.configurations.as_ref().and_then(|list| list.servers.iter().find(|entry| entry.name == server.name));
        let row = PreviewServerRow {
            name: server.name.clone(),
            port: server.port,
            url: configured.and_then(|entry| entry.url.clone()),
            server: Some(server.clone()),
            running: server.status == PreviewServerStatus::Running,
            starting: server.status == PreviewServerStatus::Starting,
            attach: false,
        };
        if server.machine.is_some() && server.status == PreviewServerStatus::Starting {
            // A page opened now would land on a refused connection a round trip before it could have
            // answered. The starting card holds until the host says the server answers.
            self.pending_open = Some(row);
            return None;
        }
        Some(row)
    }

    /// The handle to stop for this row. The pane forgets it at once.
    pub fn stop(&mut self, row: &PreviewServerRow) -> Option<String> {
        let handle = row.server.as_ref()?.handle.clone();
        if self.active.as_ref().is_some_and(|active| active.handle == handle) {
            self.active = None;
        }
        self.servers.retain(|server| server.handle != handle);
        Some(handle)
    }

    pub fn stop_all(&mut self) -> Vec<String> {
        let live = self.rows().into_iter().filter_map(|row| row.server.map(|server| server.handle)).collect();
        self.active = None;
        self.servers.clear();
        live
    }

    /// Names the server whose page the pane is showing. Opening a server someone else started claims it
    /// exactly the way starting one does, and is the answer to an earlier start that failed.
    pub fn adopt(&mut self, row: &PreviewServerRow) {
        let Some(server) = &row.server else {
            return;
        };
        self.active = Some(ActiveServer { handle: server.handle.clone(), name: server.name.clone(), port: server.port });
        self.stopped = None;
        self.start_error = None;
    }

    pub fn dismiss_stopped(&mut self) {
        self.stopped = None;
    }

    /// The page this pane was following a server for has been closed, so there is nothing left to report on it.
    pub fn forget_page(&mut self) {
        self.active = None;
        self.pending_open = None;
        self.stopped = None;
        self.start_error = None;
    }

    /// The server the log drawer follows. Empty in the two states where its output matters most would
    /// be useless: while a start is in flight, and right after one has failed.
    pub fn log_row(&self) -> Option<PreviewServerRow> {
        let rows = self.rows();
        rows.iter().find(|row| row.running && row.server.is_some()).or_else(|| rows.iter().find(|row| row.starting && row.server.is_some())).cloned()
    }
}

/// The empty log drawer's one line. "Waiting for output" asserts a server that is printing nothing.
pub fn log_empty_text(server_name: Option<&str>) -> String {
    match server_name {
        Some(name) => tf("等待 {name} 的输出…", "Waiting for output from {name}…", &[("name", &name)]),
        None => t("没有正在运行的开发服务器", "No dev server is running").to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn config(name: &str, port: u32) -> PreviewConfiguredServer {
        PreviewConfiguredServer { name: name.into(), command: Some("npm".into()), port, url: None }
    }

    fn attach_config(name: &str, url: &str) -> PreviewConfiguredServer {
        PreviewConfiguredServer { name: name.into(), command: None, port: 0, url: Some(url.into()) }
    }

    fn snapshot(handle: &str, name: &str, status: PreviewServerStatus) -> PreviewServerSnapshot {
        PreviewServerSnapshot { handle: handle.into(), server_id: name.into(), name: name.into(), port: 5173, status, started_at: String::new(), cwd: String::new(), session_id: None, machine: None, workspace: None }
    }

    fn list(servers: Vec<PreviewConfiguredServer>) -> PreviewConfigurationList {
        PreviewConfigurationList { servers, ..Default::default() }
    }

    fn started(server: PreviewServerSnapshot) -> Result<PreviewStartOutcome, String> {
        Ok(PreviewStartOutcome::Started { server, reused: false })
    }

    #[test]
    fn joins_launch_json_to_the_processes_answering_it() {
        let rows = preview_server_rows(&[config("web", 3000), attach_config("docs", "https://docs.example.com/x"), config("api", 4000)], &[snapshot("h1", "web", PreviewServerStatus::Running), snapshot("h2", "orphan", PreviewServerStatus::Running), snapshot("h3", "gone", PreviewServerStatus::Stopped)]);
        assert_eq!(rows.iter().map(|row| row.name.as_str()).collect::<Vec<_>>(), ["web", "docs", "api", "orphan"]);
        assert!(rows[0].running && rows[0].port == 5173);
        assert!(rows[1].attach && !rows[1].running);
        assert!(!rows[2].running && rows[2].port == 4000);
        assert_eq!(preview_row_detail(&rows[0]), ":5173");
        assert_eq!(preview_row_detail(&rows[1]), "docs.example.com");
    }

    #[test]
    fn a_repeated_name_takes_each_process_once() {
        let rows = preview_server_rows(&[config("dev", 1), config("dev", 2)], &[snapshot("a", "dev", PreviewServerStatus::Running), snapshot("b", "dev", PreviewServerStatus::Starting)]);
        assert_eq!(rows[0].server.as_ref().unwrap().handle, "a");
        assert_eq!(rows[1].server.as_ref().unwrap().handle, "b");
    }

    #[test]
    fn a_row_opens_when_there_is_something_to_open() {
        let rows = preview_server_rows(&[config("web", 3000), attach_config("docs", "http://x/")], &[]);
        assert!(!preview_row_openable(&rows[0]));
        assert!(preview_row_openable(&rows[1]));
    }

    #[test]
    fn a_row_is_open_by_origin() {
        let dev = preview_server_rows(&[config("web", 3000)], &[])[0].clone();
        assert!(preview_row_is_open(&dev, Some("http://localhost:3000/a")));
        assert!(!preview_row_is_open(&dev, Some("http://localhost:3001/a")));
    }

    #[test]
    fn orders_the_body_states_so_an_actions_report_is_never_hidden() {
        let error = PreviewStartError { name: "web".into(), message: "boom".into() };
        let stopped = PreviewStopped { label: "web:1".into(), name: "web".into() };
        let state = |url: &str, count: Option<usize>, pending: Option<&str>, e: Option<&PreviewStartError>, s: Option<&PreviewStopped>| preview_body_state(url, count, &[], pending, e, s);
        assert!(matches!(state("http://x/", Some(1), None, Some(&error), None), PreviewBodyState::StartFailed { .. }));
        assert_eq!(state("http://x/", Some(1), Some("web"), None, None), PreviewBodyState::Starting);
        assert_eq!(state("http://x/", Some(1), None, None, None), PreviewBodyState::Page);
        assert!(matches!(state("http://x/", Some(1), None, None, Some(&stopped)), PreviewBodyState::Stopped { .. }));
        // No page under it: the start page is what belongs there, not a card about what was closed.
        assert_eq!(state("about:blank", Some(1), None, None, Some(&stopped)), PreviewBodyState::StartPage);
        assert_eq!(state("about:blank", None, None, None, None), PreviewBodyState::Reading);
        assert_eq!(state("about:blank", Some(0), None, None, None), PreviewBodyState::NoConfig);
    }

    #[test]
    fn a_server_that_is_starting_covers_the_page() {
        let rows = preview_server_rows(&[config("web", 1)], &[snapshot("w", "web", PreviewServerStatus::Starting)]);
        assert_eq!(preview_body_state("http://x/", Some(1), &rows, None, None, None), PreviewBodyState::Starting);
    }

    #[test]
    fn a_dead_server_keeps_no_row() {
        assert!(preview_server_rows(&[], &[snapshot("h", "dead", PreviewServerStatus::Stopped)]).is_empty());
    }

    #[test]
    fn opens_a_server_on_another_machine_only_once_the_host_says_it_answers() {
        let mut core = ServersCore::default();
        core.begin_run("web");
        let mut remote = snapshot("h", "web", PreviewServerStatus::Starting);
        remote.machine = Some("devbox".into());
        assert_eq!(core.run_answered("web", started(remote.clone())), None, "held back while it starts");
        assert_eq!(core.poll_answered(list(vec![config("web", 1)]), vec![remote.clone()]), None);
        remote.status = PreviewServerStatus::Running;
        let ready = core.poll_answered(list(vec![config("web", 1)]), vec![remote]).expect("opens now");
        assert!(ready.running && !ready.starting);
    }

    #[test]
    fn a_server_gone_before_it_answered_opens_nothing() {
        let mut core = ServersCore::default();
        let mut remote = snapshot("h", "web", PreviewServerStatus::Starting);
        remote.machine = Some("devbox".into());
        core.begin_run("web");
        core.run_answered("web", started(remote));
        assert_eq!(core.poll_answered(list(vec![]), vec![]), None);
        assert!(core.stopped.is_some());
    }

    #[test]
    fn a_local_server_opens_as_soon_as_the_start_returns() {
        let mut core = ServersCore::default();
        core.begin_run("web");
        let row = core.run_answered("web", started(snapshot("h", "web", PreviewServerStatus::Running))).expect("a row");
        assert!(row.running);
        assert_eq!(core.pending_name, None);
    }

    #[test]
    fn an_attach_opens_and_claims_nothing() {
        let mut core = ServersCore::default();
        core.begin_run("docs");
        let row = core.run_answered("docs", Ok(PreviewStartOutcome::Attached { attached: PreviewAttachment { server_id: "docs".into(), name: "docs".into(), port: 0, url: "http://x/".into() } })).expect("a row");
        assert!(row.attach);
        assert_eq!(core.poll_answered(list(vec![]), vec![]), None);
        assert_eq!(core.stopped, None, "no process was ever there to stop");
    }

    #[test]
    fn reports_a_failed_start_with_the_hosts_diagnosis() {
        let mut core = ServersCore::default();
        core.begin_run("web");
        assert_eq!(core.run_answered("web", Err("spawn failed: npm".into())), None);
        assert_eq!(core.start_error.as_ref().unwrap().message, "spawn failed: npm");
        core.begin_run("web");
        assert_eq!(core.start_error, None, "a retry takes the card down");
    }

    #[test]
    fn offers_a_restart_when_the_server_behind_the_page_disappears() {
        let mut core = ServersCore::default();
        core.begin_run("web");
        core.run_answered("web", started(snapshot("h", "web", PreviewServerStatus::Running)));
        core.poll_answered(list(vec![config("web", 1)]), vec![snapshot("h", "web", PreviewServerStatus::Running)]);
        assert_eq!(core.stopped, None);
        core.poll_answered(list(vec![config("web", 1)]), vec![]);
        let stopped = core.stopped.clone().expect("the stopped card");
        assert_eq!(stopped.label, "web:5173");
        core.dismiss_stopped();
        assert_eq!(core.stopped, None);
    }

    #[test]
    fn stopping_it_yourself_is_not_a_disappearance() {
        let mut core = ServersCore::default();
        core.begin_run("web");
        let row = core.run_answered("web", started(snapshot("h", "web", PreviewServerStatus::Running))).unwrap();
        assert_eq!(core.stop(&row).as_deref(), Some("h"));
        core.poll_answered(list(vec![config("web", 1)]), vec![]);
        assert_eq!(core.stopped, None);
    }

    #[test]
    fn stops_every_server_from_the_groups_own_action() {
        let mut core = ServersCore::default();
        core.poll_answered(list(vec![config("a", 1), config("b", 2)]), vec![snapshot("h1", "a", PreviewServerStatus::Running), snapshot("h2", "b", PreviewServerStatus::Starting)]);
        assert_eq!(core.stop_all(), ["h1", "h2"]);
        assert!(core.servers.is_empty());
    }

    #[test]
    fn the_failure_card_goes_when_another_page_is_opened_over_it() {
        let mut core = ServersCore::default();
        core.begin_run("api");
        core.run_answered("api", Err("spawn failed".into()));
        let other = preview_server_rows(&[config("web", 1)], &[snapshot("w", "web", PreviewServerStatus::Running)])[0].clone();
        core.adopt(&other);
        assert_eq!(core.start_error, None);
    }

    #[test]
    fn the_replaced_row_is_not_reported_as_a_disconnect_over_the_restart() {
        let mut core = ServersCore::default();
        core.begin_run("web");
        core.run_answered("web", started(snapshot("h1", "web", PreviewServerStatus::Running)));
        // Restarted: the running row is gone before the new one is there.
        core.begin_run("web");
        assert_eq!(core.poll_answered(list(vec![]), vec![]), None);
        assert_eq!(core.stopped, None);
    }

    #[test]
    fn a_workspaces_answers_are_not_anothers() {
        let target = |id: &str| PreviewTarget { conversation_id: id.into(), ..Default::default() };
        let mut core = ServersCore::default();
        core.set_target(Some(&target("a")));
        core.poll_answered(list(vec![config("web", 1)]), vec![snapshot("h", "web", PreviewServerStatus::Running)]);
        core.set_target(Some(&target("a")));
        assert!(core.configurations.is_some(), "the same workspace keeps them");
        core.set_target(Some(&target("b")));
        assert!(core.configurations.is_none() && core.servers.is_empty());
    }

    #[test]
    fn an_unreachable_machine_keeps_what_it_had_and_says_why() {
        let mut core = ServersCore::default();
        core.poll_answered(list(vec![config("web", 1)]), vec![]);
        core.poll_failed("devbox is away".into());
        assert_eq!(core.unreachable.as_deref(), Some("devbox is away"));
        assert!(core.configurations.is_some());
        core.poll_answered(list(vec![config("web", 1)]), vec![]);
        assert_eq!(core.unreachable, None);
    }

    #[test]
    fn the_log_drawer_follows_a_running_server_before_a_starting_one() {
        let mut core = ServersCore::default();
        let api = snapshot("a", "api", PreviewServerStatus::Starting);
        core.poll_answered(list(vec![config("api", 1), config("web", 1)]), vec![api.clone()]);
        assert_eq!(core.log_row().map(|row| row.name), Some("api".to_owned()));
        core.poll_answered(list(vec![config("api", 1), config("web", 1)]), vec![api, snapshot("w", "web", PreviewServerStatus::Running)]);
        assert_eq!(core.log_row().map(|row| row.name), Some("web".to_owned()));
    }

    #[test]
    fn the_snapshot_reads_what_the_host_writes() {
        let server: PreviewServerSnapshot = serde_json::from_value(json!({"handle": "h", "serverId": "dev", "name": "dev", "port": 5173, "status": "running", "startedAt": "x", "cwd": "/w", "machine": "devbox"})).unwrap();
        assert_eq!(server.machine.as_deref(), Some("devbox"));
    }
}
