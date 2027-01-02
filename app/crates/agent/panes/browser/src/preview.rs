//! Dev servers as the pane sees them: upstream's `lib/preview.ts`.

use std::collections::HashMap;
use std::sync::{LazyLock, Mutex};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use url::Url;

/// One workspace of a conversation, by the number the model addresses it with.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PreviewTarget {
    pub conversation_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft_workspace_id: Option<String>,
    /// 1-based. Absent is workspace 1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub workspace: Option<u32>,
}

pub fn preview_target_key(target: &PreviewTarget) -> String {
    format!("{}\n{}\n{}", target.conversation_id, target.draft_workspace_id.as_deref().unwrap_or(""), target.workspace.unwrap_or(1))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum PreviewServerStatus {
    Starting,
    Running,
    Stopped,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PreviewConfiguredServer {
    pub name: String,
    #[serde(default)]
    pub command: Option<String>,
    /// Still the parser's `u32`: a port read out of a command line is not range-checked.
    #[serde(default)]
    pub port: u32,
    #[serde(default)]
    pub url: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PreviewConfigurationList {
    #[serde(default)]
    pub launch_json_path: String,
    #[serde(default)]
    pub servers: Vec<PreviewConfiguredServer>,
    #[serde(default)]
    pub problem: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PreviewServerSnapshot {
    pub handle: String,
    pub server_id: String,
    pub name: String,
    #[serde(default)]
    pub port: u32,
    pub status: PreviewServerStatus,
    /// When it started, which the tasks pane's row counts its uptime from.
    #[serde(default)]
    pub started_at: String,
    #[serde(default)]
    pub cwd: String,
    #[serde(default)]
    pub session_id: Option<String>,
    #[serde(default)]
    pub machine: Option<String>,
    #[serde(default)]
    pub workspace: Option<u32>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PreviewAttachment {
    pub server_id: String,
    pub name: String,
    pub port: u32,
    pub url: String,
}

/// Untagged, like the host's own enum: an attach started no process, so it has no snapshot.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum PreviewStartOutcome {
    Attached { attached: PreviewAttachment },
    Started { server: PreviewServerSnapshot, #[serde(default)] reused: bool },
}

/// The host's own line ceiling (`preview_servers::MAX_LOG_LINES`).
pub const PREVIEW_MAX_LOG_LINES: u32 = 200;
pub const PREVIEW_LOG_POLL_INTERVAL: Duration = Duration::from_millis(1000);
pub const PREVIEW_SERVER_POLL_INTERVAL: Duration = Duration::from_millis(1500);

/// The arguments of `preview_list_configurations` and `preview_list_servers`.
pub fn target_args(target: &PreviewTarget) -> Value {
    json!({ "target": target })
}

pub fn start_args(target: &PreviewTarget, name: Option<&str>) -> Value {
    json!({ "target": target, "name": name })
}

pub fn stop_args(handle: &str) -> Value {
    json!({ "handle": handle })
}

pub fn logs_args(handle: &str, lines: u32) -> Value {
    json!({ "handle": handle, "errorsOnly": Value::Null, "search": Value::Null, "lines": lines })
}

/// Where a configured or running server answers.
pub fn preview_server_address(port: u32, url: Option<&str>) -> String {
    match url.map(str::trim).filter(|url| !url.is_empty()) {
        Some(explicit) => explicit.to_owned(),
        None => format!("http://localhost:{port}"),
    }
}

/// `URL.origin` as a comparable string, for the schemes that have one.
fn origin_of(url: &str) -> Option<String> {
    let parsed = Url::parse(url).ok()?;
    let origin = parsed.origin();
    origin.is_tuple().then(|| origin.ascii_serialization())
}

/// Whether a page at `url` is served by a server answering at `address`. Origin equality, not string
/// equality: a route, a query, a trailing slash are still that server's page.
pub fn preview_url_is_served_at(url: Option<&str>, address: &str) -> bool {
    let Some(page) = url.map(str::trim).filter(|page| !page.is_empty() && *page != "about:blank") else {
        return false;
    };
    match (origin_of(page), origin_of(address)) {
        (Some(left), Some(right)) => left == right,
        _ => false,
    }
}

/// The one pairing rule for every place that joins a page to a server row.
pub fn preview_page_is_served_by(url: Option<&str>, server: &PreviewServerSnapshot) -> bool {
    preview_url_is_served_at(url, &preview_server_address(server.port, None))
}

/// Whether the page showing `url`, on machine `page_machine`, is the view of `server`: paired by origin and
/// machine, as the same address on two machines is two servers.
pub fn page_is_served_by_server(url: Option<&str>, page_machine: &str, server: &PreviewServerSnapshot, server_machine: &str) -> bool {
    preview_page_is_served_by(url, server) && page_machine == server_machine
}

/// Whether two page addresses are the same document's, spelled however the host spells it.
pub fn preview_addresses_match(left: &str, right: &str) -> bool {
    if left == right {
        return true;
    }
    match (Url::parse(left), Url::parse(right)) {
        (Ok(left), Ok(right)) => left.as_str() == right.as_str(),
        _ => false,
    }
}

// ----- per page, because a page outlives the pane that showed it ----------------------------------------

/// Everything `preview.ts` kept at module level, by session.
#[derive(Default)]
struct PageMemory {
    pane_closings: u64,
    theme_resynced_at: HashMap<String, u64>,
}

static MEMORY: LazyLock<Mutex<PageMemory>> = LazyLock::new(Mutex::default);

fn memory() -> std::sync::MutexGuard<'static, PageMemory> {
    MEMORY.lock().unwrap_or_else(|p| p.into_inner())
}

/// Records that a preview pane closed: every page it showed takes the app's theme afresh next time.
pub fn note_preview_pane_closed() {
    memory().pane_closings += 1;
}

/// Whether the pane showing this page is the first to show it since a pane closed. Asking answers it.
pub fn take_preview_theme_resync(session_id: &str) -> bool {
    let mut memory = memory();
    let closings = memory.pane_closings;
    if memory.theme_resynced_at.get(session_id) == Some(&closings) {
        return false;
    }
    memory.theme_resynced_at.insert(session_id.to_owned(), closings);
    true
}

// ----- wording ----------------------------------------------------------------------------------------

/// The whole-buffer replies the host sends instead of output: sentences, not log lines.
pub const PREVIEW_EMPTY_LOG_REPLIES: [&str; 3] = ["No logs yet.", "No server errors found.", "No dev server is running. preview_logs takes a process serverId from preview_list."];

/// Splits one `preview_server_logs` reply into drawer lines. Empty for every "nothing yet" reply.
pub fn preview_log_lines(rendered: &str) -> Vec<String> {
    let text = rendered.replace("\r\n", "\n");
    let reply = text.trim();
    let searched = reply.starts_with("No logs matching \"") && reply.ends_with("\".");
    if reply.is_empty() || PREVIEW_EMPTY_LOG_REPLIES.contains(&reply) || searched {
        return Vec::new();
    }
    let mut lines: Vec<String> = text.split('\n').map(str::to_owned).collect();
    while lines.last().is_some_and(String::is_empty) {
        lines.pop();
    }
    lines
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreviewLogSeverity {
    Error,
    Warn,
}

/// Claude Code's own classifier: the first 200 characters, uppercased, decide the colour.
pub fn preview_log_severity(line: &str) -> Option<PreviewLogSeverity> {
    let head: String = line.chars().take(200).collect::<String>().to_uppercase();
    if head.contains("ERROR") || head.contains("ERR!") || head.contains("FATAL") || head.contains("FAIL") {
        return Some(PreviewLogSeverity::Error);
    }
    head.contains("WARN").then_some(PreviewLogSeverity::Warn)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn server() -> PreviewServerSnapshot {
        PreviewServerSnapshot {
            handle: "h".into(),
            server_id: "dev".into(),
            name: "dev".into(),
            port: 5173,
            status: PreviewServerStatus::Running,
            started_at: String::new(),
            cwd: String::new(),
            session_id: None,
            machine: None,
            workspace: None,
        }
    }

    #[test]
    fn a_page_is_served_at_an_origin_not_a_string() {
        assert!(preview_url_is_served_at(Some("http://localhost:5173/a/b?c=1"), "http://localhost:5173"));
        assert!(!preview_url_is_served_at(Some("http://localhost:5174/"), "http://localhost:5173"));
        assert!(!preview_url_is_served_at(Some("about:blank"), "http://localhost:5173"));
        assert!(!preview_url_is_served_at(None, "http://localhost:5173"));
        assert!(!preview_url_is_served_at(Some("not a url"), "not a url"));
    }

    #[test]
    fn pairing_a_page_with_a_server() {
        assert!(preview_page_is_served_by(Some("http://localhost:5173/x"), &server()));
        assert!(!preview_page_is_served_by(Some("http://localhost:5174/x"), &server()));
        // The same address on two machines is two servers.
        assert!(page_is_served_by_server(Some("http://localhost:5173/"), "ssh:a", &server(), "ssh:a"));
        assert!(!page_is_served_by_server(Some("http://localhost:5173/"), "ssh:a", &server(), "local"));
    }

    #[test]
    fn a_theme_resync_is_answered_once_per_closing() {
        let session = "theme-1";
        assert!(take_preview_theme_resync(session));
        assert!(!take_preview_theme_resync(session));
        note_preview_pane_closed();
        assert!(take_preview_theme_resync(session));
        assert!(!take_preview_theme_resync(session));
    }

    #[test]
    fn log_replies_are_not_log_lines() {
        for reply in PREVIEW_EMPTY_LOG_REPLIES {
            assert!(preview_log_lines(reply).is_empty());
        }
        assert!(preview_log_lines("No logs matching \"x\".").is_empty());
        assert!(preview_log_lines("  \n").is_empty());
        assert_eq!(preview_log_lines("one\r\ntwo\n\n"), ["one", "two"]);
    }

    #[test]
    fn the_host_still_writes_the_replies_this_recognises() {
        let logs = include_str!("../../../host/src/preview_servers.rs");
        assert!(logs.contains("No logs yet.") && logs.contains("No server errors found."));
        assert!(logs.contains(&format!("MAX_LOG_LINES: u32 = {PREVIEW_MAX_LOG_LINES}")));
        assert!(include_str!("../../../host/src/preview.rs").contains(PREVIEW_EMPTY_LOG_REPLIES[2]));
    }

    #[test]
    fn severity_reads_the_head_of_the_line() {
        assert_eq!(preview_log_severity("npm ERR! nope"), Some(PreviewLogSeverity::Error));
        assert_eq!(preview_log_severity("Build failed"), Some(PreviewLogSeverity::Error));
        assert_eq!(preview_log_severity("warning: careful"), Some(PreviewLogSeverity::Warn));
        assert_eq!(preview_log_severity("ready in 300ms"), None);
        assert_eq!(preview_log_severity(&format!("{}error", "x".repeat(200))), None);
    }

    #[test]
    fn a_start_outcome_is_told_apart_by_its_member() {
        let attached: PreviewStartOutcome = serde_json::from_value(json!({"attached": {"serverId": "a", "name": "a", "port": 0, "url": "http://x/"}})).unwrap();
        assert!(matches!(attached, PreviewStartOutcome::Attached { .. }));
        let started: PreviewStartOutcome = serde_json::from_value(json!({"server": {"handle": "h", "serverId": "a", "name": "a", "port": 1, "status": "running"}, "reused": false})).unwrap();
        assert!(matches!(started, PreviewStartOutcome::Started { .. }));
    }
}
