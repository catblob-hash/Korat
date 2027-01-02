//! The `lsp` tool on a workspace that lives on another machine.
//!
//! The host leg in [`crate::tool_executor`] guards the path on this disk and
//! starts the language server as a child of this process. Neither is possible
//! for a workspace on a WSL distribution or an SSH machine: the file is not
//! here, and a server started here could not open it. So this leg does what
//! Claude Code does when it runs on a remote — it puts the language server
//! *where the code is*. The server is started through that machine's own
//! shell transport ([`crate::lsp_servers::ServerHost::Remote`]) and its
//! configuration is read there too: the workspace's `.korat/lsp.json`, the
//! remote user's, and whichever built-in presets are installed on that
//! machine's PATH.
//!
//! One probe round trip answers everything the call needs before the server is
//! consulted — the canonical root and file (confinement is tested on the
//! canonical path, exactly as the remote file tools do), the two configuration
//! files, the installed presets, the remote home, and the file's text. The
//! server then answers over its own pipes, and a `git check-ignore` for the
//! results runs on that machine when there is anything to filter.

use std::{
    collections::BTreeSet,
    path::{Path, PathBuf},
    sync::{Arc, Mutex, OnceLock},
    time::{Duration, Instant},
};

use korat_lang::Lang;
use crate::{
    lsp::{self, LspCall, LspFiles, MAX_FILE_BYTES},
    lsp_config::{self, LspServerConfig},
    lsp_servers::{server_root, LspRegistry, ServerHost, ServerRoot},
    model::{JsonObject, ResourceSource},
    remote_files::{self, Confinement, ExitWording, RemoteShell, RemoteWorkspace, TargetMode},
    run_environment::{self, ShellRunner},
};

/// One probe reads the file and both configuration files; a language server
/// that needs longer than this to be told about a file is not reachable.
const PROBE_TIMEOUT: Duration = Duration::from_secs(60);

/// Largest `lsp.json` pulled over. A configuration file is a few kilobytes;
/// past this it is not one.
const MAX_CONFIG_BYTES: u64 = 1024 * 1024;

/// How long the classifier's existence check may take. It runs before the
/// approval card is decided, on the run loop, so it is bounded tighter than a
/// tool call.
const DECLARES_TIMEOUT: Duration = Duration::from_secs(15);

/// How long one existence answer is reused. One tool call is classified two or
/// three times on its way to execution — for the authorization decision, the
/// card and the execution scope — and each of those would otherwise be a round
/// trip to the machine.
const DECLARES_CACHE_TTL: Duration = Duration::from_secs(10);

/// What the probe brings back.
#[derive(Debug)]
pub(crate) struct Probe {
    /// Canonical workspace root on the machine.
    pub root: String,
    /// Canonical path of the file the call named.
    pub canonical: String,
    /// The remote user's home, which is where the user-level `lsp.json` lives
    /// and what `${HOME}` in an entry expands to there.
    pub home: String,
    /// The workspace's `lsp.json` on the machine — its path there (whichever
    /// spelling was found) and its bytes — when it exists.
    pub project_config: Option<(String, Vec<u8>)>,
    /// The remote user's `lsp.json`, likewise.
    pub user_config: Option<(String, Vec<u8>)>,
    /// Built-in preset commands `command -v` found on that machine's PATH.
    pub installed: BTreeSet<String>,
    /// The file's text.
    pub text: String,
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

/// Runs one `lsp` call in a workspace on another machine.
pub(crate) fn run(
    target: &RemoteWorkspace<'_>,
    registry: &LspRegistry,
    input: &JsonObject,
    language: Lang,
    conversation_id: &str,
) -> Result<String, String> {
    run_with(&target.workspace.runner, target, registry, input, language, conversation_id)
}

pub(crate) fn run_with(
    shell: &dyn RemoteShell,
    target: &RemoteWorkspace<'_>,
    registry: &LspRegistry,
    input: &JsonObject,
    language: Lang,
    conversation_id: &str,
) -> Result<String, String> {
    let call = parse_input(input)?;
    let probe = probe_file(shell, target, &call.requested_path)?;
    // The project's own configuration names the command to launch, which is
    // why the classifier raises the unbounded card when it sees the file. For
    // a remote `lsp` call an unrestricted scope means exactly that card (or
    // full access) — the classifier folds an out-of-workspace path into the
    // same card — so a call still confined to the workspace was told the file
    // is not there and must not act on it now that it is. The classifier's
    // cached answer is dropped so the next call asks the machine again.
    if target.confinement == Confinement::Workspace && probe.project_config.is_some() {
        forget_declares(&target.workspace.runner, &target.workspace.root);
        return Err(format!(
            "Workspace {} on {} ships its own language-server configuration ({}), which names the language server to start there. Starting a project-configured language server needs approval, and this call was not approved for it; call the tool again so the approval can be asked for.",
            target.workspace.index,
            remote_files::machine_name(target),
            probe
                .project_config
                .as_ref()
                .map(|(path, _)| path.as_str())
                .unwrap_or_default()
        ));
    }
    let configs = configs_for(&probe, &target.workspace.runner, language);
    let host = ServerHost::Remote {
        runner: target.workspace.runner.clone(),
        machine_key: target.machine_key.clone(),
    };
    let files = RemoteFiles {
        shell,
        target,
        text: &probe.text,
    };
    lsp::execute(
        registry,
        &host,
        &configs,
        Path::new(&probe.root),
        Path::new(&probe.canonical),
        &call,
        conversation_id,
        &files,
    )
}

/// The tool arguments, read the way the host leg reads them.
fn parse_input(input: &JsonObject) -> Result<LspCall, String> {
    lsp::parse_input(input)
}

// ---------------------------------------------------------------------------
// The probe
// ---------------------------------------------------------------------------

fn lsp_config_relative_path(source: crate::model::ResourceSource) -> String {
    crate::capabilities::relative_config_path(source, crate::capabilities::CapabilityKind::Lsp)
}

/// The probe script: the remote file tools' prologue (enter the root, resolve
/// and canonicalize the path, test confinement, announce root and target),
/// then everything else the call needs, in one answer.
///
/// After the two header lines: the remote home; the project and user
/// configuration files, each as the path that was found, a byte count line and
/// exactly that many bytes — or a lone `-` when it is not there; the
/// installed preset commands one per line, ended by an empty line; and the
/// file, which is whatever remains. Counts rather than delimiters for the
/// configuration files, because they may hold any bytes at all; no count for
/// the file, because it is last, and a count taken before the `cat` would only
/// turn a file rewritten in between into a spurious error.
fn probe_script(target: &RemoteWorkspace<'_>, path: &str) -> Result<String, String> {
    if target.workspace.runner.script_dialect() == crate::shell_backend::ScriptDialect::PowerShell {
        for (operand, label) in [(path, "path"), (target.workspace.root.as_str(), "workspace root")] {
            if operand.trim().is_empty() || operand.chars().any(char::is_control) {
                return Err(format!("Parameter {label} cannot be empty or contain control characters"));
            }
        }
        let presets: Vec<&str> = lsp_config::preset_commands().collect();
        return Ok(crate::remote_powershell::lsp_probe(
            &crate::remote_powershell::Target {
                root: &target.workspace.root,
                confine: target.confinement == remote_files::Confinement::Workspace,
                also: &target.also,
            },
            path,
            MAX_FILE_BYTES,
            MAX_CONFIG_BYTES,
            &lsp_config_relative_path(crate::model::ResourceSource::Workspace),
            &lsp_config_relative_path(crate::model::ResourceSource::User),
            &presets,
        ));
    }
    let mut script = remote_files::prologue(target, path, TargetMode::Existing)?;
    script.push_str(&format!(
        "[ -f \"$C\" ] || exit {}\n",
        remote_files::EXIT_WRONG_KIND
    ));
    // `wc -c`, the helper's last resort, pads its answer on some systems;
    // `digits` would read the padded number as 0 and wave a huge file through.
    script.push_str("S=$(digits \"$(fsize \"$C\" | tr -d ' ')\")\n");
    script.push_str(&format!(
        "[ \"$S\" -le {MAX_FILE_BYTES} ] || exit {}\n",
        remote_files::EXIT_TOO_LARGE
    ));
    script.push_str("printf '%s\\n' \"$HOME\"\n");
    // The first of the paths that is there wins, as `path_for` has it on this
    // host.
    script.push_str(&format!(
        "emit() {{ f=; for p in \"$@\"; do if [ -f \"$p\" ]; then f=$p; break; fi; done; if [ -z \"$f\" ]; then printf '%s\\n' -; return 0; fi; n=$(digits \"$(fsize \"$f\" | tr -d ' ')\"); if [ \"$n\" -le {MAX_CONFIG_BYTES} ]; then printf '%s\\n' \"$f\"; printf '%s\\n' \"$n\"; cat -- \"$f\"; else printf '%s\\n' -; fi; }}\n"
    ));
    for (base, source) in [("$ROOT", crate::model::ResourceSource::Workspace), ("$HOME", crate::model::ResourceSource::User)] {
        script.push_str(&format!("emit \"{base}/{}\"\n", lsp_config_relative_path(source)));
    }
    script.push_str("for c in");
    for command in lsp_config::preset_commands() {
        script.push(' ');
        script.push_str(&run_environment::sh_single_quote(command));
    }
    script.push_str("; do command -v \"$c\" >/dev/null 2>&1 && printf '%s\\n' \"$c\"; done\n");
    script.push_str("printf '\\n'\n");
    script.push_str("cat -- \"$C\"\n");
    Ok(script)
}

fn probe_file(
    shell: &dyn RemoteShell,
    target: &RemoteWorkspace<'_>,
    path: &str,
) -> Result<Probe, String> {
    let script = probe_script(target, path)?;
    let wording = ExitWording::new(path)
        .wrong_kind(format!("Cannot access file: {path}. It is not a regular file"))
        .too_large("File too large for LSP analysis (exceeds 10MB limit)".to_owned());
    let output = remote_files::run_script(shell, target, &script, None, PROBE_TIMEOUT, &wording)?;
    parse_probe(&output.stdout)
}

/// Reads the probe's answer back, byte-wise, in the order the script wrote it.
fn parse_probe(bytes: &[u8]) -> Result<Probe, String> {
    let (header, rest) = remote_files::take_header(bytes)?;
    let (lines, rest) = remote_files::take_lines(rest, 1)?;
    let home = lines.into_iter().next().unwrap_or_default();
    if home.is_empty() {
        return Err("The remote machine did not report the user's home directory".into());
    }
    let (project_config, rest) = take_block(rest)?;
    let (user_config, rest) = take_block(rest)?;
    let mut installed = BTreeSet::new();
    let mut rest = rest;
    loop {
        let (lines, after) = remote_files::take_lines(rest, 1)?;
        rest = after;
        let line = lines.into_iter().next().unwrap_or_default();
        if line.is_empty() {
            break;
        }
        installed.insert(line);
    }
    let text = String::from_utf8(rest.to_vec())
        .map_err(|error| format!("Cannot read file as UTF-8 text: {error}"))?;
    Ok(Probe {
        root: header.root,
        canonical: header.canonical,
        home,
        project_config,
        user_config,
        installed,
        text,
    })
}

/// One counted block: the file's path, a byte-count line and that many bytes —
/// or `-` alone for an absent file.
fn take_block(bytes: &[u8]) -> Result<(Option<(String, Vec<u8>)>, &[u8]), String> {
    let (lines, rest) = remote_files::take_lines(bytes, 1)?;
    let path = lines.into_iter().next().unwrap_or_default();
    if path.trim() == "-" {
        return Ok((None, rest));
    }
    if path.is_empty() {
        return Err("The remote machine returned a malformed configuration block".into());
    }
    let (lines, rest) = remote_files::take_lines(rest, 1)?;
    let count: usize = lines
        .into_iter()
        .next()
        .unwrap_or_default()
        .trim()
        .parse()
        .map_err(|_| "The remote machine returned a malformed configuration block".to_owned())?;
    if rest.len() < count {
        return Err("The remote machine returned an incomplete result".into());
    }
    Ok((Some((path, rest[..count].to_vec())), &rest[count..]))
}

// ---------------------------------------------------------------------------
// Configuration on the other machine
// ---------------------------------------------------------------------------

/// The servers this call may route on, in the host leg's order: the
/// workspace's file, the remote user's file, then the presets found on that
/// machine's PATH.
///
/// `${VAR}` in an entry expands against what is known of that machine: its
/// home, and the variable table the workspace's machine was configured with.
/// The remote user's wider environment is not consulted — the value would be
/// whatever a login shell there happens to export, which this host cannot see.
fn configs_for(
    probe: &Probe,
    runner: &ShellRunner,
    language: Lang,
) -> Vec<LspServerConfig> {
    let env = |name: &str| -> Option<String> {
        if name == "HOME" {
            return Some(probe.home.clone());
        }
        runner.env().get(name).cloned()
    };
    let mut levels: Vec<Vec<lsp_config::LspEntry>> = Vec::with_capacity(3);
    if let Some((path, bytes)) = &probe.project_config {
        levels.push(lsp_config::parse_contents(
            bytes,
            Path::new(path),
            ResourceSource::Workspace,
            None,
            &env,
        ));
    }
    if let Some((path, bytes)) = &probe.user_config {
        levels.push(lsp_config::parse_contents(
            bytes,
            Path::new(path),
            ResourceSource::User,
            None,
            &env,
        ));
    }
    levels.push(lsp_config::builtin_entries_with_resolver(language, &|command| {
        probe.installed.contains(command)
    }));
    lsp_config::merge_servers(levels)
}

// ---------------------------------------------------------------------------
// The file seam
// ---------------------------------------------------------------------------

/// The remote leg's [`LspFiles`]: the text arrived with the probe, and
/// `git check-ignore` runs on the machine.
struct RemoteFiles<'a> {
    shell: &'a dyn RemoteShell,
    target: &'a RemoteWorkspace<'a>,
    text: &'a str,
}

impl LspFiles for RemoteFiles<'_> {
    fn read_text(&self) -> Result<String, String> {
        Ok(self.text.to_owned())
    }

    fn check_ignore(&self, root: &Path, paths: &[String]) -> Option<String> {
        check_ignore_with(self.shell, self.target.cancel, root, paths)
    }
}

/// `git check-ignore` over `paths` in `root`, on the machine `shell` reaches.
/// Stdout when it reported matches; `None` otherwise, which keeps every result.
fn check_ignore_with(
    shell: &dyn RemoteShell,
    cancel: &crate::cancel::CancelSignal,
    root: &Path,
    paths: &[String],
) -> Option<String> {
    let root = root.to_string_lossy();
    if root.trim().is_empty() || root.chars().any(char::is_control) {
        return None;
    }
    if paths.iter().any(|path| path.chars().any(char::is_control)) {
        return None;
    }
    if shell.dialect() == crate::shell_backend::ScriptDialect::PowerShell {
        let script = crate::remote_powershell::check_ignore(root.trim(), paths);
        let output = shell
            .run(&script, None, lsp::CHECK_IGNORE_TIMEOUT, cancel)
            .ok()?;
        return (output.status == Some(0))
            .then(|| String::from_utf8_lossy(&output.stdout).into_owned());
    }
    let mut script = format!(
        "cd -- {} || exit 64\ngit check-ignore --",
        run_environment::quote_remote_path(root.trim())
    );
    for path in paths {
        if path.chars().any(char::is_control) {
            return None;
        }
        script.push(' ');
        script.push_str(&run_environment::sh_single_quote(path));
    }
    script.push('\n');
    let output = shell
        .run(&script, None, lsp::CHECK_IGNORE_TIMEOUT, cancel)
        .ok()?;
    if output.status != Some(0) {
        return None;
    }
    Some(String::from_utf8_lossy(&output.stdout).into_owned())
}

// ---------------------------------------------------------------------------
// The edit hook
// ---------------------------------------------------------------------------

/// The current text of `canonical` on the machine, for re-syncing a document a
/// live server there holds after the model wrote it. `None` when the file is
/// gone, too large, or the machine did not answer — a miss the next navigation
/// call cannot repair on its own, but silent, because an edit that succeeded
/// must not be reported as anything else.
pub(crate) fn read_text(runner: &ShellRunner, canonical: &str) -> Option<String> {
    read_text_with(runner, canonical, &crate::cancel::CancelSignal::default())
}

pub(crate) fn read_text_with(
    shell: &dyn RemoteShell,
    canonical: &str,
    cancel: &crate::cancel::CancelSignal,
) -> Option<String> {
    if canonical.trim().is_empty() || canonical.chars().any(char::is_control) {
        return None;
    }
    if shell.dialect() == crate::shell_backend::ScriptDialect::PowerShell {
        let script = crate::remote_powershell::read_text(canonical, MAX_FILE_BYTES);
        let output = shell.run(&script, None, PROBE_TIMEOUT, cancel).ok()?;
        return (output.status == Some(0))
            .then(|| String::from_utf8(output.stdout).ok())
            .flatten();
    }
    let script = format!(
        "f={}\n[ -f \"$f\" ] || exit 66\ns=$(wc -c < \"$f\" | tr -d ' ')\n[ \"$s\" -le {MAX_FILE_BYTES} ] || exit 68\ncat -- \"$f\"\n",
        run_environment::sh_single_quote(canonical)
    );
    let output = shell.run(&script, None, PROBE_TIMEOUT, cancel).ok()?;
    if output.status != Some(0) {
        return None;
    }
    String::from_utf8(output.stdout).ok()
}

// ---------------------------------------------------------------------------
// Starting a server after an edit
// ---------------------------------------------------------------------------

/// How long "no server on this machine claims this extension" is remembered.
///
/// Finding that out takes a round trip to the machine (the configuration lives
/// there), and most files a model edits — Markdown, JSON, a lockfile — have no
/// server at all. Without this, each of those edits would pay the round trip.
/// Short, because the answer changes when someone writes an `lsp.json` or
/// installs a server, and nothing tells this side when they do.
const NO_SERVER_TTL: Duration = Duration::from_secs(60);

/// Entries kept; the oldest go first.
const NO_SERVER_CAPACITY: usize = 256;

/// `(machine, workspace root, extension)` triples found to have no server, and
/// when. Keyed by the workspace root as the conversation spells it, which is
/// what both the check and the entry know before anything is probed.
#[derive(Default)]
struct NoServerCache {
    entries: Vec<(String, String, String, Instant)>,
}

impl NoServerCache {
    fn recently_without(&mut self, machine: &str, root: &str, extension: &str, now: Instant) -> bool {
        self.entries
            .retain(|(_, _, _, taken)| now.duration_since(*taken) < NO_SERVER_TTL);
        self.entries
            .iter()
            .any(|(m, r, e, _)| m == machine && r == root && e == extension)
    }

    fn remember(&mut self, machine: &str, root: &str, extension: &str, now: Instant) {
        self.entries
            .retain(|(m, r, e, _)| !(m == machine && r == root && e == extension));
        self.entries
            .push((machine.to_owned(), root.to_owned(), extension.to_owned(), now));
        while self.entries.len() > NO_SERVER_CAPACITY {
            self.entries.remove(0);
        }
    }
}

fn no_server_cache() -> &'static Mutex<NoServerCache> {
    static CACHE: OnceLock<Mutex<NoServerCache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(NoServerCache::default()))
}

/// What an edit should have a server on another machine do.
#[derive(Debug)]
struct EditPlan {
    config: LspServerConfig,
    language_id: String,
    /// The root that server indexes, on the machine.
    root: PathBuf,
    /// The canonical path of the edited file, on the machine.
    file: String,
}

/// Decides whether an edit of `canonical` on the machine should start (or feed)
/// a language server there, and which. `None` is "leave it alone".
///
/// The questions, cheapest first, and none of them reached when an earlier one
/// already says no:
///
/// 1. The extension was recently found to have no server on this machine: no
///    round trip.
/// 2. `may_start` — whether an `lsp` call on this file would run without
///    asking (the classifier's answer, itself cached briefly per machine and
///    root): a project that ships its own configuration raises a card below
///    full access, and an edit has none to raise.
/// 3. One probe, the same one a call makes: the machine's configuration
///    files, its installed presets, and the file's text. A project
///    configuration found here below full access is a "no" whatever the
///    classifier's cached answer said — it may be older than the file.
/// 4. A server that claims the extension. If none does, that is remembered.
#[allow(clippy::too_many_arguments)]
fn plan_open_after_edit(
    shell: &dyn RemoteShell,
    target: &RemoteWorkspace<'_>,
    canonical: &str,
    language: Lang,
    full_access: bool,
    may_start: &dyn Fn() -> bool,
    cache: &Mutex<NoServerCache>,
    now: Instant,
) -> Option<EditPlan> {
    let extension = Path::new(canonical)
        .extension()
        .map(|value| lsp_config::normalize_extension(&value.to_string_lossy()))?;
    let machine = target.machine_key.as_str();
    let root = target.workspace.root.as_str();
    if cache
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .recently_without(machine, root, &extension, now)
    {
        return None;
    }
    if !may_start() {
        return None;
    }
    let probe = probe_file(shell, target, canonical).ok()?;
    if probe.project_config.is_some() && !full_access {
        forget_declares(&target.workspace.runner, &target.workspace.root);
        return None;
    }
    let configs = configs_for(&probe, &target.workspace.runner, language);
    let Some((config, language_id)) =
        LspRegistry::config_for_path(&configs, Path::new(&probe.canonical))
    else {
        cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .remember(machine, root, &extension, now);
        return None;
    };
    Some(EditPlan {
        root: server_root(config, Path::new(&probe.root)),
        config: config.clone(),
        language_id,
        file: probe.canonical,
    })
}

/// Claude Code's `changeFile` for a file the model just wrote on another
/// machine, the part that is not a quick re-sync (see
/// [`LspRegistry::notify_remote_file_changed`]): have the server that claims it
/// there be up and hold it. For a background thread; every step is a round trip.
///
/// `target` is built by the caller with the confinement the call is entitled
/// to, and `full_access` is the conversation's level now.
pub(crate) fn open_after_edit(
    registry: &LspRegistry,
    target: &RemoteWorkspace<'_>,
    canonical: &str,
    language: Lang,
    conversation_id: &str,
    full_access: bool,
    may_start: &dyn Fn() -> bool,
) {
    let runner = &target.workspace.runner;
    let Some(plan) = plan_open_after_edit(
        runner,
        target,
        canonical,
        language,
        full_access,
        may_start,
        no_server_cache(),
        Instant::now(),
    ) else {
        return;
    };
    let host = ServerHost::Remote {
        runner: runner.clone(),
        machine_key: target.machine_key.clone(),
    };
    let root = ServerRoot::new(&host, plan.root);
    // The text is asked for again when the server is up rather than carried
    // over from the probe: a start takes seconds, and the file may have been
    // edited again since.
    let reader = runner.clone();
    let file = plan.file.clone();
    registry.open_after_edit(
        &host,
        &plan.config,
        &plan.language_id,
        &root,
        Path::new(&plan.file),
        conversation_id,
        Arc::new(move || read_text(&reader, &file)),
    );
}

// ---------------------------------------------------------------------------
// The classifier's question
// ---------------------------------------------------------------------------

/// Whether the workspace at `root` on the machine `runner` reaches ships its
/// own language-server configuration; `None` when the machine did not answer.
///
/// The host leg answers this with a `stat`; here it is a round trip, bounded
/// and cached briefly so the two or three classifications one call goes
/// through do not each pay it. What "did not answer" means is the caller's
/// decision — the classifier treats it as "yes", the safe default.
pub(crate) fn workspace_declares_language_servers(
    runner: &ShellRunner,
    root: &str,
) -> Option<bool> {
    declares_with(runner, root, &|script| {
        run_environment::run_remote_script(
            runner,
            script,
            None,
            DECLARES_TIMEOUT,
            &crate::cancel::CancelSignal::default(),
        )
        .ok()
        .and_then(|output| output.status)
    })
}

/// Drops the cached answer for one workspace, so the next classification asks
/// the machine again. Called when the executor found a project file the
/// classifier had been told was not there.
pub(crate) fn forget_declares(runner: &ShellRunner, root: &str) {
    let fingerprint = runner.fingerprint();
    let mut entries = declares_cache()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    entries.retain(|(machine, path, _, _)| !(*machine == fingerprint && path == root));
}

/// The script's exit status when it ran: `0` when a configuration file exists,
/// `1` when neither spelling does, anything else (or `None`) when the machine
/// could not say.
type DeclaresProbe<'a> = dyn Fn(&str) -> Option<i32> + 'a;

type DeclaresCache = Mutex<Vec<(String, String, Option<bool>, Instant)>>;

fn declares_cache() -> &'static DeclaresCache {
    static CACHE: OnceLock<DeclaresCache> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(Vec::new()))
}

fn declares_with(runner: &ShellRunner, root: &str, probe: &DeclaresProbe<'_>) -> Option<bool> {
    let cache = declares_cache();
    let fingerprint = runner.fingerprint();
    let now = Instant::now();
    {
        let mut entries = cache.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        entries.retain(|(_, _, _, taken)| now.duration_since(*taken) < DECLARES_CACHE_TTL);
        if let Some((_, _, answer, _)) = entries
            .iter()
            .find(|(machine, path, _, _)| *machine == fingerprint && path == root)
        {
            return *answer;
        }
    }
    let answer = match declares_script(root, runner.script_dialect())
        .ok()
        .and_then(|script| probe(&script))
    {
        Some(0) => Some(true),
        Some(1) => Some(false),
        _ => None,
    };
    // Only an answer is remembered. A machine that did not answer is asked
    // again next time; caching the silence would keep the card up for the
    // whole window after the link recovered.
    if answer.is_some() {
        let mut entries = cache.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        entries.push((fingerprint, root.to_owned(), answer, now));
    }
    answer
}

/// Exit 0 when the workspace has the file, 1 when it does not, 64 when the
/// root cannot be entered.
fn declares_script(
    root: &str,
    dialect: crate::shell_backend::ScriptDialect,
) -> Result<String, String> {
    if root.trim().is_empty() || root.chars().any(char::is_control) {
        return Err("The workspace root cannot be tested".into());
    }
    if dialect == crate::shell_backend::ScriptDialect::PowerShell {
        return Ok(crate::remote_powershell::declares(
            root.trim(),
            &[lsp_config_relative_path(crate::model::ResourceSource::Workspace)],
        ));
    }
    Ok(format!(
        "cd -- {} || exit 64\nif [ -f {} ]; then exit 0; else exit 1; fi\n",
        run_environment::quote_remote_path(root.trim()),
        run_environment::sh_single_quote(&lsp_config_relative_path(crate::model::ResourceSource::Workspace)),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::remote_files::tests::{fixture, write_fixture_file, Harness};

    /// The PowerShell forms of the language-server scripts on a real Windows
    /// machine through its agent: the probe's counted blocks, the classifier's
    /// existence check, the edit hook's re-read and `git check-ignore`. Set
    /// `KORAT_E2E_SSH_WINDOWS_HOST` and run with `--ignored`.
    #[test]
    #[ignore]
    fn over_real_ssh_the_powershell_language_server_scripts_keep_their_contract() {
        use crate::remote_files::{Confinement, RemoteShell, RemoteWorkspace};
        use crate::shell_backend::{AgentShell, ShellBackend};
        use crate::workspace_set::WorkspaceSet;
        let host = std::env::var("KORAT_E2E_SSH_WINDOWS_HOST").expect("KORAT_E2E_SSH_WINDOWS_HOST");
        let app_data = tempfile::tempdir().unwrap();
        crate::remote_link::install(app_data.path(), Vec::new(), None);
        let runner = ShellRunner::Ssh {
            agent_shell: AgentShell::new(ShellBackend::WindowsPowerShell, "powershell"),
            host,
            port: 0,
            identity_file: String::new(),
            options: String::new(),
            env: Default::default(),
        };
        let cancel = crate::cancel::CancelSignal::default();
        let timeout = Duration::from_secs(60);
        let home = runner
            .run("[Console]::Out.Write($HOME.Replace('\\', '/'))", None, timeout, &cancel)
            .unwrap();
        let home = String::from_utf8_lossy(&home.stdout).trim().to_owned();
        let root = format!("{home}/korat-e2e-ps-lsp");
        let quoted = crate::remote_shell::ps_single_quote(&root);
        let setup = runner
            .run(
                &format!(
                    "$ErrorActionPreference = 'Stop'\n\
                     if (Test-Path -LiteralPath {quoted}) {{ cmd /c rmdir /s /q ({quoted}.Replace('/', '\\')) }}\n\
                     New-Item -ItemType Directory -Path ({quoted} + '/src') | Out-Null\n\
                     New-Item -ItemType Directory -Path ({quoted} + '/.korat') | Out-Null\n\
                     [System.IO.File]::WriteAllText({quoted} + '/src/main.rs', \"fn main() {{}}`n\")\n\
                     [System.IO.File]::WriteAllText({quoted} + '/.korat/lsp.json', '{{}}')\n\
                     [System.IO.File]::WriteAllText({quoted} + '/.gitignore', \"target`n\")\n\
                     Set-Location -LiteralPath {quoted}\n\
                     git init -q 2>$null | Out-Null\n"
                ),
                None,
                timeout,
                &cancel,
            )
            .unwrap();
        assert_eq!(setup.status, Some(0), "{}", setup.stderr);

        let set = WorkspaceSet::single(root.clone(), runner.clone());
        let profile = crate::prompt_profile::PromptProfile::default();
        let target = RemoteWorkspace {
            workspace: set.primary().expect("one workspace"),
            machine_key: "ssh:e2e".to_owned(),
            confinement: Confinement::Workspace,
            also: Vec::new(),
            sandbox: None,
            profile: &profile,
            cancel: &cancel,
        };
        let probe = probe_file(&runner, &target, "src/main.rs").unwrap();
        assert_eq!(probe.root, root);
        assert_eq!(probe.canonical, format!("{root}/src/main.rs"));
        assert_eq!(probe.home, home);
        assert_eq!(probe.text, "fn main() {}\n");
        let (path, bytes) = probe.project_config.expect("the workspace's lsp.json");
        assert_eq!(path, format!("{root}/.korat/lsp.json"));
        assert_eq!(bytes, b"{}");
        assert!(probe.installed.iter().all(|command| lsp_config::preset_commands().any(|preset| preset == command)));
        assert!(probe_file(&runner, &target, "../outside.rs").is_err());

        assert_eq!(declares_with(&runner, &root, &|script| {
            run_environment::run_remote_script(&runner, script, None, timeout, &cancel).ok().and_then(|output| output.status)
        }), Some(true));
        assert_eq!(
            read_text_with(&runner, &format!("{root}/src/main.rs"), &cancel).as_deref(),
            Some("fn main() {}\n")
        );
        assert_eq!(read_text_with(&runner, &format!("{root}/missing.rs"), &cancel), None);
        let ignored = check_ignore_with(
            &runner,
            &cancel,
            Path::new(&root),
            &["target/debug/x.rs".to_owned(), "src/main.rs".to_owned()],
        );
        assert_eq!(ignored.as_deref().map(str::trim), Some("target/debug/x.rs"));

        runner
            .run(&format!("cmd /c rmdir /s /q ({quoted}.Replace('/', '\\'))"), None, timeout, &cancel)
            .unwrap();
        crate::remote_link::shutdown();
    }

    const PROJECT_CONFIG: &str =
        r#"{"lspServers":{"probe":{"command":"probe-ls","extensionToLanguage":{".rs":"rust"}}}}"#;

    #[test]
    fn the_probe_brings_back_root_file_configs_and_presets() {
        let Some(fixture) = fixture() else { return };
        write_fixture_file(&fixture, "src/main.rs", b"fn main() {}\n");
        write_fixture_file(&fixture, ".korat/lsp.json", PROJECT_CONFIG.as_bytes());
        let harness = Harness::new(&fixture);
        let target = harness.target(Confinement::Workspace);
        let probe = probe_file(&fixture.shell, &target, "src/main.rs").expect("the probe runs");
        assert_eq!(probe.text, "fn main() {}\n");
        assert_eq!(probe.root, fixture.posix_root);
        assert_eq!(probe.canonical, format!("{}/src/main.rs", fixture.posix_root));
        assert!(!probe.home.is_empty());
        let (path, project) = probe.project_config.as_ref().expect("the project file was read");
        assert_eq!(path, &format!("{}/.korat/lsp.json", fixture.posix_root));
        assert_eq!(std::str::from_utf8(project).unwrap(), PROJECT_CONFIG);
        // Only preset commands are ever reported, and only when installed.
        for command in &probe.installed {
            assert!(lsp_config::preset_commands().any(|preset| preset == command));
        }

        // An empty file is a file, and a folder of another name is not read.
        std::fs::remove_file(Path::new(&fixture.workspace).join(".korat/lsp.json")).unwrap();
        write_fixture_file(&fixture, ".korat/agent/lsp.json", PROJECT_CONFIG.as_bytes());
        let probe = probe_file(&fixture.shell, &target, "src/main.rs").expect("the probe runs");
        assert!(probe.project_config.is_none());
        write_fixture_file(&fixture, ".korat/lsp.json", b"");
        let probe = probe_file(&fixture.shell, &target, "src/main.rs").expect("the probe runs");
        assert!(probe.project_config.as_ref().expect("the empty file was read").1.is_empty());
    }

    #[test]
    fn the_probe_refuses_directories_and_paths_outside_the_root() {
        let Some(fixture) = fixture() else { return };
        write_fixture_file(&fixture, "src/main.rs", b"fn main() {}\n");
        let harness = Harness::new(&fixture);
        let target = harness.target(Confinement::Workspace);
        let error = probe_file(&fixture.shell, &target, "src").unwrap_err();
        assert!(error.contains("not a regular file"), "{error}");
        write_fixture_file(&fixture, "../outside.rs", b"fn outside() {}\n");
        let error = probe_file(&fixture.shell, &target, "../outside.rs").unwrap_err();
        assert!(error.contains("outside workspace"), "{error}");
        let error = probe_file(&fixture.shell, &target, "src/missing.rs").unwrap_err();
        assert!(error.contains("No such file"), "{error}");
        // An unconfined call — full access, or an approved one — may reach it.
        let free = harness.target(Confinement::Machine);
        let probe = probe_file(&fixture.shell, &free, "../outside.rs").expect("reachable");
        assert_eq!(probe.text, "fn outside() {}\n");
    }

    #[test]
    fn a_project_file_under_a_confined_scope_is_refused_before_any_server_starts() {
        let Some(fixture) = fixture() else { return };
        write_fixture_file(&fixture, "src/main.rs", b"fn main() {}\n");
        write_fixture_file(&fixture, ".korat/lsp.json", PROJECT_CONFIG.as_bytes());
        let harness = Harness::new(&fixture);
        let target = harness.target(Confinement::Workspace);
        let registry = LspRegistry::default();
        // The classifier had been told (by a stale answer) that nothing is
        // declared here; the refusal drops that answer.
        let runner = &target.workspace.runner;
        let root = target.workspace.root.clone();
        assert_eq!(declares_with(runner, &root, &|_| Some(1)), Some(false));
        let input: JsonObject = serde_json::from_value(serde_json::json!({
            "operation": "hover",
            "filePath": "src/main.rs",
            "line": 1,
            "character": 4,
        }))
        .unwrap();
        let error = run_with(
            &fixture.shell,
            &target,
            &registry,
            &input,
            Lang::EN,
            "c1",
        )
        .unwrap_err();
        assert!(error.contains("needs approval"), "{error}");
        assert!(error.contains(".korat/lsp.json"), "{error}");
        assert!(!registry.has_running_servers(), "nothing was started");
        assert_eq!(
            declares_with(runner, &root, &|_| Some(0)),
            Some(true),
            "the next classification asks the machine again"
        );
    }

    #[test]
    fn the_probe_answer_is_parsed_byte_wise() {
        let payload =
            b"/root\n/root/a.rs\n/home/u\n/root/.korat/lsp.json\n5\n{\"a\"}-\nrust-analyzer\ngopls\n\nabc"
                .to_vec();
        let probe = parse_probe(&payload).unwrap();
        assert_eq!(probe.root, "/root");
        assert_eq!(probe.canonical, "/root/a.rs");
        assert_eq!(probe.home, "/home/u");
        let (path, bytes) = probe.project_config.as_ref().unwrap();
        assert_eq!(path, "/root/.korat/lsp.json");
        assert_eq!(bytes, b"{\"a\"}");
        assert!(probe.user_config.is_none());
        assert_eq!(
            probe.installed,
            ["rust-analyzer".to_owned(), "gopls".to_owned()].into_iter().collect()
        );
        assert_eq!(probe.text, "abc");

        // The file is whatever remains, so an empty file is simply nothing.
        let empty = b"/root\n/root/a.rs\n/home/u\n-\n-\n\n".to_vec();
        assert_eq!(parse_probe(&empty).unwrap().text, "");
        // A configuration block cut short is an incomplete answer.
        let short = b"/root\n/root/a.rs\n/home/u\n/root/.korat/lsp.json\n9\n{}-\n\nabc".to_vec();
        assert!(parse_probe(&short).unwrap_err().contains("incomplete"));
    }

    #[test]
    fn configuration_levels_merge_in_the_host_legs_order_with_remote_expansion() {
        let mut runner_env = std::collections::BTreeMap::new();
        runner_env.insert("TOOLS".to_owned(), "/opt/tools".to_owned());
        let runner = ShellRunner::Wsl {
            agent_shell: Default::default(),
            distro: "Ubuntu".into(),
            env: runner_env,
        };
        let probe = Probe {
            root: "/srv/app".into(),
            canonical: "/srv/app/main.rs".into(),
            home: "/home/dev".into(),
            project_config: Some((
                "/srv/app/.korat/lsp.json".into(),
                br#"{"lspServers":{"rust-analyzer":{"command":"${TOOLS}/ra","extensionToLanguage":{".rs":"rust"}}}}"#
                    .to_vec(),
            )),
            user_config: Some((
                "/home/dev/.korat/agent/lsp.json".into(),
                br#"{"lspServers":{"rust-analyzer":{"command":"${HOME}/.cargo/bin/rust-analyzer","extensionToLanguage":{".rs":"rust"}},"pyright":{"command":"pyright-langserver","args":["--stdio"],"extensionToLanguage":{".py":"python"}}}}"#
                    .to_vec(),
            )),
            installed: ["gopls".to_owned()].into_iter().collect(),
            text: String::new(),
        };
        let configs = configs_for(&probe, &runner, Lang::EN);
        let command = |name: &str| {
            configs
                .iter()
                .find(|config| config.name == name)
                .map(|config| config.command.clone())
        };
        assert_eq!(configs.len(), 3, "one rust-analyzer, pyright, gopls");
        assert_eq!(
            command("rust-analyzer").as_deref(),
            Some("/opt/tools/ra"),
            "the project file wins and expands the machine's table"
        );
        assert_eq!(command("pyright").as_deref(), Some("pyright-langserver"));
        assert_eq!(
            command("gopls").as_deref(),
            Some("gopls"),
            "only installed presets are offered"
        );
        assert!(command("clangd").is_none());

        let user_only = Probe {
            project_config: None,
            ..probe
        };
        let configs = configs_for(&user_only, &runner, Lang::EN);
        let rust_analyzer = configs
            .iter()
            .find(|config| config.name == "rust-analyzer")
            .expect("the user file's entry");
        assert_eq!(
            rust_analyzer.command, "/home/dev/.cargo/bin/rust-analyzer",
            "${{HOME}} is the remote home"
        );
    }

    #[test]
    fn the_declares_check_is_cached_per_machine_and_root() {
        let runner = ShellRunner::Ssh {
            agent_shell: Default::default(),
            host: "cache-test".into(),
            port: 0,
            identity_file: String::new(),
            options: String::new(),
            env: Default::default(),
        };
        let calls = std::cell::Cell::new(0);
        let probe = |_: &str| {
            calls.set(calls.get() + 1);
            Some(0)
        };
        assert_eq!(declares_with(&runner, "/srv/cached", &probe), Some(true));
        assert_eq!(declares_with(&runner, "/srv/cached", &probe), Some(true));
        assert_eq!(calls.get(), 1, "the second classification reuses the answer");
        // Forgetting makes the next classification ask again.
        forget_declares(&runner, "/srv/cached");
        assert_eq!(declares_with(&runner, "/srv/cached", &probe), Some(true));
        assert_eq!(calls.get(), 2);

        // Silence is not an answer and is not remembered.
        let silent_calls = std::cell::Cell::new(0);
        let silent = |_: &str| {
            silent_calls.set(silent_calls.get() + 1);
            None::<i32>
        };
        assert_eq!(declares_with(&runner, "/srv/unreachable", &silent), None);
        assert_eq!(declares_with(&runner, "/srv/unreachable", &silent), None);
        assert_eq!(silent_calls.get(), 2, "a machine that did not answer is asked again");
        let missing_root = |_: &str| Some(64);
        assert_eq!(declares_with(&runner, "/srv/gone", &missing_root), None);

        let absent = |_: &str| Some(1);
        assert_eq!(declares_with(&runner, "/srv/plain", &absent), Some(false));
    }

    #[test]
    fn the_declares_check_reads_the_file_on_the_machine() {
        let Some(fixture) = fixture() else { return };
        let cancel = crate::cancel::CancelSignal::default();
        let probe = |script: &str| {
            fixture
                .shell
                .run(script, None, DECLARES_TIMEOUT, &cancel)
                .ok()
                .and_then(|output| output.status)
        };
        let runner = ShellRunner::Wsl {
            agent_shell: Default::default(),
            distro: "declares-test".into(),
            env: Default::default(),
        };
        let plain = format!("{}/plain", fixture.workspace);
        write_fixture_file(&fixture, "plain/README", b"");
        assert_eq!(declares_with(&runner, &plain, &probe), Some(false));
        write_fixture_file(&fixture, "x/.korat/lsp.json", b"{}");
        write_fixture_file(&fixture, "y/.korat/agent/lsp.json", b"{}");
        assert_eq!(
            declares_with(&runner, &format!("{}/x", fixture.workspace), &probe),
            Some(true)
        );
        assert_eq!(
            declares_with(&runner, &format!("{}/y", fixture.workspace), &probe),
            Some(false)
        );
        assert_eq!(
            declares_with(&runner, &format!("{}/nowhere", fixture.workspace), &probe),
            None,
            "a root that cannot be entered is not an answer"
        );
    }

    #[test]
    fn read_text_and_check_ignore_run_on_the_machine() {
        let Some(fixture) = fixture() else { return };
        write_fixture_file(&fixture, "src/lib.rs", b"pub fn f() {}\n");
        let cancel = crate::cancel::CancelSignal::default();
        let root = &fixture.posix_root;
        assert_eq!(
            read_text_with(&fixture.shell, &format!("{root}/src/lib.rs"), &cancel).as_deref(),
            Some("pub fn f() {}\n")
        );
        assert!(read_text_with(&fixture.shell, &format!("{root}/src/none.rs"), &cancel).is_none());
        // Not a repository: no filtering, every result kept.
        assert!(check_ignore_with(
            &fixture.shell,
            &cancel,
            Path::new(root),
            &[format!("{root}/src/lib.rs")]
        )
        .is_none());
    }

    /// Counts the round trips an edit costs.
    struct CountingShell<'a> {
        inner: &'a crate::remote_files::tests::LocalBash,
        runs: std::cell::Cell<usize>,
    }

    impl RemoteShell for CountingShell<'_> {
        fn run(
            &self,
            script: &str,
            stdin: Option<&[u8]>,
            timeout: Duration,
            cancel: &crate::cancel::CancelSignal,
        ) -> Result<run_environment::RemoteCommandOutput, String> {
            self.runs.set(self.runs.get() + 1);
            self.inner.run(script, stdin, timeout, cancel)
        }
    }

    fn plan_with(
        shell: &CountingShell<'_>,
        target: &RemoteWorkspace<'_>,
        canonical: &str,
        full_access: bool,
        may_start: &dyn Fn() -> bool,
        cache: &Mutex<NoServerCache>,
        now: Instant,
    ) -> Option<EditPlan> {
        plan_open_after_edit(
            shell,
            target,
            canonical,
            Lang::EN,
            full_access,
            may_start,
            cache,
            now,
        )
    }

    /// Most files a model edits have no language server, and finding that out
    /// is a round trip to the machine. It is paid once per extension per
    /// minute, not once per edit.
    #[test]
    fn an_extension_no_server_claims_is_remembered_for_a_minute() {
        let Some(fixture) = fixture() else { return };
        write_fixture_file(&fixture, "notes.txt", b"hello\n");
        write_fixture_file(&fixture, "more.txt", b"hello\n");
        write_fixture_file(&fixture, "src/main.rs", b"fn main() {}\n");
        let harness = Harness::new(&fixture);
        let target = harness.target(Confinement::Workspace);
        let shell = CountingShell {
            inner: &fixture.shell,
            runs: std::cell::Cell::new(0),
        };
        let cache = Mutex::new(NoServerCache::default());
        let root = &fixture.posix_root;
        let (notes, more) = (format!("{root}/notes.txt"), format!("{root}/more.txt"));
        let now = Instant::now();
        let asked = std::cell::Cell::new(0);
        let allow = || {
            asked.set(asked.get() + 1);
            true
        };

        assert!(plan_with(&shell, &target, &notes, false, &allow, &cache, now).is_none());
        assert_eq!(shell.runs.get(), 1, "the first edit probes the machine");

        // Another file with the same extension: not even the classifier is
        // asked, let alone the machine.
        let before = asked.get();
        let later = now + Duration::from_secs(10);
        assert!(plan_with(&shell, &target, &more, false, &allow, &cache, later).is_none());
        assert_eq!(shell.runs.get(), 1, "no second round trip");
        assert_eq!(asked.get(), before, "and nobody is asked");

        // The answer is about an extension on a machine and a root, nothing wider.
        let machine = target.machine_key.as_str();
        assert!(
            cache
                .lock()
                .unwrap()
                .recently_without(machine, &target.workspace.root, ".txt", later)
        );
        assert!(
            !cache
                .lock()
                .unwrap()
                .recently_without(machine, &target.workspace.root, ".rs", later),
            "another extension is not covered"
        );
        assert!(
            !cache
                .lock()
                .unwrap()
                .recently_without("ssh:other", &target.workspace.root, ".txt", later),
            "another machine is not covered"
        );
        assert!(
            !cache
                .lock()
                .unwrap()
                .recently_without(machine, "/another/root", ".txt", later),
            "another root is not covered"
        );

        // After the minute the machine is asked again, because someone may
        // have written an lsp.json or installed a server since.
        let much_later = now + NO_SERVER_TTL + Duration::from_secs(1);
        assert!(plan_with(&shell, &target, &notes, false, &allow, &cache, much_later).is_none());
        assert_eq!(shell.runs.get(), 2);
    }

    #[test]
    fn the_negative_cache_is_bounded() {
        let mut cache = NoServerCache::default();
        let now = Instant::now();
        for index in 0..(NO_SERVER_CAPACITY + 40) {
            cache.remember("m", &format!("/root/{index}"), ".txt", now);
        }
        assert_eq!(cache.entries.len(), NO_SERVER_CAPACITY);
        assert!(!cache.recently_without("m", "/root/0", ".txt", now), "the oldest went first");
        assert!(cache.recently_without("m", &format!("/root/{}", NO_SERVER_CAPACITY + 39), ".txt", now));
        // Remembering twice keeps one entry.
        cache.remember("m", "/root/last", ".txt", now);
        cache.remember("m", "/root/last", ".txt", now);
        assert_eq!(
            cache.entries.iter().filter(|(_, root, _, _)| root == "/root/last").count(),
            1
        );
    }

    /// An edit has no approval card to raise: below full access a project that
    /// ships its own configuration starts nothing, whatever the classifier's
    /// cached answer said; at full access the same project's server is planned.
    #[test]
    fn an_edit_starts_a_project_configured_server_only_at_full_access() {
        let Some(fixture) = fixture() else { return };
        write_fixture_file(&fixture, "src/main.rs", b"fn main() {}\n");
        write_fixture_file(&fixture, ".korat/lsp.json", PROJECT_CONFIG.as_bytes());
        let harness = Harness::new(&fixture);
        let shell = CountingShell {
            inner: &fixture.shell,
            runs: std::cell::Cell::new(0),
        };
        let root = &fixture.posix_root;
        let canonical = format!("{root}/src/main.rs");
        let allow = || true;

        // The classifier is stubbed to say yes (a cached "no project file" from
        // before the file existed); the probe sees the file.
        let confined = harness.target(Confinement::Workspace);
        let cache = Mutex::new(NoServerCache::default());
        assert!(
            plan_with(&shell, &confined, &canonical, false, &allow, &cache, Instant::now()).is_none()
        );
        assert_eq!(shell.runs.get(), 1, "the probe is what found the project file");
        assert!(
            cache.lock().unwrap().entries.is_empty(),
            "a refusal is not an answer about the extension"
        );

        let machine = harness.target(Confinement::Machine);
        let plan = plan_with(&shell, &machine, &canonical, true, &allow, &cache, Instant::now())
            .expect("at full access the project's server is planned");
        assert_eq!(plan.config.command, "probe-ls");
        assert_eq!(plan.language_id, "rust");
        assert_eq!(plan.file, canonical);
        assert_eq!(plan.root, PathBuf::from(root));
    }

    /// The gate is asked before anything crosses the transport.
    #[test]
    fn a_refusing_gate_costs_no_round_trip() {
        let Some(fixture) = fixture() else { return };
        write_fixture_file(&fixture, "src/main.rs", b"fn main() {}\n");
        let harness = Harness::new(&fixture);
        let target = harness.target(Confinement::Workspace);
        let shell = CountingShell {
            inner: &fixture.shell,
            runs: std::cell::Cell::new(0),
        };
        let cache = Mutex::new(NoServerCache::default());
        let canonical = format!("{}/src/main.rs", fixture.posix_root);
        let deny = || false;
        assert!(plan_with(&shell, &target, &canonical, false, &deny, &cache, Instant::now()).is_none());
        assert_eq!(shell.runs.get(), 0);

        // A file with no extension cannot be claimed by anything.
        let bare = format!("{}/Makefile", fixture.posix_root);
        let allow = || true;
        assert!(plan_with(&shell, &target, &bare, false, &allow, &cache, Instant::now()).is_none());
        assert_eq!(shell.runs.get(), 0);
    }
}
