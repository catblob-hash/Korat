//! The filesystem tools on a workspace that lives on another machine.
//!
//! `ls`, `grep`, `find`, `read`, `write` and `edit` have a host leg in
//! [`crate::tool_executor`] that acts on this filesystem directly. When the
//! workspace a call names sits on a WSL distribution or an SSH machine there is
//! no such filesystem to act on, so the same six tools are expressed as bash
//! scripts and dispatched through that machine's own shell — the transport
//! [`crate::remote_directory`] already uses for the folder picker, generalized in
//! [`crate::run_environment::run_remote_script`].
//!
//! Three rules hold the leg together:
//!
//! * **The machine is the caller's decision, never the path's.** A call acts on
//!   the workspace it addressed by number; a path is resolved *inside* that
//!   workspace, so no spelling of a path can reach a machine the conversation was
//!   not granted.
//! * **Every host-supplied fragment is single-quoted.** The script is authored
//!   here and the model contributes only quoted operands; a path that could
//!   rewrite the script is refused before it is built.
//! * **The remote shell decides where a path leads, and the script checks the
//!   answer.** Confinement is tested against the canonical path — symlinks
//!   already resolved — so a link inside the root pointing out of it is refused
//!   under [`Confinement::Workspace`]. That is intended: the same rule the host
//!   leg's path guard applies.
//!
//! Records taken here are keyed by [`file_read_state::remote_key`], which folds
//! the machine's identity in: one machine's `/srv/app` is not another's, and a
//! `stat` on this host says nothing about either.

use std::path::Path;
use std::time::Duration;

use globset::Glob;

use crate::{
    cancel::CancelSignal,
    file_read_state::{self, FileReadRecord},
    image_attachments::{is_supported_image, ImageAttachmentStore, MAX_IMAGE_ATTACHMENT_BYTES},
    model::{ImageAttachment, JsonObject},
    prompt_profile::{PromptKey, PromptProfile},
    run_environment::{self, RemoteCommandOutput, ShellRunner},
    search_scope::{self, IgnoreRules},
    shell_backend::ScriptDialect,
    tool_executor::{
        apply_edit, edit_receipt, edit_replace_all, optional_string, optional_u64,
        parse_read_range, read_text, required_string, truncate_chars, unified_diff,
        check_write_gate, write_receipt_note, FileGuardContext, FileTouch, EDIT_FIND_EQUALS_REPLACE,
        FILE_MODIFIED_SINCE_READ, MAX_PATH_CHARS, MAX_TEXT_FILE, MAX_WRITE_BYTES,
    },
    workspace_set::ResolvedWorkspace,
};

#[cfg(test)] mod powershell_tests;

/// How far a call may reach on the machine.
///
/// Derived by the caller from the security classifier's `ExecutionScope`:
/// a restricted scope confines the call to the workspace root and the files
/// the conversation's instruction files import there
/// ([`RemoteWorkspace::also`]), an unrestricted one lets it name anything the
/// remote user can open.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Confinement {
    Workspace,
    Machine,
}

/// Everything a remote call needs about where it acts.
pub(crate) struct RemoteWorkspace<'a> {
    pub workspace: &'a ResolvedWorkspace,
    /// `run_environment::env_key(workspace.machine.as_ref())` — the machine's
    /// identity, which is what keeps one machine's records apart from another's.
    pub machine_key: String,
    pub confinement: Confinement,
    /// The canonical paths on the machine of the files the conversation's
    /// instruction files import there, which a call confined to the workspace
    /// may reach as well: the user named each one
    /// ([`crate::workspace_set::InstructionImports`]).
    pub also: Vec<String>,
    /// The workspace's sandbox, when it is on: every script then runs in the
    /// conversation's cell on the machine, where the sandbox confines the
    /// tool as it confines a command ([`crate::file_sandbox`]).
    pub sandbox: Option<&'a remote_agent::protocol::SandboxSpec>,
    pub profile: &'a PromptProfile,
    pub cancel: &'a CancelSignal,
}

/// What a remote `read`, `write` or `edit` hands back.
pub(crate) struct RemoteOutcome {
    pub output: String,
    pub diff: Option<String>,
    pub images: Vec<ImageAttachment>,
    /// The record the run loop commits once the result is final. Never carries
    /// an opened file: there is no local path for the renderer to open.
    pub file_touch: Option<FileTouch>,
}

/// The transport one call dispatches through.
///
/// A trait rather than a direct call so the tests can put a local Bash behind
/// the same scripts the WSL and SSH legs run.
pub(crate) trait RemoteShell {
    fn run(
        &self,
        script: &str,
        stdin: Option<&[u8]>,
        timeout: Duration,
        cancel: &CancelSignal,
    ) -> Result<RemoteCommandOutput, String>;

    /// The dialect the scripts sent through here must be written in: the
    /// machine's agent shell's.
    fn dialect(&self) -> ScriptDialect {
        ScriptDialect::Posix
    }
}

impl RemoteShell for ShellRunner {
    fn run(
        &self,
        script: &str,
        stdin: Option<&[u8]>,
        timeout: Duration,
        cancel: &CancelSignal,
    ) -> Result<RemoteCommandOutput, String> {
        run_environment::run_remote_script(self, script, stdin, timeout, cancel)
    }

    fn dialect(&self) -> ScriptDialect {
        self.script_dialect()
    }
}

/// The shell a call's scripts run in: the machine's own, or the
/// conversation's cell there when the workspace is sandboxed. It never falls
/// back from the cell to the machine's own shell.
enum Transport<'a> {
    Machine(&'a ShellRunner),
    Cell(&'a ShellRunner, &'a remote_agent::protocol::SandboxSpec),
}

impl<'a> Transport<'a> {
    fn of(target: &'a RemoteWorkspace<'_>) -> Self {
        match target.sandbox {
            Some(sandbox) => Self::Cell(&target.workspace.runner, sandbox),
            None => Self::Machine(&target.workspace.runner),
        }
    }
}

impl RemoteShell for Transport<'_> {
    fn run(
        &self,
        script: &str,
        stdin: Option<&[u8]>,
        timeout: Duration,
        cancel: &CancelSignal,
    ) -> Result<RemoteCommandOutput, String> {
        match self {
            Self::Machine(runner) => runner.run(script, stdin, timeout, cancel),
            Self::Cell(runner, sandbox) => {
                let shell = runner
                    .agent_shell()
                    .ok_or("This machine's filesystem is not reached through a remote shell")?;
                crate::remote_link::run_script_in_sandbox(
                    runner,
                    sandbox,
                    shell.script_argv(script),
                    stdin,
                    timeout,
                    cancel,
                )
            }
        }
    }

    fn dialect(&self) -> ScriptDialect {
        match self {
            Self::Machine(runner) | Self::Cell(runner, _) => runner.script_dialect(),
        }
    }
}

/// The PowerShell form of a workspace's scripts, when its machine's agent
/// shell is PowerShell ([`crate::remote_powershell`]); `None` for the POSIX
/// scripts every other agent shell reads. The root is checked the way the
/// POSIX quoting checks it.
fn powershell<'a>(
    target: &'a RemoteWorkspace<'_>,
) -> Result<Option<crate::remote_powershell::Target<'a>>, String> {
    if target.workspace.runner.script_dialect() != ScriptDialect::PowerShell {
        return Ok(None);
    }
    check_operand(&target.workspace.root, "workspace root")?;
    Ok(Some(crate::remote_powershell::Target {
        root: &target.workspace.root,
        confine: target.confinement == Confinement::Workspace,
        also: &target.also,
    }))
}

/// A search may walk a whole checkout over a link that is not fast; a file round
/// trip moves one file and should not wait nearly as long for it.
const SEARCH_TIMEOUT: Duration = Duration::from_secs(120);
const FILE_TIMEOUT: Duration = Duration::from_secs(60);

/// Exit codes the scripts reserve for conditions the host has wording for.
/// Everything else is reported with the machine's own stderr.
const EXIT_ROOT_MISSING: i32 = 64;
const EXIT_OUTSIDE: i32 = 65;
const EXIT_NOT_FOUND: i32 = 66;
pub(crate) const EXIT_WRONG_KIND: i32 = 67;
pub(crate) const EXIT_TOO_LARGE: i32 = 68;
const EXIT_CHANGED: i32 = 69;
/// `grep`'s own "bad pattern" code, passed through so the host can quote the
/// remote grep's complaint rather than invent one.
const EXIT_BAD_PATTERN: i32 = 2;

/// Lines of a remote `find` listing the host will pull over for `find`'s own
/// matching. Past it the listing is cut and the result says so: a silently
/// shortened listing reads as "no such file".
const MAX_SCANNED_ENTRIES: usize = search_scope::FIND_SCAN_LIMIT;

// ---------------------------------------------------------------------------
// Public entry points
// ---------------------------------------------------------------------------

pub(crate) fn run_ls(target: &RemoteWorkspace<'_>, input: &JsonObject) -> Result<String, String> {
    ls_with(&Transport::of(target), target, input)
}

pub(crate) fn run_grep(target: &RemoteWorkspace<'_>, input: &JsonObject) -> Result<String, String> {
    grep_with(&Transport::of(target), target, input)
}

pub(crate) fn run_find(target: &RemoteWorkspace<'_>, input: &JsonObject) -> Result<String, String> {
    find_with(&Transport::of(target), target, input)
}

pub(crate) fn run_read(
    target: &RemoteWorkspace<'_>,
    input: &JsonObject,
    attachment_store: Option<&ImageAttachmentStore>,
    file_guard: Option<FileGuardContext<'_>>,
) -> Result<RemoteOutcome, String> {
    read_with(
        &Transport::of(target),
        target,
        input,
        attachment_store,
        file_guard,
    )
}

pub(crate) fn run_write(
    target: &RemoteWorkspace<'_>,
    input: &JsonObject,
    file_guard: Option<FileGuardContext<'_>>,
) -> Result<RemoteOutcome, String> {
    write_with(&Transport::of(target), target, input, file_guard)
}

/// The largest file [`fetch`] brings over: what one script may answer
/// (`remote_link`'s `SCRIPT_OUTPUT_LIMIT`), with room for its header.
pub(crate) const MAX_FETCH_BYTES: usize = 40 << 20;

/// The bytes of a file there, whatever it holds.
pub(crate) fn fetch(target: &RemoteWorkspace<'_>, path: &str) -> Result<Vec<u8>, String> {
    fetch_with(&Transport::of(target), target, path)
}

/// Puts `bytes` into `folder` there (made when it is not there yet) as
/// `<n>.<extension>`, `n` one past the highest number in it, never over another
/// file; answers the path it got.
pub(crate) fn place(
    target: &RemoteWorkspace<'_>,
    folder: &str,
    extension: &str,
    bytes: &[u8],
) -> Result<String, String> {
    place_with(&Transport::of(target), target, folder, extension, bytes)
}

pub(crate) fn run_edit(
    target: &RemoteWorkspace<'_>,
    input: &JsonObject,
    file_guard: Option<FileGuardContext<'_>>,
) -> Result<RemoteOutcome, String> {
    edit_with(&Transport::of(target), target, input, file_guard)
}

pub(crate) fn check_repository_write(
    target: &RemoteWorkspace<'_>,
    input: &JsonObject,
) -> Result<(), String> {
    check_repository_write_with(&Transport::of(target), target, input)
}

// ---------------------------------------------------------------------------
// Script construction
// ---------------------------------------------------------------------------

/// Whether the script has to find the target already there.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum TargetMode {
    /// The target must exist; a missing one is exit 66.
    Existing,
    /// The target need not exist yet — the nearest existing ancestor is
    /// canonicalized and the remainder re-appended, so confinement is still
    /// decided on a path with every symlink resolved.
    ForWrite,
}

/// Resolution of the requested path against the workspace root.
///
/// `~` is expanded by the script rather than the shell so the operand can stay
/// fully single-quoted: a tilde inside quotes expands to nothing, and a tilde
/// outside them would let the rest of the path out of its quotes.
const RESOLVE_TARGET: &str = r#"case "$REQ" in
"~") T="$HOME" ;;
"~/"*) T="$HOME/${REQ#"~/"}" ;;
/*) T="$REQ" ;;
*) T="$ROOT/$REQ" ;;
esac
"#;

/// Canonicalization and `stat`, in whichever spelling the remote has.
///
/// `realpath -m` is the one tool that answers for a path whose last components
/// do not exist yet; without it the walk-up fallback resolves the deepest
/// existing ancestor and re-appends the rest, which resolves every symlink that
/// could exist and therefore every symlink confinement has to see.
pub(crate) const SHELL_HELPERS: &str = r#"canon_walk() {
_rest=
_cur=$1
while [ ! -d "$_cur" ]; do
_b=$(basename -- "$_cur")
_p=$(dirname -- "$_cur")
if [ "$_p" = "$_cur" ]; then break; fi
if [ -z "$_rest" ]; then _rest=$_b; else _rest=$_b/$_rest; fi
_cur=$_p
done
_base=$(cd -- "$_cur" 2>/dev/null && pwd -P) || return 1
if [ -z "$_rest" ]; then printf '%s\n' "$_base"; return 0; fi
case "$_base" in
*/) printf '%s%s\n' "$_base" "$_rest" ;;
*) printf '%s/%s\n' "$_base" "$_rest" ;;
esac
}
if realpath -m -- / >/dev/null 2>&1; then
canon() { realpath -m -- "$1"; }
elif realpath -- / >/dev/null 2>&1; then
canon() { if [ -e "$1" ]; then realpath -- "$1"; else canon_walk "$1"; fi; }
elif readlink -m -- / >/dev/null 2>&1; then
canon() { readlink -m -- "$1"; }
elif readlink -f -- / >/dev/null 2>&1; then
canon() { if [ -e "$1" ]; then readlink -f -- "$1"; else canon_walk "$1"; fi; }
else
canon() { canon_walk "$1"; }
fi
mtime() { stat -c %Y -- "$1" 2>/dev/null || stat -f %m -- "$1" 2>/dev/null || echo 0; }
fsize() { stat -c %s -- "$1" 2>/dev/null || stat -f %z -- "$1" 2>/dev/null || wc -c < "$1"; }
digits() { case "$1" in ''|*[!0-9]*) printf '0\n' ;; *) printf '%s\n' "$1" ;; esac; }
"#;

/// The confinement test, on the canonical path so a symlink cannot smuggle a
/// target past it: the root, what is under it, and each of `also` exactly.
fn confine_to_root(also: &[String]) -> Result<String, String> {
    let mut test = String::from("case \"$C\" in\n\"$ROOT\") ;;\n\"$ROOT\"/*) ;;\n");
    for path in also {
        test.push_str(&quote_operand(path, "imported file")?);
        test.push_str(") ;;\n");
    }
    test.push_str("*) printf '%s\\n' \"$C\" >&2; exit 65 ;;\nesac\n");
    Ok(test)
}

/// Marks directories with a trailing slash while keeping one traversal order.
///
/// A symlink to a directory is deliberately not marked and not descended into,
/// which is what the host leg's `WalkDir` with `follow_links(false)` reports.
///
/// One entry per line, which a file name containing a newline would split into
/// two. Accepted, as it is in the folder picker: the split names are shown and
/// nothing downstream trusts them except as a path to name back, where they
/// simply do not resolve.
const MARK_ENTRIES: &str = r#"-exec sh -c 'for p do if [ -d "$p" ] && [ ! -L "$p" ]; then printf "%s/\n" "$p"; else printf "%s\n" "$p"; fi; done' sh {} +"#;

/// The prologue every script shares: enter the root, resolve and canonicalize
/// the requested path, test confinement, then announce both.
///
/// Output line 1 is the canonical root and line 2 the canonical target. The
/// payload follows, and may be arbitrary bytes, so the host splits the header on
/// `\n` as bytes rather than reading the whole answer as text.
pub(crate) fn prologue(
    target: &RemoteWorkspace<'_>,
    path: &str,
    mode: TargetMode,
) -> Result<String, String> {
    let mut script = String::with_capacity(2048);
    script.push_str("set -f\n");
    script.push_str(&format!(
        "cd -- {} || exit {EXIT_ROOT_MISSING}\n",
        quote_root(&target.workspace.root)?
    ));
    script.push_str("ROOT=$(pwd -P)\n");
    script.push_str(&format!("REQ={}\n", quote_operand(path, "path")?));
    script.push_str(RESOLVE_TARGET);
    script.push_str(SHELL_HELPERS);
    if mode == TargetMode::Existing {
        script.push_str(&format!("[ -e \"$T\" ] || exit {EXIT_NOT_FOUND}\n"));
    }
    script.push_str(&format!("C=$(canon \"$T\") || exit {EXIT_NOT_FOUND}\n"));
    script.push_str(&format!("[ -n \"$C\" ] || exit {EXIT_NOT_FOUND}\n"));
    if target.confinement == Confinement::Workspace {
        script.push_str(&confine_to_root(&target.also)?);
    }
    script.push_str("printf '%s\\n' \"$ROOT\"\nprintf '%s\\n' \"$C\"\n");
    Ok(script)
}

/// POSIX single-quoting for the workspace root, with a bare `~` prefix left
/// outside the quotes because a remote root is recorded the way the user picked
/// it and may be spelled that way.
fn quote_root(root: &str) -> Result<String, String> {
    check_operand(root, "workspace root")?;
    Ok(run_environment::quote_remote_path(root.trim()))
}

/// POSIX single-quoting for a model-supplied operand. The quoting is what makes
/// the fragment inert; the checks keep out the two things quoting cannot hold —
/// an empty operand and control characters, which include the NUL that no argv
/// can carry.
fn quote_operand(text: &str, label: &str) -> Result<String, String> {
    check_operand(text, label)?;
    Ok(run_environment::sh_single_quote(text))
}

fn check_operand(text: &str, label: &str) -> Result<(), String> {
    if text.trim().is_empty() {
        return Err(format!("Parameter {label} cannot be empty"));
    }
    if text.chars().count() > MAX_PATH_CHARS {
        return Err(format!(
            "Parameter {label} exceeds the {MAX_PATH_CHARS}-character limit"
        ));
    }
    if text.chars().any(char::is_control) {
        return Err(format!("Parameter {label} cannot contain control characters"));
    }
    Ok(())
}

/// A search operand is not a path: a regular expression may hold almost
/// anything, so only the characters that cannot survive the trip are refused.
fn quote_search_operand(text: &str, label: &str) -> Result<String, String> {
    if text.contains('\u{0}') {
        return Err(format!("Parameter {label} cannot contain NUL"));
    }
    Ok(run_environment::sh_single_quote(text))
}

// ---------------------------------------------------------------------------
// Result parsing
// ---------------------------------------------------------------------------

/// What the header of every answer carries.
pub(crate) struct Header {
    pub root: String,
    pub canonical: String,
}

/// Splits `count` `\n`-terminated lines off the front of a raw answer.
///
/// Byte-wise on purpose: a `read` payload follows the header and is whatever the
/// file holds.
pub(crate) fn take_lines(bytes: &[u8], count: usize) -> Result<(Vec<String>, &[u8]), String> {
    let mut lines = Vec::with_capacity(count);
    let mut rest = bytes;
    for _ in 0..count {
        let Some(end) = rest.iter().position(|byte| *byte == b'\n') else {
            return Err("The remote machine returned an incomplete result".into());
        };
        lines.push(String::from_utf8_lossy(&rest[..end]).into_owned());
        rest = &rest[end + 1..];
    }
    Ok((lines, rest))
}

pub(crate) fn take_header(bytes: &[u8]) -> Result<(Header, &[u8]), String> {
    let (lines, rest) = take_lines(bytes, 2)?;
    let mut lines = lines.into_iter();
    let root = lines.next().unwrap_or_default();
    let canonical = lines.next().unwrap_or_default();
    if root.is_empty() || canonical.is_empty() {
        return Err("The remote machine did not report where it acted".into());
    }
    Ok((Header { root, canonical }, rest))
}

/// A remote path as the model should see it: relative to the workspace root, or
/// absolute when it lies outside — an imported file, or anything an unconfined
/// call reaches.
fn display_relative(root: &str, path: &str) -> String {
    if path == root {
        return ".".to_owned();
    }
    let prefix = if root.ends_with('/') {
        root.to_owned()
    } else {
        format!("{root}/")
    };
    path.strip_prefix(&prefix)
        .map(str::to_owned)
        .unwrap_or_else(|| path.to_owned())
}

fn base_name(path: &str) -> &str {
    path.rsplit('/')
        .find(|segment| !segment.is_empty())
        .unwrap_or("file")
}

// ---------------------------------------------------------------------------
// Exit-code mapping
// ---------------------------------------------------------------------------

/// The tool-specific half of the exit-code table: the two conditions whose
/// wording depends on what the call was trying to do.
pub(crate) struct ExitWording<'a> {
    path: &'a str,
    wrong_kind: String,
    too_large: String,
    /// Whether `grep`'s own exit 2 should read as a bad pattern.
    grep: bool,
}

impl<'a> ExitWording<'a> {
    pub(crate) fn new(path: &'a str) -> Self {
        Self {
            path,
            wrong_kind: format!("{path} is not of the expected kind"),
            too_large: format!(
                "Text file exceeds the {} MiB limit",
                MAX_TEXT_FILE / 1024 / 1024
            ),
            grep: false,
        }
    }

    pub(crate) fn wrong_kind(mut self, message: String) -> Self {
        self.wrong_kind = message;
        self
    }

    pub(crate) fn too_large(mut self, message: String) -> Self {
        self.too_large = message;
        self
    }

    fn grep(mut self) -> Self {
        self.grep = true;
        self
    }
}

pub(crate) fn machine_name(target: &RemoteWorkspace<'_>) -> String {
    if target.workspace.machine_label.trim().is_empty() {
        "the remote machine".to_owned()
    } else {
        target.workspace.machine_label.clone()
    }
}

/// Turns a non-zero exit into the sentence the model reads.
fn exit_message(
    target: &RemoteWorkspace<'_>,
    wording: &ExitWording<'_>,
    output: &RemoteCommandOutput,
) -> String {
    let detail = output.stderr.trim();
    match output.status {
        Some(EXIT_ROOT_MISSING) => {
            let root = &target.workspace.root;
            let base = format!(
                "Workspace {} on {} could not be entered: {root}",
                target.workspace.index,
                machine_name(target)
            );
            if detail.is_empty() {
                base
            } else {
                format!("{base} ({detail})")
            }
        }
        Some(EXIT_OUTSIDE) => {
            let resolved = if detail.is_empty() {
                String::new()
            } else {
                format!(" (it resolves to {detail})")
            };
            format!(
                "{} is outside workspace {} on {}{resolved}. Only a call with full access may name a path outside the workspace.",
                wording.path,
                target.workspace.index,
                machine_name(target)
            )
        }
        // The sandbox hides what it keeps unreadable rather than refuse it:
        // Seatbelt denies even its metadata, bubblewrap mounts over it.
        Some(EXIT_NOT_FOUND) if target.sandbox.is_some() => format!(
            "No such file or directory: {} (workspace {} is sandboxed: if it exists, its sandbox keeps it unreadable)",
            wording.path, target.workspace.index
        ),
        Some(EXIT_NOT_FOUND) => format!("No such file or directory: {}", wording.path),
        Some(EXIT_WRONG_KIND) => wording.wrong_kind.clone(),
        Some(EXIT_TOO_LARGE) => wording.too_large.clone(),
        Some(EXIT_CHANGED) => FILE_MODIFIED_SINCE_READ.to_owned(),
        Some(EXIT_BAD_PATTERN) if wording.grep => {
            format!("Invalid regular expression: {detail}")
        }
        status if crate::run_environment::answered_by_non_posix_shell(status, detail) => {
            // The machine's login shell is cmd.exe or PowerShell, so the POSIX
            // line never ran; its own "not recognized" names neither, and in a
            // console code page this host cannot read it says nothing at all.
            let said = crate::run_environment::legible_remote_reply(detail)
                .map(|reply| format!(" The machine said: {reply}"))
                .unwrap_or_default();
            format!(
                "The SSH login shell on {} is not a POSIX shell (the reply came from cmd.exe or PowerShell), so nothing can run in workspace {} until that machine's sshd DefaultShell points at a bash. Tell the user; this is a machine setting, not something a tool call can fix.{said}",
                machine_name(target),
                target.workspace.index
            )
        }
        status => {
            let said = if detail.is_empty() {
                format!("The remote command failed (exit code {status:?})")
            } else {
                detail.to_owned()
            };
            // A refusal of the machine's sandbox reads as an ordinary
            // permission error; say whose it may be.
            if target.sandbox.is_some() {
                format!(
                    "{said} (workspace {} is sandboxed: its tools cannot read credentials, or write outside the directories its sandbox lets them write or anything there that runs outside the sandbox)",
                    target.workspace.index
                )
            } else {
                said
            }
        }
    }
}

/// Runs one script and insists on a clean exit.
pub(crate) fn run_script(
    shell: &dyn RemoteShell,
    target: &RemoteWorkspace<'_>,
    script: &str,
    stdin: Option<&[u8]>,
    timeout: Duration,
    wording: &ExitWording<'_>,
) -> Result<RemoteCommandOutput, String> {
    let output = shell.run(script, stdin, timeout, target.cancel)?;
    if output.status == Some(0) {
        return Ok(output);
    }
    Err(exit_message(target, wording, &output))
}

// ---------------------------------------------------------------------------
// ls
// ---------------------------------------------------------------------------

fn ls_script(target: &RemoteWorkspace<'_>, path: &str, depth: u64) -> Result<String, String> {
    if let Some(ps) = powershell(target)? {
        check_operand(path, "path")?;
        return Ok(crate::remote_powershell::listing(
            &ps,
            path,
            depth + 1,
            search_scope::LS_REMOTE_LINES,
        ));
    }
    let mut script = prologue(target, path, TargetMode::Existing)?;
    script.push_str(&format!("[ -d \"$C\" ] || exit {EXIT_WRONG_KIND}\n"));
    script.push_str(IGNORE_PROBE);
    script.push_str(IGNORE_SECTION);
    script.push_str(&collapse_condition(true));
    // Sorted by depth before the cut, so what the line cap drops is the
    // deepest level reached — the host leg's breadth-first order.
    script.push_str(&format!(
        "{{ find \"$C\" -mindepth 1 -maxdepth {} \\( \\( \"$@\" \\) -prune {MARK_ENTRIES} \\) -o {MARK_ENTRIES} ; }} 2>/dev/null | {BY_DEPTH} | head -n {}\n",
        depth + 1,
        search_scope::LS_REMOTE_LINES
    ));
    Ok(script)
}

fn ls_with(
    shell: &dyn RemoteShell,
    target: &RemoteWorkspace<'_>,
    input: &JsonObject,
) -> Result<String, String> {
    let path = optional_string(input, "path", ".", MAX_PATH_CHARS, false)?;
    // Deeper than the deepest listing there is reads as asking for that one.
    let depth = optional_u64(input, "depth", 1)?.min(8);
    let wording = ExitWording::new(&path)
        .wrong_kind(format!("ls target is not a directory: {path}"));
    let output = run_script(
        shell,
        target,
        &ls_script(target, &path, depth)?,
        None,
        SEARCH_TIMEOUT,
        &wording,
    )?;
    let (header, rest) = take_header(&output.stdout)?;
    let (rules, rest) = search_scope::take_remote_rules(rest)?;
    let payload = String::from_utf8_lossy(rest);
    // The listing is a pipeline whose exit status is `head`'s, so a stage
    // that died upstream leaves nothing and still exits 0. An empty listing
    // the machine said something about is that, not an empty directory.
    let said = output.stderr.trim();
    if payload.lines().all(str::is_empty) && !said.is_empty() {
        return Err(format!(
            "The listing of {path} came back empty, and the remote machine said: {said}"
        ));
    }
    Ok(render_listing(target.profile, &header, &rules, &payload))
}

/// Shared rendering for `ls`: the remote's entries in breadth-first order,
/// through the same budget and marks as the host leg.
fn render_listing(
    profile: &PromptProfile,
    header: &Header,
    rules: &IgnoreRules,
    payload: &str,
) -> String {
    let mut lines = payload
        .lines()
        .filter(|line| !line.is_empty())
        .map(|line| {
            let is_dir = line.ends_with('/');
            let absolute = line.trim_end_matches('/');
            let relative = search_scope::relative_below(&header.canonical, absolute);
            let level = relative.split('/').count();
            (level, absolute.to_owned(), relative, is_dir)
        })
        .collect::<Vec<_>>();
    // The machine sorted by depth already; within a level, name order is the
    // host leg's.
    lines.sort_by(|left, right| (left.0, &left.1).cmp(&(right.0, &right.1)));
    let source_cut = lines.len() >= search_scope::LS_REMOTE_LINES;
    let last_level = lines.last().map_or(0, |line| line.0);
    let mut listing = search_scope::Listing::new();
    let mut complete = true;
    for (level, absolute, relative, is_dir) in lines {
        let collapsed = is_dir && rules.collapses(&relative);
        let display = display_relative(&header.root, &absolute);
        if !listing.push(level, &display, is_dir, collapsed, profile) {
            complete = false;
            break;
        }
    }
    if complete && source_cut {
        listing.cut_by_source(last_level);
    }
    listing.render(profile)
}

/// Decides, in the script, what Git says about the target: `IGN` becomes
/// `git` (inside a work tree, not ignored), `root` (itself ignored, so
/// nothing below it is hidden) or `names` (no Git answer). The variables
/// that would point Git at some other repository are cleared first.
///
/// The subshell's own exit 3 — the target could not be entered — must not
/// read as Git's 1.
const IGNORE_PROBE: &str = r#"unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE GIT_COMMON_DIR GIT_OBJECT_DIRECTORY GIT_ALTERNATE_OBJECT_DIRECTORIES GIT_NAMESPACE GIT_CEILING_DIRECTORIES GIT_CONFIG GIT_CONFIG_PARAMETERS GIT_CONFIG_COUNT 2>/dev/null
IGN=names
if [ -d "$C" ] && command -v git >/dev/null 2>&1; then
( cd -- "$C" 2>/dev/null || exit 3; GIT_OPTIONAL_LOCKS=0 exec git -c core.fsmonitor=false check-ignore -q . ) >/dev/null 2>&1
case $? in 0) IGN=root ;; 1) IGN=git ;; esac
fi
"#;

/// The ignore section of an `ls` or `find` answer
/// ([`search_scope::take_remote_rules`]): the mode, then — under Git — what
/// `git ls-files` lists as ignored below the target, then an empty line.
/// `IGNORED` stays set for [`collapse_condition`].
const IGNORE_SECTION: &str = r#"IGNORED=
if [ "$IGN" = git ]; then
IGNORED=$(cd -- "$C" && GIT_OPTIONAL_LOCKS=0 git -c core.fsmonitor=false -c core.quotepath=false ls-files --others --ignored --exclude-standard --directory -- . 2>/dev/null) || { IGN=names; IGNORED=; }
fi
printf '%s\n' "$IGN"
if [ -n "$IGNORED" ]; then printf '%s\n' "$IGNORED"; fi
printf '\n'
"#;

/// Sorts `find` output by depth, deepest last. The count of `/` stands in
/// for the depth: every line starts with the same target.
const BY_DEPTH: &str = r#"awk '{ n = gsub(/\//, "/"); if (substr($0, length($0), 1) == "/") n--; print n "\t" $0 }' | sort -n -k1,1 | cut -f2-"#;

/// Sets the positional parameters to a `find` condition that is true for
/// what the walk must not enter: version-control metadata always; with
/// `ignored`, also the dependency directories when there is no Git answer,
/// and the directories Git listed in `IGNORED` when there is. The Git
/// entries become `-path` patterns, so their glob characters are escaped; a
/// name Git had to quote (a control character in it) is left to the host.
fn collapse_condition(ignored: bool) -> String {
    let mut condition = String::from("set --");
    for (index, name) in search_scope::VCS_DIRECTORIES.iter().enumerate() {
        if index > 0 {
            condition.push_str(" -o");
        }
        condition.push_str(&format!(" -name {name}"));
    }
    condition.push('\n');
    if !ignored {
        return condition;
    }
    condition.push_str("if [ \"$IGN\" = names ]; then set -- \"$@\"");
    for name in search_scope::DEPENDENCY_DIRECTORIES {
        condition.push_str(&format!(" -o -name {name}"));
    }
    condition.push_str("; fi\n");
    condition.push_str(
        r#"if [ -n "$IGNORED" ]; then
CE=$(printf '%s\n' "${C%/}" | sed 's/[][*?\\]/\\&/g')
PRUNED=$(printf '%s\n' "$IGNORED" | sed -n '/^"/d; s|/$||p' | sed 's/[][*?\\]/\\&/g')
while IFS= read -r E; do
if [ -n "$E" ]; then set -- "$@" -o -path "$CE/$E"; fi
done <<KORAT_PRUNED
$PRUNED
KORAT_PRUNED
fi
"#,
    );
    condition
}

// ---------------------------------------------------------------------------
// grep
// ---------------------------------------------------------------------------

/// How many times [`grep_with`] asks the machine again, each time for eight
/// times the lines, when the remote engine's over-approximations crowd the
/// page out of its cap.
const GREP_ATTEMPTS: usize = 3;

/// Lines of answer a `files_with_matches` or `count` search accepts from the
/// machine. Those modes need every file, not the first page of matches, so
/// there is no page to size the cap by; a search that fills this says so.
const GREP_BULK_LINES: usize = 200_000;

/// Succeeds only where `grep -P` works on bytes with lookarounds and
/// subroutines, everything the PCRE rendering uses (`remote_regex`): GNU grep
/// under the C locale. A grep without `-P`, or one whose PCRE refuses any of
/// it, falls to the ERE rendering.
const PCRE_PROBE: &str = r"printf 'a\303\251b\n' | grep -qP '^(?<![^\n])a\xc3(?1)(?<=\xa9)b(?![^\n])(?(DEFINE)(\xa9))' 2>/dev/null";

/// Succeeds where `grep` can put a NUL after a file name (`--null`, GNU and
/// BSD alike). The `path\0line:text` it makes is the one spelling of a match
/// and of a context line that a file name cannot confuse: `path:12:text` and
/// `path-12-text` read the same as a file called `a:12:b`. BusyBox has no
/// `--null`; there context lines are not asked for at all.
const NULL_PROBE: &str = "printf 'x\\n' | grep --null -n -H -e x >/dev/null 2>&1";

/// Succeeds where `sort` reads NUL-terminated names and orders them field by
/// field on `/` — GNU, BSD and macOS alike — which puts `a/y` before `a.z`, as
/// a walk that sorts each directory's names does. A plain byte order puts
/// `a.z` first.
const SORT_PROBE: &str = "[ \"$(printf 'b/x\\000a.z\\000a/y\\000' | sort -z -t / -k 1,1 -k 2,2 2>/dev/null | tr '\\000' ' ')\" = 'a/y a.z b/x ' ]";

/// How many `/`-separated fields of a path the remote walk is sorted on, the
/// searched directory's own among them. Paths that agree on all of them fall
/// back to a byte order, which differs from the host's walk only where a name
/// that deep sorts below `/`.
const WALK_SORT_FIELDS: usize = 64;

/// What a remote `grep` is asked to send back. The mode of the call picks it,
/// and so does how faithfully the machine's engine can say the pattern: an
/// engine that may match more than the pattern does can only be checked line
/// by line, on the host.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GrepShape {
    /// Matching lines as `path\0line:text`, context lines as `path\0line-text`
    /// (or `path:line:text` where the machine's grep has no `--null`, and no
    /// context).
    Lines { before: usize, after: usize },
    /// `modified path` for each file with a match: the answer of an exact
    /// pattern in `files_with_matches` mode, in one trip.
    Files,
    /// `path:count` for each file with a match: the answer of an exact
    /// pattern in `count` mode.
    Counts,
}

/// One call's remote search: what to send back, and how much of it.
pub(crate) struct GrepRequest<'a> {
    pub shape: GrepShape,
    /// Lines of answer the machine may send.
    pub cap: usize,
    /// Wildcards that accept every file the call's glob does (and possibly
    /// more), for the machine to skip files by before reading them.
    pub wildcards: Option<&'a [String]>,
}

/// A wildcard as a `case` pattern: `*` and `?` stay wild and every other
/// character is taken for itself.
fn case_pattern(wildcard: &str) -> String {
    let mut text = String::with_capacity(wildcard.len() * 2);
    for character in wildcard.chars() {
        if character.is_ascii_alphanumeric() || matches!(character, '*' | '?' | '.' | '_' | '-' | '/')
            || !character.is_ascii()
        {
            text.push(character);
        } else {
            text.push('\\');
            text.push(character);
        }
    }
    text
}

/// The loop at the head of the per-batch shell that keeps only the files the
/// wildcards accept, tried on the path below the searched directory and on
/// the file's own name, as the host reads the glob.
fn glob_filter(wildcards: &[String]) -> String {
    let patterns = wildcards
        .iter()
        .map(|wildcard| case_pattern(wildcard))
        .collect::<Vec<_>>()
        .join("|");
    format!(
        "for f; do\nshift\nrel=${{f#\"$KORAT_BASE\"/}}\nok=\ncase \"$rel\" in {patterns}) ok=1 ;; esac\nif [ -z \"$ok\" ]; then case \"${{rel##*/}}\" in {patterns}) ok=1 ;; esac; fi\nif [ -n \"$ok\" ]; then set -- \"$@\" \"$f\"; fi\ndone\n[ $# -gt 0 ] || exit 0\n"
    )
}

/// The script that runs `pattern` on the machine: its [`RemotePattern`] in the
/// dialect the machine's engine reads, never the model's pattern itself.
///
/// [`RemotePattern`]: crate::remote_regex::RemotePattern
fn grep_script(
    target: &RemoteWorkspace<'_>,
    path: &str,
    pattern: &crate::remote_regex::RemotePattern,
    request: &GrepRequest<'_>,
    ere_only: bool,
) -> Result<String, String> {
    if let Some(ps) = powershell(target)? {
        check_operand(path, "path")?;
        quote_search_operand(&pattern.dotnet, "pattern")?;
        return Ok(crate::remote_powershell::grep(&ps, path, &pattern.dotnet, request));
    }
    let pcre = quote_search_operand(&pattern.pcre, "pattern")?;
    let ere = crate::remote_regex::ere_printf_argument(&pattern.ere);
    let mut script = prologue(target, path, TargetMode::Existing)?;
    // The model writes Rust regex syntax on every machine; the host translated
    // it into PCRE for a grep that has `-P` and into POSIX ERE for one that
    // does not (macOS, BusyBox, a grep built without PCRE), each byte-oriented
    // under the C locale so neither the machine's locale nor its case folding
    // changes what matches. The translation is folded for case already, so no
    // `-i`. `-U` keeps a Windows build of GNU grep from stripping the CR the
    // rendering's end anchor allows for. The ERE travels as `printf` octal
    // escapes, since its bytes need not be text. `ere_only` is the retry for a
    // PCRE that ran out of backtracking on some line: ERE engines do not
    // backtrack.
    script.push_str("LC_ALL=C\nexport LC_ALL\n");
    let ere = format!("GP=-E; KORAT_RX=$(printf {ere})");
    if ere_only {
        script.push_str(&format!("{ere}\n"));
    } else {
        script.push_str(&format!(
            "if {PCRE_PROBE}; then GP='-P -U'; KORAT_RX={pcre}; else {ere}; fi\n"
        ));
    }
    script.push_str(&format!(
        "VERR=$(grep $GP -q -e \"$KORAT_RX\" /dev/null 2>&1)\nif [ $? -eq {EXIT_BAD_PATTERN} ]; then printf '%s\\n' \"$VERR\" >&2; exit {EXIT_BAD_PATTERN}; fi\n"
    ));
    // Whether the lines carry a NUL after the file name, said first so the
    // host reads the rest the way it was written.
    script.push_str(&format!(
        "NUL=\nFMT=plain\nif {NULL_PROBE}; then NUL=--null; FMT=null; fi\nprintf '%s\\n' \"$FMT\"\n"
    ));
    // What `grep` prints and what happens to it next, by shape. `-I` skips
    // binary files; `-n` numbers the lines; the context flags only where lines
    // can be told apart from file names (`NUL`).
    let (flags, body, filter) = match request.shape {
        GrepShape::Lines { before, after } => {
            let mut script_flags = String::from("KORAT_GF=\"$GP -I -n $NUL\"\n");
            for (name, count) in [("-B", before), ("-A", after)] {
                if count > 0 {
                    script_flags.push_str(&format!(
                        "if [ -n \"$NUL\" ]; then KORAT_GF=\"$KORAT_GF {name} {count}\"; fi\n"
                    ));
                }
            }
            (
                script_flags,
                "exec grep $KORAT_GF -e \"$KORAT_RX\" /dev/null \"$@\"\n",
                String::new(),
            )
        }
        // The modification times come from the machine's own `stat`, in
        // whichever spelling it has; the check is made once, here, because
        // GNU's `stat -f` means something else entirely.
        GrepShape::Files => (
            "KORAT_GF=\"$GP -I\"\nif stat -c %Y / >/dev/null 2>&1; then KORAT_STAT=gnu; else KORAT_STAT=bsd; fi\nexport KORAT_STAT\n"
                .to_owned(),
            "grep -l $KORAT_GF -e \"$KORAT_RX\" /dev/null \"$@\" | tr '\\n' '\\000' | xargs -0 sh -c '[ $# -gt 0 ] || exit 0; case \"$KORAT_STAT\" in gnu) exec stat -c \"%Y %n\" -- \"$@\" ;; *) exec stat -f \"%m %N\" -- \"$@\" ;; esac' sh\n",
            String::new(),
        ),
        // `grep -c` lists every file it was given, matching or not.
        GrepShape::Counts => (
            "KORAT_GF=\"$GP -I\"\n".to_owned(),
            "exec grep -c $KORAT_GF -e \"$KORAT_RX\" /dev/null \"$@\"\n",
            "| grep -v -e ':0$' ".to_owned(),
        ),
    };
    script.push_str(&flags);
    // The files Git lists reach `grep` through `xargs`, whose child shell
    // prefixes each with the target — dropping any whose directory has become
    // a link since Git indexed it, which the host leg's walk would not have
    // followed either — and lets `find` pick the regular files a host-leg
    // walk would read: no links, nothing a submodule's directory hides, and
    // no limit on size — `grep` streams a file, as the host leg does, so a
    // long command's output or a log is searched like any source file. The
    // pattern travels in the environment, never through a second round of
    // quoting.
    // `find` never sees the pattern: it starts `KORAT_GREP`, which reads it
    // from the environment. In an argument, any `{}` a pattern holds would be
    // taken for `find`'s own placeholder.
    // The bodies are single-quoted words rather than here-documents inside
    // `$(…)`: bash 3.2 (macOS's `sh`) cannot parse a `)` of a `case` pattern
    // inside one.
    script.push_str(&format!(
        "KORAT_BASE=${{C%/}}\nKORAT_CORE={}\n",
        run_environment::sh_single_quote(body)
    ));
    match request.wildcards {
        Some(wildcards) => script.push_str(&format!(
            "KORAT_GREP={}\n",
            run_environment::sh_single_quote(&format!("{}{body}", glob_filter(wildcards)))
        )),
        None => script.push_str("KORAT_GREP=$KORAT_CORE\n"),
    }
    script.push_str("export KORAT_RX KORAT_GF KORAT_CORE KORAT_GREP KORAT_BASE\n");
    script.push_str("IGNORED=\nif [ -d \"$C\" ]; then\n");
    script.push_str(IGNORE_PROBE);
    script.push_str(&collapse_condition(true));
    script.push_str(
        r#"if [ "$IGN" = git ]; then
( cd -- "$C" && GIT_OPTIONAL_LOCKS=0 git -c core.fsmonitor=false -c core.quotepath=false ls-files --cached --others --exclude-standard -- . 2>/dev/null ) | sed '/^"/d' | uniq | tr '\n' '\000' | xargs -0 sh -c 'd=${1%/}; shift; for f do shift; p=$f; ok=1; while :; do case $p in */*) p=${p%/*} ;; *) break ;; esac; if [ -L "$d/$p" ]; then ok=; break; fi; done; if [ -n "$ok" ]; then set -- "$@" "$d/$f"; fi; done; [ $# -gt 0 ] || exit 0; exec find "$@" -prune -type f -exec sh -c "$KORAT_GREP" sh {} +' sh "$C"
"#,
    );
    // Without Git the host leg walks each directory in name order, which is
    // how `content` pages its matches; a `find` walks in whatever order the
    // filesystem keeps (sorted on NTFS, not on APFS or ext4). Sorting on
    // every `/`-separated field puts the walk in the host's order — `a/x`
    // before `a.txt` — without rewriting a name. A `sort` that cannot keeps
    // the walk's own order.
    script.push_str(&format!(
        "elif {SORT_PROBE}; then\nfind \"$C\" -mindepth 1 \\( -type d \\( \"$@\" \\) -prune \\) -o -type f -print0 | sort -z -t / {} | xargs -0 sh -c \"$KORAT_GREP\" sh\n",
        (1..=WALK_SORT_FIELDS)
            .map(|field| format!("-k {field},{field}"))
            .collect::<Vec<_>>()
            .join(" ")
    ));
    script.push_str(
        r#"else
find "$C" -mindepth 1 \( -type d \( "$@" \) -prune \) -o -type f -exec sh -c "$KORAT_GREP" sh {} +
fi
else
"#,
    );
    // A file named outright is searched whatever the ignore rules say, and
    // whatever the glob says.
    script.push_str("sh -c \"$KORAT_CORE\" sh \"$C\"\n");
    script.push_str(&format!("fi {filter}| head -n {}\n", request.cap));
    Ok(script)
}

/// The script that reads the modification time of each file named on standard
/// input (NUL-separated absolute paths), `modified path` a line: the second
/// trip of a `files_with_matches` search whose lines the host had to check.
fn mtimes_script(target: &RemoteWorkspace<'_>) -> Result<String, String> {
    if powershell(target)?.is_some() {
        return Ok(crate::remote_powershell::mtimes());
    }
    Ok(String::from(
        "set -f\nLC_ALL=C\nexport LC_ALL\nif stat -c %Y / >/dev/null 2>&1; then KORAT_STAT=gnu; else KORAT_STAT=bsd; fi\nexport KORAT_STAT\nxargs -0 sh -c '[ $# -gt 0 ] || exit 0; case \"$KORAT_STAT\" in gnu) exec stat -c \"%Y %n\" -- \"$@\" ;; *) exec stat -f \"%m %N\" -- \"$@\" ;; esac' sh\n",
    ))
}

/// One line of a remote `grep` that listed lines.
#[derive(Debug, PartialEq, Eq)]
struct Record {
    /// As the machine printed it: absolute.
    path: String,
    line: u64,
    /// Whether the machine called it a match (`:`) rather than context (`-`).
    matched: bool,
    text: String,
}

/// The lines of a remote `grep` answer. `null` says they carry a NUL after the
/// file name; otherwise they are `path:line:text` and the split is at the first
/// `:<digits>:`, which a Windows drive colon or a colon in a name does not
/// fool. The group separators GNU and BSD print between groups are dropped: the
/// host knows where the groups are from the line numbers.
fn parse_records(payload: &[u8], null: bool) -> Vec<Record> {
    let mut records = Vec::new();
    for raw in payload.split(|byte| *byte == b'\n') {
        let line = String::from_utf8_lossy(raw);
        // Like `str::lines`, which the host leg reads files with: the CR of a
        // CRLF line is not part of its text.
        let line = line.strip_suffix('\r').unwrap_or(&line);
        if line.is_empty() || line == "--" {
            continue;
        }
        let parsed = if null {
            line.split_once('\0').and_then(|(path, rest)| {
                let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
                let separator = *rest.as_bytes().get(digits)?;
                (digits > 0 && matches!(separator, b':' | b'-')).then(|| {
                    (
                        path,
                        &rest[..digits],
                        separator == b':',
                        &rest[digits + 1..],
                    )
                })
            })
        } else {
            split_match(line).map(|(path, number, text)| (path, number, true, text))
        };
        if let Some((path, number, matched, text)) = parsed {
            if let Ok(line) = number.parse::<u64>() {
                records.push(Record {
                    path: path.to_owned(),
                    line,
                    matched,
                    text: text.to_owned(),
                });
            }
        }
    }
    records
}

/// One line of a remote `grep` answer split into its path, line number and
/// text, for a machine that cannot put a NUL after the name. The path is
/// whatever the machine printed — an absolute POSIX path, or a Windows one
/// with its drive colon — so the split is at the first `:<digits>:`, not at
/// the first colon.
fn split_match(line: &str) -> Option<(&str, &str, &str)> {
    let mut from = 0;
    while let Some(offset) = line[from..].find(':') {
        let colon = from + offset;
        let digits = line[colon + 1..]
            .bytes()
            .take_while(u8::is_ascii_digit)
            .count();
        if digits > 0 && line.as_bytes().get(colon + 1 + digits) == Some(&b':') {
            return Some((
                &line[..colon],
                &line[colon + 1..colon + 1 + digits],
                &line[colon + 2 + digits..],
            ));
        }
        from = colon + 1;
    }
    None
}

/// `modified path` lines to `(seconds, path)`. A path may hold spaces; the
/// number is the first word.
fn parse_modified(payload: &[u8]) -> Vec<(i64, String)> {
    String::from_utf8_lossy(payload)
        .lines()
        .filter_map(|line| {
            let (seconds, path) = line.split_once(' ')?;
            Some((seconds.trim().parse::<i64>().ok()?, path.to_owned()))
        })
        .collect()
}

/// `path:count` lines to `(path, count)`: the count is the digits after the
/// last colon, so a colon in a name is the name's own.
fn parse_counts(payload: &[u8]) -> Vec<(String, u64)> {
    String::from_utf8_lossy(payload)
        .lines()
        .filter_map(|line| {
            let (path, count) = line.rsplit_once(':')?;
            let count = count.trim().parse::<u64>().ok()?;
            (count > 0).then(|| (path.to_owned(), count))
        })
        .collect()
}

/// The matching lines of `records` that `regex` — the model's pattern, built
/// as the host leg builds it — really matches, in the order the machine
/// printed them. A line the machine called a match and the pattern does not is
/// context at most: it only costs the transfer.
fn verified<'a>(
    records: &'a [Record],
    regex: &'a regex::Regex,
) -> impl Iterator<Item = (usize, &'a Record)> + 'a {
    records
        .iter()
        .enumerate()
        .filter(move |(_, record)| record.matched && regex.is_match(&record.text))
}

/// `content` matches out of the machine's lines: the first `wanted` verified
/// matches that pass the glob, each with the context lines printed beside it.
fn content_matches(
    records: &[Record],
    query: &search_scope::GrepQuery,
    regex: &regex::Regex,
    root: &str,
    canonical: &str,
    wanted: usize,
) -> Vec<search_scope::ContentMatch> {
    let (before, after) = query.context();
    let cut = |text: &str| truncate_chars(text, search_scope::GREP_LINE_CHARS);
    let mut found = Vec::new();
    for (index, record) in verified(records, regex) {
        if !glob_allows(query, canonical, &record.path) {
            continue;
        }
        let mut above = Vec::new();
        let mut expect = record.line;
        let mut at = index;
        while above.len() < before && at > 0 {
            let previous = &records[at - 1];
            if previous.path != record.path || previous.line + 1 != expect {
                break;
            }
            above.push(cut(&previous.text));
            expect = previous.line;
            at -= 1;
        }
        above.reverse();
        let mut below = Vec::new();
        let mut expect = record.line;
        let mut at = index;
        while below.len() < after && at + 1 < records.len() {
            let next = &records[at + 1];
            if next.path != record.path || expect + 1 != next.line {
                break;
            }
            below.push(cut(&next.text));
            expect = next.line;
            at += 1;
        }
        found.push(search_scope::ContentMatch {
            path: display_relative(root, &record.path),
            line: record.line,
            text: cut(&record.text),
            before: above,
            after: below,
        });
        if found.len() >= wanted {
            break;
        }
    }
    found
}

/// Whether the call's glob lets the file at the absolute `path` through: it is
/// tried on the path below the directory searched, `canonical`, and on the name.
fn glob_allows(query: &search_scope::GrepQuery, canonical: &str, path: &str) -> bool {
    // A file named outright is searched whatever the glob says.
    query.glob.is_none()
        || path == canonical
        || query.allows(&search_scope::relative_below(canonical, path))
}

/// Whether a `content` answer has everything its page needs. A machine that
/// stopped at its cap may have cut the context of the last match short, so
/// the page is complete only when the lookahead match has its own `after`
/// lines behind it.
fn content_is_complete(
    records: &[Record],
    regex: &regex::Regex,
    wanted: usize,
    after: usize,
) -> bool {
    match verified(records, regex).nth(wanted.saturating_sub(1)) {
        None => false,
        Some((index, _)) => records.len() - index - 1 >= after,
    }
}

fn grep_with(
    shell: &dyn RemoteShell,
    target: &RemoteWorkspace<'_>,
    input: &JsonObject,
) -> Result<String, String> {
    let pattern = required_string(input, "pattern", 4096, false)?;
    let path = optional_string(input, "path", ".", MAX_PATH_CHARS, false)?;
    let query = search_scope::GrepQuery::from_input(input)?;
    // The host parses the pattern itself, exactly as its own leg does: a bad
    // one is refused in the same words, and a good one is translated for the
    // machine's engine (`remote_regex`).
    let pattern = crate::remote_regex::translate(&pattern, query.case_sensitive)
        .map_err(|error| format!("Invalid regular expression: {error}"))?;
    let wording = ExitWording::new(&path).grep();
    let (before, after) = query.context();
    // Whichever engine the machine turns out to run says the pattern exactly
    // or not (`remote_regex`). An exact pattern lets a machine answer
    // `files_with_matches` and `count` in summaries; any other makes it send
    // lines for the host to check.
    let exact = if powershell(target)?.is_some() {
        pattern.dotnet_exact
    } else {
        pattern.pcre_exact && pattern.ere_exact
    };
    let shape = match (query.mode, exact) {
        (search_scope::GrepMode::Content, _) => GrepShape::Lines { before, after },
        (search_scope::GrepMode::FilesWithMatches, true) => GrepShape::Files,
        (search_scope::GrepMode::Count, true) => GrepShape::Counts,
        // Lines to check, whatever they are for.
        (_, false) => GrepShape::Lines {
            before: 0,
            after: 0,
        },
    };
    let wildcards = query
        .glob
        .as_ref()
        .and_then(search_scope::GrepGlob::wildcard_superset);
    let wanted = query.page.wanted();
    // `content` stops at its page: a machine's engine reads a translation that
    // may match more than the pattern does, never less, so every line it
    // returns is matched again here with the pattern itself. When the extra
    // lines fill the machine's cap before the page is full, there may be real
    // matches past it: ask again with more room. An exact translation never
    // comes back short. The other modes need every file, so they take as much
    // as the machine will send.
    let mut cap = match query.mode {
        // A match is at most itself and its window, and the group may add a `--`.
        search_scope::GrepMode::Content => wanted.saturating_mul(2 + before + after),
        _ => GREP_BULK_LINES,
    };
    let mut attempt = 1;
    let mut ere_only = false;
    let (header, payload, stderr, null, returned) = loop {
        let request = GrepRequest {
            shape,
            cap,
            wildcards: wildcards.as_deref(),
        };
        let output = run_script(
            shell,
            target,
            &grep_script(target, &path, &pattern, &request, ere_only)?,
            None,
            SEARCH_TIMEOUT,
            &wording,
        )?;
        // GNU grep gives up on a file whose line exhausts PCRE's limits and
        // says so on stderr, with that file's later lines unread. The ERE
        // rendering has no such limit.
        if !ere_only && output.stderr.contains("PCRE") {
            ere_only = true;
            continue;
        }
        let (header, rest) = take_header(&output.stdout)?;
        let (format, rest) = take_lines(rest, 1)?;
        let null = format[0].trim() == "null";
        let returned = rest.split(|byte| *byte == b'\n').filter(|line| !line.is_empty()).count();
        if query.mode == search_scope::GrepMode::Content && returned >= cap && attempt < GREP_ATTEMPTS {
            let records = parse_records(rest, null);
            if !content_is_complete(&records, &pattern.regex, wanted, after) {
                cap = cap.saturating_mul(8);
                attempt += 1;
                continue;
            }
        }
        break (header, rest.to_vec(), output.stderr, null, returned);
    };

    // Whatever the remote `find`/`grep` could not open is reported the way the
    // host leg reports an unreadable entry, rather than being silently dropped.
    let mut skipped = stderr
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .map(str::to_owned)
        .collect::<Vec<_>>();
    if query.mode != search_scope::GrepMode::Content && returned >= cap {
        skipped.push(format!(
            "the machine's answer was cut at {cap} lines, so this result is incomplete; narrow the pattern or path"
        ));
    }
    let profile = target.profile;
    let root = header.root.as_str();
    let canonical = header.canonical.as_str();
    let mut rendered = match query.mode {
        search_scope::GrepMode::Content => {
            let records = parse_records(&payload, null);
            let matches = content_matches(&records, &query, &pattern.regex, root, canonical, wanted);
            query.render_content(matches, skipped, profile)
        }
        search_scope::GrepMode::FilesWithMatches => {
            let files = if shape == GrepShape::Files {
                parse_modified(&payload)
                    .into_iter()
                    .filter(|(_, path)| glob_allows(&query, canonical, path))
                    .map(|(seconds, path)| search_scope::FileHit {
                        path: display_relative(root, &path),
                        modified_ms: seconds.saturating_mul(1000),
                    })
                    .collect()
            } else {
                // Lines the host had to check; the files they come from still
                // need their times, from a second trip.
                let records = parse_records(&payload, null);
                let mut paths = Vec::<String>::new();
                for (_, record) in verified(&records, &pattern.regex) {
                    if glob_allows(&query, canonical, &record.path) && !paths.contains(&record.path)
                    {
                        paths.push(record.path.clone());
                    }
                }
                modified_times(shell, target, &header, paths)?
                    .into_iter()
                    .map(|(path, seconds)| search_scope::FileHit {
                        path: display_relative(root, &path),
                        modified_ms: seconds.saturating_mul(1000),
                    })
                    .collect()
            };
            query.render_files(files, skipped, profile)
        }
        search_scope::GrepMode::Count => {
            let counts = if shape == GrepShape::Counts {
                parse_counts(&payload)
                    .into_iter()
                    .filter(|(path, _)| glob_allows(&query, canonical, path))
                    .collect::<Vec<_>>()
            } else {
                let records = parse_records(&payload, null);
                let mut counts = Vec::<(String, u64)>::new();
                for (_, record) in verified(&records, &pattern.regex) {
                    if !glob_allows(&query, canonical, &record.path) {
                        continue;
                    }
                    match counts.last_mut() {
                        Some((path, count)) if *path == record.path => *count += 1,
                        _ => counts.push((record.path.clone(), 1)),
                    }
                }
                counts
            };
            query.render_counts(
                counts
                    .into_iter()
                    .map(|(path, count)| search_scope::CountHit {
                        path: display_relative(root, &path),
                        count,
                    })
                    .collect(),
                skipped,
                profile,
            )
        }
    };
    // A machine whose grep cannot tell a context line from a file name sent
    // matches only; say so instead of leaving the model to wonder where the
    // surrounding lines went.
    if query.mode == search_scope::GrepMode::Content && before + after > 0 && !null {
        rendered.push('\n');
        rendered.push_str(profile.text(PromptKey::ToolGrepContextUnavailable));
    }
    Ok(rendered)
}

/// When each of `paths` was last modified, in seconds, by the machine's own
/// `stat`. A file that cannot be examined any more is dated at the epoch, so
/// it sorts last rather than vanishing from the answer.
fn modified_times(
    shell: &dyn RemoteShell,
    target: &RemoteWorkspace<'_>,
    header: &Header,
    paths: Vec<String>,
) -> Result<Vec<(String, i64)>, String> {
    if paths.is_empty() {
        return Ok(Vec::new());
    }
    // Only files below the directory searched are asked about: a name the
    // machine printed with a newline in it can be read as the path of anything.
    let inside = |path: &str| {
        path == header.canonical || path.starts_with(&format!("{}/", header.canonical.trim_end_matches('/')))
    };
    let mut stdin = Vec::new();
    for path in paths.iter().filter(|path| inside(path)) {
        stdin.extend_from_slice(path.as_bytes());
        stdin.push(0);
    }
    let mut dated = std::collections::HashMap::new();
    if !stdin.is_empty() {
        let output = run_script(
            shell,
            target,
            &mtimes_script(target)?,
            Some(&stdin),
            SEARCH_TIMEOUT,
            &ExitWording::new(&header.canonical),
        )?;
        dated.extend(
            parse_modified(&output.stdout)
                .into_iter()
                .map(|(seconds, path)| (path, seconds)),
        );
    }
    Ok(paths
        .into_iter()
        .map(|path| {
            let seconds = dated.get(&path).copied().unwrap_or(0);
            (path, seconds)
        })
        .collect())
}

// ---------------------------------------------------------------------------
// find
// ---------------------------------------------------------------------------

/// Whether a glob can be handed to `find -name`, which matches one path
/// component. A query with none of these characters can only ever match a file
/// name, so the remote can pre-filter and the host still applies the real
/// matcher to what comes back.
fn name_only_query(query: &str) -> bool {
    !query.contains('/') && !query.contains("**") && !query.contains('{') && !query.contains('[')
}

fn find_script(target: &RemoteWorkspace<'_>, path: &str, query: &str) -> Result<String, String> {
    if let Some(ps) = powershell(target)? {
        check_operand(path, "path")?;
        quote_search_operand(query, "query")?;
        return Ok(crate::remote_powershell::find(
            &ps,
            path,
            name_only_query(query).then_some(query),
            MAX_SCANNED_ENTRIES + 1,
        ));
    }
    let filter = if name_only_query(query) {
        format!("-name {} ", quote_search_operand(query, "query")?)
    } else {
        String::new()
    };
    let mut script = prologue(target, path, TargetMode::Existing)?;
    // `find` hides nothing Git ignores; the section only ranks the matches.
    script.push_str(IGNORE_PROBE);
    script.push_str(IGNORE_SECTION);
    // Version-control metadata can be found by name, never walked.
    script.push_str(&collapse_condition(false));
    script.push_str(&format!(
        "{{ find \"$C\" -mindepth 1 \\( \\( \"$@\" \\) -prune {filter}{MARK_ENTRIES} \\) -o {filter}{MARK_ENTRIES} ; }} 2>/dev/null | head -n {}\n",
        MAX_SCANNED_ENTRIES + 1
    ));
    Ok(script)
}

fn find_with(
    shell: &dyn RemoteShell,
    target: &RemoteWorkspace<'_>,
    input: &JsonObject,
) -> Result<String, String> {
    let query = required_string(input, "query", 1024, false)?;
    let path = optional_string(input, "path", ".", MAX_PATH_CHARS, false)?;
    let matcher = Glob::new(&query)
        .map_err(|error| format!("Invalid glob pattern: {error}"))?
        .compile_matcher();
    let wording = ExitWording::new(&path);
    let output = run_script(
        shell,
        target,
        &find_script(target, &path, &query)?,
        None,
        SEARCH_TIMEOUT,
        &wording,
    )?;
    let (header, rest) = take_header(&output.stdout)?;
    let (rules, rest) = search_scope::take_remote_rules(rest)?;
    let payload = String::from_utf8_lossy(rest);

    let lines: Vec<&str> = payload.lines().filter(|line| !line.is_empty()).collect();
    let mut found = search_scope::FindMatches::default();
    if lines.len() > MAX_SCANNED_ENTRIES {
        found.scan_cut();
    }
    for line in lines.iter().take(MAX_SCANNED_ENTRIES) {
        let directory = line.ends_with('/');
        let absolute = line.trim_end_matches('/');
        // The host leg matches the glob against the path relative to the *find
        // target*, or against the bare file name; both are derivable from the
        // header, so the same query answers the same on either machine.
        let relative = display_relative(&header.canonical, absolute);
        let matched = matcher.is_match(Path::new(&relative))
            || matcher.is_match(Path::new(base_name(absolute)));
        if !matched {
            continue;
        }
        let mut display = display_relative(&header.root, absolute);
        if directory {
            display.push('/');
        }
        let ignored = rules.ignores(
            &search_scope::relative_below(&header.canonical, absolute),
            directory,
        );
        found.push(display, ignored);
    }
    Ok(found.render(target.profile))
}

// ---------------------------------------------------------------------------
// read
// ---------------------------------------------------------------------------

/// The part of a file too big to send whole that a remote `read` cuts out on
/// the machine, so that the cost of a read is its range and not the file.
pub(crate) struct ReadSlice {
    /// The first line wanted, and the last one the machine sends: one past the
    /// lines the host will show, so the host sees whether the file goes on.
    pub first_line: u64,
    pub last_line: u64,
    /// The most bytes of those lines the machine sends. The host asks for one
    /// more than it can use, to see that the lines were cut.
    pub max_bytes: usize,
    /// Files up to this size have their lines counted, for the note that says
    /// where the read stopped.
    pub count_limit: u64,
}

/// Bytes of a slice the host can use: the most one read returns, plus the same
/// again for the line that does not fit and tells it to stop.
const READ_SLICE_BYTES: usize = 2 * read_text::READ_MAX_BYTES;

fn read_script(
    target: &RemoteWorkspace<'_>,
    path: &str,
    slice: &ReadSlice,
) -> Result<String, String> {
    if let Some(ps) = powershell(target)? {
        check_operand(path, "path")?;
        return Ok(crate::remote_powershell::read(
            &ps,
            path,
            MAX_IMAGE_ATTACHMENT_BYTES,
            slice.count_limit,
            slice,
        ));
    }
    let mut script = prologue(target, path, TargetMode::Existing)?;
    script.push_str(&format!("[ -f \"$C\" ] || exit {EXIT_WRONG_KIND}\n"));
    script.push_str("MT=$(digits \"$(mtime \"$C\")\")\nSZ=$(digits \"$(fsize \"$C\")\")\n");
    script.push_str("printf '%s\\n' \"$MT\"\nprintf '%s\\n' \"$SZ\"\n");
    // A file up to the larger of the two caps travels whole, and the host
    // decides text from image by the first twelve bytes: an image may be bigger
    // than a text file is allowed to be.
    script.push_str(&format!(
        "if [ \"$SZ\" -le {MAX_IMAGE_ATTACHMENT_BYTES} ]; then printf 'whole\\n'; cat -- \"$C\"; exit 0; fi\n"
    ));
    // Past that, only a range of text is of any use, and it is cut out here.
    // An image this large is refused as ever; UTF-16 cannot be cut at a newline
    // byte; and a NUL near the start says what the host would have said.
    script.push_str(&format!(
        r#"HEAD=$(head -c 12 "$C" | od -An -tx1 | tr -d ' \n')
case "$HEAD" in 89504e47*|ffd8ff*|47494638*|52494646????????57454250) exit {EXIT_TOO_LARGE} ;; esac
case "$HEAD" in fffe*|feff*) printf 'utf16\n'; exit 0 ;; esac
HN=$(( $(head -c 8192 "$C" | wc -c) ))
HZ=$(( $(head -c 8192 "$C" | tr -d '\000' | wc -c) ))
if [ "$HN" -ne "$HZ" ]; then printf 'binary\n'; exit 0; fi
printf 'slice\n'
S={first}
E={last}
"#,
        first = slice.first_line,
        last = slice.last_line,
    ));
    // The line count is a pass over the file: made when the file is small
    // enough for that to be cheap, and otherwise only when the range starts
    // past the end, which is when the host has to say how many lines there are.
    script.push_str(&format!(
        r#"TOTAL=-
if [ "$SZ" -le {count} ]; then
TOTAL=$(( $(wc -l < "$C") ))
if [ -n "$(tail -c 1 "$C")" ]; then TOTAL=$((TOTAL + 1)); fi
elif [ "$(( $(sed -n "${{S}}p;${{S}}q" "$C" | head -c 1 | wc -c) ))" -eq 0 ]; then
TOTAL=$(( $(wc -l < "$C") ))
if [ -n "$(tail -c 1 "$C")" ]; then TOTAL=$((TOTAL + 1)); fi
fi
MORE=0
if [ "$TOTAL" != - ]; then
if [ "$E" -lt "$TOTAL" ]; then MORE=1; fi
elif [ "$(( $(sed -n "$((E + 1))p;$((E + 1))q" "$C" | head -c 1 | wc -c) ))" -gt 0 ]; then MORE=1; fi
printf '%s\n%s\n' "$TOTAL" "$MORE"
if [ "$TOTAL" = - ] || [ "$S" -le "$TOTAL" ]; then sed -n "${{S}},${{E}}p;${{E}}q" "$C" | head -c {bytes}; fi
exit 0
"#,
        count = slice.count_limit,
        bytes = slice.max_bytes + 1,
    ));
    Ok(script)
}

fn read_with(
    shell: &dyn RemoteShell,
    target: &RemoteWorkspace<'_>,
    input: &JsonObject,
    attachment_store: Option<&ImageAttachmentStore>,
    file_guard: Option<FileGuardContext<'_>>,
) -> Result<RemoteOutcome, String> {
    read_counting(
        shell,
        target,
        input,
        attachment_store,
        file_guard,
        read_text::COUNT_SCAN_LIMIT,
    )
}

/// [`read_with`], counting the lines of files up to `count_limit` bytes
/// (the tests lower it to reach the note for a file too big to count).
fn read_counting(
    shell: &dyn RemoteShell,
    target: &RemoteWorkspace<'_>,
    input: &JsonObject,
    attachment_store: Option<&ImageAttachmentStore>,
    file_guard: Option<FileGuardContext<'_>>,
    count_limit: u64,
) -> Result<RemoteOutcome, String> {
    let path = required_string(input, "path", MAX_PATH_CHARS, false)?;
    let (start_line, end_line) = parse_read_range(input)?;
    let wording = ExitWording::new(&path)
        .wrong_kind(format!("read target is not a file: {path}"))
        .too_large(format!(
            "File exceeds the {} MiB limit",
            MAX_IMAGE_ATTACHMENT_BYTES / 1024 / 1024
        ));
    let slice = ReadSlice {
        first_line: start_line,
        last_line: start_line.saturating_add(read_text::lines_per_read(start_line, end_line)),
        max_bytes: READ_SLICE_BYTES,
        count_limit,
    };
    let output = run_script(
        shell,
        target,
        &read_script(target, &path, &slice)?,
        None,
        FILE_TIMEOUT,
        &wording,
    )?;
    let (header, rest) = take_header(&output.stdout)?;
    let (meta, body) = take_lines(rest, 3)?;
    let modified_ms = seconds_to_ms(&meta[0]);
    let profile = target.profile;
    let touch = |record: FileReadRecord| FileTouch {
        path: file_read_state::remote_key(&target.machine_key, &header.canonical),
        read: file_guard.map(|_| record),
    };

    let text = match meta[2].trim() {
        "whole" => {
            // An image read ignores any line range, as on the host.
            if is_supported_image(body) {
                if body.len() > MAX_IMAGE_ATTACHMENT_BYTES {
                    return Err(format!(
                        "Image exceeds the {} MiB limit ({} bytes)",
                        MAX_IMAGE_ATTACHMENT_BYTES / 1024 / 1024,
                        body.len()
                    ));
                }
                let store = attachment_store.ok_or_else(|| {
                    "read requires a trusted image attachment directory to read an image"
                        .to_owned()
                })?;
                // Shrunk like any image the model sees. The transfer cap above
                // stays at the stored-image size: it bounds every file sent
                // whole, text included.
                let image = store.import_compressed(base_name(&header.canonical), body)?;
                return Ok(RemoteOutcome {
                    output: profile.render(
                        PromptKey::ToolReadImage,
                        &[
                            ("path", &display_relative(&header.root, &header.canonical)),
                            ("mime", &image.mime),
                            ("width", &image.width.to_string()),
                            ("height", &image.height.to_string()),
                            ("bytes", &image.bytes.to_string()),
                        ],
                    ),
                    diff: None,
                    images: vec![image],
                    file_touch: None,
                });
            }
            let text = read_text::read_lines(
                body,
                Some(body.len() as u64),
                &path,
                start_line,
                end_line,
                profile,
            )?;
            let record = match text.whole {
                Some(whole) if body.len() as u64 <= MAX_TEXT_FILE => {
                    FileReadRecord::full_read(modified_ms, whole)
                }
                _ => FileReadRecord::partial_read(modified_ms),
            };
            (text.output, record)
        }
        "slice" => {
            let (counts, payload) = take_lines(body, 2)?;
            let total = counts[0].trim().parse::<u64>().ok();
            let mut more_after = counts[1].trim() == "1";
            // The machine was allowed one byte more than the host can use:
            // getting it means the lines were cut where the bytes ran out.
            let payload = if payload.len() > slice.max_bytes {
                more_after = true;
                &payload[..slice.max_bytes]
            } else {
                payload
            };
            let text = read_text::read_window(
                payload,
                &path,
                start_line,
                end_line,
                read_text::Window {
                    base_line: start_line,
                    total,
                    more_after,
                },
                profile,
            )?;
            // A part of a file vouches for nothing about the rest.
            (text.output, FileReadRecord::partial_read(modified_ms))
        }
        "binary" => {
            return Err(profile.render(PromptKey::ToolReadBinary, &[("path", &path)]));
        }
        "utf16" => {
            return Err(format!(
                "{path} is UTF-16 text larger than {} MiB, which cannot be read in ranges on a remote machine. Read it with a shell command there, or convert it to UTF-8.",
                MAX_IMAGE_ATTACHMENT_BYTES / 1024 / 1024
            ));
        }
        other => {
            return Err(format!(
                "The remote machine answered a read with something unexpected: {other}"
            ));
        }
    };
    let (output, record) = text;
    Ok(RemoteOutcome {
        output,
        diff: None,
        images: Vec::new(),
        // No opened file: nothing on this host answers to a remote path, so the
        // renderer has nothing to open.
        // The touch names the file on its machine whether or not the run
        // keeps a record: nested project instructions and the language
        // servers find a remote file by it.
        file_touch: Some(touch(record)),
    })
}

// The remote clock in whole milliseconds. Seconds are all `stat` promises
/// portably, and the value is only ever compared with another reading of the
/// same clock.
fn seconds_to_ms(seconds: &str) -> i64 {
    seconds
        .trim()
        .parse::<i64>()
        .unwrap_or(0)
        .saturating_mul(1000)
}

// ---------------------------------------------------------------------------
// write and edit
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum ProbeState {
    Absent,
    File,
    Other,
}

/// What the first round trip of a write or an edit learned about the target.
struct FileProbe {
    header: Header,
    state: ProbeState,
    modified_ms: i64,
    /// Opaque to the host: the script recomputes it the same way before it
    /// writes, and a mismatch is a file that changed between the two trips.
    /// Modification time alone cannot see a change inside one second, which is
    /// why the checksum is folded in.
    fingerprint: String,
    /// The file's bytes, absent when it is not a file or is past the text cap.
    body: Option<Vec<u8>>,
}

fn probe_script(target: &RemoteWorkspace<'_>, path: &str) -> Result<String, String> {
    if let Some(ps) = powershell(target)? {
        check_operand(path, "path")?;
        return Ok(crate::remote_powershell::probe(&ps, path, MAX_TEXT_FILE));
    }
    let mut script = prologue(target, path, TargetMode::ForWrite)?;
    script.push_str(&format!(
        r#"if [ ! -e "$C" ]; then
printf 'absent\n0\nabsent\nnone\n'
elif [ -f "$C" ]; then
MT=$(digits "$(mtime "$C")")
SZ=$(digits "$(fsize "$C")")
printf 'file\n%s\n%s %s\n' "$MT" "$MT" "$(cksum < "$C")"
if [ "$SZ" -le {MAX_TEXT_FILE} ]; then printf 'text\n'; cat -- "$C"; else printf 'none\n'; fi
else
printf 'other\n0\nother\nnone\n'
fi
"#
    ));
    Ok(script)
}

/// Plan mode's question about a write target, the POSIX form of
/// `remote_powershell::repository_probe`: `repository` when Git would count
/// writing it as a change — tracked, or inside a work tree and not ignored, a
/// file that does not exist yet included — and `free` otherwise, Git missing
/// included. `check-ignore` answers 1 for exactly those paths (a tracked file
/// is never reported as ignored), so it runs from the nearest directory that
/// exists, on the rest of the path.
const REPOSITORY_PROBE: &str = r#"_cur=$(dirname -- "$C")
_rest=$(basename -- "$C")
while [ ! -d "$_cur" ]; do
_b=$(basename -- "$_cur")
_p=$(dirname -- "$_cur")
if [ "$_p" = "$_cur" ]; then printf 'free
'; exit 0; fi
_rest=$_b/$_rest
_cur=$_p
done
if cd -- "$_cur" 2>/dev/null; then
unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE GIT_COMMON_DIR GIT_OBJECT_DIRECTORY GIT_ALTERNATE_OBJECT_DIRECTORIES GIT_NAMESPACE GIT_CEILING_DIRECTORIES GIT_CONFIG GIT_CONFIG_PARAMETERS GIT_CONFIG_COUNT
GIT_OPTIONAL_LOCKS=0 git -c core.fsmonitor=false check-ignore -q -- "$_rest" >/dev/null 2>&1
if [ $? -eq 1 ]; then printf 'repository
'; exit 0; fi
fi
printf 'free
'
"#;

fn repository_script(target: &RemoteWorkspace<'_>, path: &str) -> Result<String, String> {
    if let Some(ps) = powershell(target)? {
        check_operand(path, "path")?;
        return Ok(crate::remote_powershell::repository_probe(&ps, path));
    }
    let mut script = prologue(target, path, TargetMode::ForWrite)?;
    script.push_str(REPOSITORY_PROBE);
    Ok(script)
}

/// Plan mode's check of a `write` or `edit` on that machine: refused when its
/// target is part of a Git repository's content there
/// (`plan_mode::repository_write_refusal`). One round trip, which the run loop
/// takes only in plan mode and before the call reaches an approval card
/// (`tool_executor::plan_mode_refusal`). A probe that fails refuses the call
/// with its error: the write would have run the same prologue and failed alike.
fn check_repository_write_with(
    shell: &dyn RemoteShell,
    target: &RemoteWorkspace<'_>,
    input: &JsonObject,
) -> Result<(), String> {
    let path = required_string(input, "path", MAX_PATH_CHARS, false)?;
    let output = run_script(
        shell,
        target,
        &repository_script(target, &path)?,
        None,
        FILE_TIMEOUT,
        &ExitWording::new(&path),
    )?;
    let (header, rest) = take_header(&output.stdout)?;
    let (answer, _) = take_lines(rest, 1)?;
    if answer[0] == "repository" {
        return Err(crate::plan_mode::repository_write_refusal(&header.canonical));
    }
    Ok(())
}

fn probe_file(
    shell: &dyn RemoteShell,
    target: &RemoteWorkspace<'_>,
    path: &str,
    wording: &ExitWording<'_>,
) -> Result<FileProbe, String> {
    let output = run_script(
        shell,
        target,
        &probe_script(target, path)?,
        None,
        FILE_TIMEOUT,
        wording,
    )?;
    let (header, rest) = take_header(&output.stdout)?;
    let (meta, rest) = take_lines(rest, 4)?;
    let state = match meta[0].as_str() {
        "absent" => ProbeState::Absent,
        "file" => ProbeState::File,
        _ => ProbeState::Other,
    };
    let fingerprint = meta[2].clone();
    if !fingerprint_is_sane(&fingerprint) {
        return Err("The remote machine reported an unusable file fingerprint".into());
    }
    Ok(FileProbe {
        header,
        state,
        modified_ms: seconds_to_ms(&meta[1]),
        fingerprint,
        body: (meta[3] == "text").then(|| rest.to_vec()),
    })
}

/// The fingerprint goes back into the next script as a quoted operand; it is
/// machine output, not model input, but it is checked anyway so a compromised
/// or merely unusual `cksum` cannot contribute anything but digits.
fn fingerprint_is_sane(fingerprint: &str) -> bool {
    !fingerprint.is_empty()
        && fingerprint.len() <= 128
        && fingerprint
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == ' ')
}

/// Gives the temporary file the permission bits of the file it is about to
/// replace, so that renaming it over that file does not drop them (an
/// executable script would lose its executable bit). A file that does not
/// exist yet keeps the default mode.
///
/// `stat` is spelled both ways because the flags differ: `-c %a` is GNU (and
/// BusyBox), `-f %Lp` is BSD and macOS — `chmod --reference` would be GNU only.
/// Both print the mode in octal, setuid and sticky bits included, and anything
/// else (a `stat` that knows neither spelling) leaves the default in place. The
/// `chmod` is best effort for the same reason: the content is already written,
/// and a filesystem that refuses it is better served by the default mode than
/// by a failed save.
const KEEP_MODE: &str = r#"if [ -f "$C" ]; then
M=$(stat -c %a -- "$C" 2>/dev/null || stat -f %Lp -- "$C" 2>/dev/null)
case "$M" in ''|*[!0-7]*) ;; *) chmod "$M" "$TMP" 2>/dev/null ;; esac
fi
"#;

/// The compare-and-swap write: the file must still be exactly what the probe
/// saw, or the write is refused rather than overwriting someone else's change.
fn cas_write_script(
    target: &RemoteWorkspace<'_>,
    path: &str,
    fingerprint: &str,
) -> Result<String, String> {
    if let Some(ps) = powershell(target)? {
        check_operand(path, "path")?;
        return Ok(crate::remote_powershell::cas_write(&ps, path, fingerprint));
    }
    let mut script = prologue(target, path, TargetMode::ForWrite)?;
    script.push_str(&format!("FP={}\n", run_environment::sh_single_quote(fingerprint)));
    script.push_str(&format!(
        r#"if [ "$FP" = absent ]; then
if [ -e "$C" ]; then exit {EXIT_CHANGED}; fi
else
if [ ! -f "$C" ]; then exit {EXIT_CHANGED}; fi
CUR="$(digits "$(mtime "$C")") $(cksum < "$C")"
if [ "$CUR" != "$FP" ]; then exit {EXIT_CHANGED}; fi
fi
D=$(dirname -- "$C")
mkdir -p -- "$D" || exit 70
TMP="$D/.korat-write.$$"
cat > "$TMP" || {{ rm -f -- "$TMP"; exit 70; }}
{KEEP_MODE}mv -f -- "$TMP" "$C" || {{ rm -f -- "$TMP"; exit 70; }}
printf '%s\n' "$(digits "$(mtime "$C")")"
"#
    ));
    Ok(script)
}

/// Runs the swap and returns the modification time the write left behind.
fn cas_write(
    shell: &dyn RemoteShell,
    target: &RemoteWorkspace<'_>,
    path: &str,
    fingerprint: &str,
    content: &[u8],
    wording: &ExitWording<'_>,
) -> Result<i64, String> {
    let output = run_script(
        shell,
        target,
        &cas_write_script(target, path, fingerprint)?,
        Some(content),
        FILE_TIMEOUT,
        wording,
    )?;
    let (_, rest) = take_header(&output.stdout)?;
    let (lines, _) = take_lines(rest, 1)?;
    Ok(seconds_to_ms(&lines[0]))
}

fn fetch_with(
    shell: &dyn RemoteShell,
    target: &RemoteWorkspace<'_>,
    path: &str,
) -> Result<Vec<u8>, String> {
    let script = if let Some(ps) = powershell(target)? {
        check_operand(path, "path")?;
        crate::remote_powershell::fetch(&ps, path, MAX_FETCH_BYTES)
    } else {
        let mut script = prologue(target, path, TargetMode::Existing)?;
        script.push_str(&format!(
            "[ -f \"$C\" ] || exit {EXIT_WRONG_KIND}\n[ \"$(digits \"$(fsize \"$C\")\")\" -le {MAX_FETCH_BYTES} ] || exit {EXIT_TOO_LARGE}\ncat -- \"$C\"\n"
        ));
        script
    };
    let wording = ExitWording::new(path)
        .wrong_kind(format!("{path} is not a file"))
        .too_large(format!("File exceeds the {} MiB limit", MAX_FETCH_BYTES >> 20));
    let output = run_script(shell, target, &script, None, SEARCH_TIMEOUT, &wording)?;
    take_header(&output.stdout).map(|(_, bytes)| bytes.to_vec())
}

fn place_with(
    shell: &dyn RemoteShell,
    target: &RemoteWorkspace<'_>,
    folder: &str,
    extension: &str,
    bytes: &[u8],
) -> Result<String, String> {
    if extension.is_empty() || !extension.bytes().all(|b| b.is_ascii_alphanumeric()) {
        return Err(format!("{extension:?} is not a file extension"));
    }
    let script = if let Some(ps) = powershell(target)? {
        check_operand(folder, "folder")?;
        crate::remote_powershell::place(&ps, folder, extension)
    } else {
        let mut script = prologue(target, folder, TargetMode::ForWrite)?;
        script.push_str(&format!(
            r#"mkdir -p -- "$C" || exit 70
TMP="$C/.korat-write.$$"
cat > "$TMP" || {{ rm -f -- "$TMP"; exit 70; }}
N=$(ls -1 -- "$C" | sed -n 's/^0*\([0-9][0-9]*\)\..*$/\1/p' | sort -n | tail -n 1)
N=$((${{N:-0}} + 1))
until ln -- "$TMP" "$C/$N.{extension}" 2>/dev/null; do
if [ -e "$C/$N.{extension}" ]; then N=$((N + 1)); continue; fi
mv -- "$TMP" "$C/$N.{extension}" || {{ rm -f -- "$TMP"; exit 70; }}
break
done
rm -f -- "$TMP"
printf '%s\n' "$C/$N.{extension}"
"#
        ));
        script
    };
    let wording = ExitWording::new(folder);
    // (a second a MiB more: a video over a slow link)
    let timeout = SEARCH_TIMEOUT + Duration::from_secs(bytes.len() as u64 >> 20);
    let output = run_script(shell, target, &script, Some(bytes), timeout, &wording)?;
    let (_, rest) = take_header(&output.stdout)?;
    let (mut lines, _) = take_lines(rest, 1)?;
    Ok(lines.remove(0))
}

fn write_with(
    shell: &dyn RemoteShell,
    target: &RemoteWorkspace<'_>,
    input: &JsonObject,
    file_guard: Option<FileGuardContext<'_>>,
) -> Result<RemoteOutcome, String> {
    let path = required_string(input, "path", MAX_PATH_CHARS, false)?;
    let content = required_string(input, "content", MAX_WRITE_BYTES, true)?;
    if content.len() > MAX_WRITE_BYTES {
        return Err(format!(
            "Write content exceeds the {} MiB limit",
            MAX_WRITE_BYTES / 1024 / 1024
        ));
    }
    let wording =
        ExitWording::new(&path).wrong_kind(format!("write target is not a file: {path}"));
    let probe = probe_file(shell, target, &path, &wording)?;
    if probe.state == ProbeState::Other {
        return Err(format!("write target is not a file: {path}"));
    }
    // Diff metadata is best-effort, as it is on the host leg: overwriting a
    // large or non-UTF-8 file stays valid and simply produces no diff.
    let before: Option<(String, bool)> = match probe.state {
        ProbeState::Absent => Some((String::new(), true)),
        _ => probe
            .body
            .as_ref()
            .and_then(|bytes| String::from_utf8(bytes.clone()).ok())
            .map(|text| (text, false)),
    };
    let key = file_read_state::remote_key(&target.machine_key, &probe.header.canonical);
    // The host leg's gate, against a record taken on the same machine.
    let mut note = String::new();
    if let Some(guard) = file_guard {
        if !matches!(before, Some((_, true))) {
            check_write_gate(
                guard.registry.get(guard.scope, &key),
                Some(probe.modified_ms),
                before.as_ref().map(|(existing, _)| existing.as_str()),
            )?;
        }
        note = write_receipt_note(target.profile);
    }
    let written_ms = cas_write(
        shell,
        target,
        &path,
        &probe.fingerprint,
        content.as_bytes(),
        &wording,
    )?;
    if let Some(guard) = file_guard {
        // The model wrote every byte, so its copy is the current one.
        guard.registry.record(
            guard.scope,
            key.clone(),
            FileReadRecord::written(
                written_ms,
                file_read_state::normalize_text(&content),
                true,
            ),
        );
    }
    let touch = Some(FileTouch {
        path: key.clone(),
        read: None,
    });
    let diff = before.and_then(|(before, created)| unified_diff(&path, &before, &content, created));
    Ok(RemoteOutcome {
        output: format!(
            "{}{note}",
            target.profile.render(
                PromptKey::ToolWriteDone,
                &[("bytes", &content.len().to_string()), ("path", &path)],
            )
        ),
        diff,
        images: Vec::new(),
        file_touch: touch,
    })
}

fn edit_with(
    shell: &dyn RemoteShell,
    target: &RemoteWorkspace<'_>,
    input: &JsonObject,
    file_guard: Option<FileGuardContext<'_>>,
) -> Result<RemoteOutcome, String> {
    let path = required_string(input, "path", MAX_PATH_CHARS, false)?;
    let find = required_string(input, "find", MAX_WRITE_BYTES, true)?;
    if find.is_empty() {
        return Err("Parameter find cannot be empty".into());
    }
    let replace = required_string(input, "replace", MAX_WRITE_BYTES, true)?;
    let replace_all = edit_replace_all(input)?;
    if find == replace {
        return Err(EDIT_FIND_EQUALS_REPLACE.into());
    }
    let wording = ExitWording::new(&path).wrong_kind(format!("edit target is not a file: {path}"));
    let probe = probe_file(shell, target, &path, &wording)?;
    match probe.state {
        ProbeState::Absent => return Err(format!("No such file or directory: {path}")),
        ProbeState::Other => return Err(format!("edit target is not a file: {path}")),
        ProbeState::File => {}
    }
    let Some(body) = probe.body.as_ref() else {
        return Err(format!(
            "Text file exceeds the {} MiB limit",
            MAX_TEXT_FILE / 1024 / 1024
        ));
    };
    let content = String::from_utf8(body.clone())
        .map_err(|error| format!("Failed to read text file as UTF-8: {error}"))?;
    let key = file_read_state::remote_key(&target.machine_key, &probe.header.canonical);
    if let Some(guard) = file_guard {
        check_write_gate(
            guard.registry.get(guard.scope, &key),
            Some(probe.modified_ms),
            Some(&content),
        )?;
    }
    let applied = apply_edit(&content, &find, &replace, replace_all)?;
    let next = applied.text;
    if next.len() > MAX_WRITE_BYTES {
        return Err(format!(
            "Edited file exceeds the {} MiB limit",
            MAX_WRITE_BYTES / 1024 / 1024
        ));
    }
    let diff = unified_diff(&path, &content, &next, false);
    let written_ms = cas_write(
        shell,
        target,
        &path,
        &probe.fingerprint,
        next.as_bytes(),
        &wording,
    )?;
    let mut note = String::new();
    if let Some(guard) = file_guard {
        // The gate passed and the model made this change itself, so its copy
        // is still the current one.
        guard.registry.record(
            guard.scope,
            key.clone(),
            FileReadRecord::written(written_ms, file_read_state::normalize_text(&next), true),
        );
        note = write_receipt_note(target.profile);
    }
    let touch = Some(FileTouch {
        path: key.clone(),
        read: None,
    });
    Ok(RemoteOutcome {
        output: format!(
            "{}{note}",
            edit_receipt(target.profile, &path, replace_all, applied.replacements)
        ),
        diff,
        images: Vec::new(),
        file_touch: touch,
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::file_read_state::{FileReadRegistry, ScopeRef};
    use crate::workspace_set::WorkspaceSet;
    use serde_json::{json, Value};
    use std::io::Write as _;
    use std::process::{Command, Stdio};

    /// The registry key a remote record is filed under, for tests that need it
    /// without running anything.
    fn record_key(machine_key: &str, canonical_path: &str) -> std::path::PathBuf {
        file_read_state::remote_key(machine_key, canonical_path)
    }

    // -- pure tests ---------------------------------------------------------

    /// `unwrap_err` needs a `Debug` success type, and `RemoteOutcome` carries a
    /// record type that has none. The refusal is what these tests are after.
    trait Refusal {
        fn refusal(self) -> String;
    }

    impl<T> Refusal for Result<T, String> {
        fn refusal(self) -> String {
            match self {
                Ok(_) => panic!("expected a refusal"),
                Err(error) => error,
            }
        }
    }

    fn workspace_set(root: &str) -> WorkspaceSet {
        WorkspaceSet::local_root(root)
    }

    fn workspace<'a>(
        set: &'a WorkspaceSet,
        profile: &'a PromptProfile,
        cancel: &'a CancelSignal,
        confinement: Confinement,
    ) -> RemoteWorkspace<'a> {
        RemoteWorkspace {
            workspace: set.primary().expect("one workspace"),
            machine_key: "wsl:Ubuntu".to_owned(),
            confinement,
            also: Vec::new(),
            sandbox: None,
            profile,
            cancel,
        }
    }

    /// The tools' own scripts in a sandboxed cell, started through this
    /// computer's agent the way a sandboxed workspace on another machine
    /// starts them there ([`Transport::Cell`]): the workspace is read and
    /// written as ever, and what refuses the rest is the sandbox — the call is
    /// not confined to the workspace, so the scripts themselves would let it
    /// through. Run with `--ignored` (it installs the process-wide hub) after
    /// `cargo build -p agent-remote`, on a machine that can sandbox.
    #[test]
    #[ignore]
    fn in_a_sandboxed_cell_the_file_tools_meet_the_sandbox() {
        struct Cell<'a>(&'a remote_agent::protocol::SandboxSpec);
        impl RemoteShell for Cell<'_> {
            fn run(
                &self,
                script: &str,
                stdin: Option<&[u8]>,
                timeout: Duration,
                cancel: &CancelSignal,
            ) -> Result<RemoteCommandOutput, String> {
                crate::remote_link::run_script_in_sandbox(
                    &ShellRunner::default(),
                    self.0,
                    vec!["/bin/bash".into(), "-c".into(), script.into()],
                    stdin,
                    timeout,
                    cancel,
                )
            }
        }
        let app_data = tempfile::tempdir().unwrap();
        crate::remote_link::install(app_data.path(), Vec::new(), None);
        let support = crate::remote_link::sandbox_support(&ShellRunner::default())
            .expect("the local agent starts");
        if !support.available {
            eprintln!("skipped: {}", support.detail);
            return;
        }
        let base = tempfile::tempdir().unwrap();
        let base = std::fs::canonicalize(base.path()).unwrap();
        let root = base.join("ws");
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::write(root.join("src/lib.rs"), "fn needle() {}\n").unwrap();
        let secret = base.join("secret");
        std::fs::create_dir_all(&secret).unwrap();
        std::fs::write(secret.join("key"), "needle secret\n").unwrap();
        let root_text = root.to_string_lossy().into_owned();
        let mut assets = crate::model::ExecutionEnvironmentAssets::default();
        assets.sandboxes.insert(
            crate::run_environment::workspace_env_key(None, &root_text),
            crate::model::SandboxSettings {
                enabled: true,
                deny_read: vec![secret.to_string_lossy().into_owned()],
                ..Default::default()
            },
        );
        let set = WorkspaceSet::local_root(root_text).sandboxed(&assets, "conv-files-e2e");
        let sandbox = set.primary().unwrap().sandbox.clone().expect("sandboxed");
        let profile = PromptProfile::builtin();
        let cancel = CancelSignal::default();
        let target = RemoteWorkspace {
            workspace: set.primary().unwrap(),
            machine_key: "cell-e2e".to_owned(),
            confinement: Confinement::Machine,
            also: Vec::new(),
            sandbox: Some(&sandbox),
            profile: &profile,
            cancel: &cancel,
        };
        let shell = Cell(&sandbox);

        write_with(&shell, &target, &input(json!({"path": "notes/a.txt", "content": "hello\n"})), None)
            .unwrap();
        assert_eq!(std::fs::read_to_string(root.join("notes/a.txt")).unwrap(), "hello\n");
        let read = read_with(&shell, &target, &input(json!({"path": "notes/a.txt"})), None, None).unwrap();
        assert!(read.output.contains("hello"), "{}", read.output);
        edit_with(
            &shell,
            &target,
            &input(json!({"path": "src/lib.rs", "find": "needle", "replace": "haystack"})),
            None,
        )
        .unwrap();
        assert_eq!(std::fs::read_to_string(root.join("src/lib.rs")).unwrap(), "fn haystack() {}\n");
        let listed = ls_with(&shell, &target, &input(json!({"depth": 2}))).unwrap();
        assert!(listed.contains("src/lib.rs"), "{listed}");
        let grepped = grep_with(&shell, &target, &input(json!({"pattern": "haystack"}))).unwrap();
        assert!(grepped.contains("src/lib.rs"), "{grepped}");
        let found = find_with(&shell, &target, &input(json!({"query": "*.txt"}))).unwrap();
        assert!(found.contains("notes/a.txt"), "{found}");

        let key = secret.join("key").to_string_lossy().into_owned();
        let refused = read_with(&shell, &target, &input(json!({ "path": key })), None, None).refusal();
        assert!(refused.contains("sandboxed"), "{refused}");
        let outside = base.join("outside.txt").to_string_lossy().into_owned();
        for path in [".korat/launch.json", outside.as_str()] {
            let refused = write_with(&shell, &target, &input(json!({"path": path, "content": "x"})), None)
                .refusal();
            assert!(refused.contains("sandboxed"), "{path}: {refused}");
        }
        assert!(!root.join(".korat/launch.json").exists());
        assert!(!base.join("outside.txt").exists());
    }

    /// What Git ignores, on a real Linux machine over SSH through the agent,
    /// with bash and with the machine's own `sh` (dash on Debian and Ubuntu)
    /// as the agent shell: GNU `find`, `xargs` and `sort`, the machine's own
    /// `git`. Set `KORAT_E2E_SSH_HOST` (and `KORAT_E2E_SSH_PORT`,
    /// `KORAT_E2E_SSH_KEY` as needed) and run with `--ignored`.
    #[test]
    #[ignore]
    fn over_real_ssh_the_file_tools_leave_out_what_git_ignores() {
        let host = std::env::var("KORAT_E2E_SSH_HOST").expect("KORAT_E2E_SSH_HOST");
        let port = std::env::var("KORAT_E2E_SSH_PORT")
            .ok()
            .and_then(|port| port.parse().ok())
            .unwrap_or(0);
        let identity_file = std::env::var("KORAT_E2E_SSH_KEY").unwrap_or_default();
        let app_data = tempfile::tempdir().unwrap();
        crate::remote_link::install(app_data.path(), Vec::new(), None);
        let cancel = CancelSignal::default();
        let profile = PromptProfile::default();
        for backend in [
            crate::shell_backend::ShellBackend::Bash,
            crate::shell_backend::ShellBackend::Sh,
        ] {
            let runner = ShellRunner::Ssh {
                agent_shell: crate::shell_backend::AgentShell::new(backend, backend.id()),
                host: host.clone(),
                port,
                identity_file: identity_file.clone(),
                options: String::new(),
                env: Default::default(),
            };
            let root = "/tmp/korat-e2e-ignore";
            let setup = runner
                .run(
                    &format!(
                        "rm -rf {root} && mkdir -p {root}/src {root}/target/debug {root}/node_modules/pkg && cd {root} && git init -q && \\
                         printf 'target/\\nnode_modules/\\n*.log\\n.env\\n' > .gitignore && \\
                         printf 'NEEDLE=1\\n' > .env && printf 'fn needle() {{}}\\n' > src/main.rs && \\
                         printf 'needle\\n' > src/run.log && printf 'needle\\n' > target/debug/out.rs && \\
                         printf 'needle\\n' > node_modules/pkg/index.js"
                    ),
                    None,
                    FILE_TIMEOUT,
                    &cancel,
                )
                .unwrap();
            assert_eq!(setup.status, Some(0), "{}", setup.stderr);
            let set = WorkspaceSet::single(root.to_owned(), runner.clone());
            let target = RemoteWorkspace {
                workspace: set.primary().expect("one workspace"),
                machine_key: "ssh:e2e".to_owned(),
                confinement: Confinement::Workspace,
                also: Vec::new(),
                sandbox: None,
                profile: &profile,
                cancel: &cancel,
            };
            let listed = run_ls(&target, &input(json!({"depth": 3}))).unwrap();
            assert!(listed.contains("target/ (ignored)"), "{backend:?}: {listed}");
            assert!(listed.contains("node_modules/ (ignored)"), "{backend:?}: {listed}");
            assert!(!listed.contains("target/debug"), "{backend:?}: {listed}");
            assert!(listed.contains("src/main.rs"), "{backend:?}: {listed}");
            assert!(listed.contains(".env"), "{backend:?}: {listed}");
            let inside = run_ls(&target, &input(json!({"path": "target", "depth": 3}))).unwrap();
            assert!(inside.contains("target/debug/out.rs"), "{backend:?}: {inside}");

            let grepped = run_grep(&target, &input(json!({"pattern": "needle", "output_mode": "content"}))).unwrap();
            assert_eq!(grepped, "src/main.rs:1:fn needle() {}", "{backend:?}");
            let grepped = run_grep(&target, &input(json!({"pattern": "needle", "path": "node_modules", "output_mode": "content"}))).unwrap();
            assert_eq!(grepped, "node_modules/pkg/index.js:1:needle", "{backend:?}");

            let found = run_find(&target, &input(json!({"query": "*.rs"}))).unwrap();
            let lines = found.lines().collect::<Vec<_>>();
            assert_eq!(&lines[..2], &["src/main.rs", "target/debug/out.rs (ignored)"], "{backend:?}: {found}");
            let cleaned = runner.run(&format!("rm -rf {root}"), None, FILE_TIMEOUT, &cancel).unwrap();
            assert_eq!(cleaned.status, Some(0));
        }
    }

    /// The file tools against a real Windows machine over SSH, through the
    /// agent: Git Bash runs the same scripts a Unix machine does, in a
    /// workspace rooted at a Windows path the way the directory picker
    /// records one — whatever shell the account logs in with. Set
    /// `KORAT_E2E_SSH_WINDOWS_HOST` and run with `--ignored`; the agent is
    /// installed from `src-tauri/remote-agents/`.
    #[test]
    #[ignore]
    fn over_real_ssh_the_file_tools_work_on_a_windows_workspace() {
        let host = std::env::var("KORAT_E2E_SSH_WINDOWS_HOST").expect("KORAT_E2E_SSH_WINDOWS_HOST");
        let app_data = tempfile::tempdir().unwrap();
        crate::remote_link::install(app_data.path(), Vec::new(), None);
        let runner = ShellRunner::Ssh {
            agent_shell: Default::default(),
            host,
            port: 0,
            identity_file: String::new(),
            options: String::new(),
            env: Default::default(),
        };
        let cancel = CancelSignal::default();
        let home = runner
            .run("cygpath -m ~", None, FILE_TIMEOUT, &cancel)
            .unwrap();
        let home = String::from_utf8_lossy(&home.stdout).trim().to_owned();
        assert!(home.contains(":/"), "{home}");
        let root = format!("{home}/korat-e2e-files");
        let quoted = run_environment::sh_single_quote(&root);
        let reset = runner
            .run(&format!("rm -rf -- {quoted} && mkdir -p -- {quoted}"), None, FILE_TIMEOUT, &cancel)
            .unwrap();
        assert_eq!(reset.status, Some(0), "{}", reset.stderr);

        let set = WorkspaceSet::single(root.clone(), runner.clone());
        let profile = PromptProfile::default();
        let target = RemoteWorkspace {
            workspace: set.primary().expect("one workspace"),
            machine_key: "ssh:e2e".to_owned(),
            confinement: Confinement::Workspace,
            also: Vec::new(),
            sandbox: None,
            profile: &profile,
            cancel: &cancel,
        };
        run_write(
            &target,
            &input(json!({"path": "notes/hello.txt", "content": "hello 中文\nsecond line\n"})),
            None,
        )
        .unwrap();
        let read = run_read(&target, &input(json!({"path": "notes/hello.txt"})), None, None).unwrap();
        assert!(read.output.contains("hello 中文"), "{}", read.output);
        let edited = run_edit(
            &target,
            &input(json!({"path": "notes/hello.txt", "find": "second", "replace": "2nd"})),
            None,
        )
        .unwrap();
        assert!(edited.diff.as_deref().is_some_and(|diff| diff.contains("+2nd line")), "{:?}", edited.diff);
        let listing = run_ls(&target, &input(json!({"depth": 2}))).unwrap();
        assert!(listing.contains("notes/hello.txt"), "{listing}");
        let grep = run_grep(&target, &input(json!({"pattern": "2nd"}))).unwrap();
        assert!(grep.contains("hello.txt"), "{grep}");
        let found = run_find(&target, &input(json!({"query": "*.txt"}))).unwrap();
        assert!(found.contains("notes/hello.txt"), "{found}");
        let beside = run_environment::sh_single_quote(&format!("{home}/korat-e2e-outside.txt"));
        runner.run(&format!("echo secret > {beside}"), None, FILE_TIMEOUT, &cancel).unwrap();
        let outside = run_read(&target, &input(json!({"path": "../korat-e2e-outside.txt"})), None, None).refusal();
        assert!(outside.contains("outside workspace"), "{outside}");

        let cleaned = runner
            .run(&format!("rm -rf -- {quoted} {beside}"), None, FILE_TIMEOUT, &cancel)
            .unwrap();
        assert_eq!(cleaned.status, Some(0));
        crate::remote_link::shutdown();
    }

    /// The file tools against a real Windows machine whose agent shell is
    /// PowerShell: the PowerShell scripts, run by the agent, keep the POSIX
    /// scripts' contract — including confinement through a junction that leads
    /// out of the root. Set `KORAT_E2E_SSH_WINDOWS_HOST` and run with
    /// `--ignored`; `KORAT_E2E_POWERSHELL` picks the program (`powershell`,
    /// Windows PowerShell 5.1, by default; `pwsh` for PowerShell 7).
    #[test]
    #[ignore]
    fn over_real_ssh_the_powershell_agent_shell_runs_the_file_tools() {
        use crate::shell_backend::{AgentShell, ShellBackend};
        let host = std::env::var("KORAT_E2E_SSH_WINDOWS_HOST").expect("KORAT_E2E_SSH_WINDOWS_HOST");
        let program = std::env::var("KORAT_E2E_POWERSHELL").unwrap_or_else(|_| "powershell".into());
        let app_data = tempfile::tempdir().unwrap();
        crate::remote_link::install(app_data.path(), Vec::new(), None);
        let runner = ShellRunner::Ssh {
            // Either edition: the variable names the program, and its name says which.
            agent_shell: AgentShell::new(
                ShellBackend::WindowsPowerShell.of_recorded_program(&program),
                program,
            ),
            host,
            port: 0,
            identity_file: String::new(),
            options: String::new(),
            env: Default::default(),
        };
        let cancel = CancelSignal::default();
        let home = runner
            .run("[Console]::Out.Write($HOME.Replace('\\', '/'))", None, FILE_TIMEOUT, &cancel)
            .unwrap();
        let home = String::from_utf8_lossy(&home.stdout).trim().to_owned();
        assert!(home.contains(":/"), "{home}");
        let root = format!("{home}/korat-e2e-ps-files");
        let outside = format!("{home}/korat-e2e-ps-outside");
        let reset = runner
            .run(
                &format!(
                    "$ErrorActionPreference = 'Stop'\n\
                     foreach ($p in @({root}, {outside})) {{ if (Test-Path -LiteralPath $p) {{ cmd /c rmdir /s /q ($p.Replace('/', '\\')) }} }}\n\
                     New-Item -ItemType Directory -Path {root} | Out-Null\n\
                     New-Item -ItemType Directory -Path {outside} | Out-Null\n\
                     Set-Content -LiteralPath ({outside} + '/secret.txt') -Value 'secret'\n\
                     New-Item -ItemType Junction -Path ({root} + '/link') -Target {outside} | Out-Null\n",
                    root = crate::remote_shell::ps_single_quote(&root),
                    outside = crate::remote_shell::ps_single_quote(&outside),
                ),
                None,
                FILE_TIMEOUT,
                &cancel,
            )
            .unwrap();
        assert_eq!(reset.status, Some(0), "{}", reset.stderr);

        let set = WorkspaceSet::single(root.clone(), runner.clone());
        let profile = PromptProfile::default();
        let target = RemoteWorkspace {
            workspace: set.primary().expect("one workspace"),
            machine_key: "ssh:e2e".to_owned(),
            confinement: Confinement::Workspace,
            also: Vec::new(),
            sandbox: None,
            profile: &profile,
            cancel: &cancel,
        };
        run_write(
            &target,
            &input(json!({"path": "notes/it's.txt", "content": "hello 中文\nsecond line\n"})),
            None,
        )
        .unwrap();
        let read = run_read(&target, &input(json!({"path": "notes/it's.txt"})), None, None).unwrap();
        assert!(read.output.contains("hello 中文"), "{}", read.output);
        let edited = run_edit(
            &target,
            &input(json!({"path": "notes/it's.txt", "find": "second", "replace": "2nd"})),
            None,
        )
        .unwrap();
        assert!(edited.diff.as_deref().is_some_and(|diff| diff.contains("+2nd line")), "{:?}", edited.diff);
        // A second write against what the first left behind: the fingerprint
        // round trip holds, and a file changed underneath is refused.
        run_write(&target, &input(json!({"path": "notes/it's.txt", "content": "third\n"})), None).unwrap();
        let listing = run_ls(&target, &input(json!({"depth": 2}))).unwrap();
        assert!(listing.contains("notes/it's.txt") && listing.contains("link"), "{listing}");
        assert!(!listing.contains("link/secret.txt"), "a junction is not descended into: {listing}");
        let grep = run_grep(&target, &input(json!({"pattern": "th(i)rd", "output_mode": "content"}))).unwrap();
        assert!(grep.contains("notes/it's.txt:1:third"), "{grep}");
        let bad = run_grep(&target, &input(json!({"pattern": "("}))).refusal();
        assert!(bad.contains("Invalid regular expression"), "{bad}");
        let found = run_find(&target, &input(json!({"query": "*.txt"}))).unwrap();
        assert!(found.contains("notes/it's.txt"), "{found}");
        let through_junction = run_read(&target, &input(json!({"path": "link/secret.txt"})), None, None).refusal();
        assert!(through_junction.contains("outside workspace"), "{through_junction}");
        let parent = run_read(&target, &input(json!({"path": "../korat-e2e-ps-outside/secret.txt"})), None, None).refusal();
        assert!(parent.contains("outside workspace"), "{parent}");
        // The Git Bash spelling of a path in the root names the same file.
        let drive = root.chars().next().unwrap().to_ascii_lowercase();
        let posix = format!("/{drive}{}/notes/it's.txt", &root[2..]);
        let read = run_read(&target, &input(json!({"path": posix})), None, None).unwrap();
        assert!(read.output.contains("third"), "{}", read.output);

        // Made a Git work tree, the workspace hides what `.gitignore` names:
        // the directory is listed unexpanded, `grep` passes over it, and
        // `find` ranks it last — Git for Windows deciding, as on the host.
        let ignoring = runner
            .run(
                &format!(
                    "$ErrorActionPreference = 'Continue'
                     Set-Location -LiteralPath {root}
                     & git init -q 2>$null
                     New-Item -ItemType Directory -Path 'build/out' | Out-Null
                     Set-Content -LiteralPath '.gitignore' -Value 'build/'
                     Set-Content -LiteralPath 'build/out/gen.txt' -Value 'third'
                     exit $LASTEXITCODE
",
                    root = crate::remote_shell::ps_single_quote(&root),
                ),
                None,
                FILE_TIMEOUT,
                &cancel,
            )
            .unwrap();
        assert_eq!(ignoring.status, Some(0), "{}", ignoring.stderr);
        let listing = run_ls(&target, &input(json!({"depth": 3}))).unwrap();
        assert!(listing.contains("build/ (ignored)"), "{listing}");
        assert!(!listing.contains("build/out"), "{listing}");
        assert!(listing.contains(".git/ (ignored)"), "{listing}");
        let grep = run_grep(&target, &input(json!({"pattern": "third", "output_mode": "content"}))).unwrap();
        assert_eq!(grep, "notes/it's.txt:1:third", "{grep}");
        let grep = run_grep(&target, &input(json!({"pattern": "third", "path": "build", "output_mode": "content"}))).unwrap();
        assert!(grep.contains("build/out/gen.txt:1:third"), "{grep}");
        let found = run_find(&target, &input(json!({"query": "*.txt"}))).unwrap();
        let lines = found.lines().collect::<Vec<_>>();
        assert_eq!(lines[0], "notes/it's.txt", "{found}");
        assert!(found.contains("build/out/gen.txt (ignored)"), "{found}");

        let cleaned = runner
            .run(
                &format!(
                    "foreach ($p in @({}, {})) {{ cmd /c rmdir /s /q ($p.Replace('/', '\\')) }}",
                    crate::remote_shell::ps_single_quote(&root),
                    crate::remote_shell::ps_single_quote(&outside),
                ),
                None,
                FILE_TIMEOUT,
                &cancel,
            )
            .unwrap();
        assert_eq!(cleaned.status, Some(0), "{}", cleaned.stderr);
        crate::remote_link::shutdown();
    }

    #[test]
    fn every_host_supplied_fragment_reaches_the_script_quoted() {
        let set = workspace_set("~/my projects");
        let profile = PromptProfile::default();
        let cancel = CancelSignal::default();
        let target = workspace(&set, &profile, &cancel, Confinement::Workspace);
        let script = ls_script(&target, "it's here", 1).unwrap();
        // A bare `~` stays outside the quotes so the remote shell expands it;
        // everything after it is quoted.
        assert!(script.contains("cd -- ~/'my projects' || exit 64"), "{script}");
        assert!(script.contains(r#"REQ='it'\''s here'"#), "{script}");
        assert!(script.contains("case \"$C\" in"), "confinement is compiled in");
    }

    #[test]
    fn an_unconfined_call_skips_the_root_test_and_a_confined_one_does_not() {
        let set = workspace_set("/srv/app");
        let profile = PromptProfile::default();
        let cancel = CancelSignal::default();
        let confined = workspace(&set, &profile, &cancel, Confinement::Workspace);
        assert!(ls_script(&confined, ".", 1).unwrap().contains("exit 65"));
        let free = workspace(&set, &profile, &cancel, Confinement::Machine);
        assert!(!ls_script(&free, ".", 1).unwrap().contains("exit 65"));
    }

    #[test]
    fn a_path_that_could_rewrite_the_script_never_reaches_it() {
        let set = workspace_set("/srv/app");
        let profile = PromptProfile::default();
        let cancel = CancelSignal::default();
        let target = workspace(&set, &profile, &cancel, Confinement::Workspace);
        assert!(ls_script(&target, "", 1).is_err());
        assert!(ls_script(&target, "a\nrm -rf /", 1).is_err());
        assert!(ls_script(&target, "a\u{0}b", 1).is_err());
        assert!(ls_script(&target, &"x".repeat(MAX_PATH_CHARS + 1), 1).is_err());
    }

    #[test]
    fn a_pattern_may_hold_anything_a_regular_expression_may() {
        assert_eq!(
            quote_search_operand(r"fn\s+\w+", "pattern").unwrap(),
            r"'fn\s+\w+'"
        );
        assert!(quote_search_operand("a\u{0}b", "pattern").is_err());
    }

    #[test]
    fn the_header_is_split_off_a_payload_that_is_not_text() {
        let mut answer = b"/srv/app\n/srv/app/logo.png\n".to_vec();
        answer.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
        let (header, rest) = take_header(&answer).unwrap();
        assert_eq!(header.root, "/srv/app");
        assert_eq!(header.canonical, "/srv/app/logo.png");
        assert_eq!(rest[0], 0x89, "the payload keeps its raw bytes");
        assert!(take_header(b"/srv/app\n").is_err());
    }

    #[test]
    fn entries_are_shown_relative_to_the_root_with_directories_marked() {
        let profile = PromptProfile::default();
        let header = Header {
            root: "/srv/app".into(),
            canonical: "/srv/app".into(),
        };
        let rules = IgnoreRules::DependencyNames;
        let rendered = render_listing(
            &profile,
            &header,
            &rules,
            "/srv/app/src/\n/srv/app/src/main.rs\n/etc/passwd\n",
        );
        // Sorted, root-relative, and a path outside the root keeps its absolute
        // spelling — which only an unconfined call can produce.
        assert_eq!(rendered, "/etc/passwd\nsrc/\nsrc/main.rs");
        assert_eq!(
            render_listing(&profile, &header, &rules, ""),
            profile.text(PromptKey::ToolLsEmpty)
        );
        // What the rules ignore is marked, and explained once.
        let rendered = render_listing(
            &profile,
            &header,
            &rules,
            "/srv/app/node_modules/\n/srv/app/.git/\n/srv/app/src/\n",
        );
        let lines = rendered.lines().collect::<Vec<_>>();
        assert_eq!(
            &lines[..3],
            &[".git/ (ignored)", "node_modules/ (ignored)", "src/"],
            "{rendered}"
        );
        assert_eq!(lines[3], profile.text(PromptKey::ToolLsIgnoredNote));
    }

    #[test]
    fn an_overflowing_listing_says_so_on_its_last_line() {
        let profile = PromptProfile::default();
        let header = Header {
            root: "/r".into(),
            canonical: "/r".into(),
        };
        // Eight characters an entry with its newline: the budget holds 5,000.
        let payload: String = (0..6_000)
            .map(|index| format!("/r/f{index:06}\n"))
            .collect();
        let rendered = render_listing(&profile, &header, &IgnoreRules::NamedRoot, &payload);
        let lines: Vec<&str> = rendered.lines().collect();
        let fitted = search_scope::LS_BUDGET_CHARS / 8;
        assert_eq!(lines.len(), fitted + 1);
        assert_eq!(lines[fitted - 1], format!("f{:06}", fitted - 1));
        assert_eq!(
            lines[fitted],
            profile.render(
                PromptKey::ToolLsLimitPartial,
                &[("limit", &search_scope::LS_BUDGET_CHARS.to_string())]
            )
        );
        // A deeper level is what the budget cuts first, and the answer says
        // how deep it is complete.
        let mut payload = String::from("/r/a/\n/r/b/\n");
        payload.extend((0..6_000).map(|index| format!("/r/a/f{index:06}\n")));
        let rendered = render_listing(&profile, &header, &IgnoreRules::NamedRoot, &payload);
        assert!(rendered.starts_with("a/\na/f000000\n"), "{}", &rendered[..40]);
        assert!(rendered.contains("\nb/\n"));
        assert!(rendered.ends_with(&profile.render(
            PromptKey::ToolLsLimit,
            &[("limit", &search_scope::LS_BUDGET_CHARS.to_string()), ("depth", "0")]
        )));
    }

    fn record(path: &str, line: u64, matched: bool, text: &str) -> Record {
        Record {
            path: path.to_owned(),
            line,
            matched,
            text: text.to_owned(),
        }
    }

    fn content_query(extra: Value) -> search_scope::GrepQuery {
        let mut arguments = json!({"pattern": "x", "output_mode": "content"});
        for (key, value) in extra.as_object().unwrap() {
            arguments[key] = value.clone();
        }
        search_scope::GrepQuery::from_input(&input(arguments)).unwrap()
    }

    #[test]
    fn a_match_is_relative_and_its_text_and_context_are_cut_at_five_hundred_characters() {
        let long = "x".repeat(600);
        let records = vec![
            record("/srv/app/src/a.rs", 11, false, &long),
            record("/srv/app/src/a.rs", 12, true, &long),
        ];
        let regex = regex::Regex::new("x").unwrap();
        let query = content_query(json!({"before": 1}));
        let found = content_matches(&records, &query, &regex, "/srv/app", "/srv/app", 10);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].path, "src/a.rs");
        assert_eq!(found[0].line, 12);
        assert_eq!(found[0].text.chars().count(), 501);
        assert!(found[0].text.ends_with('…'));
        assert_eq!(found[0].before.len(), 1);
        assert_eq!(found[0].before[0].chars().count(), 501);
    }

    /// With `--null` a file name is the text up to the NUL, whatever colons and
    /// dashes and digits it holds; the line number and the `:` or `-` after it
    /// say whether the line matched or is context.
    #[test]
    fn a_null_terminated_line_splits_at_the_nul_and_never_inside_the_name() {
        let payload = "/w/a:12:b\u{0}7:it matched\n/w/a:12:b\u{0}8-context: with colons\n--\n/w/c-3-d.txt\u{0}1:x:2:y\r\n\n";
        let records = parse_records(payload.as_bytes(), true);
        assert_eq!(
            records,
            [
                record("/w/a:12:b", 7, true, "it matched"),
                record("/w/a:12:b", 8, false, "context: with colons"),
                record("/w/c-3-d.txt", 1, true, "x:2:y"),
            ]
        );
        // Without it only the first `:<digits>:` can be trusted, which a
        // Windows drive colon and a colon in a name do not fool.
        let plain = parse_records(b"C:/w/src/a.rs:7:let x: u8 = 1;\n/srv/a:b.txt:3::x\nno number here\n", false);
        assert_eq!(
            plain,
            [
                record("C:/w/src/a.rs", 7, true, "let x: u8 = 1;"),
                record("/srv/a:b.txt", 3, true, ":x"),
            ]
        );
        assert_eq!(
            split_match("C:/work/app/src/a.rs:7:let x: u8 = 1;"),
            Some(("C:/work/app/src/a.rs", "7", "let x: u8 = 1;"))
        );
        assert_eq!(split_match("no number here"), None);
    }

    #[test]
    fn summaries_parse_from_the_end_or_the_start_whichever_the_name_cannot_confuse() {
        assert_eq!(
            parse_modified(b"1737000000 /w/dir with space/a.txt\n1737000009 /w/b:1:c\nnot a number /w/x\n"),
            [
                (1_737_000_000, "/w/dir with space/a.txt".to_owned()),
                (1_737_000_009, "/w/b:1:c".to_owned()),
            ]
        );
        assert_eq!(
            parse_counts(b"/w/a:b:4\n/w/c.txt:0\n/w/d:12\nbroken\n"),
            [("/w/a:b".to_owned(), 4), ("/w/d".to_owned(), 12)]
        );
    }

    /// The machine's engine may return lines the pattern does not match;
    /// only the ones it does are matches, and a line it called a match that the
    /// pattern rejects is still there to be a neighbour's context.
    #[test]
    fn remote_lines_are_matched_again_with_the_pattern_itself() {
        let regex = regex::Regex::new(r"^\d+$").unwrap();
        let records = vec![
            record("/r/a.txt", 1, true, "123"),
            record("/r/a.txt", 2, true, "12a"),
            record("/r/a.txt", 3, true, "45"),
            record("/r/b.txt", 9, true, "7"),
        ];
        let query = content_query(json!({"context": 1}));
        let found = content_matches(&records, &query, &regex, "/r", "/r", 10);
        assert_eq!(
            found.iter().map(|hit| (hit.path.as_str(), hit.line)).collect::<Vec<_>>(),
            [("a.txt", 1), ("a.txt", 3), ("b.txt", 9)]
        );
        assert_eq!(found[0].after, ["12a"]);
        assert_eq!(found[1].before, ["12a"]);
        // Only the page's worth is gathered.
        assert_eq!(content_matches(&records, &query, &regex, "/r", "/r", 2).len(), 2);
    }

    /// Context is whatever consecutive lines the machine printed beside a
    /// match, and stops where the numbers do.
    #[test]
    fn context_is_the_consecutive_lines_printed_around_a_match() {
        let records = vec![
            record("/r/a.txt", 3, false, "three"),
            record("/r/a.txt", 5, true, "five"),
            record("/r/a.txt", 6, false, "six"),
            record("/r/b.txt", 7, false, "seven"),
            record("/r/b.txt", 8, true, "eight"),
        ];
        let regex = regex::Regex::new("^(five|eight)$").unwrap();
        let found = content_matches(
            &records,
            &content_query(json!({"context": 2})),
            &regex,
            "/r",
            "/r",
            10,
        );
        assert_eq!(found[0].before, Vec::<String>::new(), "line 4 is not there");
        assert_eq!(found[0].after, ["six"]);
        assert_eq!(found[1].before, ["seven"], "another file's lines are not context");
        // A page that needs the next match's context asks for more only when
        // the machine stopped at its cap.
        assert!(content_is_complete(&records, &regex, 1, 2));
        assert!(!content_is_complete(&records, &regex, 3, 0), "a third match is missing");
        assert!(!content_is_complete(&records, &regex, 2, 2), "no lines follow the last match");
    }

    #[test]
    fn a_glob_reaches_the_machine_as_case_patterns_and_the_host_checks_it_again() {
        let wildcards = ["*.rs".to_owned(), "src/*.ts".to_owned(), "a b(1)*".to_owned()];
        let script = glob_filter(&wildcards);
        assert!(
            script.contains("case \"$rel\" in *.rs|src/*.ts|a\\ b\\(1\\)*) ok=1 ;; esac"),
            "{script}"
        );
        assert!(script.contains("${rel##*/}"));
        assert_eq!(case_pattern("é*?.x"), "é*?.x");
        assert_eq!(case_pattern("a;b|c"), "a\\;b\\|c");

        let query = content_query(json!({"glob": "src/**/*.rs"}));
        assert!(glob_allows(&query, "/w", "/w/src/a/b.rs"));
        assert!(!glob_allows(&query, "/w", "/w/docs/b.rs"));
        assert!(glob_allows(&content_query(json!({})), "/w", "/w/anything"));
    }

    #[test]
    fn unreadable_entries_are_reported_rather_than_dropped() {
        struct Canned(&'static str);
        impl RemoteShell for Canned {
            fn run(
                &self,
                _script: &str,
                _stdin: Option<&[u8]>,
                _timeout: Duration,
                _cancel: &CancelSignal,
            ) -> Result<RemoteCommandOutput, String> {
                Ok(RemoteCommandOutput {
                    status: Some(0),
                    stdout: b"/r\n/r\nnull\n".to_vec(),
                    stderr: self.0.to_owned(),
                })
            }
        }
        let set = WorkspaceSet::local_root("/r".to_owned());
        let profile = PromptProfile::default();
        let cancel = CancelSignal::default();
        let target = workspace(&set, &profile, &cancel, Confinement::Workspace);
        let said = grep_with(
            &Canned("find: '/r/x': Permission denied\n"),
            &target,
            &input(json!({"pattern": "x"})),
        )
        .unwrap();
        assert_eq!(
            said,
            format!(
                "{}\n{}",
                profile.text(PromptKey::ToolGrepNoMatch),
                profile.render(
                    PromptKey::ToolGrepSkipped,
                    &[("error", "find: '/r/x': Permission denied")]
                )
            )
        );
        assert_eq!(
            grep_with(&Canned(""), &target, &input(json!({"pattern": "x"}))).unwrap(),
            profile.text(PromptKey::ToolGrepNoMatch)
        );
    }

    /// A machine whose grep has no `--null` cannot say which lines are context.
    #[test]
    fn a_grep_without_null_leaves_the_context_out_and_says_so() {
        struct Plain;
        impl RemoteShell for Plain {
            fn run(
                &self,
                _script: &str,
                _stdin: Option<&[u8]>,
                _timeout: Duration,
                _cancel: &CancelSignal,
            ) -> Result<RemoteCommandOutput, String> {
                Ok(RemoteCommandOutput {
                    status: Some(0),
                    stdout: b"/r\n/r\nplain\n/r/a.txt:2:needle here\n".to_vec(),
                    stderr: String::new(),
                })
            }
        }
        let set = WorkspaceSet::local_root("/r".to_owned());
        let profile = PromptProfile::default();
        let cancel = CancelSignal::default();
        let target = workspace(&set, &profile, &cancel, Confinement::Workspace);
        let said = grep_with(
            &Plain,
            &target,
            &input(json!({"pattern": "needle", "output_mode": "content", "context": 2})),
        )
        .unwrap();
        assert_eq!(
            said,
            format!(
                "a.txt:2:needle here\n{}",
                profile.text(PromptKey::ToolGrepContextUnavailable)
            )
        );
        let without = grep_with(
            &Plain,
            &target,
            &input(json!({"pattern": "needle", "output_mode": "content"})),
        )
        .unwrap();
        assert_eq!(without, "a.txt:2:needle here");
    }

    #[test]
    fn only_a_single_component_query_is_pushed_down_to_find() {
        assert!(name_only_query("*.txt"));
        assert!(!name_only_query("sub/**/*.txt"));
        assert!(!name_only_query("**"));
        assert!(!name_only_query("a{b,c}"));
    }

    #[test]
    fn a_fingerprint_is_only_ever_digits_and_spaces() {
        assert!(fingerprint_is_sane("1737 2919 12"));
        assert!(fingerprint_is_sane("absent"));
        assert!(!fingerprint_is_sane(""));
        assert!(!fingerprint_is_sane("1737; rm -rf /"));
        assert!(!fingerprint_is_sane("1'2"));
    }

    #[test]
    fn a_remote_record_is_keyed_by_machine_as_well_as_path() {
        assert_ne!(
            record_key("wsl:Ubuntu", "/srv/app/a.txt"),
            record_key("ssh:m1", "/srv/app/a.txt")
        );
        assert!(file_read_state::is_remote_key(&record_key(
            "wsl:Ubuntu",
            "/srv/app/a.txt"
        )));
    }

    #[test]
    fn the_exit_table_speaks_for_every_reserved_code() {
        let set = workspace_set("/srv/app");
        let profile = PromptProfile::default();
        let cancel = CancelSignal::default();
        let target = workspace(&set, &profile, &cancel, Confinement::Workspace);
        let wording = ExitWording::new("../secret")
            .wrong_kind("ls target is not a directory: ../secret".into())
            .grep();
        let answer = |status: i32, stderr: &str| RemoteCommandOutput {
            status: Some(status),
            stdout: Vec::new(),
            stderr: stderr.to_owned(),
        };
        assert!(exit_message(&target, &wording, &answer(EXIT_ROOT_MISSING, ""))
            .contains("Workspace 1"));
        let outside = exit_message(&target, &wording, &answer(EXIT_OUTSIDE, "/etc/secret"));
        assert!(outside.contains("outside workspace 1"), "{outside}");
        assert!(outside.contains("full access"), "{outside}");
        assert!(outside.contains("/etc/secret"), "{outside}");
        assert!(exit_message(&target, &wording, &answer(EXIT_NOT_FOUND, ""))
            .starts_with("No such file or directory"));
        assert_eq!(
            exit_message(&target, &wording, &answer(EXIT_WRONG_KIND, "")),
            "ls target is not a directory: ../secret"
        );
        assert!(exit_message(&target, &wording, &answer(EXIT_TOO_LARGE, ""))
            .contains("2 MiB limit"));
        assert_eq!(
            exit_message(&target, &wording, &answer(EXIT_CHANGED, "")),
            FILE_MODIFIED_SINCE_READ
        );
        assert_eq!(
            exit_message(&target, &wording, &answer(EXIT_BAD_PATTERN, "trailing backslash")),
            "Invalid regular expression: trailing backslash"
        );
        assert_eq!(
            exit_message(&target, &wording, &answer(3, "cannot open")),
            "cannot open"
        );
        // A Windows machine still logging in through cmd.exe never ran the
        // script; the model is told whose setting that is, with the raw reply.
        let cmd = exit_message(
            &target,
            &wording,
            &answer(
                1,
                "'exec' is not recognized as an internal or external command, operable program or batch file."
            ),
        );
        assert!(cmd.contains("not a POSIX shell"), "{cmd}");
        assert!(cmd.contains("DefaultShell"), "{cmd}");
        assert!(cmd.ends_with("batch file."), "{cmd}");
        // The same reply in GBK is still recognized, and its unreadable text
        // is left out rather than handed to the model.
        let gbk = String::from_utf8_lossy(b"'exec' \xb2\xbb\xca\xc7\xc4\xda\xb2\xbf\r\n");
        let cmd = exit_message(&target, &wording, &answer(1, &gbk));
        assert!(cmd.contains("not a POSIX shell"), "{cmd}");
        assert!(cmd.ends_with("a tool call can fix."), "{cmd}");
    }

    // -- integration through a local Bash -----------------------------------

    /// The same scripts the WSL and SSH legs run, executed by a Bash on this
    /// machine. It stands in for the transport only: nothing about the scripts
    /// is host-specific, so a POSIX shell here answers what a POSIX shell there
    /// would.
    /// A local POSIX shell standing in for a remote machine's agent shell,
    /// started exactly as the agent starts one ([`AgentShell::script_argv`]).
    ///
    /// Bash by default. `KORAT_TEST_AGENT_SHELL=zsh` or `=sh` runs the whole
    /// suite through that backend instead, so every script is checked in each
    /// dialect the combination table registers — zsh in `sh` emulation, and
    /// `sh`, which on most machines is dash, BusyBox ash or bash in POSIX mode.
    ///
    /// [`AgentShell::script_argv`]: crate::shell_backend::AgentShell::script_argv
    pub(crate) struct LocalBash {
        shell: crate::shell_backend::AgentShell,
    }

    impl LocalBash {
        pub(crate) fn find() -> Option<Self> {
            let backend = std::env::var("KORAT_TEST_AGENT_SHELL")
                .ok()
                .and_then(|name| crate::shell_backend::ShellBackend::parse(&name))
                .unwrap_or(crate::shell_backend::ShellBackend::Bash);
            Self::for_backend(backend)
        }

        pub(crate) fn for_backend(backend: crate::shell_backend::ShellBackend) -> Option<Self> {
            let program = match backend {
                crate::shell_backend::ShellBackend::Bash => {
                    run_environment::local_bash_candidates().into_iter().next()?
                }
                crate::shell_backend::ShellBackend::Pwsh
                | crate::shell_backend::ShellBackend::WindowsPowerShell => return None,
                other => run_environment::local_program_path(other.id())?,
            };
            Some(Self {
                shell: crate::shell_backend::AgentShell::new(backend, program),
            })
        }
    }

    impl RemoteShell for LocalBash {
        fn run(
            &self,
            script: &str,
            stdin: Option<&[u8]>,
            _timeout: Duration,
            _cancel: &CancelSignal,
        ) -> Result<RemoteCommandOutput, String> {
            let argv = self.shell.script_argv(script);
            let mut child = Command::new(&argv[0])
                .args(&argv[1..])
                .stdin(if stdin.is_some() {
                    Stdio::piped()
                } else {
                    Stdio::null()
                })
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .map_err(|error| format!("failed to start {}: {error}", self.shell.program))?;
            let writer = match (child.stdin.take(), stdin) {
                (Some(mut pipe), Some(bytes)) => {
                    let bytes = bytes.to_vec();
                    Some(std::thread::spawn(move || {
                        let _ = pipe.write_all(&bytes);
                    }))
                }
                (pipe, _) => {
                    drop(pipe);
                    None
                }
            };
            let output = child
                .wait_with_output()
                .map_err(|error| format!("failed to read bash output: {error}"))?;
            if let Some(writer) = writer {
                let _ = writer.join();
            }
            Ok(RemoteCommandOutput {
                status: output.status.code(),
                stdout: output.stdout,
                stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
            })
        }
    }

    /// A workspace root that bash can enter, plus the POSIX spelling bash gives
    /// it. On Windows the temporary directory is `C:\...`; MSYS Bash accepts the
    /// forward-slash form and reports its own mount path back.
    pub(crate) struct Fixture {
        _root: tempfile::TempDir,
        pub(crate) shell: LocalBash,
        pub(crate) workspace: String,
        pub(crate) posix_root: String,
    }

    pub(crate) fn fixture() -> Option<Fixture> {
        let Some(shell) = LocalBash::find() else {
            println!("no bash on this machine; skipping the remote-file integration tests");
            return None;
        };
        let root = tempfile::tempdir().expect("temp dir");
        let workspace_dir = root.path().join("ws");
        std::fs::create_dir_all(&workspace_dir).expect("workspace");
        let workspace = workspace_dir.to_string_lossy().replace('\\', "/");
        let posix_root = shell
            .run(
                &format!(
                    "cd -- {} && pwd -P",
                    run_environment::sh_single_quote(&workspace)
                ),
                None,
                FILE_TIMEOUT,
                &CancelSignal::default(),
            )
            .expect("bash resolves the workspace root");
        let posix_root = String::from_utf8_lossy(&posix_root.stdout).trim().to_owned();
        assert!(!posix_root.is_empty(), "bash reported no root");
        Some(Fixture {
            _root: root,
            shell,
            workspace,
            posix_root,
        })
    }

    pub(crate) fn write_fixture_file(fixture: &Fixture, relative: &str, content: &[u8]) {
        let path = std::path::Path::new(&fixture.workspace).join(relative);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).expect("fixture parent");
        }
        std::fs::write(path, content).expect("fixture file");
    }

    fn input(value: Value) -> JsonObject {
        value.as_object().expect("object").clone()
    }

    pub(crate) struct Harness {
        set: WorkspaceSet,
        profile: PromptProfile,
        cancel: CancelSignal,
    }

    impl Harness {
        pub(crate) fn new(fixture: &Fixture) -> Self {
            Self {
                set: WorkspaceSet::local_root(fixture.workspace.clone()),
                profile: PromptProfile::default(),
                cancel: CancelSignal::default(),
            }
        }

        pub(crate) fn target(&self, confinement: Confinement) -> RemoteWorkspace<'_> {
            RemoteWorkspace {
                workspace: self.set.primary().expect("one workspace"),
                machine_key: "wsl:Ubuntu".to_owned(),
                confinement,
                also: Vec::new(),
                sandbox: None,
                profile: &self.profile,
                cancel: &self.cancel,
            }
        }
    }

    /// The two legs must agree on what Git leaves out: one repository listed,
    /// searched and found through the host leg and through the scripts.
    #[test]
    fn both_legs_leave_out_what_git_ignores_alike() {
        let Some(fixture) = fixture() else { return };
        if crate::environment_tools::resolve_on_path("git").is_none() {
            return;
        }
        let status = Command::new("git")
            .args(["init", "-q"])
            .current_dir(&fixture.workspace)
            .status()
            .unwrap();
        assert!(status.success());
        write_fixture_file(&fixture, ".gitignore", b"target/\n*.log\n.env\n");
        write_fixture_file(&fixture, ".env", b"NEEDLE=1\n");
        write_fixture_file(&fixture, "src/main.rs", b"fn needle() {}\n");
        write_fixture_file(&fixture, "src/debug.log", b"needle in a log\n");
        write_fixture_file(&fixture, "target/debug/build.rs", b"fn needle() {}\n");
        write_fixture_file(&fixture, "target/debug/deep/x.rs", b"needle\n");
        write_fixture_file(&fixture, "docs/guide.md", b"nothing here\n");
        let harness = Harness::new(&fixture);
        let target = harness.target(Confinement::Workspace);
        let state = crate::state::AppState::default();
        let host = |tool: &str, arguments: Value| {
            let response = crate::tool_executor::execute(
                crate::model::ToolExecutionRequest {
                    conversation_id: "conversation-test".into(),
                    workspace_path: fixture.workspace.clone(),
                    tool_name: tool.into(),
                    input: input(arguments),
                },
                &state,
            );
            assert!(response.success, "{tool}: {}", response.output);
            response.output
        };

        let listed = ls_with(&fixture.shell, &target, &input(json!({"depth": 3}))).unwrap();
        assert_eq!(listed, host("ls", json!({"depth": 3})));
        // The ignored directory is named, not entered; an ignored file is
        // listed as it is, because nothing has to be walked to show it.
        assert!(listed.contains("target/ (ignored)"), "{listed}");
        assert!(!listed.contains("target/debug"), "{listed}");
        assert!(listed.contains(".env"), "{listed}");
        assert!(listed.contains(".git/ (ignored)"), "{listed}");
        assert!(!listed.contains(".git/HEAD"), "{listed}");
        // Named outright, an ignored directory is listed like any other.
        let inside = ls_with(&fixture.shell, &target, &input(json!({"path": "target", "depth": 3}))).unwrap();
        assert_eq!(inside, host("ls", json!({"path": "target", "depth": 3})));
        assert!(inside.contains("target/debug/deep/x.rs"), "{inside}");

        let grepped = grep_with(&fixture.shell, &target, &input(json!({"pattern": "needle"}))).unwrap();
        assert_eq!(grepped, host("grep", json!({"pattern": "needle"})));
        assert_eq!(grepped, "src/main.rs", "{grepped}");
        let content = json!({"pattern": "needle", "output_mode": "content"});
        let grepped = grep_with(&fixture.shell, &target, &input(content.clone())).unwrap();
        assert_eq!(grepped, host("grep", content));
        assert_eq!(grepped, "src/main.rs:1:fn needle() {}", "{grepped}");
        let grepped = grep_with(&fixture.shell, &target, &input(json!({"pattern": "needle", "path": "target", "output_mode": "content"}))).unwrap();
        assert_eq!(grepped, host("grep", json!({"pattern": "needle", "path": "target", "output_mode": "content"})));
        assert!(grepped.contains("target/debug/deep/x.rs:1:needle"), "{grepped}");

        let found = find_with(&fixture.shell, &target, &input(json!({"query": "*.rs"}))).unwrap();
        assert_eq!(found, host("find", json!({"query": "*.rs"})));
        let lines = found.lines().collect::<Vec<_>>();
        assert_eq!(lines[0], "src/main.rs", "{found}");
        assert_eq!(lines[1], "target/debug/build.rs (ignored)", "{found}");
        let found = find_with(&fixture.shell, &target, &input(json!({"query": ".env"}))).unwrap();
        assert_eq!(found, host("find", json!({"query": ".env"})));
        assert!(found.starts_with(".env (ignored)"), "{found}");

        // A directory Git indexed and that has since become a link out of the
        // workspace is not searched through, on either leg.
        #[cfg(unix)]
        {
            let outside = tempfile::tempdir().unwrap();
            std::fs::write(outside.path().join("a.txt"), "needle outside\n").unwrap();
            write_fixture_file(&fixture, "docs/a.txt", b"inside\n");
            let added = Command::new("git")
                .args(["add", "docs/a.txt"])
                .current_dir(&fixture.workspace)
                .status()
                .unwrap();
            assert!(added.success());
            let docs = std::path::Path::new(&fixture.workspace).join("docs");
            std::fs::remove_dir_all(&docs).unwrap();
            std::os::unix::fs::symlink(outside.path(), &docs).unwrap();
            let grepped = grep_with(&fixture.shell, &target, &input(json!({"pattern": "needle", "output_mode": "content"}))).unwrap();
            assert_eq!(grepped, host("grep", json!({"pattern": "needle", "output_mode": "content"})));
            assert!(!grepped.contains("outside"), "{grepped}");
        }
    }

    /// What a workflow's tool makes: any bytes, numbered on the machine.
    #[test]
    fn a_file_is_placed_under_the_next_number_and_read_back_whole() {
        let Some(fixture) = fixture() else { return };
        let set = workspace_set(&fixture.workspace);
        let (profile, cancel) = (PromptProfile::default(), CancelSignal::default());
        let target = workspace(&set, &profile, &cancel, Confinement::Machine);
        let bytes: Vec<u8> = (0..70_000u32).map(|n| (n * 7 % 256) as u8).collect();
        let put = |bytes: &[u8], extension| place_with(&fixture.shell, &target, ".korat/output", extension, bytes);
        assert_eq!(put(&bytes, "glb").unwrap(), format!("{}/.korat/output/1.glb", fixture.posix_root));
        std::fs::write(Path::new(&fixture.workspace).join(".korat/output/0009.notes.txt"), "x").unwrap();
        std::fs::write(Path::new(&fixture.workspace).join(".korat/output/cat 77.png"), "x").unwrap();
        assert_eq!(put(b"", "txt").unwrap(), format!("{}/.korat/output/10.txt", fixture.posix_root));
        assert!(put(&bytes, "../x").is_err());
        assert_eq!(fetch_with(&fixture.shell, &target, ".korat/output/1.glb").unwrap(), bytes);
        assert_eq!(fetch_with(&fixture.shell, &target, ".korat/output/10.txt").unwrap(), b"");
        assert!(fetch_with(&fixture.shell, &target, ".korat/output/2.glb").unwrap_err().contains("No such file"));
        assert!(fetch_with(&fixture.shell, &target, ".korat").unwrap_err().contains("is not a file"));
        let left: Vec<_> = std::fs::read_dir(Path::new(&fixture.workspace).join(".korat/output")).unwrap().flatten().filter(|e| e.file_name().to_string_lossy().starts_with('.')).collect();
        assert!(left.is_empty(), "{left:?}");
    }

    /// A stage of the listing pipeline that died — macOS's awk refusing a
    /// program the transport had mangled — exits 0 behind `head` with no
    /// entries. What it said is reported rather than read as an empty
    /// directory; a quiet empty answer still is one.
    #[test]
    fn an_empty_listing_with_stderr_reports_what_the_machine_said() {
        struct Canned(&'static str);
        impl RemoteShell for Canned {
            fn run(
                &self,
                _script: &str,
                _stdin: Option<&[u8]>,
                _timeout: Duration,
                _cancel: &CancelSignal,
            ) -> Result<RemoteCommandOutput, String> {
                Ok(RemoteCommandOutput {
                    status: Some(0),
                    stdout: b"/srv/app\n/srv/app\nnames\n\n".to_vec(),
                    stderr: self.0.to_owned(),
                })
            }
        }
        let set = WorkspaceSet::local_root("/srv/app".to_owned());
        let profile = PromptProfile::default();
        let cancel = CancelSignal::default();
        let target = RemoteWorkspace {
            workspace: set.primary().expect("one workspace"),
            machine_key: "ssh:devbox".to_owned(),
            confinement: Confinement::Workspace,
            also: Vec::new(),
            sandbox: None,
            profile: &profile,
            cancel: &cancel,
        };

        let refused = ls_with(
            &Canned("awk: syntax error at source line 1\n"),
            &target,
            &input(json!({})),
        )
        .refusal();
        assert_eq!(
            refused,
            "The listing of . came back empty, and the remote machine said: awk: syntax error at source line 1"
        );

        let empty = ls_with(&Canned(""), &target, &input(json!({}))).unwrap();
        assert_eq!(empty, profile.text(PromptKey::ToolLsEmpty));
    }

    #[test]
    fn ls_lists_entries_relative_to_the_root_and_honours_depth() {
        let Some(fixture) = fixture() else { return };
        write_fixture_file(&fixture, "a.txt", b"alpha\n");
        write_fixture_file(&fixture, "sub/b.txt", b"beta\n");
        write_fixture_file(&fixture, "sub/deep/c.txt", b"gamma\n");
        let harness = Harness::new(&fixture);
        let target = harness.target(Confinement::Workspace);

        let shallow = ls_with(&fixture.shell, &target, &input(json!({}))).unwrap();
        // `depth` counts the levels below the target the way the host leg's
        // walker counts them: 1 reaches into each immediate subdirectory.
        assert_eq!(shallow, "a.txt\nsub/\nsub/b.txt\nsub/deep/", "{shallow}");

        let deep = ls_with(&fixture.shell, &target, &input(json!({"depth": 2}))).unwrap();
        assert!(deep.contains("sub/deep/c.txt"), "{deep}");

        let scoped = ls_with(&fixture.shell, &target, &input(json!({"path": "sub"}))).unwrap();
        assert_eq!(scoped, "sub/b.txt\nsub/deep/\nsub/deep/c.txt", "{scoped}");

        let not_a_directory =
            ls_with(&fixture.shell, &target, &input(json!({"path": "a.txt"}))).refusal();
        assert_eq!(not_a_directory, "ls target is not a directory: a.txt");
        // Deeper than the cap reads as the deepest listing, not as a mistake.
        let capped = ls_with(&fixture.shell, &target, &input(json!({"depth": 9}))).unwrap();
        assert!(capped.contains("sub/deep/c.txt"), "{capped}");
    }

    /// Every POSIX agent shell the table registers runs the same scripts to
    /// the same answers: bash with no startup files, zsh in `sh` emulation,
    /// and plain `sh`. Each backend this machine has gets the round trip a
    /// conversation makes — write, read, edit, list, search, find, and a
    /// refused path outside the root.
    #[cfg(unix)]
    #[test]
    fn every_posix_agent_shell_runs_the_file_tools_alike() {
        use crate::shell_backend::ShellBackend;
        for backend in [ShellBackend::Bash, ShellBackend::Zsh, ShellBackend::Sh] {
            let Some(shell) = LocalBash::for_backend(backend) else {
                continue;
            };
            let Some(fixture) = fixture() else { return };
            write_fixture_file(&fixture, "sub/deep/c.txt", b"gamma\n");
            let harness = Harness::new(&fixture);
            let target = harness.target(Confinement::Workspace);
            write_with(
                &shell,
                &target,
                &input(json!({"path": "notes/it's.txt", "content": "hello 中文\nsecond line\n"})),
                None,
            )
            .unwrap_or_else(|error| panic!("{backend}: write: {error}"));
            let read = read_with(&shell, &target, &input(json!({"path": "notes/it's.txt"})), None, None)
                .unwrap_or_else(|error| panic!("{backend}: read: {error}"));
            assert!(read.output.contains("hello 中文"), "{backend}: {}", read.output);
            let edited = edit_with(
                &shell,
                &target,
                &input(json!({"path": "notes/it's.txt", "find": "second", "replace": "2nd"})),
                None,
            )
            .unwrap_or_else(|error| panic!("{backend}: edit: {error}"));
            assert!(edited.diff.as_deref().is_some_and(|diff| diff.contains("+2nd line")), "{backend}");
            let listing = ls_with(&shell, &target, &input(json!({"depth": 2}))).unwrap();
            assert_eq!(listing, "notes/\nnotes/it's.txt\nsub/\nsub/deep/\nsub/deep/c.txt", "{backend}");
            let grep = grep_with(&shell, &target, &input(json!({"pattern": "2nd|gamma", "output_mode": "content"}))).unwrap();
            assert!(grep.contains("notes/it's.txt:2:2nd line") && grep.contains("sub/deep/c.txt:1:gamma"), "{backend}: {grep}");
            let found = find_with(&shell, &target, &input(json!({"query": "*.txt"}))).unwrap();
            assert_eq!(found, "notes/it's.txt\nsub/deep/c.txt", "{backend}");
            let outside = read_with(&shell, &target, &input(json!({"path": "../outside.txt"})), None, None).refusal();
            assert!(outside.contains("outside workspace") || outside.contains("No such file"), "{backend}: {outside}");
        }
    }

    #[test]
    fn grep_is_case_sensitive_by_default_and_reports_relative_matches() {
        let Some(fixture) = fixture() else { return };
        write_fixture_file(&fixture, "src/a.rs", b"fn Alpha() {}\nfn beta() {}\n");
        write_fixture_file(&fixture, "src/b.rs", b"nothing here\n");
        let harness = Harness::new(&fixture);
        let target = harness.target(Confinement::Workspace);

        let strict = grep_with(&fixture.shell, &target, &input(json!({"pattern": "alpha"}))).unwrap();
        assert_eq!(strict, harness.profile.text(PromptKey::ToolGrepNoMatch));

        let loose = grep_with(
            &fixture.shell,
            &target,
            &input(json!({"pattern": "alpha", "case_sensitive": false, "output_mode": "content"})),
        )
        .unwrap();
        assert_eq!(loose, "src/a.rs:1:fn Alpha() {}", "{loose}");

        let invalid = grep_with(
            &fixture.shell,
            &target,
            &input(json!({"pattern": "a[", "case_sensitive": true})),
        )
        .refusal();
        assert!(
            invalid.starts_with("Invalid regular expression:"),
            "{invalid}"
        );
    }

    /// The model writes Rust regex syntax on every machine. Patterns the
    /// remote dialects used to read differently — `\d` (a literal `d` to
    /// ERE), `(?i)`, escaped and bare braces, word boundaries, a lazy
    /// quantifier, Unicode classes and case folding — find exactly what the
    /// host leg finds, through whichever engine this machine's grep has, and
    /// through POSIX ERE as well.
    #[test]
    fn both_legs_read_a_rust_pattern_alike() {
        let Some(fixture) = fixture() else { return };
        write_fixture_file(
            &fixture,
            "src/a.go",
            "var x interface{} = 42\nfunc Café() {}\nid := 7\nwidth := 12\r\nΣΙΓΜΑ σίγμα\naaab\nTODO: fix\n".as_bytes(),
        );
        let harness = Harness::new(&fixture);
        let target = harness.target(Confinement::Workspace);
        let state = crate::state::AppState::default();
        let host = |arguments: Value| {
            let response = crate::tool_executor::execute(
                crate::model::ToolExecutionRequest {
                    conversation_id: "conversation-test".into(),
                    workspace_path: fixture.workspace.clone(),
                    tool_name: "grep".into(),
                    input: input(arguments),
                },
                &state,
            );
            assert!(response.success, "{}", response.output);
            response.output
        };
        let cases = [
            json!({"pattern": r"\d+$"}),
            json!({"pattern": r"(?i)todo"}),
            json!({"pattern": r"interface\{\}"}),
            json!({"pattern": r"\bid\b"}),
            json!({"pattern": r"a+?b$"}),
            json!({"pattern": r"Caf\w\("}),
            json!({"pattern": r"^\p{Greek}+ \p{Greek}+$"}),
            json!({"pattern": "σιγμα", "case_sensitive": false}),
            json!({"pattern": r"[[:upper:]]{4}", "case_sensitive": true}),
            json!({"pattern": r"width := \d{2}$", "case_sensitive": true}),
        ];
        for arguments in cases {
            // Every mode answers as the host leg does, whether the machine
            // sent summaries (an exact pattern) or lines to check.
            for mode in ["content", "files_with_matches", "count"] {
                let mut arguments = arguments.clone();
                arguments["output_mode"] = json!(mode);
                let remote = grep_with(&fixture.shell, &target, &input(arguments.clone())).unwrap();
                assert_eq!(remote, host(arguments.clone()), "{arguments}");
                assert_ne!(remote, harness.profile.text(PromptKey::ToolGrepNoMatch), "{arguments}");
            }
        }
        // The ERE rendering, which macOS and BusyBox machines run, agrees too.
        let path = ".".to_owned();
        for arguments in [
            json!({"pattern": r"\d+$", "output_mode": "content"}),
            json!({"pattern": r"\bid\b", "output_mode": "content"}),
            json!({"pattern": r"interface\{\}", "output_mode": "content"}),
        ] {
            let pattern = crate::remote_regex::translate(arguments["pattern"].as_str().unwrap(), true).unwrap();
            let request = GrepRequest {
                shape: GrepShape::Lines { before: 0, after: 0 },
                cap: 100,
                wildcards: None,
            };
            let output = run_script(
                &fixture.shell,
                &target,
                &grep_script(&target, &path, &pattern, &request, true).unwrap(),
                None,
                SEARCH_TIMEOUT,
                &ExitWording::new(&path).grep(),
            )
            .unwrap();
            let (header, rest) = take_header(&output.stdout).unwrap();
            let (format, rest) = take_lines(rest, 1).unwrap();
            let records = parse_records(rest, format[0] == "null");
            let query = search_scope::GrepQuery::from_input(&input(arguments.clone())).unwrap();
            let rendered = query.render_content(
                content_matches(&records, &query, &pattern.regex, &header.root, &header.canonical, query.page.wanted()),
                Vec::new(),
                &harness.profile,
            );
            assert_eq!(rendered, host(arguments.clone()), "ERE {arguments}");
        }
    }

    /// Plan mode on another machine: the repository probe runs there and
    /// refuses a target in the repository's content — a tracked file, a new
    /// file Git would pick up — while an ignored path passes.
    #[test]
    fn plan_mode_refuses_a_remote_write_to_the_repository() {
        let Some(fixture) = fixture() else { return };
        let git = |args: &[&str]| {
            Command::new("git")
                .current_dir(&fixture.workspace)
                .args(args)
                .output()
                .is_ok_and(|output| output.status.success())
        };
        if !git(&["init", "-q"]) {
            return;
        }
        write_fixture_file(&fixture, ".gitignore", b"tmp/\n");
        write_fixture_file(&fixture, "app.txt", b"alpha\n");
        assert!(git(&["add", ".gitignore", "app.txt"]));
        let harness = Harness::new(&fixture);
        let target = harness.target(Confinement::Workspace);
        let check = |path: &str| {
            check_repository_write_with(&fixture.shell, &target, &input(json!({"path": path})))
        };

        let tracked = check("app.txt").expect_err("a tracked file is refused");
        assert!(tracked.starts_with("Plan mode is on:"), "{tracked}");
        let created = check("src/new.rs").expect_err("a new file Git would pick up is refused");
        assert!(created.starts_with("Plan mode is on:"), "{created}");
        check("tmp/notes.md").expect("an ignored path passes");
    }

    #[test]
    fn find_matches_the_same_globs_the_host_leg_matches() {
        let Some(fixture) = fixture() else { return };
        write_fixture_file(&fixture, "a.txt", b"a");
        write_fixture_file(&fixture, "sub/b.txt", b"b");
        write_fixture_file(&fixture, "sub/c.md", b"c");
        let harness = Harness::new(&fixture);
        let target = harness.target(Confinement::Workspace);

        let text = find_with(&fixture.shell, &target, &input(json!({"query": "*.txt"}))).unwrap();
        assert_eq!(text, "a.txt\nsub/b.txt", "{text}");

        let nested =
            find_with(&fixture.shell, &target, &input(json!({"query": "sub/**"}))).unwrap();
        assert!(nested.contains("sub/b.txt"), "{nested}");
        assert!(nested.contains("sub/c.md"), "{nested}");
        assert!(!nested.contains("a.txt"), "{nested}");

        let none = find_with(&fixture.shell, &target, &input(json!({"query": "*.rs"}))).unwrap();
        assert_eq!(none, harness.profile.text(PromptKey::ToolFindNoMatch));
    }

    #[test]
    fn read_records_a_full_file_and_only_remembers_a_slice_of_a_range() {
        let Some(fixture) = fixture() else { return };
        write_fixture_file(&fixture, "notes.txt", b"one\ntwo\nthree\n");
        write_fixture_file(&fixture, "latin.txt", &[b'a', 0xFF, 0xFE, b'b', b'\n']);
        write_fixture_file(&fixture, "binary.bin", &[b'M', b'Z', 0x90, 0, 3, 0]);
        let harness = Harness::new(&fixture);
        let target = harness.target(Confinement::Workspace);
        let registry = FileReadRegistry::default();
        let guard = FileGuardContext {
            scope: ScopeRef {
                id: "c1",
                parent: None,
            },
            registry: &registry,
        };
        let key = record_key(&target.machine_key, &format!("{}/notes.txt", fixture.posix_root));

        let full = read_with(
            &fixture.shell,
            &target,
            &input(json!({"path": "notes.txt"})),
            None,
            Some(guard),
        )
        .unwrap();
        assert_eq!(full.output, "one\ntwo\nthree");
        let touch = full.file_touch.expect("a guarded read leaves a record");
        assert_eq!(touch.path, key);
        let record = touch.read.expect("a read records what it saw");
        assert!(record.full, "a whole-file read vouches for the file");
        assert!(record.modified_ms > 0, "the remote clock was read");

        let ranged = read_with(
            &fixture.shell,
            &target,
            &input(json!({"path": "notes.txt", "start_line": 2, "end_line": 2})),
            None,
            Some(guard),
        )
        .unwrap();
        assert_eq!(ranged.output, "two");
        assert!(
            !ranged
                .file_touch
                .and_then(|touch| touch.read)
                .expect("record")
                .full,
            "a ranged read vouches for nothing"
        );

        let past_end = read_with(
            &fixture.shell,
            &target,
            &input(json!({"path": "notes.txt", "start_line": 40})),
            None,
            None,
        )
        .unwrap();
        assert_eq!(
            past_end.output,
            harness.profile.render(PromptKey::ToolReadRangeOutOfBounds, &[("total", "3")])
        );

        // Not UTF-8 is not a failure; a NUL says binary.
        let lossy = read_with(
            &fixture.shell,
            &target,
            &input(json!({"path": "latin.txt"})),
            None,
            Some(guard),
        )
        .unwrap();
        assert!(lossy.output.starts_with("a\u{fffd}\u{fffd}b"), "{}", lossy.output);
        assert!(lossy.output.contains("not valid UTF-8"), "{}", lossy.output);
        assert!(
            !lossy.file_touch.and_then(|touch| touch.read).expect("record").full,
            "a lossy decoding vouches for nothing"
        );
        let binary = read_with(
            &fixture.shell,
            &target,
            &input(json!({"path": "binary.bin"})),
            None,
            None,
        )
        .refusal();
        assert!(
            binary.starts_with("This tool cannot read binary files: binary.bin"),
            "{binary}"
        );

        let missing = read_with(
            &fixture.shell,
            &target,
            &input(json!({"path": "nope.txt"})),
            None,
            None,
        )
        .refusal();
        assert_eq!(missing, "No such file or directory: nope.txt");
    }

    #[test]
    fn write_creates_parents_and_is_gated_on_what_the_conversation_read() {
        let Some(fixture) = fixture() else { return };
        write_fixture_file(&fixture, "existing.txt", b"before\n");
        let harness = Harness::new(&fixture);
        let target = harness.target(Confinement::Workspace);
        let registry = FileReadRegistry::default();
        let guard = FileGuardContext {
            scope: ScopeRef {
                id: "c1",
                parent: None,
            },
            registry: &registry,
        };

        // A new file needs no prior read, and its parents are made on the way.
        let created = write_with(
            &fixture.shell,
            &target,
            &input(json!({"path": "made/up/new.txt", "content": "fresh\n"})),
            Some(guard),
        )
        .unwrap();
        assert!(created.diff.is_some(), "a created file still carries a diff");
        assert_eq!(
            std::fs::read_to_string(
                std::path::Path::new(&fixture.workspace).join("made/up/new.txt")
            )
            .unwrap(),
            "fresh\n"
        );

        // An existing file the conversation never read is refused.
        let refused = write_with(
            &fixture.shell,
            &target,
            &input(json!({"path": "existing.txt", "content": "after\n"})),
            Some(guard),
        )
        .refusal();
        assert_eq!(refused, crate::tool_executor::FILE_NOT_READ);

        read_with(
            &fixture.shell,
            &target,
            &input(json!({"path": "existing.txt"})),
            None,
            Some(guard),
        )
        .unwrap()
        .file_touch
        .map(|touch| {
            registry.record(guard.scope, touch.path, touch.read.expect("record"));
        })
        .expect("a guarded read hands back a record");

        let written = write_with(
            &fixture.shell,
            &target,
            &input(json!({"path": "existing.txt", "content": "after\n"})),
            Some(guard),
        )
        .unwrap();
        assert!(
            written
                .output
                .contains(harness.profile.text(PromptKey::ToolFileStateCurrent)),
            "{}",
            written.output
        );
        let key = record_key(
            &target.machine_key,
            &format!("{}/existing.txt", fixture.posix_root),
        );
        let record = registry.get(guard.scope, &key).expect("the write recorded");
        assert!(record.matches("after\n"), "the record holds what was written");
    }

    #[test]
    fn edit_applies_once_and_keeps_the_file_s_own_line_endings() {
        let Some(fixture) = fixture() else { return };
        write_fixture_file(&fixture, "crlf.txt", b"alpha\r\nbeta\r\n");
        let harness = Harness::new(&fixture);
        let target = harness.target(Confinement::Workspace);

        let edited = edit_with(
            &fixture.shell,
            &target,
            &input(json!({"path": "crlf.txt", "find": "beta", "replace": "gamma"})),
            None,
        )
        .unwrap();
        assert!(edited.diff.is_some());
        assert_eq!(
            std::fs::read(std::path::Path::new(&fixture.workspace).join("crlf.txt")).unwrap(),
            b"alpha\r\ngamma\r\n",
            "a CRLF file stays CRLF"
        );
        assert_eq!(
            edited.output,
            harness.profile.render(PromptKey::ToolEditDone, &[("path", "crlf.txt")]),
            "an unguarded edit adds no receipt note"
        );

        let missing = edit_with(
            &fixture.shell,
            &target,
            &input(json!({"path": "crlf.txt", "find": "nowhere", "replace": "x"})),
            None,
        )
        .refusal();
        assert_eq!(missing, "The exact text to replace was not found");

        let directory = edit_with(
            &fixture.shell,
            &target,
            &input(json!({"path": ".", "find": "a", "replace": "b"})),
            None,
        )
        .refusal();
        assert_eq!(directory, "edit target is not a file: .");
    }

    #[test]
    fn edit_replaces_every_occurrence_only_when_asked_to() {
        let Some(fixture) = fixture() else { return };
        write_fixture_file(&fixture, "many.txt", b"x = 1\r\nx = 2\r\n");
        let harness = Harness::new(&fixture);
        let target = harness.target(Confinement::Workspace);
        let file = std::path::Path::new(&fixture.workspace).join("many.txt");

        let ambiguous = edit_with(
            &fixture.shell,
            &target,
            &input(json!({"path": "many.txt", "find": "x", "replace": "y"})),
            None,
        )
        .refusal();
        assert!(
            ambiguous.starts_with("The search text occurs 2 times; edit requires exactly one match. "),
            "{ambiguous}"
        );
        assert!(
            ambiguous.ends_with("\n  line 1, col 1: x = 1\n  line 2, col 1: x = 2"),
            "{ambiguous}"
        );

        let same = edit_with(
            &fixture.shell,
            &target,
            &input(json!({"path": "many.txt", "find": "x", "replace": "x", "replace_all": true})),
            None,
        )
        .refusal();
        assert_eq!(same, EDIT_FIND_EQUALS_REPLACE);

        let edited = edit_with(
            &fixture.shell,
            &target,
            &input(json!({"path": "many.txt", "find": "x", "replace": "y", "replace_all": true})),
            None,
        )
        .unwrap();
        assert_eq!(std::fs::read(&file).unwrap(), b"y = 1\r\ny = 2\r\n");
        assert_eq!(
            edited.output,
            harness.profile.render(
                PromptKey::ToolEditDoneAll,
                &[("path", "many.txt"), ("count", "2")]
            )
        );

        // `replace_all` spelled as a string, as Claude Code also accepts it.
        let spelled = edit_with(
            &fixture.shell,
            &target,
            &input(json!({"path": "many.txt", "find": "y", "replace": "z", "replace_all": "true"})),
            None,
        )
        .unwrap();
        assert_eq!(std::fs::read(&file).unwrap(), b"z = 1\r\nz = 2\r\n");
        assert_eq!(
            spelled.output,
            harness.profile.render(
                PromptKey::ToolEditDoneAll,
                &[("path", "many.txt"), ("count", "2")]
            )
        );
    }

    /// As on the host leg: a file changed behind the model is refused whatever
    /// the edit would make of it, until the model reads it again.
    #[test]
    fn a_file_changed_behind_the_guard_is_refused_until_it_is_read_again() {
        let Some(fixture) = fixture() else { return };
        write_fixture_file(&fixture, "drift.txt", b"one\ntwo\n");
        write_fixture_file(&fixture, "rescue.txt", b"keep\nanchor\n");
        write_fixture_file(&fixture, "settled.txt", b"say hi\n");
        let harness = Harness::new(&fixture);
        let target = harness.target(Confinement::Workspace);
        let registry = FileReadRegistry::default();
        let guard = FileGuardContext {
            scope: ScopeRef {
                id: "c1",
                parent: None,
            },
            registry: &registry,
        };
        for name in ["drift.txt", "rescue.txt", "settled.txt"] {
            let touch = read_with(
                &fixture.shell,
                &target,
                &input(json!({ "path": name })),
                None,
                Some(guard),
            )
            .unwrap()
            .file_touch
            .expect("a guarded read hands back a record");
            registry.record(guard.scope, touch.path, touch.read.expect("record"));
        }

        // `stat` promises whole seconds, so the file has to land in a later one
        // for the change to be visible at all — which is exactly the window the
        // compare-and-swap fingerprint closes for everything finer than this.
        std::thread::sleep(Duration::from_millis(1_100));
        write_fixture_file(&fixture, "drift.txt", b"something else entirely\n");
        write_fixture_file(&fixture, "rescue.txt", b"rewritten\nanchor\n");
        write_fixture_file(&fixture, "settled.txt", "say “hi”\n".as_bytes());

        // The search text gone, still there, or the edit already made: all stale.
        for (name, find, replace) in [
            ("drift.txt", "two", "three"),
            ("rescue.txt", "anchor", "moored"),
            ("settled.txt", "say \"hi\"", "say “hi”"),
        ] {
            let refused = edit_with(
                &fixture.shell,
                &target,
                &input(json!({"path": name, "find": find, "replace": replace})),
                Some(guard),
            )
            .refusal();
            assert_eq!(refused, FILE_MODIFIED_SINCE_READ, "{name}");
        }
        let overwrite = write_with(
            &fixture.shell,
            &target,
            &input(json!({"path": "rescue.txt", "content": "blind\n"})),
            Some(guard),
        )
        .refusal();
        assert_eq!(overwrite, FILE_MODIFIED_SINCE_READ);
        assert_eq!(
            std::fs::read(std::path::Path::new(&fixture.workspace).join("rescue.txt")).unwrap(),
            b"rewritten\nanchor\n"
        );

        // A fresh read lets the edit through, and the model's copy is current.
        let touch = read_with(
            &fixture.shell,
            &target,
            &input(json!({ "path": "rescue.txt" })),
            None,
            Some(guard),
        )
        .unwrap()
        .file_touch
        .expect("a guarded read hands back a record");
        registry.record(guard.scope, touch.path, touch.read.expect("record"));
        edit_with(
            &fixture.shell,
            &target,
            &input(json!({"path": "rescue.txt", "find": "anchor", "replace": "moored"})),
            Some(guard),
        )
        .unwrap();
        let key = record_key(
            &target.machine_key,
            &format!("{}/rescue.txt", fixture.posix_root),
        );
        let record = registry.get(guard.scope, &key).expect("the edit recorded");
        assert!(record.in_model_context);
    }

    #[test]
    fn confinement_refuses_what_lies_outside_the_root_until_a_call_has_full_access() {
        let Some(fixture) = fixture() else { return };
        write_fixture_file(&fixture, "inside.txt", b"inside\n");
        // A sibling of the workspace root, inside the temporary directory that
        // is cleaned up with it.
        let outside = std::path::Path::new(&fixture.workspace)
            .parent()
            .expect("parent")
            .join("outside.txt");
        std::fs::write(&outside, b"outside\n").expect("outside file");
        let absolute = format!(
            "{}/outside.txt",
            fixture
                .posix_root
                .rsplit_once('/')
                .map(|(head, _)| head)
                .unwrap_or("")
        );

        let harness = Harness::new(&fixture);
        let confined = harness.target(Confinement::Workspace);
        for path in ["../outside.txt", absolute.as_str()] {
            let refused = read_with(
                &fixture.shell,
                &confined,
                &input(json!({ "path": path })),
                None,
                None,
            )
            .refusal();
            assert!(refused.contains("outside workspace 1"), "{refused}");
            assert!(refused.contains("full access"), "{refused}");
        }

        let free = harness.target(Confinement::Machine);
        for path in ["../outside.txt", absolute.as_str()] {
            let allowed = read_with(
                &fixture.shell,
                &free,
                &input(json!({ "path": path })),
                None,
                None,
            )
            .unwrap();
            assert_eq!(allowed.output, "outside", "{path}");
        }
    }

    /// A file the conversation's instruction files import counts as one of
    /// its workspaces' files: a confined call reaches it, by its canonical
    /// path, and nothing beside it.
    #[test]
    fn a_confined_call_reaches_an_imported_file_and_nothing_beside_it() {
        let Some(fixture) = fixture() else { return };
        let parent = std::path::Path::new(&fixture.workspace)
            .parent()
            .expect("parent")
            .to_path_buf();
        std::fs::write(parent.join("style.md"), b"imported\n").expect("imported file");
        std::fs::write(parent.join("beside.md"), b"beside\n").expect("sibling file");
        let posix_parent = fixture
            .posix_root
            .rsplit_once('/')
            .map(|(head, _)| head.to_owned())
            .unwrap_or_default();
        let imported = format!("{posix_parent}/style.md");

        let harness = Harness::new(&fixture);
        let mut confined = harness.target(Confinement::Workspace);
        confined.also = vec![imported.clone()];
        for path in [imported.as_str(), "../style.md"] {
            let read = read_with(&fixture.shell, &confined, &input(json!({ "path": path })), None, None)
                .unwrap();
            assert_eq!(read.output, "imported", "{path}");
        }
        let refused = read_with(
            &fixture.shell,
            &confined,
            &input(json!({ "path": format!("{posix_parent}/beside.md") })),
            None,
            None,
        )
        .refusal();
        assert!(refused.contains("outside workspace 1"), "{refused}");
    }

    #[test]
    fn an_imported_file_is_a_quoted_arm_of_the_confinement_test() {
        let set = workspace_set("/srv/app");
        let profile = PromptProfile::default();
        let cancel = CancelSignal::default();
        let mut confined = workspace(&set, &profile, &cancel, Confinement::Workspace);
        confined.also = vec!["/home/dev/it's $(here).md".to_owned()];
        let script = ls_script(&confined, ".", 1).unwrap();
        assert!(script.contains("'/home/dev/it'\\''s $(here).md') ;;"), "{script}");
        assert!(script.contains("exit 65"));
    }

    #[test]
    fn a_write_whose_fingerprint_no_longer_matches_is_refused_rather_than_applied() {
        let Some(fixture) = fixture() else { return };
        write_fixture_file(&fixture, "cas.txt", b"original\n");
        let harness = Harness::new(&fixture);
        let target = harness.target(Confinement::Workspace);

        // The real race — a writer between the two round trips — cannot be
        // injected from here, so the swap is run directly with the fingerprint
        // such a writer would have invalidated.
        let stale = cas_write_script(&target, "cas.txt", "1 2 3").unwrap();
        let answer = fixture
            .shell
            .run(&stale, Some(b"replaced\n"), FILE_TIMEOUT, &CancelSignal::default())
            .unwrap();
        assert_eq!(answer.status, Some(EXIT_CHANGED));
        assert_eq!(
            std::fs::read_to_string(std::path::Path::new(&fixture.workspace).join("cas.txt"))
                .unwrap(),
            "original\n",
            "a refused swap leaves the file alone"
        );

        // The same script with the fingerprint the probe actually took goes
        // through, and reports the time it left behind.
        let probe = probe_file(
            &fixture.shell,
            &target,
            "cas.txt",
            &ExitWording::new("cas.txt"),
        )
        .unwrap();
        assert_eq!(probe.state, ProbeState::File);
        let written = cas_write(
            &fixture.shell,
            &target,
            "cas.txt",
            &probe.fingerprint,
            b"replaced\n",
            &ExitWording::new("cas.txt"),
        )
        .unwrap();
        assert!(written > 0);
        assert_eq!(
            std::fs::read_to_string(std::path::Path::new(&fixture.workspace).join("cas.txt"))
                .unwrap(),
            "replaced\n"
        );

        // A file that was absent when probed but exists by the time the swap
        // runs is the same refusal from the other side.
        let absent = cas_write_script(&target, "later.txt", "absent").unwrap();
        write_fixture_file(&fixture, "later.txt", b"someone else\n");
        let answer = fixture
            .shell
            .run(&absent, Some(b"mine\n"), FILE_TIMEOUT, &CancelSignal::default())
            .unwrap();
        assert_eq!(answer.status, Some(EXIT_CHANGED));
    }

    /// The write goes through a temporary file and a rename, and the temporary
    /// starts out with the default mode. The script must hand the replaced
    /// file's mode to it first, or an edit turns an executable script into a
    /// plain file — and it must do so without `chmod --reference`, which is GNU
    /// only: the remote may be a Mac.
    ///
    /// The mode half needs a filesystem whose modes mean something. Git Bash on
    /// NTFS reports 644 for everything it cannot tell apart, so there that half
    /// is skipped (and said so); the content half runs everywhere.
    #[test]
    fn a_write_keeps_the_mode_of_the_file_it_replaces() {
        let Some(fixture) = fixture() else { return };
        let cancel = CancelSignal::default();
        let sh = |script: String| {
            let answer = fixture
                .shell
                .run(&script, None, FILE_TIMEOUT, &cancel)
                .expect("the shell runs");
            String::from_utf8_lossy(&answer.stdout).trim().to_owned()
        };
        let root = run_environment::sh_single_quote(&fixture.posix_root);
        // The same two spellings the script uses.
        let mode_of = |name: &str| {
            sh(format!(
                "cd -- {root} && (stat -c %a -- {name} 2>/dev/null || stat -f %Lp -- {name})",
                name = run_environment::sh_single_quote(name)
            ))
        };
        let modes_are_real = {
            write_fixture_file(&fixture, "mode-probe", b"x");
            sh(format!("cd -- {root} && chmod 751 mode-probe")); // prints nothing
            mode_of("mode-probe") == "751"
        };

        write_fixture_file(&fixture, "tool.sh", b"#!/bin/sh\necho old\n");
        write_fixture_file(&fixture, "secret.txt", b"old\n");
        sh(format!("cd -- {root} && chmod 755 tool.sh && chmod 600 secret.txt"));

        let harness = Harness::new(&fixture);
        let target = harness.target(Confinement::Workspace);
        for (name, content) in [("tool.sh", "#!/bin/sh\necho new\n"), ("secret.txt", "new\n")] {
            let probe = probe_file(&fixture.shell, &target, name, &ExitWording::new(name)).unwrap();
            cas_write(
                &fixture.shell,
                &target,
                name,
                &probe.fingerprint,
                content.as_bytes(),
                &ExitWording::new(name),
            )
            .unwrap();
            assert_eq!(
                std::fs::read_to_string(std::path::Path::new(&fixture.workspace).join(name))
                    .unwrap(),
                content,
                "{name} holds the new content"
            );
        }
        // A file that did not exist gets whatever a plain create gives, and
        // no temporary is left beside anything.
        cas_write(
            &fixture.shell,
            &target,
            "fresh.txt",
            "absent",
            b"first\n",
            &ExitWording::new("fresh.txt"),
        )
        .unwrap();
        let leftovers = sh(format!("cd -- {root} && ls -a | grep -c korat-write || true"));
        assert_eq!(leftovers, "0", "no temporary file is left behind");

        if !modes_are_real {
            eprintln!("skipped the mode half: this shell's filesystem does not keep modes");
            return;
        }
        assert_eq!(mode_of("tool.sh"), "755", "the executable bit survives the write");
        assert_eq!(mode_of("secret.txt"), "600", "a private file stays private");
        sh(format!("cd -- {root} && : > baseline.txt"));
        assert_eq!(
            mode_of("fresh.txt"),
            mode_of("baseline.txt"),
            "a new file is not given anybody's mode"
        );
    }

    /// Both spellings of `stat` are in the script, and neither is the
    /// GNU-only `chmod --reference`.
    #[test]
    fn the_write_script_reads_the_mode_in_both_gnu_and_bsd_spellings() {
        let set = workspace_set("/srv/app");
        let profile = PromptProfile::default();
        let cancel = CancelSignal::default();
        let target = workspace(&set, &profile, &cancel, Confinement::Workspace);
        let script = cas_write_script(&target, "tool.sh", "absent").unwrap();
        assert!(script.contains("stat -c %a"), "{script}");
        assert!(script.contains("stat -f %Lp"), "{script}");
        assert!(!script.contains("--reference"), "{script}");
        let keep = script.find("chmod \"$M\"").expect("the mode is applied");
        let rename = script.find("mv -f").expect("the swap");
        assert!(keep < rename, "the mode is set before the rename publishes the file");
    }

    // -- grep and read: modes, context, glob and big files, through bash -------

    /// What the host leg answers for the same call.
    fn host_leg(fixture: &Fixture, tool: &str, arguments: Value) -> String {
        let response = crate::tool_executor::execute(
            crate::model::ToolExecutionRequest {
                conversation_id: "conversation-test".into(),
                workspace_path: fixture.workspace.clone(),
                tool_name: tool.into(),
                input: input(arguments),
            },
            &crate::state::AppState::default(),
        );
        assert!(response.success, "{tool}: {}", response.output);
        response.output
    }

    /// Dates a fixture file `seconds` ago, on the clock both legs read.
    fn age(fixture: &Fixture, relative: &str, seconds: u64) {
        std::fs::OpenOptions::new()
            .write(true)
            .open(std::path::Path::new(&fixture.workspace).join(relative))
            .unwrap()
            .set_modified(std::time::SystemTime::now() - Duration::from_secs(seconds))
            .unwrap();
    }

    fn search_fixture(fixture: &Fixture) {
        write_fixture_file(fixture, "src/a.rs", b"one\nfn needle() {}\nthree\nfour\nfive\nsix\nseven\nlet needle = 1;\nnine\n");
        write_fixture_file(fixture, "src/deep/b.rs", b"Needle in a haystack\nand a needle\n");
        write_fixture_file(fixture, "docs/c.md", b"# notes\nthe needle is here\n");
        write_fixture_file(fixture, "top.rs", b"needle\n");
        write_fixture_file(fixture, "my file.rs", b"first\nneedle with space\nlast\n");
        write_fixture_file(fixture, "a-3-b.txt", b"x\nneedle in a dashed name\ny\n");
        write_fixture_file(fixture, "none.txt", b"nothing here\n");
        for (name, seconds) in [
            ("src/a.rs", 900),
            ("src/deep/b.rs", 800),
            ("docs/c.md", 700),
            ("top.rs", 600),
            ("my file.rs", 500),
            ("a-3-b.txt", 400),
            ("none.txt", 100),
        ] {
            age(fixture, name, seconds);
        }
    }

    fn every_mode_agrees(fixture: &Fixture) {
        let harness = Harness::new(fixture);
        let target = harness.target(Confinement::Workspace);
        let cases = [
            json!({"pattern": "needle"}),
            json!({"pattern": "needle", "case_sensitive": false}),
            json!({"pattern": "needle", "output_mode": "content"}),
            json!({"pattern": "needle", "output_mode": "content", "context": 1}),
            json!({"pattern": "needle", "output_mode": "content", "context": 2, "case_sensitive": false}),
            json!({"pattern": "needle", "output_mode": "content", "before": 1}),
            json!({"pattern": "needle", "output_mode": "content", "after": 3, "limit": 3}),
            json!({"pattern": "needle", "output_mode": "content", "context": 1, "limit": 2, "offset": 2}),
            json!({"pattern": "needle", "output_mode": "count"}),
            json!({"pattern": "needle", "output_mode": "count", "limit": 2, "offset": 1}),
            json!({"pattern": "needle", "limit": 3}),
            json!({"pattern": "needle", "limit": 3, "offset": 3}),
            json!({"pattern": "needle", "offset": 40}),
            json!({"pattern": "needle", "glob": "*.rs"}),
            json!({"pattern": "needle", "glob": "src/**/*.rs", "output_mode": "content"}),
            json!({"pattern": "needle", "glob": "*.{md,txt}", "output_mode": "count"}),
            json!({"pattern": "needle", "glob": "my file.rs", "output_mode": "content", "context": 1}),
            json!({"pattern": "needle", "glob": "a-3-*", "output_mode": "content", "context": 1}),
            json!({"pattern": "needle", "glob": "*.zig"}),
            json!({"pattern": "needle", "path": "src", "glob": "deep/*.rs", "output_mode": "content"}),
            json!({"pattern": "needle", "path": "src/a.rs", "glob": "*.zig", "output_mode": "content"}),
            // A pattern its translation can only widen: lines come back to be
            // checked, and the files' dates by a second trip.
            json!({"pattern": r"ne\w+le"}),
            json!({"pattern": r"ne\w+le", "output_mode": "count"}),
            json!({"pattern": r"ne\w+le", "glob": "*.rs", "output_mode": "content", "context": 1}),
        ];
        for arguments in cases {
            let remote = grep_with(&fixture.shell, &target, &input(arguments.clone())).unwrap();
            assert_eq!(remote, host_leg(fixture, "grep", arguments.clone()), "{arguments}");
        }
        let widened = crate::remote_regex::translate(r"ne\w+le", true).unwrap();
        assert!(
            !(widened.pcre_exact && widened.ere_exact),
            "the pattern is meant to need the host's check"
        );
        // The shapes themselves.
        let listed = grep_with(&fixture.shell, &target, &input(json!({"pattern": "needle"}))).unwrap();
        assert_eq!(
            listed,
            "a-3-b.txt\nmy file.rs\ntop.rs\ndocs/c.md\nsrc/deep/b.rs\nsrc/a.rs",
            "newest first"
        );
        let counted = grep_with(
            &fixture.shell,
            &target,
            &input(json!({"pattern": "needle", "output_mode": "count"})),
        )
        .unwrap();
        assert!(counted.starts_with("a-3-b.txt:1\ndocs/c.md:1\nmy file.rs:1\nsrc/a.rs:2\nsrc/deep/b.rs:1\ntop.rs:1\n"), "{counted}");
        assert!(counted.ends_with("Total: 7 matching line(s) in 6 file(s)."), "{counted}");
        let context = grep_with(
            &fixture.shell,
            &target,
            &input(json!({"pattern": "fn needle", "output_mode": "content", "context": 1, "glob": "src/*.rs"})),
        )
        .unwrap();
        assert_eq!(context, "src/a.rs-1-one\nsrc/a.rs:2:fn needle() {}\nsrc/a.rs-3-three");
    }

    #[test]
    fn every_grep_mode_answers_alike_on_both_legs_in_a_plain_directory() {
        let Some(fixture) = fixture() else { return };
        search_fixture(&fixture);
        every_mode_agrees(&fixture);
    }

    #[test]
    fn every_grep_mode_answers_alike_on_both_legs_in_a_git_work_tree() {
        let Some(fixture) = fixture() else { return };
        if crate::environment_tools::resolve_on_path("git").is_none() {
            return;
        }
        let status = Command::new("git")
            .args(["init", "-q"])
            .current_dir(&fixture.workspace)
            .status()
            .unwrap();
        assert!(status.success());
        write_fixture_file(&fixture, ".gitignore", b"ignored/\n");
        write_fixture_file(&fixture, "ignored/z.rs", b"needle\n");
        search_fixture(&fixture);
        age(&fixture, ".gitignore", 1000);
        every_mode_agrees(&fixture);
    }

    /// Every file `grep` is shown is regular and text, whatever its size; a link
    /// to a file outside and a binary file — however big — are passed over on
    /// both legs. A text file past 2 MiB is searched on both, in every mode.
    #[test]
    fn what_grep_passes_over_is_the_same_on_both_legs() {
        let Some(fixture) = fixture() else { return };
        write_fixture_file(&fixture, "ok.txt", b"needle\n");
        write_fixture_file(&fixture, "binary.bin", b"needle\0needle\n");
        // 4.2 MiB of text, the match we look for on its last line.
        let mut big = b"needle filler\n".repeat(300_000);
        big.extend_from_slice(b"needle tail-marker\n");
        write_fixture_file(&fixture, "big.txt", &big);
        // A binary file past 2 MiB: still binary, still passed over.
        let mut big_binary = b"MZ\x90\x00needle\n".to_vec();
        big_binary.extend_from_slice(&b"needle filler\n".repeat(300_000));
        write_fixture_file(&fixture, "big.bin", &big_binary);
        // Dated apart, so the newest-first listing has no tie to break.
        age(&fixture, "big.txt", 300);
        age(&fixture, "ok.txt", 100);
        age(&fixture, "binary.bin", 200);
        age(&fixture, "big.bin", 250);
        let harness = Harness::new(&fixture);
        let target = harness.target(Confinement::Workspace);
        for arguments in [
            json!({"pattern": "needle", "output_mode": "files_with_matches"}),
            json!({"pattern": "needle", "output_mode": "count"}),
            // The one match in `big.txt` that only a search of its whole length reaches.
            json!({"pattern": "tail-marker", "output_mode": "content", "context": 1}),
            json!({"pattern": "tail-marker", "output_mode": "count"}),
        ] {
            let remote = grep_with(&fixture.shell, &target, &input(arguments.clone())).unwrap();
            assert_eq!(remote, host_leg(&fixture, "grep", arguments.clone()), "{arguments}");
            assert!(remote.contains("big.txt"), "{arguments}: {remote}");
            assert!(!remote.contains("binary") && !remote.contains("big.bin"), "{arguments}: {remote}");
        }
        let listed = grep_with(
            &fixture.shell,
            &target,
            &input(json!({"pattern": "needle", "output_mode": "files_with_matches"})),
        )
        .unwrap();
        assert_eq!(listed, "ok.txt\nbig.txt");
        let tail = grep_with(
            &fixture.shell,
            &target,
            &input(json!({"pattern": "tail-marker", "output_mode": "content", "context": 1})),
        )
        .unwrap();
        assert_eq!(tail, "big.txt-300000-needle filler\nbig.txt:300001:needle tail-marker");
    }

    fn numbered_log(lines: usize) -> Vec<u8> {
        (1..=lines)
            .map(|n| format!("line {n:06} of the log\n"))
            .collect::<String>()
            .into_bytes()
    }

    #[test]
    fn a_remote_file_past_five_mebibytes_is_read_by_range_as_the_host_leg_reads_it() {
        let Some(fixture) = fixture() else { return };
        // 6 MiB: past what is sent whole, so the machine cuts the range out.
        let log = numbered_log(270_000);
        assert!(log.len() > MAX_IMAGE_ATTACHMENT_BYTES);
        write_fixture_file(&fixture, "big.log", &log);
        let harness = Harness::new(&fixture);
        let target = harness.target(Confinement::Workspace);
        let remote = |arguments: Value| {
            read_with(&fixture.shell, &target, &input(arguments), None, None).unwrap().output
        };
        for arguments in [
            json!({"path": "big.log"}),
            json!({"path": "big.log", "start_line": 150000, "end_line": 150002}),
            json!({"path": "big.log", "start_line": 269999}),
            json!({"path": "big.log", "start_line": 269999, "end_line": 270000}),
            json!({"path": "big.log", "start_line": 270001}),
            json!({"path": "big.log", "start_line": 100000, "end_line": 109000}),
            json!({"path": "big.log", "start_line": 2000, "end_line": 2000}),
        ] {
            assert_eq!(remote(arguments.clone()), host_leg(&fixture, "read", arguments.clone()), "{arguments}");
        }
        let head = remote(json!({"path": "big.log"}));
        assert!(head.ends_with("… showing lines 1–2000 of 270000. Continue with start_line=2001."), "{}", &head[head.len() - 90..]);

        // A file too big to count says so, and still reads by range.
        let uncounted = read_counting(
            &fixture.shell,
            &target,
            &input(json!({"path": "big.log", "start_line": 5})),
            None,
            None,
            1000,
        )
        .unwrap()
        .output;
        assert!(uncounted.starts_with("line 000005 of the log\n"), "{uncounted}");
        assert!(
            uncounted.ends_with("… showing lines 5–2004; the total line count was not computed because the file is large. Continue with start_line=2005."),
            "{}",
            &uncounted[uncounted.len() - 140..]
        );
        let past = read_counting(
            &fixture.shell,
            &target,
            &input(json!({"path": "big.log", "start_line": 300000})),
            None,
            None,
            1000,
        )
        .unwrap()
        .output;
        assert_eq!(past, "(The file has only 270000 lines, so the requested start_line is out of range)");
        let near_end = read_counting(
            &fixture.shell,
            &target,
            &input(json!({"path": "big.log", "start_line": 269999})),
            None,
            None,
            1000,
        )
        .unwrap()
        .output;
        assert_eq!(near_end, "line 269999 of the log\nline 270000 of the log");

        // Nothing it reads is a record `edit` could build on.
        let registry = FileReadRegistry::default();
        let guard = FileGuardContext {
            scope: ScopeRef {
                id: "c1",
                parent: None,
            },
            registry: &registry,
        };
        let outcome = read_with(&fixture.shell, &target, &input(json!({"path": "big.log"})), None, Some(guard)).unwrap();
        assert!(!outcome.file_touch.and_then(|touch| touch.read).expect("record").full);
    }

    #[test]
    fn a_remote_file_past_five_mebibytes_that_is_not_text_is_refused_for_what_it_is() {
        let Some(fixture) = fixture() else { return };
        let mut binary = b"MZ\x90\x00\x03\x00".to_vec();
        binary.resize(MAX_IMAGE_ATTACHMENT_BYTES + 1024, b'a');
        write_fixture_file(&fixture, "big.bin", &binary);
        let mut utf16 = vec![0xFF, 0xFE];
        utf16.resize(MAX_IMAGE_ATTACHMENT_BYTES + 1024, 0x61);
        write_fixture_file(&fixture, "big16.txt", &utf16);
        let mut image = b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR".to_vec();
        image.resize(MAX_IMAGE_ATTACHMENT_BYTES + 1024, 0);
        write_fixture_file(&fixture, "big.png", &image);
        let mut odd = numbered_log(270_000);
        odd.extend_from_slice(b"caf\xe9 \xff\xfe\n");
        write_fixture_file(&fixture, "big-latin.log", &odd);
        let harness = Harness::new(&fixture);
        let target = harness.target(Confinement::Workspace);
        let read = |path: &str, start: u64| {
            read_with(&fixture.shell, &target, &input(json!({"path": path, "start_line": start})), None, None)
        };
        let refused = read("big.bin", 1).refusal();
        assert!(refused.starts_with("This tool cannot read binary files: big.bin"), "{refused}");
        let refused = read("big16.txt", 1).refusal();
        assert!(refused.contains("UTF-16"), "{refused}");
        let refused = read("big.png", 1).refusal();
        assert_eq!(
            refused,
            format!("File exceeds the {} MiB limit", MAX_IMAGE_ATTACHMENT_BYTES / 1024 / 1024)
        );
        // Bytes that are not UTF-8 are text with replacements, as on the host.
        let lossy = read("big-latin.log", 270_001).unwrap().output;
        assert!(lossy.starts_with("caf\u{fffd} \u{fffd}\u{fffd}"), "{lossy}");
        assert!(lossy.contains("not valid UTF-8"), "{lossy}");
    }

    #[test]
    fn a_line_longer_than_a_slice_is_cut_not_refused_on_a_remote_big_file() {
        let Some(fixture) = fixture() else { return };
        let mut text = b"first\n".to_vec();
        text.extend_from_slice(&vec![b'z'; 6 * 1024 * 1024]);
        text.extend_from_slice(b"\nlast\n");
        write_fixture_file(&fixture, "wide.txt", &text);
        let harness = Harness::new(&fixture);
        let target = harness.target(Confinement::Workspace);
        let head = read_with(&fixture.shell, &target, &input(json!({"path": "wide.txt"})), None, None)
            .unwrap()
            .output;
        assert!(head.starts_with("first\n"), "{}", &head[..20]);
        assert!(head.contains("… showing lines 1–1 of 3"), "{}", &head[head.len() - 100..]);
        let wide = read_with(&fixture.shell, &target, &input(json!({"path": "wide.txt", "start_line": 2, "end_line": 2})), None, None)
            .unwrap()
            .output;
        assert!(wide.len() < read_text::READ_MAX_BYTES, "{}", wide.len());
        assert!(wide.starts_with("zzzz") && wide.contains("[line cut:"), "{}", &wide[wide.len() - 80..]);
        let last = read_with(&fixture.shell, &target, &input(json!({"path": "wide.txt", "start_line": 3})), None, None)
            .unwrap()
            .output;
        assert_eq!(last, "last");
    }
}
