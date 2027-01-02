use super::*;
use crate::korat_memory::{
    create_document, edit_document, execute_tool, list_documents, read_document, remote_project_root,
    MemoryRoots, MemoryTierAccess,
};
use crate::prompt_profile::PromptProfile;
use crate::remote_files::tests::LocalBash;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

// -- answers ----------------------------------------------------------------

#[test]
fn the_beginnings_are_read_by_their_sizes() {
    let bytes = b"korat-memory 1\nready\na.md\n6\n# a\nE\nb.md\n0\nE\n";
    assert_eq!(
        parse_heads(bytes).unwrap(),
        Some(vec![("a.md".into(), b"# a\nE\n".to_vec()), ("b.md".into(), Vec::new())])
    );
    assert_eq!(parse_heads(b"korat-memory 1\nempty\nE\n").unwrap(), Some(Vec::new()));
    assert_eq!(parse_heads(b"korat-memory 1\noccupied\nE\n").unwrap(), None);
    assert!(parse_heads(&bytes[..bytes.len() - 2]).is_err());
    assert!(parse_heads(b"korat-memory 1\nready\na.md\n9\nshort").is_err());
    assert!(parse_heads(b"something else\n").is_err());
}

#[test]
fn every_operand_reaches_the_scripts_quoted() {
    let write = posix_write("it's.md", "17 2 3");
    assert!(write.contains("D=\"$M\"/'it'\\''s.md'"), "{write}");
    assert!(write.contains("FP='17 2 3'"), "{write}");
    for code in ["exit 67", "exit 69", "exit 70"] {
        assert!(write.contains(code), "{code}");
    }
    assert!(posix_read("a.md", 10).contains("exit 66"));
    assert!(posix_read("a.md", 10).contains("exit 68"));
    assert!(fingerprint_is_sane("1700000000 4294967295 12"));
    assert!(!fingerprint_is_sane("1'; rm -rf / #"));

    let ps = crate::remote_powershell::memory_write("C:/w/it's", "it\u{2019}s.md", "17 abc");
    assert!(ps.contains("Native-Path 'C:/w/it''s'"), "{ps}");
    assert!(ps.contains("'it\u{2019}\u{2019}s.md'"), "{ps}");
    assert!(ps.contains("$KoratExpected = '17 abc'"), "{ps}");
    for code in ["Quit 67", "Quit 69", "Quit 70"] {
        assert!(ps.contains(code), "{code}");
    }
    let ps = crate::remote_powershell::memory_read("C:/w", "a.md", 10);
    assert!(ps.contains("Quit 66") && ps.contains("Quit 68"), "{ps}");
    let ps = crate::remote_powershell::memory_heads("C:/w", 4096);
    for state in ["'occupied'", "'empty'", "'ready'", "'E'"] {
        assert!(ps.contains(&format!("Out-Line {state}")), "{state}");
    }
    assert!(ps.contains("$bytes.Length, 4096)"));
    let ps = crate::remote_powershell::memory_remove("C:/w", "a.md", "17 abc");
    assert!(ps.contains("-ne '17 abc'"), "{ps}");
}

/// PowerShell names ignore case: nothing a memory script adds may assign the
/// helpers' prologue variables in any spelling.
#[test]
fn the_powershell_memory_scripts_keep_clear_of_the_prologue_variables() {
    let assigned = regex::Regex::new(r"(?im)^\s*\$(c|t|root|req)\s*=").unwrap();
    for script in [
        crate::remote_powershell::memory_heads("C:/w", 10),
        crate::remote_powershell::memory_read("C:/w", "a.md", 10),
        crate::remote_powershell::memory_write("C:/w", "a.md", "absent"),
        crate::remote_powershell::memory_remove("C:/w", "a.md", "1 a"),
    ] {
        let body = &script[script.find("$KoratTier =").expect("prologue")..];
        assert!(!assigned.is_match(body), "{body}");
    }
}

// -- the scripts, for real --------------------------------------------------

/// A workspace on a machine played by a local POSIX shell.
struct Workspace {
    _directory: tempfile::TempDir,
    root: PathBuf,
}

impl Workspace {
    fn new() -> Self {
        let directory = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(directory.path()).unwrap().join("ws");
        std::fs::create_dir_all(&root).unwrap();
        Self {
            _directory: directory,
            root,
        }
    }

    fn place(&self, shell: Arc<dyn RemoteShell + Send + Sync>) -> RemoteMemoryPlace {
        RemoteMemoryPlace {
            shell,
            machine: "ssh:memory-test".into(),
            label: "memory-test".into(),
            root: self.root.to_string_lossy().into_owned(),
        }
    }

    fn memory(&self, name: &str) -> PathBuf {
        self.root.join(".korat/memory").join(name)
    }
}

fn bash() -> Option<Arc<dyn RemoteShell + Send + Sync>> {
    LocalBash::find().map(|shell| Arc::new(shell) as Arc<dyn RemoteShell + Send + Sync>)
}

#[test]
fn project_memory_on_another_machine_is_written_read_and_listed_there() {
    let Some(shell) = bash() else { return };
    let workspace = Workspace::new();
    let root = remote_project_root(workspace.place(shell.clone()));

    let created = create_document(&root, "build", "cargo test needs the env.", "build command").unwrap();
    assert_eq!(created.name, "build");
    assert_eq!(
        std::fs::read_to_string(workspace.memory("build.md")).unwrap(),
        "---\ndescription: build command\n---\n\ncargo test needs the env."
    );
    assert!(create_document(&root, "build", "again", "again")
        .unwrap_err()
        .contains("already exists"));

    edit_document(&root, "build", "needs the env", "needs the bundled env", "build command, edited").unwrap();
    assert_eq!(
        read_document(&root, "build").unwrap().content,
        "cargo test needs the bundled env."
    );
    // Another conversation of the same workspace shares it.
    let other = remote_project_root(workspace.place(shell));
    assert_eq!(listed(&other), [("build".to_owned(), "build command, edited".to_owned())]);

    let roots = MemoryRoots {
        global: None,
        projects: vec![crate::korat_memory::ProjectMemory {
            workspace: 1,
            path: "/srv/app".into(),
            root: other,
        }],
        access: MemoryTierAccess::ALL,
    };
    let profile = PromptProfile::default();
    let context = roots.render_context(&profile).unwrap();
    assert!(context.contains("- build — build command, edited\n"), "{context}");
    let input = serde_json::json!({ "name": "build" });
    assert_eq!(
        execute_tool(&roots, "read_project_memory", input.as_object().unwrap(), &profile).unwrap(),
        "cargo test needs the bundled env."
    );

    // A memory deleted on the machine leaves the context.
    std::fs::remove_file(workspace.memory("build.md")).unwrap();
    assert!(roots.render_context(&profile).is_none());
    assert!(read_document(roots.project().unwrap(), "build")
        .unwrap_err()
        .contains("No memory named build"));
}

fn listed(root: &crate::korat_memory::MemoryRoot) -> Vec<(String, String)> {
    list_documents(root).unwrap().into_iter().map(|memory| (memory.name, memory.description)).collect()
}

/// Files somebody else put there: an empty one, one longer than what is read
/// of it, and names no memory has.
#[test]
fn every_file_in_the_folder_is_listed_from_its_beginning() {
    let Some(shell) = bash() else { return };
    let workspace = Workspace::new();
    let root = remote_project_root(workspace.place(shell));
    assert!(listed(&root).is_empty());
    std::fs::create_dir_all(workspace.root.join(".korat/memory/folder.md")).unwrap();
    assert!(listed(&root).is_empty());
    let long = "字".repeat(4000);
    for (name, text) in [
        ("b c.md", format!("---\ndescription: 长的\n---\n\n{long}")),
        ("a.md", String::new()),
        ("E.md", "E\n".to_owned()),
        ("it's.md", "---\nname: x\ndescription: 'quoted: here'\n---\nbody".to_owned()),
        ("notes.txt", "x".to_owned()),
        (".hidden.md", "x".to_owned()),
    ] {
        std::fs::write(workspace.memory(name), text).unwrap();
    }
    let pair = |name: &str, description: &str| (name.to_owned(), description.to_owned());
    assert_eq!(listed(&root), [pair("a", ""), pair("b c", "长的"), pair("E", ""), pair("it's", "quoted: here")]);
    assert_eq!(read_document(&root, "b c").unwrap().content, long);
}

/// The settings page's memory window over a workspace on another machine.
#[test]
fn a_person_opens_saves_renames_and_deletes_a_memory_on_another_machine() {
    use crate::korat_memory::{add_for_user, delete_for_user, open_for_user, save_for_user, TypedMemory};
    let Some(shell) = bash() else { return };
    let workspace = Workspace::new();
    let root = remote_project_root(workspace.place(shell));
    let typed = |name, description, content| TypedMemory { name, description, content };
    let names = || listed(&root).into_iter().map(|(name, _)| name).collect::<Vec<_>>();
    add_for_user(&root, "style", "how to write", "tabs").unwrap();
    add_for_user(&root, "build", "how to build", "cargo test").unwrap();
    assert!(add_for_user(&root, "build", "again", "again").is_err(), "taken");
    assert_eq!(names(), ["build", "style"]);

    let opened = open_for_user(&root, "build").unwrap();
    assert!(opened.path.ends_with("/ws/.korat/memory/build.md"), "{}", opened.path);
    let saved = save_for_user(&root, "build", &opened.fingerprint, typed("build", "how to build it", "cargo test --all")).unwrap();
    assert_eq!((saved.description.as_str(), saved.content.as_str()), ("how to build it", "cargo test --all"));
    // The text from before the save is no longer what is there.
    assert!(save_for_user(&root, "build", &opened.fingerprint, typed("build", "old", "old")).is_err());
    assert!(save_for_user(&root, "build", &opened.fingerprint, typed("other", "old", "old")).is_err());
    assert!(delete_for_user(&root, "build", &opened.fingerprint).is_err());

    assert!(save_for_user(&root, "build", &saved.fingerprint, typed("style", "x", "x")).is_err(), "taken");
    assert_eq!(names(), ["build", "style"]);
    let moved = save_for_user(&root, "build", &saved.fingerprint, typed("tests", "how to test", "cargo test")).unwrap();
    assert_eq!(names(), ["style", "tests"]);

    delete_for_user(&root, "tests", &moved.fingerprint).unwrap();
    assert!(!workspace.memory("tests.md").exists());
    assert_eq!(names(), ["style"]);
    delete_for_user(&root, "tests", &moved.fingerprint).expect("gone already");
}

/// Runs another writer's change just before the scripts that write `name`,
/// as many times as asked: a second Korat, or a person, at that moment.
struct Interfering {
    inner: Arc<dyn RemoteShell + Send + Sync>,
    name: &'static str,
    times: AtomicUsize,
    change: Box<dyn Fn() + Send + Sync>,
}

impl RemoteShell for Interfering {
    fn run(
        &self,
        script: &str,
        stdin: Option<&[u8]>,
        timeout: Duration,
        cancel: &CancelSignal,
    ) -> Result<RemoteCommandOutput, String> {
        let writes = script.contains(&format!("D=\"$M\"/'{}'", self.name)) && script.contains("FP=");
        if writes
            && self
                .times
                .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |left| left.checked_sub(1))
                .is_ok()
        {
            (self.change)();
        }
        self.inner.run(script, stdin, timeout, cancel)
    }
}

fn interfering(
    inner: Arc<dyn RemoteShell + Send + Sync>,
    name: &'static str,
    times: usize,
    change: impl Fn() + Send + Sync + 'static,
) -> Arc<dyn RemoteShell + Send + Sync> {
    Arc::new(Interfering {
        inner,
        name,
        times: AtomicUsize::new(times),
        change: Box::new(change),
    })
}

#[test]
fn a_memory_that_appeared_meanwhile_is_not_written_over() {
    let Some(shell) = bash() else { return };
    let workspace = Workspace::new();
    let document = workspace.memory("mine.md");
    let shell = interfering(shell, "mine.md", 1, move || {
        std::fs::create_dir_all(document.parent().unwrap()).unwrap();
        std::fs::write(&document, "theirs").unwrap();
    });
    let root = remote_project_root(workspace.place(shell));
    let error = create_document(&root, "mine", "two", "mine").unwrap_err();
    assert!(error.contains("already exists"), "{error}");
    assert_eq!(std::fs::read_to_string(workspace.memory("mine.md")).unwrap(), "theirs");
}

#[test]
fn an_edit_of_a_document_changed_since_it_was_read_is_refused() {
    let Some(shell) = bash() else { return };
    let workspace = Workspace::new();
    create_document(&remote_project_root(workspace.place(shell.clone())), "notes", "alpha beta", "notes").unwrap();
    let document = workspace.memory("notes.md");
    let shell = interfering(shell, "notes.md", 1, move || {
        std::fs::write(&document, "alpha beta, and a line someone added").unwrap();
    });
    let root = remote_project_root(workspace.place(shell));

    let error = edit_document(&root, "notes", "beta", "gamma", "notes").unwrap_err();
    assert!(error.contains("changed while it was being edited"), "{error}");
    assert_eq!(
        std::fs::read_to_string(workspace.memory("notes.md")).unwrap(),
        "alpha beta, and a line someone added"
    );
}

// A Unix symlink.
#[cfg(unix)]
#[test]
fn a_linked_memory_folder_is_refused_and_never_followed() {
    let Some(shell) = bash() else { return };
    let workspace = Workspace::new();
    let elsewhere = workspace.root.parent().unwrap().join("elsewhere");
    std::fs::create_dir_all(&elsewhere).unwrap();
    std::fs::create_dir_all(workspace.root.join(".korat")).unwrap();
    std::os::unix::fs::symlink(&elsewhere, workspace.root.join(".korat/memory")).unwrap();
    std::fs::write(elsewhere.join("x.md"), "outside").unwrap();
    let root = remote_project_root(workspace.place(shell));

    assert!(list_documents(&root).is_err());
    assert!(read_document(&root, "x").is_err());
    let error = create_document(&root, "y", "y", "y").unwrap_err();
    assert!(error.contains("occupied"), "{error}");
    assert!(!elsewhere.join("y.md").exists());
}
