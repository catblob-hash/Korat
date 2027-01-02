//! Managing what is remembered through a real host: the two buttons of the memory page, the windows they open, and what happens to the files.

mod support;

use std::path::{Path, PathBuf};

use fluent::el::hash_key;
use agent_client::prelude::*;
use agent_settings_conv::logic::{capability_workspace_key, CapabilityWorkspace};
use agent_settings_conv::memory::{manage_key, memory_add_key, memory_part_key, memory_row_key, memory_window_key, MemoryWindow};
use agent_settings_conv::{conversation_settings_pane, Page};
use support::*;

const CONV: &str = "conv1";

fn view(app: &mut App) -> E {
    conversation_settings_pane(app).unwrap_or_else(|| div())
}

/// Memory files the way the model's tool leaves them.
fn remember(folder: &Path, memories: &[(&str, &str, &str)]) {
    std::fs::create_dir_all(folder).unwrap();
    for (name, description, content) in memories {
        std::fs::write(folder.join(format!("{name}.md")), file(description, content)).unwrap();
    }
}

fn file(description: &str, content: &str) -> String {
    format!("---\ndescription: {description}\n---\n\n{content}")
}

fn global(rig: &Rig) -> PathBuf {
    rig.home.join(".korat/agent/memory")
}

fn open(tag: &str) -> (Rig, App) {
    let (mut rig, mut app) = Rig::new(tag);
    init_live(&mut app);
    create_conversation(&mut app, CONV);
    rig.click(&mut app, &view, ("nav", CONV, Page::Memory));
    (rig, app)
}

fn wait_for(rig: &mut Rig, app: &mut App, words: &str) {
    let start = std::time::Instant::now();
    while !rig.shows_containing(words) {
        assert!(start.elapsed().as_secs() < 20, "waiting for {words:?}: {:?}", rig.said());
        std::thread::sleep(std::time::Duration::from_millis(5));
        rig.frame(app, &view);
    }
}

/// Name, description and content, as the Agent has them, by name; nothing about the file beyond that.
#[test]
fn the_window_shows_names_descriptions_and_contents() {
    let (mut rig, mut app) = open("memory-list");
    remember(&global(&rig), &[("style", "how to write", "# Style"), ("build", "how to build", "**Build**")]);
    std::fs::write(global(&rig).join("plain.md"), "by hand").unwrap();
    rig.click(&mut app, &view, manage_key(CONV, false));
    wait_for(&mut rig, &mut app, "编辑");
    let said = rig.said();
    let at = |words: &str| said.iter().position(|s| s == words).unwrap_or_else(|| panic!("{words}: {said:?}"));
    assert!(at("build") < at("how to build") && at("how to build") < at("plain") && at("plain") < at("style") && at("style") < at("how to write"), "{said:?}");
    assert_eq!(said.iter().filter(|s| *s == "how to build").count(), 2, "the first one is open: {said:?}");
    assert!(!said.iter().any(|s| s.contains(".md")), "{said:?}");

    rig.click(&mut app, &view, memory_row_key(CONV, None, "style"));
    rig.until(&mut app, &view, "the other", |_| shown("how to write"));
}

/// Whether the open memory is the one described so: the list says it once, the page beside it once more.
fn shown(description: &str) -> bool {
    agent_settings_conv::widgets::probe::said().iter().filter(|s| *s == description).count() == 2
}

fn opened(rig: &mut Rig, app: &mut App, description: &'static str) {
    rig.until(app, &view, description, move |_| shown(description));
}

#[test]
fn an_edit_is_written_to_the_file() {
    let (mut rig, mut app) = open("memory-edit");
    remember(&global(&rig), &[("a", "first", "one"), ("b", "second", "two")]);
    rig.click(&mut app, &view, manage_key(CONV, false));
    opened(&mut rig, &mut app, "first");
    rig.click(&mut app, &view, memory_part_key(CONV, "edit"));
    rig.replace_in(&mut app, &view, memory_part_key(CONV, "description"), "the first");
    rig.replace_in(&mut app, &view, memory_part_key(CONV, "content"), "one and a half");
    rig.click(&mut app, &view, memory_part_key(CONV, "save"));
    opened(&mut rig, &mut app, "the first");
    assert_eq!(std::fs::read_to_string(global(&rig).join("a.md")).unwrap(), file("the first", "one and a half"));
    assert_eq!(std::fs::read_to_string(global(&rig).join("b.md")).unwrap(), file("second", "two"));

    // Its name is the file's.
    rig.click(&mut app, &view, memory_part_key(CONV, "edit"));
    rig.replace_in(&mut app, &view, memory_part_key(CONV, "name"), "b");
    rig.click(&mut app, &view, memory_part_key(CONV, "save"));
    wait_for(&mut rig, &mut app, "已经有叫 b 的记忆了");
    rig.replace_in(&mut app, &view, memory_part_key(CONV, "name"), "z");
    rig.click(&mut app, &view, memory_part_key(CONV, "save"));
    let row = memory_row_key(CONV, None, "z");
    rig.until(&mut app, &view, "its row", move |_| fluent::el::rect_of(row.clone()).is_some());
    opened(&mut rig, &mut app, "the first");
    assert!(!global(&rig).join("a.md").exists());
    assert_eq!(std::fs::read_to_string(global(&rig).join("z.md")).unwrap(), file("the first", "one and a half"));
    assert_eq!(std::fs::read_dir(global(&rig)).unwrap().count(), 2);
}

/// The model may write to a memory while someone edits it here: what it wrote stands, and what was typed is still there.
#[test]
fn a_file_changed_since_it_was_opened_is_not_written_over() {
    let (mut rig, mut app) = open("memory-conflict");
    remember(&global(&rig), &[("a", "first", "one")]);
    rig.click(&mut app, &view, manage_key(CONV, false));
    opened(&mut rig, &mut app, "first");
    rig.click(&mut app, &view, memory_part_key(CONV, "edit"));
    rig.replace_in(&mut app, &view, memory_part_key(CONV, "content"), "mine");
    std::fs::write(global(&rig).join("a.md"), "the model's").unwrap();
    rig.click(&mut app, &view, memory_part_key(CONV, "save"));
    wait_for(&mut rig, &mut app, "在别处改过了");
    assert_eq!(std::fs::read_to_string(global(&rig).join("a.md")).unwrap(), "the model's");
    assert!(rig.exists(memory_part_key(CONV, "save")), "still being edited");
}

/// A new memory is a file under the name typed; nothing is written before it is saved.
#[test]
fn a_memory_is_added_from_the_list() {
    let (mut rig, mut app) = open("memory-add");
    rig.click(&mut app, &view, manage_key(CONV, false));
    wait_for(&mut rig, &mut app, "还没有记忆");
    rig.click(&mut app, &view, memory_add_key(CONV, None));
    assert!(!global(&rig).exists(), "nothing before it is saved");
    rig.click(&mut app, &view, memory_part_key(CONV, "cancel"));
    assert!(!rig.exists(memory_part_key(CONV, "save")));

    rig.click(&mut app, &view, memory_add_key(CONV, None));
    rig.replace_in(&mut app, &view, memory_part_key(CONV, "content"), "**数字**");
    rig.replace_in(&mut app, &view, memory_part_key(CONV, "description"), "答复里写数字");
    rig.click(&mut app, &view, memory_part_key(CONV, "save"));
    assert!(!global(&rig).exists(), "it needs a name");
    rig.replace_in(&mut app, &view, memory_part_key(CONV, "name"), "数/字");
    rig.click(&mut app, &view, memory_part_key(CONV, "save"));
    wait_for(&mut rig, &mut app, "名字要能当文件名");
    rig.replace_in(&mut app, &view, memory_part_key(CONV, "name"), "数字");
    rig.click(&mut app, &view, memory_part_key(CONV, "save"));
    opened(&mut rig, &mut app, "答复里写数字");
    assert_eq!(std::fs::read_to_string(global(&rig).join("数字.md")).unwrap(), file("答复里写数字", "**数字**"));

    // Typed and not saved: asked about, like an edit.
    rig.click(&mut app, &view, memory_add_key(CONV, None));
    rig.replace_in(&mut app, &view, memory_part_key(CONV, "content"), "另一条");
    rig.click(&mut app, &view, memory_row_key(CONV, None, "数字"));
    assert!(rig.shows_containing("要放弃吗"), "{:?}", rig.said());
    rig.click(&mut app, &view, memory_part_key(CONV, "discard"));
    assert!(rig.exists(memory_part_key(CONV, "edit")));
    assert_eq!(std::fs::read_dir(global(&rig)).unwrap().count(), 1);
}

/// The window keeps nothing: what changes in the folder is there in the open window, and in the next one opened.
#[test]
fn the_folder_is_all_there_is() {
    let (mut rig, mut app) = open("memory-stateless");
    remember(&global(&rig), &[("a", "first", "one")]);
    rig.click(&mut app, &view, manage_key(CONV, false));
    opened(&mut rig, &mut app, "first");
    remember(&global(&rig), &[("b", "second", "two"), ("a", "first again", "one more")]);
    opened(&mut rig, &mut app, "first again");
    wait_for(&mut rig, &mut app, "second");
    std::fs::remove_file(global(&rig).join("a.md")).unwrap();
    opened(&mut rig, &mut app, "second");
    assert!(!rig.exists(memory_row_key(CONV, None, "a")));

    rig.click(&mut app, &view, Sheet::<App>::close_key(memory_window_key(CONV, false)));
    std::fs::remove_dir_all(global(&rig)).unwrap();
    rig.click(&mut app, &view, manage_key(CONV, false));
    assert!(!rig.exists(memory_row_key(CONV, None, "b")), "nothing from the last time");
    wait_for(&mut rig, &mut app, "还没有记忆");
}

/// The project's window is about the project's workspaces: a folder this conversation alone works in is not one of them.
#[test]
fn a_folder_attached_to_the_conversation_is_not_the_projects() {
    let (mut rig, mut app) = open("memory-attached");
    let attached = rig.dir.join("attached");
    remember(&attached.join(".korat/memory"), &[("x", "of the attached one", "x")]);
    remember(&rig.project.join(".korat/memory"), &[("p", "of the project", "p")]);
    let entry = agent_client::model::AttachedWorkspace { machine: None, path: attached.to_string_lossy().into_owned() };
    app.doc.workspaces.iter_mut().flat_map(|w| w.conversations.iter_mut()).filter(|c| c.id == CONV).for_each(|c| c.attached_workspaces = vec![entry.clone()]);
    rig.click(&mut app, &view, manage_key(CONV, true));
    wait_for(&mut rig, &mut app, "of the project");
    assert!(!rig.shows(attached.to_str().unwrap()), "{:?}", rig.said());
    assert!(!rig.shows("of the attached one"));
}

#[test]
fn leaving_an_unsaved_edit_asks_first() {
    let (mut rig, mut app) = open("memory-leave");
    remember(&global(&rig), &[("a", "first", "one"), ("b", "second", "two")]);
    rig.click(&mut app, &view, manage_key(CONV, false));
    opened(&mut rig, &mut app, "first");
    let close = Sheet::<App>::close_key(memory_window_key(CONV, false));

    // Nothing typed: nothing to ask.
    rig.click(&mut app, &view, memory_part_key(CONV, "edit"));
    rig.click(&mut app, &view, memory_part_key(CONV, "cancel"));
    assert!(rig.exists(memory_part_key(CONV, "edit")));

    rig.click(&mut app, &view, memory_part_key(CONV, "edit"));
    rig.replace_in(&mut app, &view, memory_part_key(CONV, "content"), "typed");
    rig.click(&mut app, &view, close);
    assert!(rig.shows_containing("要放弃吗"), "{:?}", rig.said());
    rig.click(&mut app, &view, memory_part_key(CONV, "keep"));
    assert!(rig.exists(memory_part_key(CONV, "save")));

    rig.click(&mut app, &view, memory_row_key(CONV, None, "b"));
    assert!(rig.shows_containing("要放弃吗"));
    rig.click(&mut app, &view, memory_part_key(CONV, "discard"));
    opened(&mut rig, &mut app, "second");
    assert_eq!(std::fs::read_to_string(global(&rig).join("a.md")).unwrap(), file("first", "one"));

    rig.click(&mut app, &view, close);
    assert!(!rig.exists(memory_row_key(CONV, None, "a")), "closed");
}

#[test]
fn deleting_asks_and_then_shows_what_took_its_place() {
    let (mut rig, mut app) = open("memory-delete");
    remember(&global(&rig), &[("a", "first", "one"), ("b", "second", "two")]);
    rig.click(&mut app, &view, manage_key(CONV, false));
    opened(&mut rig, &mut app, "first");
    let question = hash_key(memory_window_key(CONV, false));
    rig.click(&mut app, &view, memory_part_key(CONV, "delete"));
    assert!(rig.shows("删除「a」？"), "{:?}", rig.said());
    rig.click(&mut app, &view, ("delete-cancel", question));
    assert!(global(&rig).join("a.md").is_file());

    rig.click(&mut app, &view, memory_part_key(CONV, "delete"));
    rig.click(&mut app, &view, ("delete-confirm", question));
    opened(&mut rig, &mut app, "second");
    assert!(!global(&rig).join("a.md").exists());

    rig.click(&mut app, &view, memory_part_key(CONV, "delete"));
    rig.click(&mut app, &view, ("delete-confirm", question));
    wait_for(&mut rig, &mut app, "还没有记忆");
    assert!(!rig.exists(memory_part_key(CONV, "edit")), "nothing picked");
}

/// A project's memory is what every one of its workspaces keeps in its own `.korat`: each is a part of the list, and an edit goes back to the one it came from.
#[test]
fn the_project_window_lists_each_workspace_apart() {
    let seeded = seed("memory-project");
    let paths = [seeded.project.clone(), seeded.dir.join("second"), seeded.dir.join("empty")];
    let second = paths[1].clone();
    remember(&paths[0].join(".korat/memory"), &[("notes", "of the first", "1")]);
    remember(&second.join(".korat/memory"), &[("notes", "of the second", "2")]);
    std::fs::create_dir_all(&paths[2]).unwrap();
    let (mut rig, mut app) = Rig::open(seeded);
    init_live(&mut app);
    let workspaces: Vec<CapabilityWorkspace> = paths
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let path = p.to_string_lossy().into_owned();
            CapabilityWorkspace { number: i + 1, key: capability_workspace_key(None, &path), machine: None, path }
        })
        .collect();
    let keys: Vec<String> = workspaces.iter().map(|w| w.key.clone()).collect();
    let window = move |app: &mut App| -> E { MemoryWindow { scope: "w".into(), workspaces: Some(workspaces.clone()), ssh_machines: Vec::new(), on_close: Rc::new(|_| {}) }.view(app) };
    rig.until(&mut app, &window, "both lists", |_| {
        let said = agent_settings_conv::widgets::probe::said();
        ["of the first", "of the second", "还没有记忆"].iter().all(|w| said.iter().any(|s| s == w))
    });
    for path in &paths {
        assert!(rig.shows(path.to_str().unwrap()), "{:?}", rig.said());
    }

    rig.click(&mut app, &window, memory_row_key("w", Some(&keys[1]), "notes"));
    rig.until(&mut app, &window, "the second's", |_| shown("of the second"));
    rig.click(&mut app, &window, memory_part_key("w", "edit"));
    rig.replace_in(&mut app, &window, memory_part_key("w", "content"), "22");
    rig.click(&mut app, &window, memory_part_key("w", "save"));
    let edit = memory_part_key("w", "edit");
    rig.until(&mut app, &window, "the save", move |_| fluent::el::rect_of(edit.clone()).is_some());
    assert_eq!(std::fs::read_to_string(second.join(".korat/memory/notes.md")).unwrap(), file("of the second", "22"));
    assert_eq!(std::fs::read_to_string(rig.project.join(".korat/memory/notes.md")).unwrap(), file("of the first", "1"));

    // A new one goes where its row is.
    rig.click(&mut app, &window, memory_add_key("w", Some(&keys[2])));
    rig.replace_in(&mut app, &window, memory_part_key("w", "name"), "third");
    rig.replace_in(&mut app, &window, memory_part_key("w", "description"), "of the third");
    rig.click(&mut app, &window, memory_part_key("w", "save"));
    let row = memory_row_key("w", Some(&keys[2]), "third");
    rig.until(&mut app, &window, "its row", move |_| fluent::el::rect_of(row.clone()).is_some());
    assert!(paths[2].join(".korat/memory/third.md").is_file());
    assert!(!paths[0].join(".korat/memory/third.md").exists());
}

#[test]
fn a_project_has_its_button_and_a_draft_without_one_does_not() {
    let (mut rig, mut app) = open("memory-buttons");
    rig.frame(&mut app, &view);
    assert!(rig.exists(manage_key(CONV, false)));
    assert!(rig.exists(manage_key(CONV, true)));
    rig.click(&mut app, &view, manage_key(CONV, true));
    wait_for(&mut rig, &mut app, "还没有记忆");
    assert!(rig.shows("项目记忆"));
    assert!(rig.shows(rig.project.to_str().unwrap()), "{:?}", rig.said());
}

#[test]
#[ignore = "draws pictures"]
fn pictures() {
    let out = PathBuf::from(std::env::var("KORAT_SHOTS").expect("KORAT_SHOTS"));
    std::fs::create_dir_all(&out).unwrap();
    let (mut rig, mut app) = open("memory-shots");
    let body = "用户要的是**直接的数字**，不要“大约”。\n\n**为什么：** 上次的报告只写了“快了不少”，没法比较。\n\n**怎么做：**\n\n- 每个结论带上测的是什么、测了几次\n- 时间用毫秒，写到整数\n\n```bash\ncargo test --workspace\n```\n\n相关：[[measure-first]]\n";
    let many: Vec<(String, String)> = (0..22).map(|i| (format!("note-{i}"), format!("第 {i} 条：构建前先看磁盘剩余空间，不够时先问再清理"))).collect();
    let mut documents: Vec<(&str, &str, &str)> = many.iter().map(|(n, d)| (n.as_str(), d.as_str(), "x")).collect();
    documents.push(("0-numbers", "报告里写测出来的数字，并说明测的是什么；不要用“快了不少”这种说法", body));
    remember(&global(&rig), &documents);
    remember(&rig.project.join(".korat/memory"), &[("notes", "这个仓库的测试分四份跑", body), ("style", "提交信息用英文", "x")]);
    rig.shot(&mut app, &view, &out.join("memory-page.png"));
    rig.click(&mut app, &view, manage_key(CONV, false));
    opened(&mut rig, &mut app, "报告里写测出来的数字，并说明测的是什么；不要用“快了不少”这种说法");
    rig.shot(&mut app, &view, &out.join("memory-global.png"));
    rig.click(&mut app, &view, memory_part_key(CONV, "edit"));
    rig.shot(&mut app, &view, &out.join("memory-edit.png"));
    rig.type_into(&mut app, &view, memory_part_key(CONV, "content"), "x");
    rig.click(&mut app, &view, Sheet::<App>::close_key(memory_window_key(CONV, false)));
    rig.shot(&mut app, &view, &out.join("memory-leave.png"));
    rig.click(&mut app, &view, memory_part_key(CONV, "discard"));
    rig.click(&mut app, &view, manage_key(CONV, true));
    opened(&mut rig, &mut app, "这个仓库的测试分四份跑");
    rig.shot(&mut app, &view, &out.join("memory-project.png"));
    rig.click(&mut app, &view, memory_part_key(CONV, "delete"));
    rig.shot(&mut app, &view, &out.join("memory-delete.png"));
    rig.click(&mut app, &view, ("delete-cancel", hash_key(memory_window_key(CONV, true))));
    let key = capability_workspace_key(None, rig.project.to_str().unwrap());
    rig.click(&mut app, &view, memory_add_key(CONV, Some(&key)));
    rig.shot(&mut app, &view, &out.join("memory-add.png"));
}
