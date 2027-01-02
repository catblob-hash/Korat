//! The windows that manage what is remembered: the list of what was kept on the left, the picked one on the right, to read, change or delete.
//!
//! A memory is what the Agent has of it: a name, a description and a content. Its file is named by the name and holds the other two.
//!
//! What is shown is what the folders hold: `~/.korat/agent`, or the `.korat` of each of the project's workspaces. They are read again and again
//! while the window is open, and nothing of them is kept anywhere else. The host reads and writes them, and refuses to write over a file that
//! changed since it was opened.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use fluent::el::rect_of;
use agent_client::doc::failure_message;
use agent_client::model::SshMachineConfig;
use agent_client::prelude::*;
use agent_ui_common::markdown::{markdown_content, MarkdownOptions};
use agent_ui_common::path_text::path_text;
use serde::Deserialize;

use crate::catalog::machine_icon;
use crate::logic::{parse_capability_workspace_key, workspace_location_title, workspace_machine_label, CapabilityWorkspace};
use crate::ops::{invoke_ui, invoke_ui_to_show};
use crate::widgets::*;

const WIDTH: f32 = 880.0;
const HEIGHT: f32 = 600.0;
const LIST_W: f32 = 270.0;
/// The description's field, which grows with what is typed.
const DESCRIPTION_H: f32 = 30.0;
const DESCRIPTION_MAX: f32 = 84.0;

/// How often a folder is read while the window is open: one on this computer, and one behind a connection.
const HERE: Duration = Duration::from_secs(2);
const AWAY: Duration = Duration::from_secs(10);

#[derive(Clone, Debug, Default, Deserialize)]
struct Listed {
    name: String,
    description: String,
}

#[derive(Clone, Debug, Default, Deserialize)]
struct Listing {
    folder: String,
    documents: Vec<Listed>,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
struct Opened {
    name: String,
    description: String,
    content: String,
    path: String,
    fingerprint: String,
}

/// A document: the workspace it is in (`None` is the global level) and its name.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Place {
    workspace: Option<String>,
    name: String,
}

/// What the window does next, once nothing typed would be lost by it.
#[derive(Clone)]
enum Goal {
    Close,
    Open(Place),
    /// A new document in a level.
    Add(Option<String>),
    /// Back from typing to reading.
    Read,
}

/// A level's folder as it was last read.
#[derive(Default)]
struct Level {
    listing: Option<Result<Listing, String>>,
    read_at: Option<Instant>,
    /// The reading on its way, by its number; an answer to an earlier one says nothing any more.
    reading: Option<u64>,
}

#[derive(Clone, Default, PartialEq)]
struct Edit {
    name: String,
    description: String,
    content: String,
}

#[derive(Default)]
struct Window {
    scope: String,
    levels: HashMap<Option<String>, Level>,
    readings: u64,
    picked: Option<Place>,
    /// The picked document, once it is read.
    read: Option<Result<Opened, String>>,
    /// The level a new document is being written for; what is typed is in `edit`.
    adding: Option<Option<String>>,
    edit: Option<Edit>,
    /// A save or a delete is on its way.
    busy: bool,
    /// Asked for while something typed is not saved.
    waiting: Option<Goal>,
    deleting: bool,
}

impl Window {
    fn dirty(&self) -> bool {
        match (&self.edit, &self.read) {
            (Some(edit), _) if self.adding.is_some() => *edit != Edit::default(),
            (Some(edit), Some(Ok(read))) => edit.name != read.name || edit.description != read.description || edit.content != read.content,
            _ => false,
        }
    }

    fn listing(&self, workspace: &Option<String>) -> Option<&Result<Listing, String>> {
        self.levels.get(workspace)?.listing.as_ref()
    }
}

/// One memory window: the global level alone, or the project's workspaces one under another.
pub struct MemoryWindow {
    pub scope: String,
    /// `None` manages the global level.
    pub workspaces: Option<Vec<CapabilityWorkspace>>,
    pub ssh_machines: Vec<SshMachineConfig>,
    pub on_close: Rc<dyn Fn(&mut App)>,
}

/// The button that opens a window, in the row of the switch it belongs to.
pub fn manage_key(scope: &str, project: bool) -> (&'static str, String, bool) {
    ("memory-manage", scope.to_owned(), project)
}

/// A document's row in the list.
pub fn memory_row_key(scope: &str, workspace: Option<&str>, name: &str) -> (&'static str, String, Option<String>, String) {
    ("memory-row", scope.to_owned(), workspace.map(str::to_owned), name.to_owned())
}

/// The row that adds a document to a level.
pub fn memory_add_key(scope: &str, workspace: Option<&str>) -> (&'static str, String, Option<String>) {
    ("memory-add", scope.to_owned(), workspace.map(str::to_owned))
}

/// The buttons and fields beside the list: `edit`, `delete`, `cancel`, `save`, `keep`, `discard`, `name`, `description`, `content`.
pub fn memory_part_key(scope: &str, part: &'static str) -> (&'static str, String, &'static str) {
    ("memory-part", scope.to_owned(), part)
}

/// What the window's own keys, its close button's and its delete question's, are made of.
pub fn memory_window_key(scope: &str, project: bool) -> (&'static str, String, bool) {
    ("memory-window", scope.to_owned(), project)
}

/// Where a level is, for the host: the machine and the folder, or nothing for the global one.
fn location(workspace: &Option<String>) -> Value {
    workspace.as_deref().map_or(Value::Null, |key| {
        let (machine, path) = parse_capability_workspace_key(key);
        json!({ "machine": machine, "path": path })
    })
}

/// Reads the levels that were not read for a while, and drops those the project no longer has.
fn watch(app: &mut App, st: &Local<Window>, levels: &[(Option<String>, Duration)]) {
    let due: Vec<_> = st.update(|w| {
        w.levels.retain(|key, _| levels.iter().any(|(k, _)| k == key));
        let here = |w: &Window, key: &Option<String>| w.levels.contains_key(key) || levels.iter().any(|(k, _)| k == key);
        if w.picked.as_ref().is_some_and(|p| !here(w, &p.workspace)) {
            (w.picked, w.read) = (None, None);
            w.edit = w.edit.take().filter(|_| w.adding.is_some());
        }
        if w.adding.as_ref().is_some_and(|key| !here(w, key)) {
            (w.adding, w.edit) = (None, None);
        }
        levels.iter().filter(|(key, every)| w.levels.get(key).is_none_or(|l| l.reading.is_none() && l.read_at.is_none_or(|at| at.elapsed() >= *every))).cloned().collect()
    });
    for (key, every) in due {
        list(app, st, key, every);
    }
}

fn list(app: &mut App, st: &Local<Window>, workspace: Option<String>, every: Duration) {
    let number = st.update(|w| {
        w.readings += 1;
        w.levels.entry(workspace.clone()).or_default().reading = Some(w.readings);
        w.readings
    });
    // (the window opens with what this computer has to say)
    let to_show = every == HERE && st.with(|w| w.listing(&workspace).is_none());
    let (st, key) = (st.clone(), workspace.clone());
    let args = json!({ "workspace": location(&workspace) });
    let done = move |app: &mut App, result: Result<Listing, String>| {
        let next = st.update(|w| {
            let level = w.levels.get_mut(&key).filter(|l| l.reading == Some(number))?;
            (level.reading, level.read_at) = (None, Some(Instant::now()));
            let before = level.listing.replace(result.map_err(|reason| failure_message(&reason, t("无法读取记忆", "Could not read the memory"))));
            let names = |l: &Option<Result<Listing, String>>| l.as_ref().and_then(|l| l.as_ref().ok()).map(|l| l.documents.iter().map(|d| d.name.clone()).collect::<Vec<_>>());
            let now = names(&level.listing)?;
            if w.edit.is_some() || w.busy {
                return None;
            }
            match &w.picked {
                None => now.first().map(|name| Place { workspace: key.clone(), name: name.clone() }),
                Some(picked) if picked.workspace != key => None,
                Some(picked) if now.contains(&picked.name) => Some(picked.clone()),
                // It is gone: what took its place in the list, or the last one.
                Some(picked) => {
                    let at = names(&before).and_then(|b| b.iter().position(|name| *name == picked.name)).unwrap_or(0);
                    let next = now.get(at).or(now.last()).map(|name| Place { workspace: key.clone(), name: name.clone() });
                    // Nothing is left there: another workspace's.
                    let next = next.or_else(|| w.levels.iter().filter_map(|(k, l)| Some(Place { workspace: k.clone(), name: names(&l.listing)?.into_iter().next()? })).min_by(|a, b| a.workspace.cmp(&b.workspace)));
                    if next.is_none() {
                        (w.picked, w.read) = (None, None);
                    }
                    next
                }
            }
        });
        app.set_timer(every, |_| repaint());
        if let Some(place) = next {
            read(app, &st, place);
        }
    };
    if to_show { invoke_ui_to_show(app, "list_memories", args, done) } else { invoke_ui(app, "list_memories", args, done) }
}

/// Reads a level again now, whenever it was read last.
fn again(st: &Local<Window>, workspace: &Option<String>) {
    st.update(|w| {
        if let Some(level) = w.levels.get_mut(workspace) {
            (level.reading, level.read_at) = (None, None);
        }
    });
    repaint();
}

fn open(app: &mut App, st: &Local<Window>, place: Place) {
    st.update(|w| {
        w.edit = None;
        w.adding = None;
        w.waiting = None;
    });
    read(app, st, place);
}

/// Shows a document as it is in its folder. The one shown stays until this one is read, so that the page does not blink.
fn read(app: &mut App, st: &Local<Window>, place: Place) {
    // (the first one comes with the window; a later one takes the place of the one shown, once it is read)
    let here = place.workspace.as_deref().is_none_or(|key| parse_capability_workspace_key(key).0.is_none());
    let to_show = here && st.with(|w| w.read.is_none());
    st.update(|w| w.picked = Some(place.clone()));
    let st = st.clone();
    let args = json!({ "workspace": location(&place.workspace), "name": place.name });
    let done = move |_: &mut App, result: Result<Opened, String>| {
        st.update(|w| {
            if w.picked.as_ref() == Some(&place) && w.edit.is_none() && !w.busy {
                w.read = Some(result.map_err(|reason| failure_message(&reason, t("无法读取这条记忆", "Could not read this memory"))));
            }
        });
    };
    if to_show { invoke_ui_to_show(app, "open_memory", args, done) } else { invoke_ui(app, "open_memory", args, done) }
}

fn act(app: &mut App, st: &Local<Window>, on_close: &Rc<dyn Fn(&mut App)>, goal: Goal) {
    match goal {
        Goal::Close => on_close(app),
        Goal::Open(place) => open(app, st, place),
        Goal::Add(level) => {
            let scope = st.update(|w| {
                w.adding = Some(level);
                w.edit = Some(Edit::default());
                w.waiting = None;
                w.scope.clone()
            });
            focus_request(("field", memory_part_key(&scope, "name")));
        }
        Goal::Read => st.update(|w| {
            w.edit = None;
            w.adding = None;
            w.waiting = None;
        }),
    }
}

/// Does it, or asks first when something typed would go with it.
fn go(app: &mut App, st: &Local<Window>, on_close: &Rc<dyn Fn(&mut App)>, goal: Goal) {
    // (a save or a delete on its way says itself how it ended)
    if st.with(|w| w.busy) {
        return;
    }
    if st.with(Window::dirty) {
        st.update(|w| w.waiting = Some(goal));
    } else {
        act(app, st, on_close, goal);
    }
}

fn save(app: &mut App, st: &Local<Window>) {
    // Where it goes, by which command, and what with it.
    let ready = st.with(|w| {
        let edit = w.edit.clone().filter(|_| !w.busy)?;
        if let Some(level) = &w.adding {
            return Some((level.clone(), "add_memory", json!({ "workspace": location(level), "name": edit.name, "description": edit.description, "content": edit.content })));
        }
        let (Some(place), Some(Ok(read))) = (&w.picked, &w.read) else { return None };
        Some((place.workspace.clone(), "save_memory", json!({ "workspace": location(&place.workspace), "name": place.name, "fingerprint": read.fingerprint, "newName": edit.name, "description": edit.description, "content": edit.content })))
    });
    let Some((workspace, command, args)) = ready else { return };
    if !st.with(Window::dirty) {
        st.update(|w| w.edit = None);
        return;
    }
    st.update(|w| {
        w.busy = true;
        w.waiting = None;
    });
    let st = st.clone();
    invoke_ui::<Opened>(app, command, args, move |_, result| {
        let saved = st.update(|w| {
            w.busy = false;
            match result {
                Ok(opened) => {
                    w.picked = Some(Place { workspace: workspace.clone(), name: opened.name.clone() });
                    w.read = Some(Ok(opened));
                    w.adding = None;
                    w.edit = None;
                    true
                }
                Err(reason) => {
                    fail(failure_message(&reason, t("无法保存这条记忆", "Could not save this memory")));
                    false
                }
            }
        });
        if saved {
            again(&st, &workspace);
        }
    });
}

fn delete(app: &mut App, st: &Local<Window>) {
    let ready = st.with(|w| match (&w.picked, &w.read) {
        (Some(place), Some(Ok(read))) if !w.busy => Some((place.clone(), read.fingerprint.clone())),
        _ => None,
    });
    st.update(|w| w.deleting = false);
    let Some((place, fingerprint)) = ready else { return };
    st.update(|w| {
        w.busy = true;
    });
    let st = st.clone();
    invoke_ui::<Value>(app, "delete_memory", json!({ "workspace": location(&place.workspace), "name": place.name, "fingerprint": fingerprint }), move |_, result| {
        // (what is left, and so what is shown next, the list says when it is read again)
        st.update(|w| {
            w.busy = false;
            match result {
                Ok(_) => w.read = None,
                Err(reason) => fail(failure_message(&reason, t("无法删除这条记忆", "Could not delete this memory"))),
            }
        });
        again(&st, &place.workspace);
    });
}

impl MemoryWindow {
    pub fn view(self, app: &mut App) -> E {
        let t_ = theme();
        let Self { scope, workspaces, ssh_machines, on_close } = self;
        let project = workspaces.is_some();
        let key = memory_window_key(&scope, project);
        let st = use_state(key.clone(), || Window { scope: scope.clone(), ..Window::default() });
        let read_from: Vec<(Option<String>, Duration)> = match &workspaces {
            Some(all) => all.iter().map(|w| (Some(w.key.clone()), if w.machine.is_some() { AWAY } else { HERE })).collect(),
            None => vec![(None, HERE)],
        };
        watch(app, &st, &read_from);

        let height = HEIGHT.min(window_size().1 - 48.0).max(320.0);
        let levels = match &workspaces {
            Some(all) => all.iter().map(|w| level_part(&scope, &st, &on_close, Some(w), &ssh_machines)).collect(),
            None => vec![level_part(&scope, &st, &on_close, None, &ssh_machines)],
        };
        let rail = col().key(("memory-list", scope.as_str(), project)).w(LIST_W).shrink0().min_h(0.0).scroll_y().px(9.0).py(9.0).gap(12.0).border_right(t_.divider).children(levels);
        let detail = col().flex1().min_w(0.0).min_h(0.0).children(self::detail(app, &scope, &st, &on_close));

        let folder = if project { String::new() } else { st.with(|w| w.listing(&None).and_then(|l| l.as_ref().ok()).map(|l| l.folder.clone())).unwrap_or_default() };
        let title = if project { t("项目记忆", "Project memory") } else { t("全局记忆", "Global memory") };
        let close: Rc<dyn Fn(&mut App)> = {
            let (st, on_close) = (st.clone(), on_close.clone());
            Rc::new(move |app: &mut App| go(app, &st, &on_close, Goal::Close))
        };
        let window = conv_sheet(key.clone(), WIDTH, title, close).about(folder).filled(height).child([row().w_full().flex1().min_h(0.0).child(rail).child(detail)]).build();

        let asked = st.with(|w| match &w.read {
            Some(Ok(read)) if w.deleting && w.edit.is_none() => Some(read.clone()),
            _ => None,
        });
        let question = asked.map(|read| {
            let (no, yes) = (st.clone(), st.clone());
            delete_dialog(key, &read.name, &read.path, t("之后的对话都不会再记得它。", "Later conversations will no longer remember it."), Rc::new(move |_| no.update(|w| w.deleting = false)), Rc::new(move |app| delete(app, &yes)))
        });
        col().child(window).child(question)
    }
}

/// One level of the list: a workspace under its own heading, or the global level, which the window's name says already.
fn level_part(scope: &str, st: &Local<Window>, on_close: &Rc<dyn Fn(&mut App)>, workspace: Option<&CapabilityWorkspace>, ssh_machines: &[SshMachineConfig]) -> E {
    let t_ = theme();
    let key = workspace.map(|w| w.key.clone());
    let heading = workspace.map(|w| {
        say(&w.path);
        let machine = workspace_machine_label(w.machine.as_ref(), ssh_machines);
        let location = workspace_location_title(&w.path, w.machine.as_ref(), ssh_machines);
        row()
            .items_center()
            .gap(6.0)
            .h(24.0)
            .px(9.0)
            .shrink0()
            .child(icon(machine_icon(w.machine.as_ref()), 13.0).color(t_.text_secondary).shrink0())
            .child(path_text(("memory-path", scope, w.key.as_str()), w.path.clone(), CAPTION_STRONG, t_.text_secondary).min_w(0.0).full_text(location))
            .child(machine.map(|m| {
                say(&m);
                text(m).ty(FINE).color(t_.text_tertiary).nowrap().shrink0()
            }))
    });
    let (listing, picked, adding) = st.with(|w| (w.listing(&key).cloned(), w.picked.clone().filter(|_| w.adding.is_none()), w.adding.as_ref() == Some(&key)));
    let line = |active: bool, goal: Goal| {
        let (st, on_close) = (st.clone(), on_close.clone());
        row()
            .items_center()
            .gap(7.0)
            .h(30.0)
            .px(9.0)
            .radius(6.0)
            .shrink0()
            .when(active, |e| e.bg(t_.subtle_pressed).aria_current(AriaCurrent::True))
            .hover_bg(t_.subtle_hover)
            .on_click(move |app: &mut App| go(app, &st, &on_close, goal.clone()))
    };
    let add = {
        let color = if adding { t_.text_primary } else { t_.text_secondary };
        let words = t("添加记忆", "Add a memory");
        say(words);
        line(adding, Goal::Add(key.clone())).key(memory_add_key(scope, key.as_deref())).child(icon("Plus", 13.0).color(color).shrink0()).child(text(words).ty(CAPTION).color(color).nowrap())
    };
    let note = |words: E| row().px(9.0).min_h(24.0).items_center().child(words);
    let rows: Vec<E> = match listing {
        None => Vec::new(),
        Some(Err(reason)) => vec![note(small(reason))],
        Some(Ok(listing)) if listing.documents.is_empty() => vec![note(small(t("还没有记忆", "Nothing remembered yet")))],
        Some(Ok(listing)) => listing
            .documents
            .into_iter()
            .map(|document| {
                let active = picked.as_ref().is_some_and(|p| p.workspace == key && p.name == document.name);
                let (name, description) = (document.name.clone(), document.description);
                say(&name);
                let about = (!description.is_empty()).then(|| {
                    say(&description);
                    text(description).ty(FINE).color(t_.text_tertiary).ellipsis().min_w(0.0)
                });
                let color = if active { t_.text_primary } else { t_.text_secondary };
                let place = Place { workspace: key.clone(), name: document.name.clone() };
                line(active, Goal::Open(place))
                    .h(if about.is_some() { 42.0 } else { 30.0 })
                    .key(memory_row_key(scope, key.as_deref(), &document.name))
                    .child(col().flex1().min_w(0.0).gap(1.0).child(text(name).ty(CAPTION).color(color).ellipsis().min_w(0.0)).child(about))
            })
            .collect(),
    };
    col().gap(2.0).min_w(0.0).child(heading).child(add).children(rows)
}

/// The picked document: its name, its description, what can be done with it, and its content. Or a new one, typed the same way.
fn detail(app: &mut App, scope: &str, st: &Local<Window>, on_close: &Rc<dyn Fn(&mut App)>) -> Option<E> {
    let t_ = theme();
    let page = || col().w_full().flex1().min_h(0.0).px(SHEET_X).pt(16.0).pb(SHEET_X).gap(6.0);
    let read = if st.with(|w| w.adding.is_some()) {
        Opened::default()
    } else {
        match st.with(|w| w.read.clone())? {
            Ok(read) => read,
            Err(reason) => return Some(page().child(small(reason).role(Role::Alert))),
        }
    };
    let (edit, busy, waiting) = st.with(|w| (w.edit.clone(), w.busy, w.waiting.is_some()));
    let part = |id: &'static str| memory_part_key(scope, id);
    let field_of = |id: &'static str, value: &str, write: fn(&mut Edit, String)| {
        let st = st.clone();
        field(part(id), value.to_owned()).on_change(move |_: &mut App, v| {
            st.update(|w| {
                if let Some(edit) = &mut w.edit {
                    write(edit, v);
                }
                w.waiting = None;
            });
        })
    };

    let head = match &edit {
        Some(edit) => col()
            .gap(6.0)
            .child(field_of("name", &edit.name, |e, v| e.name = v).placeholder(t("名字", "Name")).build().aria_label(t("名字", "Name")))
            .child(field_of("description", &edit.description, |e, v| e.description = v).placeholder(t("描述：一句话说明记了什么", "Description: what it records, in one sentence")).multiline(DESCRIPTION_H, DESCRIPTION_MAX).build().aria_label(t("描述", "Description"))),
        None => {
            say(&read.name);
            say(&read.description);
            col()
                .gap(3.0)
                .child(text(read.name.clone()).ty(BODY_STRONG).selectable().role(Role::Heading).aria_level(3))
                .child((!read.description.is_empty()).then(|| text(read.description.clone()).ty(BODY_SMALL).color(t_.text_secondary).selectable()))
        }
    };

    let buttons = if waiting {
        let (keep, drop, on_close) = (st.clone(), st.clone(), on_close.clone());
        row()
            .child(label(t("有未保存的修改，要放弃吗？", "There are unsaved changes. Discard them?")).flex1().min_w(0.0))
            .child(btn(part("keep"), Look::Standard, t("继续编辑", "Keep editing")).on_click(move |_: &mut App| keep.update(|w| w.waiting = None)))
            .child(btn(part("discard"), Look::Danger, t("放弃", "Discard")).on_click(move |app: &mut App| {
                if let Some(goal) = drop.update(|w| w.waiting.take()) {
                    act(app, &drop, &on_close, goal);
                }
            }))
    } else if let Some(edit) = &edit {
        let (back, sv, on_close) = (st.clone(), st.clone(), on_close.clone());
        row()
            .child(btn(part("save"), Look::Accent, t("保存", "Save")).disabled(busy || edit.name.trim().is_empty() || edit.description.trim().is_empty()).on_click(move |app: &mut App| save(app, &sv)))
            .child(btn(part("cancel"), Look::Standard, t("取消", "Cancel")).disabled(busy).on_click(move |app: &mut App| go(app, &back, &on_close, Goal::Read)))
    } else {
        let (ed, de) = (st.clone(), st.clone());
        let start = Edit { name: read.name.clone(), description: read.description.clone(), content: read.content.clone() };
        let focus = part("content");
        row()
            .child(btn(part("edit"), Look::Standard, t("编辑", "Edit")).disabled(busy).on_click(move |_: &mut App| {
                ed.update(|w| {
                    w.edit = Some(start.clone());
                });
                focus_request(("field", focus.clone()));
            }))
            .child(btn(part("delete"), Look::Standard, t("删除", "Delete")).disabled(busy).on_click(move |_: &mut App| de.update(|w| w.deleting = true)))
    };

    // The same box holds the text whether it is read or typed.
    let well = part("well");
    let body = match &edit {
        Some(edit) => {
            // As tall as the box was drawn, which another line over it changes a frame later.
            let room = rect_of(well.clone()).map_or(200.0, |r| r.h);
            let drawn = use_state(("memory-room", scope), || room);
            if drawn.update(|d| std::mem::replace(d, room)) != room {
                repaint();
            }
            field_of("content", &edit.content, |e, v| e.content = v).placeholder(t("内容", "Content")).multiline(room, room).ty(MONO_SMALL).build().aria_label(t("内容", "Content"))
        }
        None => {
            let options = MarkdownOptions { single_dollar_math: app.doc.global_settings.appearance.single_dollar_math, ..MarkdownOptions::default() };
            col().key(("memory-body", scope, read.path.as_str())).w_full().flex1().min_h(0.0).scroll_y().bg(t_.control_fill).radius(t_.corner).field_box(false).px(14.0).py(12.0).child(markdown_content(("memory-text", scope, read.path.as_str()), &read.content, options))
        }
    };
    Some(
        page()
            .child(head)
            .child(buttons.items_center().gap(8.0).pt(4.0).pb(4.0))
            .child(col().key(well).w_full().flex1().min_h(0.0).child(body)),
    )
}

/// A memory switch's way to what it remembers.
pub fn manage_button(scope: &str, project: bool, open: &Local<Option<bool>>) -> E {
    let open = open.clone();
    let name = if project { t("管理项目记忆", "Manage project memory") } else { t("管理全局记忆", "Manage global memory") };
    btn(manage_key(scope, project), Look::Standard, t("管理", "Manage")).h(28.0).aria_label(name).on_click(move |_: &mut App| open.set(Some(project)))
}
