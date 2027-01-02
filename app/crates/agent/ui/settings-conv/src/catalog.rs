//! `CatalogRow.tsx` and `CapabilitySelectionPage` from `ConversationSettingsPages.tsx`: one line per catalog entry, and the one page every
//! catalog of named things is drawn on.
//!
//! The catalogs differ only in what they are called and which of them a run can lock, so they share one page rather than near-copies.
//! Entries are read from the global `~/.korat/agent` and from each workspace, so the page is divided that way, and a conversation uses the union.

use std::collections::{HashMap, HashSet};

use agent_client::model::{ResourceDescriptor, ResourceSource, RunTarget, SshMachineConfig, UnreadableLevel};
use agent_client::prelude::*;
use agent_client::reach::name_in_id;
use agent_ui_common::popover_menu::open_menu_at;

use crate::lock::{lock_hint, LockTone};
use crate::logic::{catalog_order, parse_capability_workspace_key, reorder_ids, sort_by_order, workspace_location_title, workspace_machine_label, write_catalog_order, CapabilityWorkspace, OrderScope};
use crate::ops::McpProbeReport;
use crate::widgets::*;

// ---------------------------------------------------------------- rows

#[derive(Default)]
struct DragState {
    source: Option<String>,
    moved: bool,
    /// The row and whether the drop lands before it.
    target: Option<(String, bool)>,
    /// A drag never ends in a click: the release that finished one still counts as a click on the row it started on when it ends there. Nor does a press
    /// that began when the row did nothing: the one that ends the typing of its name.
    swallow_click: bool,
}

/// The drag-sort a catalog list is under. `list_id` must be unique among the lists on screen, because a preset's window mounts a second copy.
#[derive(Clone)]
pub struct CatalogSort {
    pub list_id: String,
    /// The row ids in their current visible order, for keyboard reordering and hit-testing a drop.
    pub ids: Rc<Vec<String>>,
    /// False while a search is on: adjacency means nothing then.
    pub enabled: bool,
    pub on_reorder: Rc<dyn Fn(&mut App, String, String, bool)>,
}

/// The ⋯ menu at the end of a catalog row, by the page's list and the entry: `popover_menu::trigger_key` of it opens the menu,
/// `popover_menu::row_key(it, action)` is an entry.
pub fn row_menu_key(list_id: &str, id: &str) -> (&'static str, String, String) {
    ("row-menu", list_id.to_owned(), id.to_owned())
}

pub fn catalog_row_key(list_id: &str, id: &str) -> u64 {
    hash_key(("catalog-row", list_id, id))
}

impl CatalogSort {
    fn state(&self) -> Local<DragState> {
        use_state(("catalog-drag", self.list_id.as_str()), DragState::default)
    }

    fn drop_target_at(&self, source: &str, y: f32) -> Option<(String, bool)> {
        for id in self.ids.iter() {
            if id == source {
                continue;
            }
            if let Some(r) = rect_of(catalog_row_key(&self.list_id, id))
                && y >= r.y
                && y < r.y + r.h
            {
                return Some((id.clone(), y < r.y + r.h / 2.0));
            }
        }
        None
    }

    /// A list row moved one place up (`-1`) or down (`1`) from the keyboard.
    pub fn move_by_keyboard(&self, app: &mut App, id: &str, direction: i32) {
        let Some(index) = self.ids.iter().position(|i| i == id) else { return };
        let Some(neighbour) = index.checked_add_signed(direction as isize).and_then(|i| self.ids.get(i)) else { return };
        (self.on_reorder)(app, id.to_owned(), neighbour.clone(), direction < 0);
    }
}

#[derive(Clone)]
pub struct Badge {
    pub text: String,
    pub warning: bool,
}

impl Badge {
    pub fn plain(text: impl Into<String>) -> Self {
        Self { text: text.into(), warning: false }
    }

    pub fn warning(text: impl Into<String>) -> Self {
        Self { text: text.into(), warning: true }
    }

    fn view(self) -> E {
        let t_ = theme();
        say(&self.text);
        row().px(4.0).py(1.0).radius(4.0).shrink0().when(self.warning, |e| e.bg(t_.caution_bg)).child(text(self.text).ty(FINE).nowrap().color(if self.warning { t_.caution } else { t_.text_tertiary }))
    }
}

/// A row that does one thing: a press anywhere on it but its ⋯ does it. What stands before its name ([`press_mark`]) only says so.
pub struct Press {
    /// What a press does, for a reader.
    pub label: String,
    /// Why it cannot be done now.
    pub held: Option<String>,
    pub run: Rc<dyn Fn(&mut App)>,
}

/// The arrow before a row whose press puts it into the conversation.
fn press_mark(held: bool) -> E {
    let t_ = theme();
    row().center().size(20.0, 20.0).shrink0().child(icon("CornerDownLeft", 13.0).color(if held { t_.text_disabled } else { t_.text_secondary }))
}

pub struct Toggle {
    /// One of a list where at most one is picked: a radio dot rather than a check box.
    pub radio: bool,
    pub label: String,
    pub on_toggle: Rc<dyn Fn(&mut App)>,
}

/// One line in a catalog: whether it is on leads as a check box, what it is called fills the middle, and what can be done to it waits behind
/// the ⋯ at the end. It is one line tall, so a path or a model binding rides `detail`, which only a reader says, as does what is wrong with it, and a
/// path also comes up on hover as `location`. The body is the drag handle; a row that is on or off (`toggle`), or does
/// something (`press`), takes a click too, and a drag never ends in one. A right click on it opens the ⋯ menu where the pointer is.
#[derive(Default)]
pub struct CatalogRow {
    pub id: Option<String>,
    pub name: String,
    pub detail: Option<String>,
    /// Where the entry lives, drawn while the pointer rests on its name.
    pub location: Option<String>,
    pub badge: Option<Badge>,
    pub icon: Option<&'static str>,
    /// Buttons drawn on the row itself, for the one thing a row is mostly there to do.
    pub actions: Vec<E>,
    /// Everything else that can be done to the entry, behind the ⋯.
    pub menu: Vec<RowAction>,
    /// The list the ⋯ is keyed by, where it is not the one the row is sorted in: a page divided into levels keys every row's menu by the page.
    pub menu_list: Option<String>,
    pub name_editor: Option<E>,
    pub on: bool,
    pub tone: Option<LockTone>,
    pub toggle: Option<Toggle>,
    pub press: Option<Press>,
    pub sort: Option<CatalogSort>,
    /// Identity for a row that cannot be arranged, so it can still be found.
    pub fallback_key: Option<String>,
}

impl CatalogRow {
    pub fn view(self) -> E {
        let t_ = theme();
        let sortable = self.id.is_some() && self.sort.as_ref().is_some_and(|s| s.enabled);
        let list_id = self.sort.as_ref().map_or("", |s| s.list_id.as_str()).to_owned();
        let id = self.id.clone().unwrap_or_else(|| self.fallback_key.clone().unwrap_or_else(|| self.name.clone()));
        let key = catalog_row_key(&list_id, &id);
        let mut reader_lines: Vec<String> = self.press.as_ref().and_then(|press| press.held.clone()).into_iter().collect();
        if let Some(d) = self.detail.filter(|d| !d.is_empty()) {
            reader_lines.push(d);
        }
        if sortable {
            let k = if cfg!(target_os = "macos") { "Option" } else { "Alt" };
            reader_lines.push(tf("拖动整行排序 · {key} + ↑/↓ 键盘排序", "Drag the row to reorder · {key} + ↑/↓ to reorder with the keyboard", &[("key", &k)]));
        }
        let picks = self.toggle.is_some();
        let radio = self.toggle.as_ref().is_some_and(|tg| tg.radio);
        let spoken: Arc<str> = Arc::from(self.toggle.as_ref().map(|tg| tg.label.as_str()).or(self.press.as_ref().map(|press| press.label.as_str())).unwrap_or(self.name.as_str()));
        say(&self.name);
        let mut el = row()
            .key(key)
            .items_center()
            .gap(8.0)
            .w_full()
            .min_h(30.0)
            .px(7.0)
            .radius(6.0)
            .shrink0()
            .min_w(0.0)
            .hover_bg(t_.subtle_hover)
            // A row on the move is one stop, the keyboard's way to arrange it. One that picks is a button whatever it holds beside its name.
            .when(picks || sortable || self.press.is_some(), |e| e.aria_label(spoken))
            .when(picks, |e| e.role(if radio { Role::RadioButton } else { Role::CheckBox }).aria_checked(self.on))
            .when(self.press.is_some(), |e| e.role(Role::Button))
            .when(sortable, |e| e.aria_keyshortcuts("Alt+ArrowUp Alt+ArrowDown"))
            .when(flashing(key), |e| e.bg(t_.selection));
        if !reader_lines.is_empty() {
            el = el.tip(reader_lines.join("\n"));
        }
        let press = self.press.as_ref().filter(|press| press.held.is_none()).map(|press| press.run.clone());
        let on_press = self.toggle.as_ref().map(|tg| tg.on_toggle.clone()).or(press);
        if let Some(sort) = self.sort.clone().filter(|_| sortable) {
            let drag = sort.state();
            // Drawn where a drop would land, so a reader can see it before letting go.
            if let Some((_, before)) = drag.with(|d| d.target.clone()).filter(|(t, _)| *t == id) {
                let line = div().absolute().left(0.0).right(0.0).h(2.0).bg(t_.accent).pass_through();
                el = el.child(if before { line.top(-1.0) } else { line.bottom(-1.0) });
            }
            if drag.with(|d| d.moved && d.source.as_deref() == Some(id.as_str())) {
                el = el.opacity(0.5);
            }
            let (source_id, moving) = (id.clone(), sort.clone());
            let drag_for_pointer = drag.clone();
            let idle = on_press.is_none();
            el = el.on_pointer(move |app: &mut App, e| match e.phase {
                Phase::Down => drag_for_pointer.set(DragState { source: Some(source_id.clone()), swallow_click: idle, ..DragState::default() }),
                Phase::Move => {
                    if e.dy.abs() < 4.0 && !drag_for_pointer.with(|d| d.moved) {
                        return;
                    }
                    let target = moving.drop_target_at(&source_id, e.y);
                    drag_for_pointer.update(|d| {
                        d.moved = true;
                        d.target = target;
                    });
                }
                Phase::Up => {
                    let (moved, idle, target) = drag_for_pointer.with(|d| (d.moved, d.swallow_click, d.target.clone()));
                    drag_for_pointer.set(DragState { swallow_click: moved || idle, ..DragState::default() });
                    if let (true, Some((target, before))) = (moved, target) {
                        (moving.on_reorder)(app, source_id.clone(), target, before);
                    }
                }
            });
            let (key_id, key_sort) = (id.clone(), sort.clone());
            el = el.focusable().on_key(move |app: &mut App, press| {
                if !press.alt || !matches!(press.key, Key::Up | Key::Down) {
                    return false;
                }
                key_sort.move_by_keyboard(app, &key_id, if press.key == Key::Up { -1 } else { 1 });
                true
            });
            let swallow = drag;
            if let Some(run) = on_press {
                el = el.on_click(move |app: &mut App| {
                    if swallow.with(|d| d.swallow_click) {
                        swallow.update(|d| d.swallow_click = false);
                        return;
                    }
                    run(app);
                });
            }
        } else if let Some(run) = on_press {
            el = el.on_click(move |app: &mut App| run(app));
        }
        // A field being typed in has nothing to add on hover, and the row's place doesn't belong over it.
        let location = self.location.filter(|_| self.name_editor.is_none());
        let name_view = self.name_editor.unwrap_or_else(|| text(self.name.clone()).ty(CAPTION).ellipsis().flex1().min_w(0.0));
        // A name cut short comes up with it, since the two share one place to rest on.
        let name_view = match location {
            Some(location) => name_view.cut_text(format!("{}\n{location}", self.name)).hover_text(location),
            None => name_view,
        };
        if picks {
            el = el.child(if radio { radio_glyph(self.on) } else { check_glyph(if self.on { Check::On } else { Check::Off }) });
        } else {
            el = el.child(self.press.as_ref().map(|press| press_mark(press.held.is_some())));
        }
        el = el
            .child(self.icon.map(|name| icon(name, 13.0).color(t_.text_secondary)))
            .child(name_view)
            .child(lock_mark(self.tone))
            .child(self.badge.map(Badge::view));
        if !self.actions.is_empty() {
            el = el.child(row().items_center().gap(2.0).shrink0().children(self.actions));
        }
        let menu = row_menu_key(&self.menu_list.unwrap_or(list_id), &id);
        let el = if self.menu.is_empty() {
            el
        } else {
            let menu = menu.clone();
            el.on_context_menu(move |_: &mut App, e| open_menu_at(menu.clone(), e.x, e.y))
        };
        el.child(row_menu(menu, &self.name, self.menu))
    }
}

/// The list every catalog page draws its rows into.
pub fn catalog_list(rows: Vec<E>) -> E {
    col().gap(1.0).min_w(0.0).children(rows)
}

// ---------------------------------------------------------------- the page

/// Which catalog a page lists.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CatalogKind {
    Skills,
    Mcp,
    Hooks,
    Agents,
    ToolDescriptions,
}

impl CatalogKind {
    pub fn icon(self) -> &'static str {
        match self {
            Self::Skills => "Box",
            Self::Mcp => "Blocks",
            Self::Hooks => "FolderCog",
            Self::Agents => "Bot",
            Self::ToolDescriptions => "ScrollText",
        }
    }

    /// The name the host's `reveal_capability_location` and the docs site know it by.
    pub fn wire(self) -> &'static str {
        match self {
            Self::Skills => "skills",
            Self::Mcp => "mcp",
            Self::Hooks => "hooks",
            Self::Agents => "agents",
            Self::ToolDescriptions => "toolDescriptions",
        }
    }

    fn order_scope(self) -> OrderScope {
        match self {
            Self::Skills => OrderScope::Skills,
            Self::Mcp => OrderScope::Mcp,
            Self::Hooks => OrderScope::Hooks,
            Self::Agents => OrderScope::Agents,
            Self::ToolDescriptions => OrderScope::ToolDescriptions,
        }
    }
}

/// What a connection test on an MCP row currently knows, held per id so a re-test replaces the last result.
#[derive(Clone, Debug, PartialEq)]
pub enum McpProbeState {
    Running,
    Ok { tool_count: usize, detail: String },
    Failed { detail: String },
}

pub type ResourceFn<R> = Rc<dyn Fn(&ResourceDescriptor) -> R>;

pub struct CapabilityPage {
    pub kind: CatalogKind,
    /// Unique among the lists on screen: the preset editor mounts a second copy.
    pub list_id: String,
    pub resources: Vec<ResourceDescriptor>,
    pub selected_ids: Vec<String>,
    /// At most one entry is selected; turning one on replaces the other.
    pub single: bool,
    /// How the conversation's lock draws a row.
    pub tone_of: Option<Rc<dyn Fn(&str, bool) -> Option<LockTone>>>,
    pub on_change: Rc<dyn Fn(&mut App, Vec<String>)>,
    /// Unticks a dangling selection past the lock: clearing it is never toned and never refused.
    pub on_untick_dangling: Option<Rc<dyn Fn(&mut App, String)>>,
    /// Removes the entry from the catalog itself, not merely from this conversation.
    pub on_delete: Option<Rc<dyn Fn(&mut App, ResourceDescriptor)>>,
    pub unreadable_levels: Vec<UnreadableLevel>,
    pub dangling_detail: Option<String>,
    pub selected_unavailable_detail: Option<String>,
    pub search_label: String,
    pub empty_title: String,
    /// Controls below the list for a policy over the whole catalog, drawn whether or not the catalog has anything in it.
    /// What adds to the list, at the end of its tools.
    pub add: Option<E>,
    pub footer: Option<E>,
    /// `None` is the preset editor, which points at no conversation and shows every workspace the catalog has entries of.
    pub workspaces: Option<Vec<CapabilityWorkspace>>,
    pub ssh_machines: Vec<SshMachineConfig>,
    pub on_rescan: Option<Rc<dyn Fn(&mut App)>>,
    pub on_reveal: Option<Rc<dyn Fn(&mut App, CatalogKind, Option<String>)>>,
    pub on_probe: Option<crate::ops::ProbeFn>,
    /// The entry's own entries in its ⋯ menu, before delete: edit, configure.
    pub row_actions: Option<ResourceFn<Vec<RowAction>>>,
    pub row_detail: Option<ResourceFn<Option<String>>>,
    pub row_badge: Option<ResourceFn<Option<Badge>>>,
}

pub(crate) fn machine_icon(machine: Option<&RunTarget>) -> &'static str {
    match machine {
        None => "Folder",
        Some(RunTarget::Wsl { .. }) => "SquareTerminal",
        Some(RunTarget::Ssh { .. }) => "Server",
    }
}

/// Unlike the toolbar's count, this reads the rows handed to it.
/// One section of a page: the global level or one workspace. Each is its own sortable list, so a row is only ever dragged among the rows of
/// the level it was read from.
fn capability_section(list_id: String, label: String, first: bool, heading: Vec<E>, ids: Rc<Vec<String>>, sortable: bool, on_reorder: Rc<dyn Fn(&mut App, String, String, bool)>, empty: Option<String>, rows: impl FnOnce(CatalogSort) -> Vec<E>) -> E {
    let sort = CatalogSort { list_id, ids: ids.clone(), enabled: sortable, on_reorder };
    col()
        .gap(3.0)
        .min_w(0.0)
        .when(!first, |e| e.pt(8.0).border_top_faded(theme().divider))
        .role(Role::Region)
        .aria_label(label)
        .child(row().items_center().gap(6.0).min_h(24.0).px(4.0).min_w(0.0).children(heading))
        .when(!ids.is_empty(), |e| e.child(catalog_list(rows(sort))))
        .child(if ids.is_empty() { empty.map(|s| small(s).px(4.0).pt(2.0)) } else { None })
}

impl CapabilityPage {
    /// The rows this conversation may select: the global level and each of its workspaces. Anything else belongs to a workspace this
    /// conversation does not have, so a selection of one shows as dangling, as the host treats it.
    fn scoped(&self) -> Vec<ResourceDescriptor> {
        match &self.workspaces {
            None => self.resources.clone(),
            Some(ws) => self.resources.iter().filter(|r| r.workspace_key.as_ref().is_none_or(|k| ws.iter().any(|w| w.key == *k))).cloned().collect(),
        }
    }

    /// The workspaces drawn as sections. The preset editor draws every workspace the catalog read something from, or tried to.
    fn sections(&self) -> Vec<CapabilityWorkspace> {
        if let Some(ws) = &self.workspaces {
            return ws.clone();
        }
        let mut seen = HashSet::new();
        self.resources
            .iter()
            .filter_map(|r| r.workspace_key.as_deref())
            .chain(self.unreadable_levels.iter().map(|l| l.workspace_key.as_str()))
            .filter(|k| !k.is_empty() && seen.insert(k.to_string()))
            .map(|key| {
                let (machine, path) = parse_capability_workspace_key(key);
                CapabilityWorkspace { number: 0, key: key.to_owned(), machine, path }
            })
            .collect()
    }

    pub fn view(self, app: &mut App) -> E {
        let t_ = theme();
        let list_id = self.list_id.clone();
        let query = use_state(("capability-query", list_id.as_str()), String::new);
        let probes = use_state(("capability-probes", list_id.as_str()), HashMap::<String, McpProbeState>::new);
        let deleting = use_state(("capability-deleting", list_id.as_str()), || None::<ResourceDescriptor>);
        let only_selected = use_state(("capability-only-selected", list_id.as_str()), || false);
        let order = use_state(("catalog-order", self.kind, list_id.as_str()), || catalog_order(app, self.kind.order_scope()));
        let sections = self.sections();
        let scoped = self.scoped();
        let ordered = sort_by_order(&scoped, &order.borrow(), |r| r.id.as_str());
        let selected_set: HashSet<&String> = self.selected_ids.iter().collect();
        let known: HashSet<&String> = scoped.iter().map(|r| &r.id).collect();
        // A selection whose resource has left the catalog is kept: the scan may simply not have reached it yet.
        let dangling: Vec<String> = self.selected_ids.iter().filter(|id| !known.contains(id)).cloned().collect();
        let needle = query.with(|q| q.trim().to_lowercase());
        let matches = |hay: &str| hay.to_lowercase().contains(&needle);
        let narrowing = only_selected.get();
        let visible: Vec<ResourceDescriptor> = ordered.iter().filter(|r| needle.is_empty() || matches(&r.name) || matches(&r.description) || matches(&r.location)).filter(|r| !narrowing || selected_set.contains(&r.id)).cloned().collect();
        let visible_dangling: Vec<String> = if needle.is_empty() { dangling.clone() } else { dangling.iter().filter(|id| matches(&name_in_id(id))).cloned().collect() };
        let rows_of = |key: Option<&str>| -> Vec<ResourceDescriptor> { visible.iter().filter(|r| r.workspace_key.as_deref() == key).cloned().collect() };

        let reorder: Rc<dyn Fn(&mut App, String, String, bool)> = {
            let ordered_ids: Vec<String> = ordered.iter().map(|r| r.id.clone()).collect();
            let (order, scope) = (order.clone(), self.kind.order_scope());
            Rc::new(move |app: &mut App, source, target, before| {
                let next = reorder_ids(&ordered_ids, &source, &target, before);
                order.set(next.clone());
                write_catalog_order(app, scope, next);
            })
        };

        let on_change = self.on_change.clone();
        let current = self.selected_ids.clone();
        let single = self.single;
        let toggle: Rc<dyn Fn(&mut App, &str, bool)> = Rc::new(move |app: &mut App, id: &str, checked: bool| {
            let next: Vec<String> = if single {
                if checked { vec![id.to_owned()] } else { Vec::new() }
            } else {
                let mut next: Vec<String> = current.iter().filter(|e| *e != id).cloned().collect();
                if checked {
                    next.push(id.to_owned());
                }
                next
            };
            on_change(app, next);
        });

        // A run goes without what is missing, so a row says no more of it than that it is; what comes of it is in its tooltip.
        let dangling_detail = self.dangling_detail.clone().unwrap_or_else(|| t("已不存在，会略过它。点一下就清掉。", "No longer there, so it is left out. Click to clear it.").to_owned());
        let unusable_selected = self.selected_unavailable_detail.clone().unwrap_or_else(|| t("用不了，会略过它。", "It cannot be used, so it is left out.").to_owned());

        let row_ctx = Rc::new(RowContext {
            kind: self.kind,
            tone_of: self.tone_of.clone(),
            on_delete: self.on_delete.clone(),
            on_probe: self.on_probe.clone(),
            row_actions: self.row_actions.clone(),
            row_detail: self.row_detail.clone(),
            row_badge: self.row_badge.clone(),
            probes: probes.clone(),
            deleting: deleting.clone(),
            single: self.single,
            toggle: toggle.clone(),
            unusable_selected,
            list_id: list_id.clone(),
        });

        let empty_note = if !scoped.is_empty() || !dangling.is_empty() { Some(t("这里还没有条目", "Nothing here yet").to_owned()) } else { None };
        let render_rows = |rows: &[ResourceDescriptor], sort: CatalogSort, selected: &HashSet<&String>| -> Vec<E> { rows.iter().map(|r| row_ctx.row(r, sort.clone(), selected.contains(&r.id))).collect() };

        // Searching or showing only the selected rows: the list is not the whole one, so it is not arranged, and a level with nothing to show is left out.
        let filtering = !needle.is_empty() || narrowing;
        let mut sections_col = col().gap(10.0).min_w(0.0);
        let global_rows = rows_of(None);
        let mut first_section = true;
        if !filtering || !global_rows.is_empty() {
            let ids: Rc<Vec<String>> = Rc::new(global_rows.iter().map(|r| r.id.clone()).collect());
            say(t("全局", "Global"));
            say("~/.korat/agent");
            let mut heading: Vec<E> = vec![
                icon("Home", 13.0).color(t_.text_secondary),
                text(t("全局", "Global")).ty(CAPTION_STRONG),
                text("~/.korat/agent").ty(FINE).color(t_.text_tertiary).flex1(),
            ];
            if let Some(reveal) = self.on_reveal.clone() {
                let kind = self.kind;
                heading.push(icon_btn(("reveal", list_id.as_str(), "global"), "FolderOpen", t("打开全局配置目录", "Open the global config folder")).size(22.0, 22.0).on_click(move |app: &mut App| reveal(app, kind, None)));
            }
            let (rows_ref, sel) = (&global_rows, &selected_set);
            first_section = false;
            sections_col = sections_col.child(capability_section(format!("{list_id}:global"), t("全局", "Global").to_owned(), true, heading, ids, !filtering, reorder.clone(), if !filtering { empty_note.clone() } else { None }, |sort| render_rows(rows_ref, sort, sel)));
        }
        for workspace in &sections {
            let rows = rows_of(Some(&workspace.key));
            if filtering && rows.is_empty() {
                continue;
            }
            let machine = workspace_machine_label(workspace.machine.as_ref(), &self.ssh_machines);
            let ids: Rc<Vec<String>> = Rc::new(rows.iter().map(|r| r.id.clone()).collect());
            say(&workspace.path);
            let location = workspace_location_title(&workspace.path, workspace.machine.as_ref(), &self.ssh_machines);
            let mut heading: Vec<E> = vec![icon(machine_icon(workspace.machine.as_ref()), 13.0).color(t_.text_secondary), agent_ui_common::path_text::path_text(("capability-section-path", list_id.as_str(), workspace.key.as_str()), workspace.path.clone(), CAPTION_STRONG, t_.text_secondary).min_w(0.0).full_text(location.clone())];
            if let Some(m) = machine {
                say(&m);
                heading.push(text(m).ty(FINE).color(t_.text_tertiary).nowrap().shrink0());
            }
            // (a machine that did not answer: its rows are missing, not gone)
            if let Some(level) = self.unreadable_levels.iter().find(|l| l.workspace_key == workspace.key) {
                say(&level.message);
                heading.push(icon("TriangleAlert", 13.0).color(t_.caution).shrink0().tooltip(level.message.clone()));
            }
            heading.push(div().flex1());
            if let Some(reveal) = self.on_reveal.clone() {
                let (kind, key) = (self.kind, workspace.key.clone());
                let tip = tf("打开 {path} 的配置目录", "Open the config folder of {path}", &[("path", &workspace.path)]);
                heading.push(icon_btn(("reveal", list_id.as_str(), workspace.key.as_str()), "FolderOpen", tip).size(22.0, 22.0).on_click(move |app: &mut App| reveal(app, kind, Some(key.clone()))));
            }
            let (rows_ref, sel) = (&rows, &selected_set);
            sections_col = sections_col.child(capability_section(format!("{list_id}:{}", workspace.key), location, std::mem::replace(&mut first_section, false), heading, ids, !filtering, reorder.clone(), if !filtering { empty_note.clone() } else { None }, |sort| render_rows(rows_ref, sort, sel)));
        }

        // Never toned: the entry it named has nothing left to declare, so unticking it rewrites no cache.
        if !visible_dangling.is_empty() {
            let rows = visible_dangling
                .iter()
                .map(|id| {
                    let id_for_toggle = id.clone();
                    let (untick, on_change, current) = (self.on_untick_dangling.clone(), self.on_change.clone(), self.selected_ids.clone());
                    let name = name_in_id(id);
                    say(&dangling_detail);
                    CatalogRow {
                        name: name.clone(),
                        fallback_key: Some(id.clone()),
                        detail: Some(dangling_detail.clone()),
                        badge: Some(Badge::warning(t("已失效", "Gone"))),
                        on: true,
                        toggle: Some(Toggle {
                            radio: self.single,
                            label: name,
                            on_toggle: Rc::new(move |app: &mut App| match &untick {
                                Some(f) => f(app, id_for_toggle.clone()),
                                None => on_change(app, current.iter().filter(|e| **e != id_for_toggle).cloned().collect()),
                            }),
                        }),
                        ..CatalogRow::default()
                    }
                    .view()
                })
                .collect();
            sections_col = sections_col.child(catalog_list(rows));
        }

        if visible.is_empty() && visible_dangling.is_empty() {
            let words = if narrowing && needle.is_empty() {
                t("还没有选中任何条目", "Nothing selected yet").to_owned()
            } else if needle.is_empty() {
                self.empty_title.clone()
            } else {
                t("没有匹配的条目", "No matching entry").to_owned()
            };
            let body = small(words).ty(CAPTION);
            sections_col = sections_col.child(row().h(120.0).center().child(body));
        }

        let search = search_box(("capability-search", list_id.clone()), &query, &self.search_label);
        let narrow_toggle = only_selected.clone();
        let only = icon_btn(("capability-only-selected", list_id.as_str()), "ListChecks", t("只看已选", "Selected only")).size(28.0, 28.0).when(narrowing, |e| e.bg(t_.selection)).role(Role::CheckBox).aria_checked(narrowing).on_click(move |_| narrow_toggle.update(|v| *v = !*v));
        let rescan = self.on_rescan.clone().map(|rescan| icon_btn(("rescan", list_id.as_str()), "RefreshCw", t("重新扫描", "Rescan")).size(28.0, 28.0).on_click(move |app: &mut App| rescan(app)));
        let toolbar = row().items_center().gap(4.0).min_w(0.0).child(search.mr(4.0)).child(only).child(rescan).child(self.add);

        let dialog = deleting.get().map(|resource| {
            let (cancel, confirm) = (deleting.clone(), deleting.clone());
            let on_delete = self.on_delete.clone();
            let body = if self.kind == CatalogKind::Agents {
                t("角色文件会被删掉，所有对话都不能再用这个角色。不能撤销。", "The role's file is deleted and no conversation can use this role any more. This cannot be undone.")
            } else {
                t("文件会被删掉，所有选了它的对话都会失去它。不能撤销。", "The file is deleted, and every conversation that selected it loses it. This cannot be undone.")
            };
            let (name, location) = (resource.name.clone(), resource.location.clone());
            delete_dialog(
                ("capability-delete", list_id.as_str()),
                &name,
                &location,
                body,
                Rc::new(move |_| cancel.set(None)),
                Rc::new(move |app: &mut App| {
                    confirm.set(None);
                    if let Some(f) = &on_delete {
                        f(app, resource.clone());
                    }
                }),
            )
        });

        col().gap(12.0).min_w(0.0).child(toolbar).child(sections_col).child(self.footer).child(dialog)
    }
}

struct RowContext {
    kind: CatalogKind,
    tone_of: Option<Rc<dyn Fn(&str, bool) -> Option<LockTone>>>,
    on_delete: Option<Rc<dyn Fn(&mut App, ResourceDescriptor)>>,
    on_probe: Option<crate::ops::ProbeFn>,
    row_actions: Option<ResourceFn<Vec<RowAction>>>,
    row_detail: Option<ResourceFn<Option<String>>>,
    row_badge: Option<ResourceFn<Option<Badge>>>,
    probes: Local<HashMap<String, McpProbeState>>,
    deleting: Local<Option<ResourceDescriptor>>,
    single: bool,
    toggle: Rc<dyn Fn(&mut App, &str, bool)>,
    unusable_selected: String,
    list_id: String,
}

impl RowContext {
    fn row(&self, resource: &ResourceDescriptor, sort: CatalogSort, is_selected: bool) -> E {
        let row_tone = self.tone_of.as_ref().and_then(|f| f(&resource.id, is_selected));
        // An entry the last request carried is not deleted out from under it.
        let in_play = is_selected && row_tone.is_some();
        let probe = self.probes.with(|p| p.get(&resource.id).cloned());
        // The badge is one slot with one meaning: what a test just said, or that the entry cannot run. An unavailable row is never probed.
        let badge = match &probe {
            Some(McpProbeState::Running) => None,
            Some(McpProbeState::Ok { tool_count, .. }) => Some(Badge::plain(tf("{count} 个工具", "{count} tools", &[("count", tool_count)]))),
            Some(McpProbeState::Failed { .. }) => Some(Badge::warning(t("连接失败", "Connection failed"))),
            None if !resource.available => Some(Badge::warning(t("不可用", "Unavailable"))),
            None => self.row_badge.as_ref().and_then(|f| f(resource)),
        };
        let mut menu: Vec<RowAction> = Vec::new();
        if let Some(own) = &self.row_actions {
            menu.extend(own(resource));
        }
        if self.kind == CatalogKind::Mcp
            && resource.available
            && let Some(on_probe) = self.on_probe.clone()
        {
            let (probes, res, name) = (self.probes.clone(), resource.clone(), resource.name.clone());
            let running = matches!(probe, Some(McpProbeState::Running));
            menu.push(RowAction {
                disabled: running,
                ..RowAction::new("probe", t("测试连接", "Test connection"), "Plug", move |app: &mut App| {
                    let id = res.id.clone();
                    probes.update(|p| {
                        p.insert(id.clone(), McpProbeState::Running);
                    });
                    let (probes, name) = (probes.clone(), name.clone());
                    on_probe(
                        app,
                        res.clone(),
                        Box::new(move |_app, result| {
                            let next = probe_state_of(result);
                            if let McpProbeState::Failed { detail } = &next {
                                fail(tf("{name} 连接失败：{reason}", "{name}: connection failed: {reason}", &[("name", &name), ("reason", detail)]));
                            }
                            probes.update(|p| {
                                p.insert(id, next);
                            });
                        }),
                    );
                })
            });
        }
        // A built-in entry has no copy of its own to remove, and one the last request carried is still in the model's hands. Deleting asks first, in a
        // dialog that says where the file is and that every conversation loses it.
        if self.on_delete.is_some() && resource.source != ResourceSource::Builtin {
            let (deleting, res) = (self.deleting.clone(), resource.clone());
            menu.push(RowAction {
                disabled: in_play,
                note: in_play.then(|| t("上一次请求还带着它，缓存凉了再删。", "The last request still carries it; delete it once the cache is cold.").to_owned()),
                ..RowAction::new("delete", t("删除文件…", "Delete file…"), "Trash2", move |_| deleting.set(Some(res.clone())))
            });
        }
        let mut detail: Vec<String> = Vec::new();
        if resource.available && !resource.description.is_empty() {
            detail.push(resource.description.clone());
        }
        if let Some(line) = self.row_detail.as_ref().and_then(|f| f(resource)) {
            detail.push(line);
        }
        if !resource.location.is_empty() {
            detail.push(resource.location.clone());
        }
        if let Some(tone) = row_tone {
            detail.push(lock_hint(tone).to_owned());
        }
        if is_selected && !resource.available {
            say(&self.unusable_selected);
            detail.push(self.unusable_selected.clone());
        }
        if let Some(McpProbeState::Ok { detail: d, .. }) = &probe
            && !d.is_empty()
        {
            detail.push(d.clone());
        }
        // Why it cannot run comes first.
        let wrong = match &probe {
            Some(McpProbeState::Failed { detail }) if !detail.is_empty() => Some(detail.clone()),
            _ => (!resource.available && !resource.description.is_empty()).then(|| resource.description.clone()),
        };
        if let Some(wrong) = wrong {
            say(&wrong);
            detail.insert(0, wrong);
        }
        let toggle = self.toggle.clone();
        let id = resource.id.clone();
        CatalogRow {
            id: Some(resource.id.clone()),
            name: resource.name.clone(),
            detail: Some(detail.join("\n")),
            location: Some(resource.location.clone()).filter(|location| !location.is_empty()),
            badge,
            menu,
            menu_list: Some(self.list_id.clone()),
            on: is_selected,
            tone: row_tone,
            sort: Some(sort),
            toggle: Some(Toggle { radio: self.single, label: resource.name.clone(), on_toggle: Rc::new(move |app: &mut App| toggle(app, &id, !is_selected)) }),
            ..CatalogRow::default()
        }
        .view()
    }
}

/// A failed probe says why, and then what the server said while it tried: the last few stderr lines are usually the whole diagnosis.
pub fn probe_state_of(result: Result<McpProbeReport, String>) -> McpProbeState {
    match result {
        Err(reason) => McpProbeState::Failed { detail: reason },
        Ok(report) if report.ok => McpProbeState::Ok { tool_count: report.tools.len(), detail: [report.server_name, report.server_version].into_iter().flatten().filter(|s| !s.is_empty()).collect::<Vec<_>>().join(" ") },
        Ok(report) => {
            let tail = report.logs.len().saturating_sub(5);
            McpProbeState::Failed { detail: report.error.into_iter().chain(report.logs.into_iter().skip(tail)).filter(|s| !s.is_empty()).collect::<Vec<_>>().join("\n") }
        }
    }
}
