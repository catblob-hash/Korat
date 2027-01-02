//! The pages of the bar: the instances, the Agent, the assets (pictures and clips, saved workflows, models: what every
//! instance uses), the settings (`settings`). A page has a head of its own (its tabs, its tools, or heads of its parts),
//! no rail beside it. The open instance stays open behind it.

use std::collections::BTreeMap;
use std::rc::Rc;

use super::el::*;
use fluent::theme::*;
use fluent::{Key, KeyPress};

use super::widgets::{E, power, tool};
use super::{BAR_H, mini, settings};
use crate::app::{App, Instance, Place};
use crate::brand::palette;
use crate::conn::Mode;
use crate::instances;
use crate::library;

/// An instance's name on its card.
const NAME: TypeStyle = TypeStyle { size: 17.0, line: 24.0, ..BODY_STRONG };

/// How far a page's words are from its edges.
pub const PAGE_X: f32 = 28.0;
/// How far they are under its head.
pub const PAGE_TOP: f32 = 8.0;
/// A page's head.
const HEAD_H: f32 = 44.0;

/// A page: what its head has (`tabs` at its start, `tools` at its end), and what it shows under it.
pub struct Page {
    pub tabs: Vec<E>,
    pub tools: Vec<E>,
    pub body: E,
}

pub fn view(app: &mut App) -> E {
    let page = match app.place {
        Place::Instances => instances_page(app),
        Place::Agent => agent_page(app),
        Place::Assets => super::assets::page(app),
        Place::Settings => settings::page(app),
    };
    let agent = app.place == Place::Agent;
    let mut c = col().key(("korat-page", agent)).w_full().flex1().min_h(0.0).clip();
    // (the Agent's page, the instances' and the settings have heads of their own, or none)
    if !page.tabs.is_empty() || !page.tools.is_empty() {
        let tools = row().gap(6.0).items_center().shrink0().children(page.tools);
        c = c.child(row().key("korat-page-head").w_full().h(HEAD_H).px(PAGE_X).gap(2.0).items_center().shrink0().children(page.tabs).child(div().flex1()).child(tools));
    }
    c.child(page.body)
}

/// Goes to a page of the bar (the settings: at the page of theirs they were left at).
pub fn go(app: &mut App, place: Place) {
    if place == Place::Settings {
        let at = app.settings;
        return settings::open(app, at);
    }
    app.place = place;
    instances::home(app);
}

/// A tab of a page, as the bar's tabs look: the one in view (`on`) is the choice made.
pub fn tab(name: &'static str, on: bool) -> E {
    let p = palette();
    super::tab_look(row(), on).px(12.0).child(raw_text(crate::i18n::many(name)).ty(if on { BODY_SMALL_STRONG } else { BODY_SMALL }).color(if on { p.text } else { p.sub }).nowrap())
}

/// What a page lists, `most` wide at most, scrolled.
pub fn scroll(key: &'static str, most: f32, body: E) -> E {
    let inner = col().w_full().max_w(most).px(PAGE_X).pt(PAGE_TOP).pb(PAGE_X).child(body);
    col().key(key).w_full().flex1().min_h(0.0).scroll_y().child(inner)
}

/// The Agent's page: the host's page, under the bar.
fn agent_page(app: &mut App) -> Page {
    let (w, h) = window_size();
    Page { tabs: Vec::new(), tools: Vec::new(), body: crate::agent::page(app, (w, h - BAR_H)) }
}

/// What a page with nothing on it shows, in its middle.
pub fn empty(key: &'static str, ic: &'static str, words: &'static str, more: Option<E>) -> E {
    let p = palette();
    let mut c = col().key(key).w_full().flex1().min_h(0.0).px(PAGE_X).pb(BAR_H).gap(16.0).center().child(icon(ic, 40.0).color(p.block)).child(text(words).ty(BODY).color(p.dim));
    if let Some(m) = more {
        c = c.child(m);
    }
    c
}

/// A search box over a page, its words in a state of the same key.
pub fn search(key: &'static str, w: f32) -> (E, String) {
    let p = palette();
    let q = use_state(key, String::new);
    let words = q.get();
    let (set, clear) = (q.clone(), q.clone());
    let f = field::<App>(key, words.clone())
        .ty(BODY_SMALL)
        .bare()
        .on_change(move |_, v| {
            set.set(v);
            repaint();
        })
        .on_key(move |_, k: &KeyPress| {
            if k.key == Key::Escape {
                clear.set(String::new());
                repaint();
                return true;
            }
            false
        })
        .build();
    let b = row().w(w).h(28.0).px(10.0).gap(8.0).items_center().radius(CORNER).bg(p.card).field_box(false).child(icon("Search", 13.0).color(p.dim)).child(div().flex1().min_w(0.0).child(f));
    (b, words.trim().to_lowercase())
}

// ---------------------------------------------------------------- instances

/// The list of instances.
const LIST_W: f32 = 248.0;
/// A workflow's thumbnail on an instance's side.
const THUMB_W: f32 = 216.0;

fn new_button() -> E {
    let p = palette();
    button("").key("korat-inst-first").gap(7.0).h(28.0).child(icon("Plus", 14.0).color(p.text)).child(text("新建实例").ty(BODY_SMALL_STRONG).color(p.text).nowrap()).on_click(|app: &mut App| super::connect::open_new(app))
}

/// Picks an instance in the list.
pub fn pick(id: u64) {
    use_state("korat-inst-picked", || 0u64).set(id);
}

/// The instance picked in the list (kept by the page): the one open if none was, else the first.
fn picked(app: &App) -> u64 {
    let kept = use_state("korat-inst-picked", || 0u64).get();
    if app.instance(kept).is_some() {
        return kept;
    }
    app.open.or(app.saved.instances.first().map(|i| i.id)).unwrap_or(0)
}

/// The instances: their list on the left, the one picked beside it (what it is, what can be done with it, its
/// workflows).
fn instances_page(app: &App) -> Page {
    if app.saved.instances.is_empty() {
        return Page { tabs: Vec::new(), tools: Vec::new(), body: empty("korat-page-instances", "Server", "没有实例", Some(new_button())) };
    }
    let on = picked(app);
    let body = row().key("korat-page-instances").w_full().flex1().min_h(0.0).child(instance_list(app, on)).child(instance_side(app, on));
    Page { tabs: Vec::new(), tools: Vec::new(), body }
}

fn place_of(inst: &Instance) -> String {
    let place = match inst.conn.mode {
        Mode::NoEngine => return inst.conn.machine(),
        Mode::Local => "这台电脑".to_owned(),
        Mode::Ssh => format!("SSH {}", inst.conn.machine()),
    };
    if inst.conn.name != inst.name { format!("{place} · {}", inst.conn.name) } else { place }
}

/// What closing an instance is called: the backend stops on its machine.
pub fn close_words(inst: &Instance) -> &'static str {
    if inst.conn.has_backend() { "停止并关闭" } else { "关闭" }
}

/// Opens an instance at one of its tabs.
fn open_tab(app: &mut App, id: u64, tab: u64) {
    instances::open(app, id);
    instances::switch_tab(app, tab);
}

/// Where the menu of an instance in the list is open: whose, and at which place.
fn menu_at() -> Local<Option<(u64, f32, f32)>> {
    use_state("korat-inst-row-menu", || None)
}

/// The list: its head (how many, a new one), then each instance in the order the user gave them (the open one's light is
/// lit, and a button closes it): a press picks one, a double press opens it, a drag puts it in another place, the other
/// button has a menu.
fn instance_list(app: &App, on: u64) -> E {
    let (p, t) = (palette(), theme());
    let head = row()
        .key("korat-inst-head")
        .w_full()
        .h(HEAD_H)
        .pl(16.0)
        .pr(8.0)
        .gap(8.0)
        .items_center()
        .shrink0()
        .child(text("实例").ty(BODY_STRONG).color(p.text).nowrap())
        .child(raw_text(app.saved.instances.len().to_string()).ty(BODY_SMALL).color(p.dim))
        .child(div().flex1())
        .child(tool("korat-inst-new", "Plus", "新建实例", 28.0, 15.0).on_click(|app: &mut App| super::connect::open_new(app)));
    let pick = use_state("korat-inst-picked", || 0u64);
    const LIST: &str = "korat-inst-list";
    let mut list = col().key(LIST).w_full().flex1().min_h(0.0).px(8.0).pb(12.0).gap(2.0).scroll_y();
    let sort = sort("korat-inst-order");
    sort.step();
    for inst in &app.saved.instances {
        let id = inst.id;
        let name = id.to_string();
        let (chosen, alive) = (id == on, app.open == Some(id));
        let light = div().size(8.0, 8.0).radius(4.0).shrink0().bg(if alive { p.eye } else { p.track });
        let words = col()
            .flex1()
            .min_w(0.0)
            .gap(1.0)
            .child(raw_text(inst.name.clone()).ty(if chosen { BODY_SMALL_STRONG } else { BODY_SMALL }).color(p.text).ellipsis())
            .child(raw_text(crate::i18n::tr(&place_of(inst)).to_string()).ty(CAPTION).color(p.dim).ellipsis());
        let (set, ends, menu) = (pick.clone(), sort.clone(), pick.clone());
        let mut line = row()
            .key(("korat-inst", id))
            .w_full()
            .h(50.0)
            .pl(10.0)
            .pr(if alive { 6.0 } else { 10.0 })
            .gap(10.0)
            .items_center()
            .shrink0()
            .radius(CORNER)
            .at_once()
            // (one held lies over the others)
            .map(|e| match (sort.lifted(&name), chosen) {
                (true, _) => e.bg(t.flyout.over(p.press)).hairline(t.field_stroke),
                (_, true) => e.bg(p.card),
                _ => e.hover_bg(p.hover),
            })
            .role(Role::Button)
            .aria_pressed(chosen)
            .aria_label(inst.name.clone())
            .aria_keyshortcuts("Alt+ArrowUp Alt+ArrowDown")
            .child(light)
            .child(words)
            .on_click(move |_: &mut App| {
                if ends.swallows_click() {
                    return;
                }
                set.set(id);
                repaint();
            })
            .on_double_click(move |app: &mut App| instances::open(app, id))
            .on_context_menu(move |_: &mut App, ev| {
                menu.set(id);
                menu_at().set(Some((id, ev.x, ev.y)));
                repaint();
            })
            .on_key(move |app: &mut App, k| {
                let moves = k.alt && matches!(k.key, Key::Up | Key::Down);
                if moves {
                    instances::nudge(app, id, k.key == Key::Down);
                }
                moves
            });
        if alive {
            line = line.child(power(("korat-inst-off", id), close_words(inst), 28.0, 15.0).on_click(instances::close));
        }
        let all = |app: &App| app.saved.instances.iter().filter_map(|i| rect_of(("korat-inst", i.id)).map(|r| (i.id.to_string(), r))).collect();
        let line = line.on_pointer(sort.handle(&name, LIST, all, move |app: &mut App, next, after| {
            if let Ok(next) = next.parse() {
                instances::put(app, id, next, after);
            }
        }));
        list = list.child(sort.place(&name, line));
    }
    let mut rail = col().key("korat-inst-rail").w(LIST_W).h_full().shrink0().border_right(t.divider).child(head).child(list);
    if let Some((id, x, y)) = menu_at().get()
        && app.instance(id).is_some()
    {
        rail = rail.child(row_menu(app, id).popover_at(x, y, |_: &mut App| {
            menu_at().set(None);
            repaint();
        }));
    }
    sort.escapes(rail)
}

/// What can be done with an instance of the list.
fn row_menu(app: &App, id: u64) -> E {
    let mut rows = vec![menu_row("打开", move |app: &mut App| instances::open(app, id)).icon("LogIn"), menu_row("插件管理器", move |app: &mut App| crate::store::open(app, id)).icon("Blocks"), menu_row("详情", move |app: &mut App| super::connect::open_details(app, id)).icon("Settings2")];
    if app.open == Some(id) {
        rows.push(menu_row("关闭", instances::close).icon("Power").danger().separated());
    }
    let close: Handler<App> = Rc::new(|_| {
        menu_at().set(None);
        repaint();
    });
    menu_panel(rows, close).key("korat-inst-row-menu")
}

/// The instance picked: its name and how it is, what can be done with it, where it is, its workflows.
fn instance_side(app: &App, id: u64) -> E {
    let p = palette();
    let Some(inst) = app.instance(id) else { return div().flex1() };
    let open = app.open == Some(id);
    let engine = inst.conn.engine();

    // ---- the head: its name, its light, what can be done with it
    let mut name = row().flex1().min_w(0.0).gap(12.0).items_center().child(raw_text(inst.name.clone()).ty(NAME).color(p.text).ellipsis().min_w(0.0).selectable());
    if open {
        name = name.child(row().gap(7.0).items_center().shrink0().child(div().size(8.0, 8.0).radius(4.0).bg(p.eye)).child(text("已打开").ty(BODY_SMALL).color(p.eye).nowrap()));
    }
    let confirm = use_state(("korat-delete-confirm", id), || false);
    let mut acts = row().gap(2.0).items_center().shrink0();
    acts = acts.child(tool(("korat-inst-details", id), "Settings2", "详情", 32.0, 16.0).on_click(move |app: &mut App| super::connect::open_details(app, id)));
    let manager = if window_size().0 >= 1040.0 {
        row().h(32.0).px(8.0).gap(6.0).items_center().radius(CORNER).hover_bg(p.hover).role(Role::Button).aria_label(crate::i18n::tr("插件管理器"))
            .child(icon("Blocks", 15.0).color(p.sub)).child(text("插件管理器").ty(BODY_SMALL_STRONG).color(p.text).nowrap())
    } else { tool(("korat-inst-plugins", id), "Blocks", "插件管理器", 32.0, 16.0) };
    acts = acts.child(manager.key(("korat-inst-plugins", id)).on_click(move |app: &mut App| crate::store::open(app, id)));
    let ask = confirm.clone();
    acts = acts.child(tool(("korat-inst-del", id), "Trash2", "删除这个实例", 32.0, 16.0).on_click(move |_| ask.set(true)));
    if open {
        acts = acts.child(power(("korat-inst-close", id), close_words(inst), 32.0, 17.0).on_click(instances::close));
    }
    let go = if open { accent_button("返回实例") } else { button("打开").bg(p.tile).hover_bg(p.tile.over(p.hover)).press_bg(p.tile.over(p.press)) };
    acts = acts.child(go.key(("korat-inst-go", id)).h(32.0).px(16.0).ml(8.0).on_click(move |app: &mut App| instances::open(app, id)));
    let head = row().key("korat-inst-side-head").w_full().h(HEAD_H + 12.0).gap(12.0).items_center().shrink0().child(name).child(acts);
    let mut side = col().w_full().max_w(1040.0).px(PAGE_X).pb(PAGE_X).child(head);

    // ---- deleting it, asked under the head
    if confirm.get() {
        let c = confirm.clone();
        let words = if engine { "停止并删除那台机器上的实例和服务端，以及这里的工作流？模型文件保留。" } else { "删除这个实例、它的插件和工作流？模型文件保留。" };
        side = side.child(
            row()
                .key("korat-inst-delete-ask")
                .w_full()
                .pb(10.0)
                .gap(8.0)
                .items_center()
                .child(text(words).ty(CAPTION).color(p.red).flex1().min_w(0.0))
                .child(subtle_button("取消").on_click(move |_| c.set(false)))
                .child(danger_button("删除").key(("korat-inst-delete", id)).on_click(move |app: &mut App| instances::delete(app, id))),
        );
    }

    side = side.child(facts(app, inst)).child(settings::parting());

    // (the plugins it does not ask about any more, to be asked about again)
    let mut enabled = Vec::new();
    for e in app.saved.plugins.iter().filter(|e| e.instance == id && e.opened.is_none()) {
        let hosts: Vec<&str> = e.sites.iter().filter_map(|s| korat_plugin_host::address(s)).collect();
        let plugin = e.plugin.clone();
        let x = tool(("korat-inst-plugin-x", e.plugin.clone()), "X", "不再总是启用", 28.0, 13.0).on_click(move |app: &mut App| {
            app.saved.plugins.retain(|e| e.instance != id || e.plugin != plugin);
            app.save();
        });
        let words = raw_text(format!("{} · {}", e.plugin, hosts.join(" · "))).ty(BODY_SMALL).color(p.text).ellipsis().flex1().min_w(0.0);
        enabled.push(settings::item("总是启用", row().h(settings::FIELD_H).gap(4.0).items_center().child(words).child(x)));
    }
    if !enabled.is_empty() {
        side = side.child(settings::rows(enabled.into_iter().map(|f| div().w_full().py(4.0).child(f)).collect())).child(settings::parting());
    }

    // ---- its workflows
    let mut grid = row().key(("korat-inst-tabs", id)).w_full().wrap().gap(12.0);
    for t in &inst.tabs {
        let tab = t.id;
        grid = grid.child(
            col()
                .key(("korat-inst-tab", id, tab))
                .w(THUMB_W)
                .px(12.0)
                .pt(12.0)
                .pb(9.0)
                .gap(8.0)
                .shrink0()
                .radius(CORNER + 2.0)
                .bg(p.card)
                .hover_bg(p.card.over(p.hover))
                .role(Role::Button)
                .aria_label(t.title.clone())
                .child(mini::view(mini::of_tab(app, id, tab), 88.0))
                .child(raw_text(t.title.clone()).ty(CAPTION).color(p.sub).ellipsis())
                .on_click(move |app: &mut App| open_tab(app, id, tab)),
        );
    }
    let new_tab = tool(("korat-inst-new-tab", id), "Plus", "新工作流", 28.0, 15.0).on_click(move |app: &mut App| {
        instances::enter(app, id);
        instances::new_tab(app);
    });
    side = side.child(settings::counted("工作流", inst.tabs.len(), vec![new_tab])).child(grid);
    col().key(("korat-inst-side", id)).flex1().min_w(0.0).h_full().scroll_y().child(side)
}

/// What an instance is, to be read (its details set it): a cell for each thing, its picture, its name, what it is; those
/// there can be several of (model directories, the options it starts with) over the whole width.
fn facts(app: &App, inst: &Instance) -> E {
    let p = palette();
    let open = app.open == Some(inst.id);
    let c = &inst.conn;
    let cell = |ic: &'static str, name: &'static str, what: E| {
        let mark = row().size(32.0, 32.0).center().radius(CORNER + 1.0).bg(p.card).shrink0().child(icon(ic, 15.0).color(p.sub));
        row().gap(12.0).py(9.0).items_start().child(mark).child(col().flex1().min_w(0.0).gap(1.0).child(text(name).ty(CAPTION).color(p.dim).nowrap()).child(what))
    };
    let said = |s: String| raw_text(s).ty(BODY_SMALL).color(p.text).ellipsis().selectable();
    let each =
        |all: Vec<String>| row().w_full().wrap().gap(6.0).pt(3.0).children(all.into_iter().map(|s| row().h(26.0).max_w(960.0).px(9.0).items_center().radius(6.0).bg(p.card).child(raw_text(s).ty(MONO_BODY).color(p.text).ellipsis().selectable())));

    let mut cells = vec![match c.mode {
        Mode::Ssh => cell("Server", "机器", said(format!("SSH {}", c.machine()))),
        Mode::Local => cell("Monitor", "机器", said(crate::i18n::tr(&c.machine()).to_string())),
        Mode::NoEngine => cell("Workflow", "机器", said(crate::i18n::tr(&c.machine()).to_string())),
    }];
    // (how it is logged in to, when that is more than the machine's name)
    if c.mode == Mode::Ssh && (!c.key.trim().is_empty() || !c.ssh_options.trim().is_empty()) {
        cells.push(cell("KeyRound", "登录", said(ssh_of(inst))));
    }
    if c.has_backend() {
        cells.push(cell("Box", "实例名", said(c.name.clone())));
        cells.push(cell("Folder", "安装位置", said(if c.home.trim().is_empty() { "~/.korat".to_owned() } else { c.home.trim().to_owned() })));
    }
    if open && !app.conn.backend_version.is_empty() {
        cells.push(cell("Package", "服务端", said(app.conn.backend_version.clone())));
    }
    let mut all = col().key(("korat-inst-facts", inst.id)).w_full().child(row().w_full().wrap().children(cells.into_iter().map(|e| e.w(252.0).pr(16.0).shrink0())));
    if !inst.model_dirs.is_empty() {
        all = all.child(cell("HardDrive", "模型目录", each(inst.model_dirs.clone())).w_full());
    }
    let options = crate::options::each(&c.args);
    all.child(cell("Terminal", "启动参数", if options.is_empty() { text("默认").ty(BODY_SMALL).color(p.sub) } else { each(options) }).w_full())
}

/// How it is logged in to: the ssh command's own part (user@host, key, options).
fn ssh_of(inst: &Instance) -> String {
    let c = &inst.conn;
    let mut s = c.host.trim().to_owned();
    if !c.key.trim().is_empty() {
        s.push_str(&format!(" -i {}", c.key.trim()));
    }
    if !c.ssh_options.trim().is_empty() {
        s.push(' ');
        s.push_str(c.ssh_options.trim());
    }
    s
}

// ---------------------------------------------------------------- workflows

/// The saved workflow being opened, to be put into an instance picked from a menu (none is open and there are several).
fn opening() -> Local<Option<String>> {
    use_state("korat-wf-opening", || None)
}

/// Opens a saved workflow in the open instance, else in the only one there is, else in one picked.
fn open_saved(app: &mut App, name: &str) {
    let only = match app.saved.instances.as_slice() {
        [one] => Some(one.id),
        _ => None,
    };
    match app.open.or(only) {
        Some(id) => {
            instances::enter(app, id);
            library::open(app, name);
            // (its file is gone: the instance all the same)
            instances::open(app, id);
        }
        None if app.saved.instances.is_empty() => super::connect::open_new(app),
        None => opening().set(Some(name.to_owned())),
    }
    repaint();
}

/// The saved workflows, for the assets' page: its tools, what it lists.
pub fn workflows(app: &App) -> (Vec<E>, E) {
    let p = palette();
    let names = library::list(&app.data_dir);
    let import = tool("korat-wf-add", "Upload", "导入工作流文件", 28.0, 15.0).on_click(library::pick_add);
    let made = library::made_groups();
    if names.is_empty() && made.is_empty() {
        return (vec![import], empty("korat-page-workflows", "Workflow", "没有保存的工作流", None));
    }
    let (q_box, q) = search("korat-wf-q", 220.0);
    let mut folders: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for n in names.into_iter().filter(|n| q.is_empty() || n.to_lowercase().contains(&q)) {
        let folder = n.rsplit_once('/').map(|(f, _)| f.to_owned()).unwrap_or_default();
        folders.entry(folder).or_default().push(n);
    }
    let mut body = col().w_full().gap(20.0);
    let of_library = made.into_iter().map(|(group, all)| {
        let hit = |s: &str| q.is_empty() || crate::i18n::tr(s).to_lowercase().contains(&q);
        (crate::i18n::tr(group).to_string(), all.into_iter().filter(|(_, w)| hit(w.title) || hit(w.about)).map(|w| w.0).collect::<Vec<_>>())
    });
    for (folder, names) in folders.into_iter().chain(of_library.filter(|g| !g.1.is_empty())) {
        let mut grid = row().w_full().wrap().gap(12.0);
        for n in names {
            grid = grid.child(workflow_card(app, n));
        }
        let mut part = col().w_full().gap(10.0);
        if !folder.is_empty() {
            part = part.child(row().gap(8.0).items_center().child(icon("Folder", 14.0).color(p.dim)).child(raw_text(folder).ty(BODY_SMALL_STRONG).color(p.sub)));
        }
        body = body.child(part.child(grid));
    }
    if let Some(m) = super::side::wf_menu(app, open_saved) {
        body = body.child(m);
    }
    (vec![q_box, import], scroll("korat-page-workflows", 1600.0, body))
}

fn workflow_card(app: &App, name: String) -> E {
    let p = palette();
    let anchor = hash_key(("korat-wf-card", name.clone()));
    let (open, menu) = (name.clone(), name.clone());
    // (one of the library's says which model it runs; there is nothing to rename or delete)
    let made = library::made(&name);
    let title = made.map_or_else(|| library::leaf(&name).to_owned(), |w| crate::i18n::tr(w.title).to_string());
    let mut c = col()
        .key(anchor)
        .w(224.0)
        .px(16.0)
        .pt(16.0)
        .pb(12.0)
        .gap(12.0)
        .radius(12.0)
        .bg(p.card)
        .hover_bg(p.card.over(p.hover))
        .role(Role::Button)
        .aria_label(title.clone())
        .child(mini::view(mini::of_saved(app, &name), 92.0))
        .child(col().w_full().gap(1.0).child(raw_text(title).ty(BODY_SMALL).color(p.text).ellipsis()).child(made.map(|w| raw_text(crate::i18n::tr(w.about).to_string()).ty(CAPTION).color(p.dim).ellipsis())))
        .on_click(move |app: &mut App| open_saved(app, &open));
    if made.is_none() {
        c = c.on_context_menu(move |_: &mut App, ev| super::side::open_wf_menu(&menu, ev.x, ev.y));
    }
    if opening().get().as_deref() == Some(&name) {
        let close: Handler<App> = Rc::new(|_| {
            opening().set(None);
            repaint();
        });
        let dismiss = close.clone();
        let rows = app
            .saved
            .instances
            .iter()
            .map(|i| {
                let (id, name) = (i.id, name.clone());
                MenuRow::new(i.name.clone(), move |app: &mut App| {
                    instances::open(app, id);
                    library::open(app, &name);
                })
                .icon("Server")
            })
            .collect();
        c = c.child(menu_panel(rows, close).key("korat-wf-opening").min_w(200.0).popover(anchor, Side::Below, Align::Start, 4.0, move |a| dismiss(a)));
    }
    c
}
