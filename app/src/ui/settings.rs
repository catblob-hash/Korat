//! The settings: a page of the bar, with a list of its own pages at its left and the one picked beside it. This app's
//! pages first: how the whole of it looks and speaks (its theme, its language, how the Agent's conversations are shown;
//! the Agent's host draws that page, and asks this app for what is this app's), the providers of models behind APIs on
//! two pages, one with their language models, which are the Agent's too, and one with their media models (`media`,
//! `api`), its version. Then the Agent's, which its host draws (`agent_page::page`): what opens one of those in there
//! opens it here.
//!
//! How this app's pages are set: rows on the page's own ground, a name in a column of one width and what sets it
//! after it, hairlines fading out at their ends between what belongs apart. The only shapes are the things that are
//! worked: a field, a choice made, a button. Nothing is a box in a box, and every column has a width that what is in
//! it does not change.

use std::rc::Rc;
use std::sync::Arc;

use super::el::*;
use fluent::theme::*;

use super::home::Page;
use super::widgets::{E, choice, spinner};
use crate::app::{App, Place, SettingsTab};
use crate::brand::palette;
use crate::i18n::Lang;
use crate::media::Side;
#[cfg(feature = "desktop")]
use agent_page::page::{self, SettingsView};

/// The column of the rows' names.
pub const LABEL_W: f32 = 72.0;
/// A field, a dropdown, a button of a row.
pub const FIELD_H: f32 = 32.0;
/// How far a page's words are from its edges, and from its top.
pub const PAGE_X: f32 = 22.0;
pub const PAGE_TOP: f32 = 14.0;

/// This app's pages: what each is, its icon, its name.
const OWN: [(SettingsTab, &str, &str); 4] =
    [(SettingsTab::Look, "Palette", "外观"), (SettingsTab::Api(Side::Llm), "MessageSquare", "LLM API"), (SettingsTab::Api(Side::Media), "Image", "多媒体 API"), (SettingsTab::About, "Info", "关于")];
/// The Agent's.
/// (Not its providers: they are those of the page with their language models; not its Appearance: that is the whole app's, `SettingsTab::Look`.)
#[cfg(feature = "desktop")]
const AGENT: [(SettingsView, &str, &str); 6] = [
    (SettingsView::SearchProviders, "Search", "搜索提供商"),
    (SettingsView::LocalModel, "BrainCircuit", "本地小模型"),
    (SettingsView::Shortcuts, "Command", "快捷键"),
    (SettingsView::Usage, "ChartColumn", "用量统计"),
    (SettingsView::Dependencies, "Terminal", "环境依赖"),
    (SettingsView::Permissions, "ShieldCheck", "权限"),
];

// ---------------------------------------------------------------- the page

/// Whether they are in view.
pub fn shown(app: &App) -> bool {
    super::at(app, Place::Settings)
}

/// Goes to them, at one of their pages.
pub fn open(app: &mut App, tab: SettingsTab) {
    if !shown(app) {
        // (from a canvas, the page left before it may have been this one)
        let place = if app.place == Place::Settings { Place::default() } else { app.place };
        app.settings_from = (app.home, place);
        app.place = Place::Settings;
        crate::instances::home(app);
    }
    go(app, tab);
}

/// Goes to them, at the page they were left at; from them, back to what was in view before (⌘,).
pub fn toggle(app: &mut App) {
    if shown(app) {
        (app.home, app.place) = app.settings_from;
        repaint();
    } else {
        let at = app.settings;
        open(app, at);
    }
}

/// The page of the Agent's host a tab is, when its host draws it.
#[cfg(feature = "desktop")]
fn host_view(tab: SettingsTab) -> Option<SettingsView> {
    match tab {
        SettingsTab::Look => Some(SettingsView::Appearance),
        SettingsTab::Agent(view) => Some(view),
        SettingsTab::Api(_) | SettingsTab::About => None,
    }
}

/// The tab a page of the Agent's host is. (Its providers are those of the page with their language models.)
#[cfg(feature = "desktop")]
fn tab_of(view: SettingsView) -> SettingsTab {
    match view {
        SettingsView::Appearance => SettingsTab::Look,
        SettingsView::Providers => SettingsTab::Api(Side::Llm),
        view => SettingsTab::Agent(view),
    }
}

/// Shows a page: one the Agent's host draws starts it (once) and is opened there; leaving one closes it there.
fn go(app: &mut App, tab: SettingsTab) {
    crate::media::drop_drafts(app);
    app.settings = tab;
    #[cfg(feature = "desktop")]
    match host_view(tab) {
        Some(view) => {
            crate::agent::start(app);
            if let Some(m) = crate::agent::host(app) {
                page::show_settings(m, view);
            }
        }
        None => {
            if let Some(m) = crate::agent::host(app) {
                page::leave_settings(m);
            }
        }
    }
    repaint();
}

/// Keeps the Agent's host in step, every tick: a page of its settings opened in there is shown here; with the settings
/// left for another page, whichever way, the one open in there is closed.
#[cfg(feature = "desktop")]
pub fn follow_agent(app: &mut App) {
    let (here, tab) = (shown(app), app.settings);
    let was = std::mem::replace(&mut app.agent.settings_shown, here);
    let Some(m) = crate::agent::host(app) else { return };
    match (page::settings_open(m), here) {
        (Some(_), false) if was => page::leave_settings(m),
        (Some(view), _) if !here || tab != tab_of(view) => open(app, tab_of(view)),
        (None, true) => {
            if let Some(view) = host_view(tab) {
                page::show_settings(m, view);
            }
        }
        _ => {}
    }
}

/// Whether the page shown is one the Agent's host draws, or its Claude Agent among the providers (the frame is then drawn
/// in its theme).
pub fn on_agent(app: &App) -> bool {
    #[cfg(not(feature = "desktop"))]
    return { let _ = app; false };
    #[cfg(feature = "desktop")]
    return shown(app) && (host_view(app.settings).is_some() || app.settings == SettingsTab::Api(Side::Llm) && app.media_desk.picked(Side::Llm) == crate::media::CLAUDE);
}

/// The page: the list of its pages, a line, the one picked.
pub fn page(app: &mut App) -> Page {
    let shown = match app.settings {
        SettingsTab::Look => look_page(app),
        SettingsTab::Api(side) => super::media::page(app, side),
        SettingsTab::About => own_page("korat-settings-about", "关于", about(app)),
        #[cfg(feature = "desktop")]
        SettingsTab::Agent(view) => agent_page(app, view),
    };
    let side = col().key("korat-settings-side").flex1().min_w(0.0).h_full().child(col().key(("korat-settings-page", app.settings)).w_full().flex1().min_h(0.0).child(shown)).turns(app.settings);
    Page { tabs: Vec::new(), tools: Vec::new(), body: row().key("korat-settings").w_full().flex1().min_h(0.0).child(rail(app)).child(side) }
}

/// The list of pages: this app's, then the Agent's under its name.
fn rail(app: &App) -> E {
    let (p, t) = (palette(), theme());
    let w = if window_size().0 <= 860.0 { 154.0 } else { 190.0 };
    let newer = crate::update::offered(app).is_some() || matches!(app.update.state, crate::update::State::Ready { .. });
    let item = |tab: SettingsTab, ic: &'static str, name: &'static str, dot: bool| {
        let on = app.settings == tab;
        let color = if on { p.text } else { p.sub };
        let mut r = row()
            .key(("korat-settings-tab", tab))
            .w_full()
            .h(34.0)
            .px(10.0)
            .gap(8.0)
            .items_center()
            .shrink0()
            .radius(CORNER)
            .when(on, |e| e.bg(p.card))
            .at_once()
            .when(!on, |e| e.hover_bg(p.hover))
            .role(Role::Tab)
            .aria_selected(on)
            .child(icon(ic, 16.0).color(color))
            .child(text(name).ty(if on { BODY_SMALL_STRONG } else { BODY_SMALL }).color(color).ellipsis().flex1().min_w(0.0));
        if dot {
            r = r.child(div().size(6.0, 6.0).radius(3.0).bg(p.amber).shrink0());
        }
        r.on_click(move |app: &mut App| go(app, tab))
    };
    let mut c = col().key("korat-settings-rail").w(w).h_full().shrink0().px(8.0).pt(8.0).pb(12.0).gap(2.0).scroll_y().border_right(t.divider).role(Role::TabList);
    for (tab, ic, name) in OWN {
        c = c.child(item(tab, ic, name, tab == SettingsTab::About && newer));
    }
    #[cfg(feature = "desktop")]
    {
        c = c.child(row().w_full().pt(9.0).pb(2.0).px(10.0).shrink0().child(text("Agent").ty(FINE).color(p.dim).nowrap()));
        for (view, ic, name) in AGENT {
            c = c.child(item(SettingsTab::Agent(view), ic, name, false));
        }
    }
    c
}

/// One of this app's pages: what it has, scrolled.
fn own_page(key: &'static str, name: &'static str, body: E) -> E {
    // (no title over it: the rail names it; a screen reader is told)
    col().key(key).w_full().flex1().min_h(0.0).scroll_y().role(Role::Region).aria_label(crate::i18n::tr(name)).child(col().w_full().max_w(720.0).pt(PAGE_TOP).px(PAGE_X).pb(30.0).child(body))
}

/// One of the Agent's pages, as its host draws it.
#[cfg(feature = "desktop")]
fn agent_page(app: &mut App, view: SettingsView) -> E {
    agent_part(app, |m| page::settings_page(m, view))
}

/// How the whole app looks: the Agent's host draws the page, with this app's theme and language on it (`agent::dress`
/// says what they are, `agent::tick` takes what is chosen there). A host that could not start leaves those two, here.
fn look_page(app: &mut App) -> E {
    #[cfg(feature = "desktop")]
    {
        crate::agent::start(app);
        if app.agent.app.is_some() {
            return agent_page(app, SettingsView::Appearance);
        }
        toast_while("korat-agent-failed", app.agent.failed.as_deref());
    }
    own_page("korat-settings-look", "外观", own_look(app))
}

/// A part of the page the Agent's host draws (starting it, once).
#[cfg(feature = "desktop")]
pub(super) fn agent_part(app: &mut App, draw: impl FnOnce(&mut agent_client::App) -> fluent::el::El<agent_client::App>) -> E {
    crate::agent::start(app);
    match app.agent.app.as_deref_mut() {
        Some(m) => {
            m.window_zoom = 1.0;
            m.frame_no += 1;
            draw(m).lens(crate::agent::host)
        }
        None => super::agent_failed(app),
    }
}

// ---------------------------------------------------------------- what the pages are made of

/// A hairline between rows, fading out at its ends.
pub fn line() -> E {
    super::widgets::fade_line()
}

/// A row: its name in the names' column, then what sets it (as high as that is: the name stays by its first line).
pub fn item(name: &'static str, control: E) -> E {
    let p = palette();
    let label = row().w(LABEL_W).h(FIELD_H).items_center().shrink0().child(text(name).ty(BODY_SMALL).color(p.sub).nowrap());
    row().w_full().gap(12.0).items_start().child(label).child(div().flex1().min_w(0.0).child(control))
}

/// The head of a part of a page: its name, its tools at the end.
pub fn section(name: &'static str, tools: Vec<E>) -> E {
    counted(name, 0, tools)
}

/// The same with how many it has after its name (none: nothing is said).
pub fn counted(name: &'static str, count: usize, tools: Vec<E>) -> E {
    let p = palette();
    let mut head = row().w_full().h(36.0).gap(4.0).items_center().shrink0().child(raw_text(crate::i18n::many(name)).ty(BODY_SMALL_STRONG).color(p.text).nowrap());
    if count > 0 {
        head = head.child(raw_text(count.to_string()).ty(BODY_SMALL).color(p.dim).ml(4.0));
    }
    head = head.child(div().flex1());
    for t in tools {
        head = head.child(t);
    }
    head
}

/// A hairline with room around it: between two parts of a page.
pub fn parting() -> E {
    div().w_full().py(10.0).shrink0().child(line())
}

/// Rows one under the other, a hairline between each two.
pub fn rows(all: Vec<E>) -> E {
    let mut c = col().w_full();
    for (i, r) in all.into_iter().enumerate() {
        if i > 0 {
            c = c.child(line());
        }
        c = c.child(r);
    }
    c
}

/// A field on the page's ground; what is typed goes to `done` when it is left or Enter is pressed.
pub fn well_field(key: impl std::hash::Hash + Clone + 'static, value: &str, hint: &str, mono: bool, done: impl Fn(&mut App, String) + 'static) -> E {
    // (left as it was: nothing to do)
    let was = value.to_owned();
    let done = Rc::new(move |app: &mut App, v: String| {
        if v != was {
            done(app, v);
        }
    });
    let left = done.clone();
    let f = field::<App>(key, value.to_owned()).ty(if mono { MONO_BODY } else { BODY_SMALL }).bare().placeholder(hint.to_owned()).on_submit(move |app, v| done(app, v)).on_blur(move |app, v| left(app, v)).build();
    well(f)
}

/// The box of a field, with whatever else is in it: the one shape of what is typed into.
pub fn well(inner: E) -> E {
    row().w_full().h(FIELD_H).px(10.0).items_center().radius(CORNER).bg(palette().card).field_box(false).child(div().flex1().min_w(0.0).child(inner))
}

/// A dropdown of a row, `w` wide.
pub fn pick(key: impl std::hash::Hash + Clone, names: Vec<std::sync::Arc<str>>, at: usize, w: f32, on_change: impl Fn(&mut App, usize) + 'static) -> E {
    let p = palette();
    select::<App>(key, names, at, on_change).bg(p.card).hover_bg(p.card.over(p.hover)).radius(CORNER).h(FIELD_H).w(w).shrink0()
}

/// The tools at a row's end (none where a row has not got one: its room stays).
pub fn tools<const N: usize>(all: [Option<E>; N]) -> E {
    let mut r = row().h(FIELD_H).gap(4.0).items_center().justify_end().shrink0();
    for t in all {
        r = r.child(t.unwrap_or_else(|| div().size(28.0, 28.0).shrink0()));
    }
    r
}

// ---------------------------------------------------------------- the app's own

/// The theme and the language, where the Agent's host cannot draw them.
fn own_look(app: &App) -> E {
    let themes = ["system", "light", "dark"];
    let theme = choice("korat-set-theme", &["跟随系统", "浅色", "深色"], themes.iter().position(|t| *t == app.saved.theme).unwrap_or(0), move |app: &mut App, i| {
        app.saved.theme = themes[i].to_owned();
        app.save();
        repaint();
    });
    let langs: Vec<&str> = std::iter::once("").chain(Lang::all().map(Lang::code)).collect();
    let names: Vec<Arc<str>> = std::iter::once(crate::i18n::tr("跟随系统")).chain(Lang::all().map(|l| Arc::from(l.name()))).collect();
    let lang = pick("korat-set-lang", names, langs.iter().position(|l| *l == app.saved.lang).unwrap_or(0), 200.0, move |app: &mut App, i| {
        app.saved.lang = langs[i].to_owned();
        crate::i18n::set(crate::i18n::of_setting(langs[i]));
        app.save();
        repaint();
    });
    rows(vec![one("主题", theme), one("语言", lang)])
}

/// A row of a page with room above and under it.
fn one(name: &'static str, control: E) -> E {
    div().w_full().py(8.0).child(item(name, control))
}

/// The version and its updates, the licence.
/// Whose models ask to be named here, with a link, wherever they can be used (ACE Music v1 Flash Community License, section 3, "Attribution link").
const CREDITS: &[(&str, &str)] = &[("ACE Music", "https://acemusic.ai")];

fn about(app: &App) -> E {
    let p = palette();
    let credits = CREDITS.iter().map(|(name, url)| {
        let url = *url;
        row().key(("korat-credit", *name)).gap(5.0).items_center().cursor(fluent::CursorKind::Hand).tip(url).on_click(move |_: &mut App| crate::jobs::open_url(url)).child(raw_text(*name).ty(CAPTION).color(p.sub)).child(icon("ExternalLink", 11.0).color(p.sub))
    });
    // (GPL-3.0 §5(d): the copyright, no warranty, the license and where it is)
    let legal = col()
        .w_full()
        .pt(16.0)
        .gap(3.0)
        .child(raw_text("Copyright (C) 2026 The Korat Authors · GPL-3.0-or-later").ty(CAPTION).color(p.dim).selectable())
        .child(text("不提供任何担保；可按这份许可证再发布、修改（全文：随附的 LICENSE）").ty(CAPTION).color(p.dim).selectable());
    col().w_full().child(rows(vec![one("版本", version(app)), one("致谢", row().h(FIELD_H).gap(16.0).items_center().children(credits))])).child(line()).child(legal)
}

/// This app's version; when the release index has a newer one, the button that puts it in: a click downloads it (the
/// percentage shows), the next one restarts into it.
fn version(app: &App) -> E {
    use crate::update::State;
    let p = palette();
    let mut r = row().h(FIELD_H).gap(12.0).items_center().child(raw_text(format!("Korat {}", crate::releases::APP_VERSION)).ty(BODY_SMALL).color(p.text).nowrap().selectable());
    let note = |words: String| text(words).ty(CAPTION).color(p.dim).nowrap();
    match &app.update.state {
        State::Downloading { got, total, .. } => {
            let percent = if *total > 0 { (got * 100 / total).min(100) } else { 0 };
            r = r.child(spinner(14.0)).child(note(format!("下载更新 {percent}%")));
        }
        State::Ready { version, .. } => r = r.child(accent_button("重启更新").h(30.0).tip(format!("换成 {version} 并重新打开")).on_click(crate::update::restart)),
        State::Applying { .. } => r = r.child(spinner(14.0)),
        State::Idle | State::Failed(_) => {
            let failed = if let State::Failed(e) = &app.update.state { Some(format!("更新失败：{e}")) } else { None };
            toast_while("korat-update-error", failed.as_deref());
            if let Some(up) = crate::update::offered(app) {
                let rel = &up.release;
                let tip = format!("{}（{}）{}", rel.version, rel.channel_name(), if rel.notes.is_empty() { String::new() } else { format!("：{}", rel.notes) });
                r = r.child(accent_button(format!("更新到 {}", rel.version)).h(30.0).tip(tip).on_click(crate::update::start));
            } else if app.releases_busy {
                r = r.child(spinner(14.0));
            } else {
                if matches!(app.releases, Some(Err(_))) {
                    r = r.child(note("检查更新失败".into()));
                } else if app.releases.is_some() {
                    r = r.child(note("已是最新".into()));
                }
                r = r.child(button("检查更新").h(30.0).on_click(|app: &mut App| {
                    if !app.demo {
                        app.check_releases();
                    }
                    repaint();
                }));
            }
        }
    }
    r
}
