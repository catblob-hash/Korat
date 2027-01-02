//! The settings' two pages of providers (`media::Side`): the same list and the same side beside it, with a provider's
//! language models on one (`super::api`) and its media models on the other; a provider that has both is on both, with
//! the same keys. On the left the providers (in the order they are dragged into), a green dot on those turned on; on the
//! right the one picked: its name with what opens more of it beside it (its console's page of keys, the dialog of one of
//! the user's own: its name, address and format), the switch that turns it on at the end; under that its keys, its
//! options (of its media models, on their page) and its models. All of them are rows of one shape: what it is, then its
//! tools; what is set of one is set in a dialog, and both kinds of models are taken from its list in one
//! (`super::pull`). What it all means is in `crate::media`; how it is set, in `super::settings`. Among the ones with
//! language models is the Agent's Claude Agent, which runs the Claude Code CLI: its side is the Agent's own, as its host
//! draws it (`agent_page::page::claude_agent_page`), and only the Agent asks it.

use std::rc::Rc;
use std::sync::Arc;

use super::el::*;
use super::pull;
use super::settings::{FIELD_H, PAGE_X, parting, pick, rows as lined, section, tools, well, well_field};
use super::widgets::{E, list_sheet, sheet_group, sheet_head, sheet_row, sheet_search, spinner, ticked, tool};
use crate::app::{App, Dialog, SettingsTab};
use crate::brand::palette;
use crate::media::{self, Auth, CLAUDE, Kind, Model, Own, OwnModel, Provider, Side, catalog};
use fluent::theme::*;
use fluent::{Key, KeyPress};

/// The most the picked provider's side takes.
const PANE_W: f32 = 720.0;
/// The rail of providers, as wide as the Agent's.
const RAIL_W: f32 = 216.0;

/// Goes to a provider's keys, from a media node: with its media models, else (one with none, which a request of the user's
/// own asks) with its language models. None named: at the one picked there last.
pub fn open(app: &mut App, provider: &str) {
    let side = if provider.is_empty() || Side::Media.has(&app.saved, provider) { Side::Media } else { Side::Llm };
    if !provider.is_empty() {
        app.media_desk.pick(side, provider);
    }
    super::settings::open(app, SettingsTab::Api(side));
}

pub fn page(app: &mut App, side: Side) -> E {
    if !side.has(&app.saved, app.media_desk.picked(side)) {
        let first = rows(app, side, "").first().map(|r| r.id.clone()).unwrap_or_default();
        app.media_desk.pick(side, &first);
    }
    let on = app.media_desk.picked(side).to_owned();
    #[cfg(feature = "desktop")]
    if on == CLAUDE {
        let pane = col().key(("korat-media-pane", side, on.clone())).flex1().min_w(0.0).h_full().child(super::settings::agent_part(app, agent_page::page::claude_agent_page));
        return page_of(list(app, side, &on), pane);
    }
    let pane = match (app.own_media(&on).cloned(), catalog::provider(&on)) {
        (Some(o), _) => own(app, side, &o),
        (None, Some(p)) => known_one(app, side, p),
        _ => div(),
    };
    let pane = col().key(("korat-media-pane", side, on.clone())).flex1().min_w(0.0).h_full().scroll_y().child(col().w_full().max_w(PANE_W).pt(4.0).px(PAGE_X).pb(40.0).shrink0().child(pane));
    page_of(list(app, side, &on), pane)
}

/// The list and what it opens, side by side (as high as the page, however long what is in them is).
fn page_of(list: E, pane: E) -> E {
    row().key("korat-media").w_full().flex1().min_h(0.0).child(list).child(pane)
}

// ---------------------------------------------------------------- the providers

struct Row {
    id: String,
    name: String,
    own: bool,
    /// It is turned on.
    lit: bool,
}

/// The providers of a page in their order (`media::order`), those that are searched for (by a media model they run too,
/// where those are).
fn rows(app: &App, side: Side, q: &str) -> Vec<Row> {
    let q = q.trim().to_lowercase();
    let hit = |p: &Provider| p.id.contains(&q) || p.name.to_lowercase().contains(&q) || p.en.to_lowercase().contains(&q) || side == Side::Media && p.routes.iter().filter_map(|r| catalog::model(&r.model)).any(|m| m.title.to_lowercase().contains(&q));
    let on = |id: &str| side.on(&app.saved, id);
    media::order(&app.saved)
        .into_iter()
        .filter(|id| side.has(&app.saved, id))
        .filter_map(|id| {
            #[cfg(not(feature = "desktop"))]
            if id == CLAUDE {
                return None;
            }
            #[cfg(feature = "desktop")]
            if id == CLAUDE {
                let found = ["claude agent", "claude code", "anthropic"].iter().any(|n| n.contains(&q));
                let lit = app.agent.app.as_deref().and_then(agent_page::page::claude_agent).is_some_and(|p| p.enabled);
                return found.then(|| Row { name: "Claude Agent".into(), own: false, lit, id });
            }
            if let Some(o) = app.own_media(&id) {
                return o.name.to_lowercase().contains(&q).then(|| Row { name: o.name.clone(), own: true, lit: on(&id), id });
            }
            let p = catalog::provider(&id).filter(|p| hit(p))?;
            // (signed in to on the computer Korat is on)
            if cfg!(target_family = "wasm") && matches!(p.auth, Auth::Chatgpt {}) {
                return None;
            }
            Some(Row { name: p.name.clone(), own: false, lit: on(&id), id })
        })
        .collect()
}

/// The providers: a search over them, the list, whose rows are dragged into another order (Alt and an arrow moves one
/// by the keyboard), a button under it that adds one's own.
fn list(app: &App, side: Side, on: &str) -> E {
    let (p, t) = (palette(), theme());
    let q = use_state(("korat-media-q", side), String::new);
    let set = q.clone();
    let f = field::<App>(("korat-media-search", side), q.get())
        .ty(CAPTION)
        .bare()
        .on_change(move |_, v| {
            set.set(v);
            repaint();
        })
        .build();
    let find = row().key("korat-media-find").h(30.0).pl(8.0).pr(3.0).gap(6.0).items_center().radius(CORNER).bg(p.card).field_box(false).child(icon("Search", 13.0).color(p.dim)).child(div().flex1().min_w(0.0).child(f));
    let scroller = ("korat-media-list", side);
    let mut c = col().key(scroller).w_full().flex1().min_h(0.0).pt(8.0).pb(2.0).px(9.0).gap(3.0).scroll_y();
    // (some of them, as a search finds them, have no order of their own)
    let whole = q.get().trim().is_empty();
    let sort = sort("korat-media-order");
    sort.step();
    for r in rows(app, side, &q.get()) {
        let chosen = r.id == on;
        let pick = r.id.clone();
        let shown = if r.own { r.name.clone() } else { crate::i18n::tr(&r.name).to_string() };
        let initial: String = shown.trim().chars().next().map_or_else(|| "?".to_owned(), |c| c.to_uppercase().collect());
        let avatar = row().size(22.0, 22.0).center().radius(6.0).shrink0().bg(p.press).child(raw_text(initial).ty(FINE).color(p.sub).nowrap());
        let mut line = row()
            .key(("korat-media-row", r.id.clone()))
            .w_full()
            .min_h(30.0)
            .pl(5.0)
            .pr(10.0)
            .gap(7.0)
            .items_center()
            .shrink0()
            .radius(CORNER)
            .at_once()
            // (one held lies over the others)
            .map(|e| match (sort.lifted(&r.id), chosen) {
                (true, _) => e.bg(t.flyout.over(p.press)).hairline(t.field_stroke),
                (_, true) => e.bg(p.card),
                _ => e.hover_bg(p.hover),
            })
            .role(Role::Button)
            .aria_pressed(chosen)
            .child(avatar)
            .child(raw_text(shown).ty(if chosen { CAPTION_STRONG } else { CAPTION }).color(if r.lit || chosen { p.text } else { p.sub }).ellipsis().flex1().min_w(0.0));
        // (green: turned on)
        if r.lit {
            line = line.child(div().key(("korat-media-lit", r.id.clone())).size(6.0, 6.0).radius(3.0).bg(p.eye).shrink0());
        }
        let ends = sort.clone();
        line = line.on_click(move |app: &mut App| {
            if ends.swallows_click() {
                return;
            }
            app.media_desk.pick(side, &pick);
            app.media_desk.shown.clear();
            repaint();
        });
        if whole {
            let all = |app: &App| media::order(&app.saved).into_iter().filter_map(|id| rect_of(("korat-media-row", id.clone())).map(|r| (id, r))).collect();
            let (put, by_key) = (r.id.clone(), r.id.clone());
            line = line.on_pointer(sort.handle(&r.id, scroller, all, move |app: &mut App, next, after| media::put(app, &put, next, after))).aria_keyshortcuts("Alt+ArrowUp Alt+ArrowDown").on_key(move |app: &mut App, k| {
                let moves = k.alt && matches!(k.key, Key::Up | Key::Down);
                if moves {
                    let listed: Vec<String> = rows(app, side, "").into_iter().map(|r| r.id).collect();
                    media::nudge(app, &by_key, k.key == Key::Down, &listed);
                }
                moves
            });
        }
        c = c.child(sort.place(&r.id, line));
    }
    let add = button("").key("korat-media-add").w_full().h(30.0).gap(6.0).child(icon("Plus", 13.0).color(p.sub)).child(text("自定义提供商").ty(CAPTION).color(p.sub).nowrap()).on_click(|app: &mut App| {
        media::new_own(app);
        focus_request(("field", "korat-own-name"));
    });
    let rail = col().key("korat-media-rail").w(RAIL_W).h_full().shrink0().border_right(t.divider).child(div().w_full().pt(9.0).px(9.0).shrink0().child(find)).child(c).child(div().w_full().pt(8.0).px(9.0).pb(9.0).shrink0().child(add));
    sort.escapes(rail)
}

/// The first row of a provider's side: its name and the buttons that open more of it beside it, what turns it on at the
/// end.
fn pane_head(name: E, tools: Vec<E>, end: E) -> E {
    let mut left = row().flex1().min_w(0.0).gap(2.0).items_center().child(name.ty(BODY_STRONG).color(palette().text).ellipsis().min_w(0.0).mr(4.0));
    for t in tools {
        left = left.child(t);
    }
    row().w_full().h(40.0).mb(6.0).gap(12.0).items_center().shrink0().child(left).child(end)
}

/// The button that asks a provider for its list, of its language models as of its media models: what it answers is in a
/// dialog, to keep some of.
pub(super) fn pull_button(key: impl std::hash::Hash, busy: bool, ask: impl Fn(&mut App) + 'static) -> E {
    let p = palette();
    subtle_button("").key(key).h(28.0).px(9.0).gap(7.0).child(if busy { spinner(13.0) } else { icon("RefreshCw", 13.0).color(p.sub) }).child(text("拉取模型").ty(BODY_SMALL).color(p.sub).nowrap()).on_click(move |app: &mut App| {
        ask(app);
        repaint();
    })
}

/// The switch that turns a provider on for the models of the page: only one turned on runs any.
fn on_switch(app: &App, side: Side, provider: &str) -> E {
    let on = side.on(&app.saved, provider);
    let to = provider.to_owned();
    switch(on, move |app: &mut App| media::turn(app, side, &to, !on)).key(("korat-media-on", provider.to_owned())).tip(if on { "停用" } else { "启用" })
}

/// The button to the page of a provider's console where its keys are made.
fn keys_page(url: &'static str) -> E {
    tool("korat-media-get", "ExternalLink", "获取密钥", 28.0, 14.0).on_click(move |_: &mut App| crate::jobs::open_url(url))
}

// ---------------------------------------------------------------- one of the catalogue's

fn known_one(app: &App, side: Side, v: &'static Provider) -> E {
    let page = (!v.keys_url.is_empty()).then(|| keys_page(&v.keys_url)).into_iter().collect();
    let mut parts = vec![if matches!(v.auth, Auth::Chatgpt {}) { accounts(app, v) } else { keys(app, &v.id, Some(v)) }];
    match side {
        Side::Llm => parts.push(super::api::section_of(app, &v.id)),
        Side::Media => {
            parts.extend(options(app, &v.id, v));
            parts.push(models(app, &v.id));
        }
    }
    pane(pane_head(text(v.name.clone()), page, on_switch(app, side, &v.id)), parts)
}

/// A provider's side: its head, its parts under it with a fading line between each two.
fn pane(head: E, parts: Vec<E>) -> E {
    let mut c = col().w_full().child(head);
    for (i, part) in parts.into_iter().enumerate() {
        if i > 0 {
            c = c.child(parting());
        }
        c = c.child(part);
    }
    c
}

// ---------------------------------------------------------------- what is set once for all its models

/// The options of the format a provider speaks, which are its media models' requests': a row each.
fn options(app: &App, provider: &str, v: &'static Provider) -> Option<E> {
    let p = palette();
    if v.options.is_empty() {
        return None;
    }
    let one = |name: E, set: E| row().w_full().min_h(40.0).py(4.0).gap(12.0).items_center().child(name).child(set);
    let mut all = Vec::new();
    for o in &v.options {
        let at = media::options_id(provider, v);
        let key = ("korat-media-opt", at.clone(), o.key.clone());
        let now = media::option(&app.saved, &at, o);
        let mut name = row().flex1().min_w(0.0).items_center().child(text(o.label().0).ty(BODY_SMALL).color(p.text).nowrap());
        if !o.tip.is_empty() {
            name = name.tip(o.tip.clone());
        }
        let set = match o.kind {
            catalog::Wk::Toggle => {
                let on = now.as_bool().unwrap_or(false);
                switch(on, move |app: &mut App| app.set_media_option(&at, o, serde_json::json!(!on))).key(key)
            }
            catalog::Wk::Choice => {
                let names: Vec<Arc<str>> = o.of.iter().map(|x| Arc::from(&*crate::i18n::tr(&catalog::choice_text(x)))).collect();
                let at_now = o.of.iter().position(|x| *x == now).unwrap_or(0);
                pick(key, names, at_now, 180.0, move |app, i| app.set_media_option(&at, o, o.of[i].clone()))
            }
            _ => {
                let was = now.as_str().unwrap_or_default().to_owned();
                div().w(240.0).shrink0().child(well_field(key, &was, "", false, move |app, typed| app.set_media_option(&at, o, serde_json::json!(typed.trim()))))
            }
        };
        all.push(one(name, set));
    }
    Some(lined(all))
}

// ---------------------------------------------------------------- keys

/// The keys of a provider (`v`: none for one of the user's own): a line each; the + over them adds one in a dialog.
fn keys(app: &App, provider: &str, v: Option<&'static Provider>) -> E {
    let to = provider.to_owned();
    let add = tool(("korat-media-key-add", provider.to_owned()), "Plus", "添加密钥", 28.0, 15.0).on_click(move |app: &mut App| {
        media::new_key(app, &to);
        focus_first(app);
    });
    let rows = app.saved.media.keys.iter().filter(|k| k.provider == provider).map(|k| key_line(app, k, v)).collect();
    col().w_full().child(section("密钥", vec![add])).child(lined(rows))
}

/// Puts the caret in the key's dialog: in its key, where it is new; in its name, where it is not.
fn focus_first(app: &App) {
    let Some(e) = app.media_desk.editing.as_ref() else { return };
    match media::cred_of(&app.saved, &e.provider).into_iter().find(|c| !c.plain).filter(|_| e.new) {
        Some(c) => focus_request(("field", ("korat-media-secret", e.id.clone(), c.key.clone(), false))),
        None => focus_request(("field", ("korat-media-key-name", e.id.clone()))),
    }
}

/// How wide a key's name is on its line at least (names as short as "1" line up what follows them) and at most.
const NAME_W: (f32, f32) = (56.0, 160.0);

/// A key as it is: its name, its region and the parts of it in plain sight, whether it is filled in; what sets or
/// removes it. What is wrong with it, under it.
fn key_line(app: &App, k: &media::Key, v: Option<&'static Provider>) -> E {
    let p = palette();
    let mut said = row().flex1().min_w(0.0).gap(10.0).items_center();
    if let Some(r) = v.and_then(|v| region_of(v, &k.region)) {
        said = said.child(text(r.name.clone()).ty(BODY_SMALL).color(p.sub).nowrap().shrink0());
    }
    // (those of its provider's format: another's it spoke stay under their names, out of sight)
    for c in media::cred_of(&app.saved, &k.provider).into_iter().filter(|c| c.plain) {
        if let Some(v) = k.plain.get(&c.key) {
            said = said.child(raw_text(v.clone()).ty(MONO_BODY).color(p.sub).nowrap().shrink0().tip(crate::i18n::tr(&c.label).to_string()));
        }
    }
    // (what it is with stays whole; the bullets give way)
    said = said.child(if k.has_key { raw_text("••••••••").ty(MONO_BODY).color(p.dim).ellipsis().min_w(0.0) } else { text("未填写密钥").ty(BODY_SMALL).color(p.dim).ellipsis().min_w(0.0) });
    let (set, out) = (k.id.clone(), k.id.clone());
    let edit = tool(("korat-media-key-set", k.id.clone()), "Pencil", "编辑", 28.0, 13.0).on_click(move |app: &mut App| {
        media::edit_key(app, &set);
        focus_first(app);
    });
    let gone = tool(("korat-media-x", k.id.clone()), "X", "删除密钥", 28.0, 13.0).on_click(move |app: &mut App| media::remove_key(app, &out));
    let name = raw_text(k.name.clone()).ty(BODY_SMALL).color(p.text).ellipsis().min_w(NAME_W.0).max_w(NAME_W.1).shrink0();
    let r = row().key(("korat-media-key", k.id.clone())).w_full().h(40.0).gap(12.0).items_center().child(name).child(said).child(tools([Some(edit), Some(gone)]));
    toast_while(("korat-media-key-error", &k.id), app.media_desk.errors.get(&k.id).filter(|_| app.media_desk.editing.is_none()).map(String::as_str));
    r
}

/// The region of a provider's a key is at, where it has several to pick from.
fn region_of<'a>(v: &'a Provider, at: &str) -> Option<&'a catalog::Region> {
    (v.regions.len() > 1).then(|| v.regions.iter().find(|r| r.base == at).unwrap_or(&v.regions[0]))
}

/// What a key, an address, an id is typed of: letters, digits and the signs a program reads (an input method types
/// letters while such a field has the caret, rather than composing words it could not show).
fn latin(c: char) -> bool {
    c.is_ascii_graphic()
}

/// A row of a dialog: its name, what sets it.
pub(super) fn dialog_item(name: &str, control: E) -> E {
    sheet_item(crate::i18n::tr(name).to_string(), control)
}

/// A dialog that sets something: what it is and of whom, its rows, what is wrong, its buttons at the foot.
pub(super) fn dialog_of(width: f32, title: &'static str, about: String, rows: Vec<E>, under: Option<E>, foot: Vec<E>, close: fn(&mut App)) -> Sheet<App> {
    Sheet::new("korat-dialog", width, crate::i18n::tr(title).to_string(), crate::i18n::tr("关闭").to_string(), close).about(about).child(rows).child(under.map(sheet_under)).foot(foot)
}

/// The foot of a dialog that keeps what is typed in it: what leaves it, what keeps it (while it can). The keys of its
/// buttons are `<key>-cancel` and `<key>-save`.
pub(super) fn dialog_foot(key: &str, keep: &'static str, can: bool, save: fn(&mut App), close: fn(&mut App)) -> Vec<E> {
    let ok = accent_button(keep).key(format!("{key}-save"));
    vec![button("取消").key(format!("{key}-cancel")).on_click(close), if can { ok.on_click(save) } else { ok.disabled(true) }]
}

/// Escape in a field of a dialog closes it.
pub(super) fn leaves(close: fn(&mut App)) -> impl Fn(&mut App, &KeyPress) -> bool + 'static {
    move |app, k| {
        if k.key == Key::Escape {
            close(app);
            return true;
        }
        false
    }
}

/// What is typed into the key being set, put where `f` puts it.
fn drafting(f: impl Fn(&mut media::KeyEdit, String) + 'static) -> impl Fn(&mut App, String) + 'static {
    move |app, typed| {
        if let Some(e) = app.media_desk.editing.as_mut() {
            f(e, typed);
        }
    }
}

/// The dialog of a key being added or set: its name, its region, the parts of it in plain sight, the key itself. Kept
/// as typed when it is saved (`media::save_key`); a new one is kept once something secret is typed in it.
pub fn key_dialog(app: &App) -> E {
    let Some(e) = app.media_desk.editing.as_ref() else { return div() };
    let id = e.id.clone();
    let v = catalog::provider(&e.provider).filter(|v| v.builtin);
    let parts = media::cred_of(&app.saved, &e.provider);
    let stored = app.saved.media.keys.iter().find(|k| k.id == e.id);
    let save = |app: &mut App, _: String| media::save_key(app);
    let mut rows = Vec::new();
    let name = field::<App>(("korat-media-key-name", id.clone()), e.name.clone())
        .ty(BODY_SMALL)
        .bare()
        .max_chars(24)
        .placeholder(media::next_key_name(&app.saved, &e.provider, &e.id))
        .on_change(drafting(|e, t| e.name = t))
        .on_submit(save)
        .on_key(leaves(media::close_key))
        .build();
    rows.push(dialog_item("名称", well(name)));
    if let Some(v) = v.filter(|v| v.regions.len() > 1) {
        let names: Vec<Arc<str>> = v.regions.iter().map(|r| Arc::from(&*crate::i18n::tr(&r.name))).collect();
        let now = v.regions.iter().position(|r| r.base == e.region).unwrap_or(0);
        rows.push(dialog_item(
            "区域",
            pick(("korat-media-region", id.clone()), names, now, 220.0, move |app, i| {
                if let Some(e) = app.media_desk.editing.as_mut() {
                    e.region = if i == 0 { String::new() } else { v.regions[i].base.clone() };
                }
            }),
        ));
    }
    for c in parts.iter().filter(|c| c.plain) {
        let part = c.key.clone();
        let f = field::<App>(("korat-media-plain", id.clone(), c.key.clone()), e.plain.get(&c.key).cloned().unwrap_or_default())
            .ty(MONO_BODY)
            .bare()
            .only(latin)
            .on_change(drafting(move |e, t| drop(e.plain.insert(part.clone(), t))))
            .on_submit(save)
            .on_key(leaves(media::close_key))
            .build();
        let row = well(f);
        rows.push(dialog_item(&c.label, if c.tip.is_empty() { row } else { row.tip(crate::i18n::tr(&c.tip).to_string()) }));
    }
    // (a key of one part that is there is that part, needed or not)
    let secret: Vec<&&'static catalog::Cred> = parts.iter().filter(|c| !c.plain).collect();
    let sole = secret.len() == 1;
    for c in &secret {
        rows.push(dialog_item(&c.label, secret_field(app, e, stored, c, c.optional && !sole)));
    }
    let typed = e.typed.values().any(|v| !v.trim().is_empty());
    let foot = dialog_foot("korat-media-key", if e.new { "添加" } else { "保存" }, !e.new || typed, media::save_key, media::close_key);
    let about = v.map_or_else(|| media::provider_name(&app.saved, &e.provider).unwrap_or_default(), |v| crate::i18n::tr(&v.name).to_string());
    toast_while(("korat-media-edit-error", &e.id), app.media_desk.errors.get(&e.id).map(String::as_str));
    dialog_of(480.0, if e.new { "添加密钥" } else { "编辑密钥" }, about, rows, None, foot, media::close_key).build()
}

/// One secret part of the key being set: kept out of sight, as bullets while it is typed (as it is, while it is shown).
/// Only Latin letters, digits and signs go in.
fn secret_field(app: &App, e: &media::KeyEdit, stored: Option<&media::Key>, c: &'static catalog::Cred, optional: bool) -> E {
    let part = c.key.clone();
    let shown = app.media_desk.shown.get(&e.id).map(|v| v.get(&part).cloned().unwrap_or_default());
    let seen = shown.is_some();
    let value = e.typed.get(&part).cloned().or(shown).unwrap_or_default();
    let filled = stored.is_some_and(|k| k.has_key);
    let hint = if filled && !optional { "••••••••••••••••".to_owned() } else { String::new() };
    let f = field::<App>(("korat-media-secret", e.id.clone(), part.clone(), seen), value)
        .ty(MONO_BODY)
        .bare()
        .obscure(!seen)
        .only(latin)
        .placeholder(hint)
        .on_change(move |app: &mut App, typed| {
            if let Some(e) = app.media_desk.editing.as_mut() {
                e.typed.insert(part.clone(), typed);
            }
        })
        .on_submit(|app: &mut App, _| media::save_key(app))
        .on_key(leaves(media::close_key))
        .build();
    let mut inner = row().flex1().min_w(0.0).gap(6.0).items_center().child(div().flex1().min_w(0.0).child(f));
    if let Some(k) = stored.filter(|k| k.has_key) {
        let look = k.id.clone();
        inner = inner.child(tool(("korat-media-see", k.id.clone()), if seen { "EyeOff" } else { "Eye" }, if seen { "隐藏" } else { "显示" }, 24.0, 14.0).mr(-6.0).on_click(move |app: &mut App| media::show_key(app, &look)));
    }
    well(inner)
}

/// Accounts signed in to in the browser, in place of keys: a line each.
fn accounts(app: &App, v: &'static Provider) -> E {
    let p = palette();
    let all: Vec<&media::Key> = app.saved.media.keys.iter().filter(|k| k.provider == v.id).collect();
    let enter = move |app: &mut App| {
        let id = media::add_key(app, &v.id);
        media::sign_in(app, &id);
    };
    // (another, once those there are signed in)
    let head = if all.is_empty() {
        Some(accent_button("登录 ChatGPT").key("korat-media-sign-in").h(30.0).on_click(enter))
    } else {
        all.iter().all(|k| k.has_key).then(|| tool("korat-media-account-add", "Plus", "添加账号", 28.0, 15.0).on_click(enter))
    };
    let mut rows = Vec::new();
    for k in &all {
        let busy = app.media_desk.signing.contains(&k.id);
        let (again, gone) = (k.id.clone(), k.id.clone());
        let mut r = row().key(("korat-media-account", k.id.clone())).w_full().h(40.0).gap(10.0).items_center();
        r = r.child(if k.has_key { raw_text(k.name.clone()).ty(BODY_SMALL).color(p.text).ellipsis().min_w(0.0) } else { text(if busy { "在浏览器里登录…" } else { "未登录" }).ty(BODY_SMALL).color(p.dim).nowrap() });
        toast_while(("korat-media-account-error", &k.id), app.media_desk.errors.get(&k.id).map(String::as_str));
        r = r.child(div().flex1());
        let mut act = None;
        if busy {
            act = Some(row().size(28.0, 28.0).center().shrink0().child(spinner(14.0)));
        } else if !k.has_key {
            r = r.child(button("登录").h(30.0).on_click(move |app: &mut App| media::sign_in(app, &again)));
        }
        let tip = if busy { "取消" } else { "退出登录" };
        rows.push(r.child(tools([act, Some(tool(("korat-media-out", k.id.clone()), "X", tip, 28.0, 13.0).on_click(move |app: &mut App| media::remove_key(app, &gone)))])));
    }
    col().w_full().child(section("账号", head.into_iter().collect())).child(lined(rows))
}

// ---------------------------------------------------------------- one of the user's own

/// One of the user's own: its keys, its language models, or its format's options and its media models. Its name, address
/// and format are set in its dialog, which the button beside its name opens.
fn own(app: &App, side: Side, o: &Own) -> E {
    let mut tools = Vec::new();
    if let Some(url) = media::at_home(o).map(|v| v.keys_url.as_str()).filter(|u| !u.is_empty()) {
        tools.push(keys_page(url));
    }
    let to = o.id.clone();
    tools.push(tool(("korat-media-set", o.id.clone()), "Settings2", "提供商设置", 28.0, 14.0).on_click(move |app: &mut App| {
        media::set_own(app, &to);
        focus_request(("field", "korat-own-name"));
    }));
    let format = catalog::provider(o.format());
    let mut parts = Vec::new();
    if !media::cred_of(&app.saved, &o.id).is_empty() {
        parts.push(keys(app, &o.id, None));
    }
    match side {
        Side::Llm => parts.push(super::api::section_of(app, &o.id)),
        Side::Media => {
            parts.extend(format.and_then(|v| options(app, &o.id, v)));
            // (a maker's own address has the maker's models; a relay the ones it was given)
            match media::at_home(o) {
                Some(v) if !v.routes.is_empty() => parts.push(runs(v)),
                Some(_) => {}
                None if format.is_some_and(|v| !v.routes.is_empty()) || !o.models.is_empty() => parts.push(models(app, &o.id)),
                None => {}
            }
        }
    }
    pane(pane_head(raw_text(o.name.clone()), tools, on_switch(app, side, &o.id)), parts)
}

/// The formats an address can speak on the page in view: those that take any model first. (And the one it has: the button
/// that tells it may have told one of the other page's.)
fn formats(app: &App, now: &str) -> Vec<&'static Provider> {
    let side = if let SettingsTab::Api(side) = app.settings { side } else { Side::Media };
    let mut v: Vec<&'static Provider> = catalog().providers.iter().filter(|p| !matches!(p.auth, Auth::Chatgpt {}) && (side.speaks(p) || p.id == now)).collect();
    v.sort_by_cached_key(|p| (p.id != media::COMMON, p.id != media::CUSTOM, !p.routes.iter().any(|r| r.model == "*"), p.name.to_lowercase()));
    v
}

/// What is typed into the dialog of one of the user's own, put where `f` puts it.
fn drafting_own(f: impl Fn(&mut media::OwnDraft, String) + 'static) -> impl Fn(&mut App, String) + 'static {
    move |app, typed| {
        if let Some(d) = app.media_desk.draft.as_mut() {
            f(d, typed);
            repaint();
        }
    }
}

/// The dialog of one of the user's own, being added or set: its name, its address (left empty: its format's own), the
/// format it speaks, picked or told by the button beside it. The one being set can be deleted here.
pub fn own_dialog(app: &App) -> E {
    let Some(d) = app.media_desk.draft.as_ref() else { return div() };
    let p = palette();
    let save = |app: &mut App, _: String| media::save_own(app);
    let name = field::<App>("korat-own-name", d.name.clone()).ty(BODY_SMALL).bare().max_chars(40).placeholder(media::draft_name(&app.saved, d)).on_change(drafting_own(|d, t| d.name = t)).on_submit(save).on_key(leaves(media::close_own)).build();
    let all = formats(app, &d.protocol);
    let names: Vec<Arc<str>> = all.iter().map(|v| Arc::from(&*crate::i18n::tr(&v.name))).collect();
    let now = all.iter().position(|v| v.id == d.protocol).unwrap_or(0);
    let hint = all.get(now).map(|v| v.base.clone()).filter(|b| !b.is_empty()).unwrap_or_else(|| "https://api.example.com/v1".to_owned());
    let base = field::<App>("korat-own-base", d.base.clone())
        .ty(MONO_BODY)
        .bare()
        .only(latin)
        .placeholder(hint)
        .on_change(drafting_own(|d, t| {
            d.base = t;
            (d.error, d.builtin) = (None, None);
        }))
        .on_submit(save)
        .on_key(leaves(media::close_own))
        .build();
    let format = pick("korat-own-format", names, now, 240.0, move |app, i| media::draft_format(app, &all[i].id));
    let tell = button("")
        .key("korat-own-identify")
        .h(FIELD_H)
        .gap(7.0)
        .tip("根据地址识别格式和模型")
        .child(if d.asking { spinner(13.0) } else { icon("ScanSearch", 14.0).color(p.text) })
        .child(text("识别").ty(BODY_SMALL).color(p.text).nowrap())
        .on_click(media::identify);
    let rows = vec![dialog_item("名称", well(name)), dialog_item("地址", well(base)), dialog_item("格式", row().w_full().gap(8.0).items_center().child(format).child(tell))];
    toast_while("korat-own-error", d.error.as_deref());
    let under = match (&d.error, d.builtin) {
        (None, Some(b)) => {
            let go = b.id.clone();
            let say = text(format!("「{}」已经内置", crate::i18n::tr(&b.name))).ty(CAPTION).color(p.sub).nowrap();
            let to = subtle_button("使用内置的").key("korat-own-builtin").h(28.0).on_click(move |app: &mut App| {
                media::close_own(app);
                media::show(app, &go);
            });
            Some(row().w_full().gap(8.0).items_center().child(say).child(to))
        }
        _ => None,
    };
    let (start, foot) = match d.id.clone() {
        Some(id) if d.deleting => (
            Some(text("删除提供商和它的密钥？").ty(BODY_SMALL).color(p.red).nowrap()),
            vec![
                button("取消").on_click(|app: &mut App| {
                    if let Some(d) = app.media_desk.draft.as_mut() {
                        d.deleting = false;
                    }
                }),
                danger_button("删除").key("korat-own-delete-yes").on_click(move |app: &mut App| {
                    media::close_own(app);
                    media::remove_own(app, &id);
                }),
            ],
        ),
        id => {
            let gone = id.is_some().then(|| {
                subtle_button("删除").key("korat-own-delete").h(32.0).on_click(|app: &mut App| {
                    if let Some(d) = app.media_desk.draft.as_mut() {
                        d.deleting = true;
                    }
                })
            });
            (gone, dialog_foot("korat-own", if id.is_some() { "保存" } else { "添加" }, !d.asking, media::save_own, media::close_own))
        }
    };
    dialog_of(520.0, if d.id.is_some() { "提供商设置" } else { "添加提供商" }, String::new(), rows, under, foot, media::close_own).foot_start(start).build()
}

/// The media models a provider has (built in or the user's own), taken from its list or picked from the catalogue: a
/// line each, what it calls one set in a dialog.
fn models(app: &App, provider: &str) -> E {
    let Some(o) = media::shelf(&app.saved, provider) else { return div() };
    let mut head = Vec::new();
    // (asked for with a key)
    if media::lists(&app.saved, &o.id) && media::asks(&app.saved, &o.id) {
        let ask = o.id.clone();
        head.push(pull_button(("korat-media-fetch", o.id.clone()), app.media_desk.listing.contains(&o.id), move |app: &mut App| {
            media::list_models(app, &ask);
            // (one at the address of a leader's built in is that one now, and is shown instead)
            if app.media_desk.picked(Side::Media) == ask {
                app.dialog = Some(Dialog::MediaList);
            }
        }));
    }
    head.push(tool("korat-media-pick-open", "Plus", "选择模型", 28.0, 15.0).on_click(|app: &mut App| {
        app.dialog = Some(Dialog::MediaModels);
        repaint();
    }));
    let mut rows = Vec::new();
    for has in &o.models {
        let Some(m) = catalog::model(&has.key) else { continue };
        let via = media::via(&app.saved, m, &o.id).ok();
        // (one it has while it is turned off is no less there)
        let can = via.is_some() || media::own_via(&o, m).is_some();
        let key = (o.id.clone(), has.key.clone());
        let (set, gone) = (key.clone(), key.clone());
        let name = model_name(m, called(&o, m, has), can);
        let name = match media::own_via(&o, m) {
            // (asked in another format than the provider's, as its list told)
            Some(v) if v.proto.id != o.format() => name.tip(format!("这个模型使用 {} 的格式", crate::i18n::tr(&v.proto.name))),
            Some(_) => name,
            None => name.tip("这个地址不支持该模型"),
        };
        rows.push(row().key(("korat-media-model", key.clone())).w_full().h(40.0).gap(8.0).items_center().child(name).child(kind_mark(m.out)).child(tools([
            Some(tool(("korat-media-model-set", key.clone()), "Pencil", "编辑", 28.0, 13.0).on_click(move |app: &mut App| {
                media::edit_model(app, &set.0, &set.1);
                focus_request(("field", "korat-media-model-id"));
            })),
            Some(tool(("korat-media-model-x", key), "X", "移除", 28.0, 13.0).on_click(move |app: &mut App| app.change_models(&gone.0, |models| models.retain(|x| x.key != m.key)))),
        ])));
    }
    col().w_full().child(section("多媒体模型", head)).child(lined(rows))
}

/// A media model on its line: what it is, and what its provider calls it.
fn model_name(m: &Model, id: String, can: bool) -> E {
    let p = palette();
    let name = text(m.title.clone()).ty(BODY_SMALL).color(if can { p.text } else { p.red }).ellipsis().min_w(0.0);
    row().flex1().min_w(0.0).gap(8.0).items_center().child(name).child(raw_text(id).ty(MONO_SMALL).color(p.dim).ellipsis().min_w(0.0))
}

/// What a model makes, in its place at a line's end.
fn kind_mark(k: Kind) -> E {
    row().size(18.0, 18.0).center().shrink0().child(icon(kind_icon(k), 13.0).color(palette().dim))
}

/// What a provider calls a media model it has: as it was set or its list had it, else as the catalogue asks it by.
fn called(o: &Own, m: &'static Model, has: &OwnModel) -> String {
    if has.id.trim().is_empty() { usual(o, m, has) } else { has.id.trim().to_owned() }
}

/// What the catalogue asks a model by at a provider (by use, where it has a name for each).
fn usual(o: &Own, m: &'static Model, has: &OwnModel) -> String {
    let by_use = has.tasks.iter().map(|t| t.id.as_str()).collect::<Vec<_>>().join(" / ");
    if !by_use.is_empty() {
        return by_use;
    }
    let bare = Own { models: vec![OwnModel { id: String::new(), ..has.clone() }], ..o.clone() };
    media::own_via(&bare, m).map_or_else(|| m.key.clone(), |v| v.model)
}

/// The dialog of what a provider calls a media model.
pub fn model_dialog(app: &App) -> E {
    let Some(e) = app.media_desk.model.as_ref() else { return div() };
    let (Some(o), Some(m)) = (media::shelf(&app.saved, &e.provider), catalog::model(&e.key)) else { return div() };
    let Some(has) = o.models.iter().find(|x| x.key == e.key) else { return div() };
    let f = field::<App>("korat-media-model-id", e.id.clone())
        .ty(MONO_BODY)
        .bare()
        .placeholder(usual(&o, m, has))
        .on_change(|app: &mut App, typed| {
            if let Some(e) = app.media_desk.model.as_mut() {
                e.id = typed;
            }
        })
        .on_submit(|app: &mut App, _| media::save_model(app))
        .on_key(leaves(media::close_model))
        .build();
    let foot = dialog_foot("korat-media-model", "保存", true, media::save_model, media::close_model);
    dialog_of(480.0, "编辑模型", crate::i18n::tr(&m.title).to_string(), vec![dialog_item("模型 ID", well(f))], None, foot, media::close_model).build()
}

/// The models a maker's own address runs: all of them, a line each.
fn runs(v: &'static Provider) -> E {
    let mut models: Vec<(&'static Model, String)> = v.routes.iter().filter_map(|r| Some((catalog::model(&r.model)?, if r.id.is_empty() { r.model.clone() } else { r.id.clone() }))).collect();
    models.dedup_by_key(|(m, _)| &m.key);
    let rows = models.into_iter().map(|(m, id)| row().w_full().h(40.0).gap(8.0).items_center().child(model_name(m, id, true)).child(kind_mark(m.out)).child(tools([None, None]))).collect();
    col().w_full().child(section("多媒体模型", Vec::new())).child(lined(rows))
}

// ---------------------------------------------------------------- picking from what it lists

/// The media models the provider picked lists, to keep some of; under them those that are none of ours by their names,
/// each to be said which it is. One of ours that nothing here can ask that provider for is left out.
pub fn found(app: &App) -> E {
    let id = app.media_desk.picked(Side::Media).to_owned();
    let Some(o) = media::shelf(&app.saved, &id) else { return div() };
    let needle = pull::needle();
    let is = |words: &str| needle.is_empty() || words.to_lowercase().contains(&needle);
    let all = app.media_desk.found.get(&id).cloned().unwrap_or_default();
    let unknown: Vec<_> = app.media_desk.unknown.get(&id).into_iter().flatten().filter(|l| l.is.is_none()).collect();
    let shown: Vec<OwnModel> = all.iter().filter(|f| catalog::model(&f.key).is_some_and(|m| is(&m.title) || is(&m.key) || is(&f.id) || is(&m.maker) || is(&m.maker_en))).cloned().collect();
    let kept = |key: &str| o.models.iter().any(|m| m.key == key);
    let mut groups: Vec<(E, Vec<E>)> = Vec::new();
    let mut under = "";
    for f in &shown {
        let Some(m) = catalog::model(&f.key) else { continue };
        if m.maker != under || groups.is_empty() {
            under = &m.maker;
            groups.push((text(under), Vec::new()));
        }
        let on = kept(&f.key);
        let (to, it) = (id.clone(), f.clone());
        let r = pull::one(&f.key, on, text(m.title.clone()).ty(BODY_SMALL), Some(&called(&o, m, f)), vec![kind_mark(m.out)]).on_click(move |app: &mut App| media::keep(app, &to, std::slice::from_ref(&it), !on));
        if let Some((_, rows)) = groups.last_mut() {
            rows.push(r);
        }
    }
    let strange: Vec<E> = unknown.iter().filter(|l| is(&l.id)).map(|l| stranger(&o, l)).collect();
    if !strange.is_empty() {
        groups.push((text("未识别"), strange));
    }
    let every_on = !shown.is_empty() && shown.iter().all(|f| kept(&f.key));
    let to = id.clone();
    let every: Option<(bool, pull::Every)> = (!shown.is_empty()).then(|| (every_on, Rc::new(move |app: &mut App, on| media::keep(app, &to, &shown, on)) as pull::Every));
    let again = id.clone();
    let any = !all.is_empty() || !unknown.is_empty();
    pull::dialog(crate::i18n::tr(&o.name).to_string(), app.media_desk.listing.contains(&id), move |app: &mut App| media::list_models(app, &again), app.media_desk.errors.get(&id).cloned(), any, every, groups)
}

/// A media model it lists that is none of ours by its name, and what says which it is.
fn stranger(o: &Own, l: &media::reach::Listed) -> E {
    let name = raw_text(l.id.clone()).ty(MONO_BODY).color(palette().sub).ellipsis().flex1().min_w(0.0);
    let r = row().key(("korat-media-strange", l.id.clone())).w_full().h(36.0).pl(46.0).pr(12.0).gap(10.0).items_center().shrink0().child(name);
    let it = l.clone();
    r.child(subtle_button("指定模型…").key(("korat-media-strange-is", o.id.clone(), l.id.clone())).h(28.0).on_click(move |app: &mut App| {
        app.media_desk.naming = Some(it.clone());
        app.dialog = Some(Dialog::MediaModels);
        repaint();
    }))
}

fn kind_icon(k: Kind) -> &'static str {
    crate::graph::n_api::kind_icon(k)
}

// ---------------------------------------------------------------- picking its models

fn close_picker(app: &mut App) {
    let named = app.media_desk.naming.take().is_some();
    if app.dialog == Some(Dialog::MediaModels) {
        // (which one of the list is: back to the list)
        app.dialog = named.then_some(Dialog::MediaList);
    }
    use_state("korat-media-pick-q", String::new).set(String::new());
    repaint();
}

/// The catalogue's models a provider can have (by its format), to keep some of.
pub fn picker(app: &App) -> E {
    let p = palette();
    let Some(o) = media::shelf(&app.saved, app.media_desk.picked(Side::Media)) else { return div() };
    let naming = app.media_desk.naming.clone();
    let (title, whose) = naming.as_ref().map_or(("选择模型", &o.name), |l| ("指定模型", &l.id));
    let head = sheet_head(title, whose.clone(), vec![tool("korat-media-pick-x", "X", "关闭", 28.0, 14.0).on_click(close_picker)]);
    let (search, needle) = sheet_search("korat-media-pick-q", "korat-media-pick-search", close_picker, None);
    let hit = |m: &Model| needle.is_empty() || m.title.to_lowercase().contains(&needle) || m.key.contains(&needle) || m.maker.to_lowercase().contains(&needle) || m.maker_en.to_lowercase().contains(&needle);
    let found: Vec<&'static Model> = catalog().models.iter().filter(|m| hit(m) && media::own_can(&o, m)).collect();
    let found = naming.as_ref().map_or_else(|| found.clone(), |l| found.iter().copied().filter(|m| l.can_be(m)).collect());
    // (the ones it is named like, first)
    let near = naming.as_ref().filter(|_| needle.is_empty()).map(|l| l.near(&found)).unwrap_or_default();
    let mut list = col().w_full().pb(8.0);
    let mut under = "";
    let rest = found.into_iter().filter(|m| !near.iter().any(|n| n.key == m.key)).map(|m| (m.maker.as_str(), m));
    for (group, m) in near.iter().map(|m| ("名称相近", *m)).chain(rest) {
        if group != under {
            under = group;
            list = list.child(sheet_group(text(under)));
        }
        let on = naming.is_none() && o.models.iter().any(|x| x.key == m.key);
        let (to, it) = (o.id.clone(), naming.clone());
        list = list.child(
            sheet_row(("korat-media-pick", m.key.as_str()))
                .role(if naming.is_some() { Role::Button } else { Role::CheckBox })
                .aria_checked(on)
                .children(naming.is_none().then(|| ticked(on)))
                .child(text(m.title.clone()).ty(BODY_SMALL).color(if on || naming.is_some() { p.text } else { p.sub }).ellipsis().flex1().min_w(0.0))
                .child(icon(kind_icon(m.out), 13.0).color(p.dim))
                .on_click(move |app: &mut App| {
                    if let Some(l) = &it {
                        media::is_this(app, &to, l, m);
                        close_picker(app);
                        return;
                    }
                    app.change_models(&to, |models| {
                        if on {
                            models.retain(|x| x.key != m.key);
                        } else {
                            models.push(OwnModel { key: m.key.clone(), ..OwnModel::default() });
                        }
                    });
                }),
        );
    }
    list_sheet("korat-media-pick-list", col().w_full().shrink0().child(head).child(search), Some(list), Some(Rc::new(close_picker)))
}
