//! The dialog of what a provider lists, to keep some of: the same for its language models (`super::api`) and its media
//! models (`super::media`).

use std::rc::Rc;

use super::el::*;
use super::widgets::{E, list_sheet, sheet_group, sheet_head, sheet_row, sheet_search, spinner, ticked, tool};
use crate::app::{App, Dialog};
use crate::brand::palette;
use fluent::theme::*;

const WORDS: &str = "korat-pull-q";

/// What was typed over the list, to look for.
pub fn needle() -> String {
    use_state(WORDS, String::new).get().trim().to_lowercase()
}

pub fn close(app: &mut App) {
    if matches!(app.dialog, Some(Dialog::ApiModels | Dialog::MediaList)) {
        app.dialog = None;
    }
    use_state(WORDS, String::new).set(String::new());
    repaint();
}

/// One of the list: whether it is kept, its name, its id where that is another, and what it is at the end.
pub fn one(id: &str, on: bool, name: E, sub: Option<&str>, end: Vec<E>) -> E {
    let p = palette();
    let mut r = sheet_row(("korat-pull", id.to_owned())).role(Role::CheckBox).aria_checked(on).child(ticked(on)).child(name.color(if on { p.text } else { p.sub }).ellipsis().min_w(0.0));
    if let Some(s) = sub {
        r = r.child(raw_text(s.to_owned()).ty(MONO_SMALL).color(p.dim).ellipsis().min_w(0.0));
    }
    r = r.child(div().flex1());
    for e in end {
        r = r.child(e);
    }
    r
}

/// Keeps all that is shown, or lets it go.
pub type Every = Rc<dyn Fn(&mut App, bool)>;

/// The dialog: `about` whom, asked again by `again`; `groups` (a name, its rows) under the search, with the button that
/// takes them all or lets them go (`every`: whether all shown are kept, and what a press does; none with none shown).
pub fn dialog(about: String, busy: bool, again: impl Fn(&mut App) + 'static, error: Option<String>, found: bool, every: Option<(bool, Every)>, groups: Vec<(E, Vec<E>)>) -> E {
    let fetch = if busy { row().size(28.0, 28.0).center().shrink0().child(spinner(14.0)) } else { tool("korat-pull-again", "RefreshCw", "重新拉取", 28.0, 14.0).on_click(again) };
    let head = sheet_head("拉取模型", about, vec![fetch, tool("korat-pull-x", "X", "关闭", 28.0, 14.0).on_click(close)]);
    let top = col().w_full().shrink0().child(head);
    toast_while("korat-pull-error", error.as_deref().filter(|_| !busy));
    if !found {
        return list_sheet("korat-pull-list", top, None, Some(Rc::new(close)));
    }
    let button = every.map(|(all, put)| subtle_button(if all { "全部移除" } else { "全部添加" }).key("korat-pull-all").h(28.0).on_click(move |app: &mut App| put(app, !all)));
    let (search, _) = sheet_search(WORDS, "korat-pull-search", close, button);
    let mut list = col().w_full().pb(8.0);
    for (name, rows) in groups {
        list = list.child(sheet_group(name));
        for r in rows {
            list = list.child(r);
        }
    }
    list_sheet("korat-pull-list", top.child(search.arrives()), Some(list), Some(Rc::new(close)))
}
