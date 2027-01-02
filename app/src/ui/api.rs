//! The language models of a provider, on their page of the settings (`super::media`): those kept, to try and to set in a
//! dialog, and the list it answers to keep some of. What it all means is in `crate::media::llm`.

use std::collections::HashSet;
use std::rc::Rc;

use super::el::*;
use super::media::{dialog_foot, dialog_item, dialog_of, leaves, pull_button};
use super::pull;
use super::settings::{rows, section, tools, well};
use super::widgets::{E, spinner, tool};
use crate::api::{self, Edit, Model, Trial};
use crate::app::{App, Dialog};
use crate::brand::palette;
use crate::media::{self, llm};
use fluent::theme::*;

// ---------------------------------------------------------------- its models

/// A number of tokens, short: 128K, 1M.
fn tokens(n: u64) -> String {
    match n {
        0 => String::new(),
        n if n >= 1_000_000 => format!("{}M", crate::form::num_text(&serde_json::json!((n as f64 / 100_000.0).round() / 10.0))),
        n if n >= 1000 => format!("{}K", (n as f64 / if n % 1024 == 0 && n % 1000 != 0 { 1024.0 } else { 1000.0 }).round()),
        n => n.to_string(),
    }
}

/// What was typed as a number of tokens: 128000, 128K, 1M.
fn tokens_of(s: &str) -> u64 {
    let s = s.trim().to_lowercase();
    let (n, by) = match s.strip_suffix('k') {
        Some(n) => (n, 1000.0),
        None => s.strip_suffix('m').map_or((s.as_str(), 1.0), |n| (n, 1_000_000.0)),
    };
    n.trim().parse::<f64>().ok().filter(|n| *n > 0.0).map_or(0, |n| (n * by) as u64)
}

/// The language models kept of a provider, under a head of their own.
pub(super) fn section_of(app: &App, provider: &str) -> E {
    let p = palette();
    let id = provider.to_owned();
    let kept: &[Model] = app.saved.media.llm.get(provider).map_or(&[], |v| v.as_slice());
    let at = llm::at(&app.saved, provider);
    let asks = at.is_some() && media::asks(&app.saved, provider);
    let mut head = Vec::new();
    // (asked for with a key)
    if asks && at.as_ref().is_some_and(|a| a.lists) {
        let ask = id.clone();
        head.push(pull_button(("korat-api-get", id.clone()), app.api.listing.contains(&id), move |app: &mut App| {
            llm::list(app, &ask);
            app.dialog = Some(Dialog::ApiModels);
        }));
    }
    let to = id.clone();
    head.push(tool(("korat-api-plus", id.clone()), "Plus", "手动添加", 28.0, 15.0).on_click(move |app: &mut App| edit(app, &to, None)));
    let mut c = col().w_full().child(section("语言模型", head));
    let groups = api::grouped(kept);
    let many = groups.len() > 1;
    for (name, list) in groups {
        if many {
            c = c.child(row().w_full().h(28.0).pb(3.0).items_end().child(raw_text(name).ty(CAPTION).color(p.dim)));
        }
        c = c.child(rows(list.into_iter().map(|m| model_row(app, &id, asks, m)).collect()));
    }
    c
}

/// A model kept: its name, how its trial went, what it takes, and what tries, sets or removes it.
fn model_row(app: &App, provider: &str, asks: bool, m: &Model) -> E {
    let p = palette();
    let key = (provider.to_owned(), m.id.clone());
    let mut said = row().flex1().min_w(0.0).gap(8.0).items_center().child(raw_text(m.shown().to_owned()).ty(BODY_SMALL).color(p.text).ellipsis().min_w(0.0));
    if m.shown() != m.id {
        said = said.child(raw_text(m.id.clone()).ty(MONO_SMALL).color(p.dim).ellipsis().min_w(0.0));
    }
    let mut r = row().key(("korat-api-model", key.clone())).w_full().h(40.0).gap(8.0).items_center().child(said);
    let trial = app.api.trials.get(&key);
    toast_while(("korat-api-trial", &key), trial.and_then(|t| if let Trial::Failed(e) = t { Some(e.as_str()) } else { None }));
    match trial {
        Some(Trial::Running) => r = r.child(spinner(13.0)),
        Some(Trial::Done(ms)) => r = r.child(row().gap(5.0).items_center().shrink0().child(icon("Check", 13.0).color(p.sub)).child(text(format!("{:.1} 秒", *ms as f64 / 1000.0)).ty(CAPTION).color(p.sub).nowrap())),
        Some(Trial::Failed(e)) => {
            r = r.child(icon("CircleAlert", 13.0).color(p.sub).shrink0().tip(e.clone()));
        }
        None => {}
    }
    let (try_it, set, gone) = (key.clone(), key.clone(), key.clone());
    let r = r.children(meta(m.vision, m.context)).child(tools([
        asks.then(|| tool(("korat-api-try", key.clone()), "Plug", "测试", 28.0, 14.0).on_click(move |app: &mut App| llm::try_model(app, &try_it.0, &try_it.1))),
        Some(tool(("korat-api-model-set", key.clone()), "Pencil", "编辑", 28.0, 13.0).on_click(move |app: &mut App| edit(app, &set.0, Some(&set.1)))),
        Some(tool(("korat-api-model-x", key), "X", "移除", 28.0, 13.0).on_click(move |app: &mut App| llm::change(app, &gone.0, |kept| kept.retain(|m| m.id != gone.1)))),
    ]));
    r
}

/// What a model takes, each in a place of its own: the rows' ends are one column.
fn meta(vision: bool, context: u64) -> [E; 2] {
    let p = palette();
    let sees = row().size(18.0, 18.0).center().shrink0();
    [if vision { sees.tip("图像输入").child(icon("Image", 13.0).color(p.dim)) } else { sees }, raw_text(tokens(context)).ty(CAPTION).color(p.dim).w(40.0).text_end().shrink0()]
}

// ---------------------------------------------------------------- one of them in its dialog

/// Opens the dialog of a model kept (by its id), or of one to add.
pub fn edit(app: &mut App, provider: &str, id: Option<&str>) {
    let was = id.and_then(|id| app.saved.media.llm.get(provider)?.iter().find(|m| m.id == id));
    let m = was.cloned().unwrap_or_default();
    app.api.editing = Some(Edit { provider: provider.to_owned(), was: id.map(str::to_owned), context: tokens(m.context), output: tokens(m.output), id: m.id, name: m.name, group: m.group, vision: m.vision });
    app.dialog = Some(Dialog::ApiModel);
    focus_request(("field", ("korat-api-model-field", if id.is_some() { "name" } else { "id" })));
    repaint();
}

fn close_edit(app: &mut App) {
    app.api.editing = None;
    if app.dialog == Some(Dialog::ApiModel) {
        app.dialog = None;
    }
    repaint();
}

/// Whether another model of the provider has the id typed.
fn taken(app: &App, e: &Edit) -> bool {
    let id = e.id.trim();
    e.was.as_deref() != Some(id) && app.saved.media.llm.get(&e.provider).is_some_and(|v| v.iter().any(|m| m.id == id))
}

fn save_edit(app: &mut App) {
    let Some(e) = app.api.editing.clone().filter(|e| !e.id.trim().is_empty() && !taken(app, e)) else { return };
    close_edit(app);
    let m = Model { id: e.id.trim().to_owned(), name: e.name.trim().to_owned(), group: e.group.trim().to_owned(), context: tokens_of(&e.context), output: tokens_of(&e.output), vision: e.vision };
    llm::change(app, &e.provider, |kept| match e.was.as_ref().and_then(|was| kept.iter_mut().find(|k| k.id == *was)) {
        Some(k) => *k = m,
        None => kept.push(m),
    });
}

/// The dialog of a language model: its id, and what is known of it, to be put right.
pub fn model_dialog(app: &App) -> E {
    let Some(e) = app.api.editing.as_ref() else { return div() };
    let one = |slot: &'static str, value: &str, hint: String, mono: bool, put: fn(&mut Edit, String)| {
        let f = field::<App>(("korat-api-model-field", slot), value.to_owned())
            .ty(if mono { MONO_BODY } else { BODY_SMALL })
            .bare()
            .placeholder(hint)
            .on_change(move |app: &mut App, typed| {
                if let Some(e) = app.api.editing.as_mut() {
                    put(e, typed);
                    repaint();
                }
            })
            .on_submit(|app: &mut App, _| save_edit(app))
            .on_key(leaves(close_edit))
            .build();
        well(f)
    };
    let id = e.id.trim();
    let sees = row().h(super::settings::FIELD_H).items_center().child(switch(e.vision, |app: &mut App| {
        if let Some(e) = app.api.editing.as_mut() {
            e.vision = !e.vision;
        }
    }));
    let rows = vec![
        dialog_item("模型 ID", one("id", &e.id, String::new(), true, |e, v| e.id = v)),
        dialog_item("名称", one("name", &e.name, id.to_owned(), false, |e, v| e.name = v)),
        dialog_item("分组", one("group", &e.group, if id.is_empty() { String::new() } else { api::group_of(&Model { id: id.to_owned(), ..Model::default() }) }, false, |e, v| e.group = v)),
        dialog_item("上下文", one("context", &e.context, "128K".into(), true, |e, v| e.context = v)),
        dialog_item("最大输出", one("output", &e.output, "8K".into(), true, |e, v| e.output = v)),
        dialog_item("图像输入", sees),
    ];
    let twice = taken(app, e);
    toast_while("korat-api-model-twice", twice.then_some("模型已存在"));
    let foot = dialog_foot("korat-api-model", if e.was.is_some() { "保存" } else { "添加" }, !id.is_empty() && !twice, save_edit, close_edit);
    let about = media::provider_name(&app.saved, &e.provider).map(|n| crate::i18n::tr(&n).to_string()).unwrap_or_default();
    dialog_of(480.0, if e.was.is_some() { "编辑模型" } else { "添加模型" }, about, rows, None, foot, close_edit).build()
}

// ---------------------------------------------------------------- picking from what it lists

/// The language models the provider picked lists, to keep some of.
pub fn picker(app: &App) -> E {
    let id = app.media_desk.picked(media::Side::Llm).to_owned();
    let Some(name) = media::provider_name(&app.saved, &id) else { return div() };
    let found = app.api.found.get(&id).cloned().unwrap_or_default();
    let kept: HashSet<&str> = app.saved.media.llm.get(&id).into_iter().flatten().map(|m| m.id.as_str()).collect();
    let needle = pull::needle();
    let shown: Vec<Model> = found.iter().filter(|m| needle.is_empty() || m.id.to_lowercase().contains(&needle) || m.name.to_lowercase().contains(&needle)).cloned().collect();
    let groups = api::grouped(&shown)
        .into_iter()
        .map(|(name, of)| {
            let rows = of.into_iter().map(|m| {
                let on = kept.contains(m.id.as_str());
                let (to, it) = (id.clone(), m.clone());
                pull::one(&m.id, on, raw_text(m.id.clone()).ty(MONO_BODY), None, meta(m.vision, m.context).into()).on_click(move |app: &mut App| llm::keep(app, &to, std::slice::from_ref(&it), !on))
            });
            (raw_text(name), rows.collect())
        })
        .collect();
    let all = !shown.is_empty() && shown.iter().all(|m| kept.contains(m.id.as_str()));
    let to = id.clone();
    let every: Option<(bool, pull::Every)> = (!shown.is_empty()).then(|| (all, Rc::new(move |app: &mut App, on| llm::keep(app, &to, &shown, on)) as pull::Every));
    let again = id.clone();
    pull::dialog(crate::i18n::tr(&name).to_string(), app.api.listing.contains(&id), move |app: &mut App| llm::list(app, &again), app.api.list_errors.get(&id).cloned(), !found.is_empty(), every, groups)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokens_are_short_and_read_back() {
        assert_eq!([tokens(0), tokens(800), tokens(128_000), tokens(131_072), tokens(1_000_000), tokens(1_500_000)], ["", "800", "128K", "128K", "1M", "1.5M"].map(String::from));
        assert_eq!([tokens_of("128K"), tokens_of(" 1.5m "), tokens_of("8192"), tokens_of("x"), tokens_of("")], [128_000, 1_500_000, 8192, 0, 0]);
    }
}
