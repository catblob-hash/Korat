//! The providers of the media models behind APIs, for the settings: the ones built in, the user's own, their keys, their models. (Those of language models are
//! the Agent's, which a phone does not have.) What a key is never goes to the interface but when it is asked to be shown.

use std::cell::RefCell;

use serde_json::{Value, json};

use super::acts::{Done, OK, With};
use crate::app::App;
use crate::phone::tr;
use crate::media::{self, Auth, KeyEdit, Own, OwnDraft, OwnModel, Side, catalog};

const SIDE: Side = Side::Media;

thread_local! {
    /// The provider whose page is open ("": the list of them).
    static OPEN: RefCell<Option<String>> = const { RefCell::new(None) };
}

/// The providers and the one looked at, while their pages are open.
pub fn watched(app: &App) -> Vec<(String, Value)> {
    let Some(of) = OPEN.with_borrow(Clone::clone) else { return Vec::new() };
    let mut out = vec![("providers".to_owned(), all(app))];
    if !of.is_empty() {
        out.push(("provider".to_owned(), one(app, &of)));
    }
    if app.media_desk.draft.is_some() {
        out.push(("drafted".to_owned(), drafted(app)));
    }
    out
}

pub fn act(app: &mut App, what: &str, w: &With) -> Done {
    let of = w.text("of").to_owned();
    match what {
        "watch" => OPEN.set(w.0["of"].as_str().map(str::to_owned)),
        "turn" => media::turn(app, SIDE, &of, w.flag("on")),
        "move" => {
            let ids = shown(app);
            let to = w.at("to")?;
            if let Some(from) = ids.iter().position(|x| *x == of)
                && let Some(next) = ids.get(to).filter(|n| **n != of)
            {
                media::put(app, &of, next, to > from);
            }
        }
        // ---- keys
        "key" => {
            let id = w.text("id");
            let texts = |k: &str| w.0[k].as_object().into_iter().flatten().filter_map(|(k, v)| Some((k.clone(), v.as_str()?.to_owned()))).collect();
            let new = id.is_empty();
            let id = if new { media::new_key(app, &of) } else { id.to_owned() };
            app.media_desk.editing = Some(KeyEdit { id, provider: of, new, name: w.text("name").to_owned(), region: w.text("region").to_owned(), plain: texts("plain"), typed: texts("typed") });
            media::save_key(app);
        }
        "drop_key" => media::remove_key(app, w.text("id")),
        "show_key" => media::show_key(app, w.text("id")),
        "hide_keys" => app.media_desk.shown.clear(),
        // ---- what is set once for all its models
        "option" => {
            let (at, key) = (w.text("at").to_owned(), w.text("key"));
            let v = format_of(app, &of).ok_or("no such provider")?;
            let o = v.options.iter().find(|o| o.key == key).ok_or("no such option")?;
            app.set_media_option(&at, o, w.0["value"].clone());
        }
        // ---- its models
        "ask" => media::list_models(app, &of),
        "keep" => {
            let on = w.flag("on");
            let keys: Vec<&str> = w.0["keys"].as_array().into_iter().flatten().filter_map(Value::as_str).collect();
            // (as its list has them, where it was asked; else as the catalogue asks them by)
            let known = app.media_desk.found.get(&of).cloned().unwrap_or_default();
            let models: Vec<OwnModel> = keys.iter().filter(|k| catalog::model(k).is_some()).map(|k| known.iter().find(|m| m.key == **k).cloned().unwrap_or_else(|| OwnModel { key: (*k).to_owned(), ..OwnModel::default() })).collect();
            media::keep(app, &of, &models, on);
        }
        "call" => {
            media::edit_model(app, &of, w.text("key"));
            if let Some(m) = app.media_desk.model.as_mut() {
                m.id = w.text("id").to_owned();
            }
            media::save_model(app);
        }
        "is" => {
            let l = app.media_desk.unknown.get(&of).and_then(|u| u.iter().find(|l| l.id == w.text("id"))).cloned().ok_or("it is not listed any more")?;
            media::is_this(app, &of, &l, catalog::model(w.text("key")).ok_or("no such model")?);
        }
        "picks" => return Ok(picks(app, &of, w.text("q"), w.text("strange"))),
        // ---- one of the user's own
        "new_own" => media::new_own(app),
        "set_own" => media::set_own(app, &of),
        "draft" => {
            if let Some(d) = app.media_desk.draft.as_mut() {
                d.name = w.text("name").to_owned();
                if d.base != w.text("base") {
                    (d.base, d.error, d.builtin) = (w.text("base").to_owned(), None, None);
                }
            }
            let format = w.text("format");
            if app.media_desk.draft.as_ref().is_some_and(|d| d.protocol != format) && !format.is_empty() {
                media::draft_format(app, format);
            }
        }
        "identify" => media::identify(app),
        "save_own" => {
            let base = app.media_desk.draft.as_ref().map(|d| d.base.clone()).unwrap_or_default();
            media::save_own(app);
            // (it stays open where its address is none)
            if app.media_desk.draft.is_some() {
                return Ok(json!(false));
            }
            return Ok(json!(app.saved.media.own.iter().rev().find(|o| base.is_empty() || o.base.contains(base.trim_end_matches('/'))).map(|o| o.id.clone())));
        }
        "drop_draft" => media::close_own(app),
        "remove_own" => media::remove_own(app, &of),
        _ => return Err(format!("not known: api.{what}")),
    }
    OK
}

/// The providers of the page, in their order.
fn shown(app: &App) -> Vec<String> {
    let there = |id: &String| SIDE.has(&app.saved, id) && !catalog::provider(id).is_some_and(|p| matches!(p.auth, Auth::Chatgpt {}));
    media::order(&app.saved).into_iter().filter(there).collect()
}

fn format_of(app: &App, id: &str) -> Option<&'static catalog::Provider> {
    match app.own_media(id) {
        Some(o) => catalog::provider(o.format()),
        None => catalog::provider(id),
    }
}

fn all(app: &App) -> Value {
    shown(app)
        .into_iter()
        .filter_map(|id| {
            let own = app.own_media(&id);
            let name = own.map(|o| o.name.clone()).or_else(|| catalog::provider(&id).map(|p| tr(&p.name).to_string()))?;
            Some(json!({"id": id, "name": name, "own": own.is_some(), "on": SIDE.on(&app.saved, &id), "keys": media::keys_of(&app.saved, &id).count()}))
        })
        .collect()
}

fn model(o: &Own, m: &'static media::Model, has: &OwnModel) -> Value {
    let usual = || {
        let by_use = has.tasks.iter().map(|t| t.id.as_str()).collect::<Vec<_>>().join(" / ");
        if !by_use.is_empty() {
            return by_use;
        }
        let bare = Own { models: vec![OwnModel { id: String::new(), ..has.clone() }], ..o.clone() };
        media::own_via(&bare, m).map_or_else(|| m.key.clone(), |v| v.model)
    };
    let via = media::own_via(o, m);
    let other = via.as_ref().filter(|v| v.proto.id != o.format()).map(|v| tr(&format!("这个模型使用 {} 的格式", tr(&v.proto.name))).to_string());
    json!({"key": m.key, "title": tr(&m.title), "maker": tr(&m.maker), "makes": crate::graph::n_api::kind_icon(m.out), "id": has.id.trim(), "usual": usual(), "can": via.is_some(), "note": other})
}

fn one(app: &App, id: &str) -> Value {
    let (own, v) = (app.own_media(id), format_of(app, id));
    let Some(o) = media::shelf(&app.saved, id) else { return Value::Null };
    let home = if own.is_some() { media::at_home(&o) } else { None };
    let regions: Vec<Value> = v.filter(|v| own.is_none() && v.regions.len() > 1).into_iter().flat_map(|v| &v.regions).enumerate().map(|(i, r)| json!({"name": tr(&r.name), "base": if i == 0 { "" } else { &r.base }})).collect();
    let cred: Vec<Value> = media::cred_of(&app.saved, id).into_iter().map(|c| json!({"key": c.key, "label": tr(&c.label), "optional": c.optional, "plain": c.plain, "tip": tr(&c.tip)})).collect();
    let keys: Vec<Value> = app
        .saved
        .media
        .keys
        .iter()
        .filter(|k| k.provider == id)
        .map(|k| json!({"id": k.id, "name": k.name, "region": k.region, "plain": k.plain, "filled": k.has_key, "shown": app.media_desk.shown.get(&k.id), "error": app.media_desk.errors.get(&k.id).map(|e| tr(e).to_string())}))
        .collect();
    let options: Vec<Value> = v
        .into_iter()
        .flat_map(|v| v.options.iter().map(move |o| (media::options_id(id, v), o)))
        .map(|(at, o)| {
            let kind = match o.kind {
                catalog::Wk::Toggle => "toggle",
                catalog::Wk::Choice => "choice",
                _ => "text",
            };
            let of: Vec<Value> = o.of.iter().map(|x| json!({"value": x, "label": tr(&catalog::choice_text(x))})).collect();
            json!({"at": at, "key": o.key, "name": tr(o.label().0), "tip": tr(&o.tip), "kind": kind, "of": of, "value": media::option(&app.saved, &at, o)})
        })
        .collect();
    // (a maker's own address has all of the maker's models, and nothing to choose)
    let whole: Vec<Value> = home
        .into_iter()
        .flat_map(|v| &v.routes)
        .filter_map(|r| catalog::model(&r.model).map(|m| json!({"key": m.key, "title": tr(&m.title), "makes": crate::graph::n_api::kind_icon(m.out), "usual": if r.id.is_empty() { &r.model } else { &r.id }, "can": true})))
        .collect();
    let kept = |key: &str| o.models.iter().any(|m| m.key == key);
    let found: Option<Vec<Value>> = app.media_desk.found.get(id).map(|l| {
        l.iter()
            .filter_map(|f| {
                let mut v = model(&o, catalog::model(&f.key)?, f);
                v["on"] = json!(kept(&f.key));
                Some(v)
            })
            .collect()
    });
    json!({
        "id": id, "name": if own.is_some() { o.name.clone() } else { tr(&o.name).to_string() }, "own": own.is_some(), "on": SIDE.on(&app.saved, id), "base": o.base,
        "console": if own.is_some() { home } else { v }.map(|v| v.keys_url.as_str()).filter(|u| !u.is_empty()),
        "regions": regions, "cred": cred, "keys": keys, "options": options, "whole": home.is_some(),
        "models": if home.is_some() { whole } else { o.models.iter().filter_map(|has| Some(model(&o, catalog::model(&has.key)?, has))).collect() },
        "picks": home.is_none() && (v.is_some_and(|v| !v.routes.is_empty()) || !o.models.is_empty()),
        "lists": media::lists(&app.saved, id) && media::asks(&app.saved, id), "asking": app.media_desk.listing.contains(id), "found": found,
        "strange": app.media_desk.unknown.get(id).into_iter().flatten().filter(|l| l.is.is_none()).map(|l| l.id.as_str()).collect::<Vec<_>>(),
        "error": app.media_desk.errors.get(id).map(|e| tr(e).to_string()),
    })
}

/// The catalogue's models a provider can have; for one it lists that nobody here knew (`strange`), those it can be, the ones named like it first.
fn picks(app: &App, id: &str, q: &str, strange: &str) -> Value {
    let Some(o) = media::shelf(&app.saved, id) else { return Value::Null };
    let q = q.trim().to_lowercase();
    let naming = app.media_desk.unknown.get(id).and_then(|u| u.iter().find(|l| l.id == strange));
    let hit = |m: &media::Model| q.is_empty() || [&m.title, &m.key, &m.maker, &m.maker_en].iter().any(|s| s.to_lowercase().contains(&q));
    let all: Vec<&'static media::Model> = catalog::catalog().models.iter().filter(|m| hit(m) && media::own_can(&o, m) && naming.is_none_or(|l| l.can_be(m))).collect();
    let near = naming.filter(|_| q.is_empty()).map(|l| l.near(&all)).unwrap_or_default();
    let rest = all.iter().copied().filter(|m| !near.iter().any(|n| n.key == m.key)).map(|m| (tr(&m.maker), m));
    near.iter().map(|m| (tr("名称相近"), *m)).chain(rest).map(|(group, m)| json!({"group": group, "key": m.key, "title": tr(&m.title), "makes": crate::graph::n_api::kind_icon(m.out), "on": o.models.iter().any(|x| x.key == m.key)})).collect()
}

/// One of the user's own as it is being set.
fn drafted(app: &App) -> Value {
    let Some(d) = &app.media_desk.draft else { return Value::Null };
    let d: &OwnDraft = d;
    let mut all: Vec<&'static catalog::Provider> = catalog::catalog().providers.iter().filter(|p| !matches!(p.auth, Auth::Chatgpt {}) && (SIDE.speaks(p) || p.id == d.protocol)).collect();
    all.sort_by_cached_key(|p| (p.id != media::COMMON, p.id != media::CUSTOM, !p.routes.iter().any(|r| r.model == "*"), p.name.to_lowercase()));
    let hint = catalog::provider(&d.protocol).map(|p| p.base.clone()).filter(|b| !b.is_empty()).unwrap_or_else(|| "https://api.example.com/v1".to_owned());
    json!({
        "id": d.id, "name": d.name, "base": d.base, "format": d.protocol, "asking": d.asking, "error": d.error.as_ref().map(|e| tr(e).to_string()), "usual": media::draft_name(&app.saved, d), "hint": hint,
        "builtin": d.builtin.map(|b| json!({"id": b.id, "name": tr(&b.name)})), "formats": all.iter().map(|p| json!({"id": p.id, "name": tr(&p.name)})).collect::<Vec<_>>(),
    })
}
