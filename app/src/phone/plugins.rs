//! Native phone presentation of the same shelf used by the desktop.
use super::acts::{Done, OK, With};
use super::tr;
use crate::app::{App, Dialog};
use crate::store::{self, How, Page, Preview, Shelf, Sort};
use serde_json::{Value, json};

const PAGES: [(Page, &str); 5] = [
    (Page::All, "全部"), (Page::Installed, "已安装"), (Page::Workflow, "当前工作流"),
    (Page::Missing, "缺失"), (Page::Updates, "可更新"),
];
const SORTS: [(Sort, &str); 5] = [
    (Sort::Relevance, "相关度"), (Sort::Downloads, "下载量"), (Sort::Name, "名称排序"),
    (Sort::Recent, "最近发布"), (Sort::Size, "文件大小"),
];

pub fn state(app: &App) -> Value {
    if app.dialog == Some(Dialog::Missing)
        && let (Some(id), Some(w)) = (app.open, &app.store.wanted)
    {
        let models: Vec<_> = w.models.iter().map(|m| {
            let mut row = json!({"name":m.leaf(), "folder":m.folder});
            if let Some(h) = store::held(app, m) {
                row["bytes"] = json!(h.bytes);
                row["licence"] = json!(if h.noncommercial { tr(&format!("{}（不可商用）", h.licence)) } else { h.licence.clone() });
            }
            match store::how_model(app, m) {
                How::Can(_) => row["available"] = json!(true),
                How::Comes(part, _) => row["progress"] = json!(part),
                How::Here => row["here"] = json!(true),
                How::Named => {}
            }
            row
        }).collect();
        return json!({"id":id, "models":models, "missingPlugins":w.missing_plugins});
    }
    let Some(s) = &app.store.shelf else {
        return match crate::plugins::asks(app) {
            Some((name, sites)) => json!({"ask":name, "sites":sites}),
            None => json!({}),
        };
    };
    let all = s.catalog((app.open == Some(s.of)).then_some(app));
    let scoped = s.scoped(&all);
    let tags = Shelf::tag_counts(&scoped);
    let pages = PAGES.map(|(page, label)| json!({"label":tr(label), "count":all.iter().filter(|l| page.includes(l)).count()}));
    let rows: Vec<_> = s.results(&scoped, &s.query).iter().map(|l| {
        let preview = match &l.media.preview {
            Preview::Readme {image,dark} => json!({"image":image,"dark":dark}),
            Preview::Owner {avatar,repo,platform,version,stars,forks} => json!({"image":avatar,"repo":repo,"platform":platform,"version":version,"stars":stars,"forks":forks}),
            Preview::Unavailable => Value::Null,
        };
        let mut row = json!({
            "id":l.called(), "title":l.display_title(), "about":l.about, "author":l.plugin.author,
            "image":preview, "current":l.plugin.version, "here":l.here, "enabled":l.plugin.enabled,
            "newer":l.newer, "wrong":l.plugin.wrong, "busy":s.busy.iter().any(|n| n == l.called()),
            "count":l.nodes.len(), "downloads":l.downloads, "latest":l.versions.first().map(|v| &v.version)
        });
        if l.called() == s.selected {
            let v = s.choice.edition(&l.versions);
            row["detail"] = json!({
                "tags":l.tags, "home":l.home, "licence":l.licence_for(v),
                "versions":l.versions.iter().map(|v| &v.version).collect::<Vec<_>>(),
                "version":v.map(|v|&v.version), "sources":v.map(|v|&v.sources),
                "source":v.map(|v|s.choice.host(v)), "update":l.can_update(v),
                "nodes":v.map(|v|&v.nodes).filter(|n| !n.is_empty()).unwrap_or(&l.nodes)
                    .iter().map(|n| &n.title).collect::<Vec<_>>()
            });
        }
        row
    }).collect();
    json!({"id":s.of, "pages":pages, "page":PAGES.iter().position(|p| p.0 == s.page),
        "sorts":SORTS.map(|(_,name)|tr(name)), "sort":SORTS.iter().position(|p|p.0 == s.sort),
        "tags":tags,"tag":s.tag, "query":s.query,"rows":rows,"loading":s.loading,"selected":s.selected})
}

pub fn act(app: &mut App, action: &str, w: &With) -> Done {
    match action {
        "open" => {
            let id = w.id("id")?;
            if app.instance(id).is_some() { store::open(app, id); }
        }
        "close" if app.dialog == Some(Dialog::Missing) => store::close_wanted(app),
        "close" => store::close(app),
        "missing" if app.dialog == Some(Dialog::Missing) => {
            if let Some(id) = app.open {
                store::close_wanted(app);
                store::open(app, id);
                if let Some(s) = &mut app.store.shelf { s.switch_page(Page::Missing); }
            }
        }
        "fetch" if app.dialog == Some(Dialog::Missing) => store::fetch_all(app),
        "refresh" => store::read(app, true),
        "answer" => crate::plugins::answer(app, w.flag("enable"), w.flag("always")),
        _ => {
            let Some(s) = app.store.shelf.as_mut() else { return OK };
            let val = w.text("value");
            match action {
                "scope" => if let Some((p,_)) = PAGES.get(w.at("index")?) { s.switch_page(*p); },
                "sort" => if let Some((sort,_)) = SORTS.get(w.at("index")?) { s.sort = *sort; },
                "query" => s.query = val.into(),
                "tag" => s.tag = val.into(),
                "select" => {
                    s.select(val);
                    if let Some(prior) = app.plugin_choices.get(val) {
                        s.choice.source.clone_from(&prior.source);
                    }
                }
                "version" => {
                    s.choice.version = val.into();
                    app.plugin_choices.entry(s.selected.clone()).or_default().version = val.into();
                }
                "source" => {
                    s.choice.source = val.into();
                    app.plugin_choices.entry(s.selected.clone()).or_default().source = val.into();
                }
                "enable" => store::act(app, "enable", val),
                "disable" => store::act(app, "disable", val),
                "remove" if s.selected == val => store::act(app, "remove", val),
                "install" if s.selected == val => store::install_version(app, val, w.text("version"), w.text("source")),
                _ => return Err("unknown plugin action".into()),
            }
        }
    }
    OK
}
