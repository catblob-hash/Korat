//! An instance's details: what it is called, where it is installed, the version of its backend; its model directories, any
//! number of them; the options it starts with, each with a control and all of them as the command line they make (as ComfyUI has its server's).
//! A list of the pages at the left, the one picked beside it, and one way to keep it all (`machine::save`): what the
//! backend takes only as it starts has a running instance started again.

use super::connect::{close, default_models, pick_path, plain_icon, reach_help, version_controls, work_state};
use super::el::*;
use super::settings::{FIELD_H, line, section, well};
use super::widgets::{E, tool};
use fluent::theme::*;

use crate::app::App;
use crate::brand::palette;
use crate::conn::Mode;
use crate::machine::{self, PathFor};
use crate::options::{self, Opt, Takes};

pub const WIDTH: f32 = 780.0;
const RAIL_W: f32 = 168.0;
/// The column of the rows' names.
const NAME_W: f32 = 88.0;
const PAGE_X: f32 = 22.0;
/// The field of an option's value; one of a path.
const VALUE_W: f32 = 168.0;
const PATH_W: f32 = 280.0;

const PAGES: [(&str, &str); 3] = [("Settings2", "常规"), ("HardDrive", "模型"), ("Terminal", "启动参数")];
const MODELS: u8 = 1;
const OPTIONS: u8 = 2;

pub fn height() -> f32 {
    560f32.min(window_size().1 - 60.0)
}

pub fn body(app: &mut App) -> E {
    let engine = app.draft.as_ref().is_some_and(|d| d.engine());
    let backend = app.draft.as_ref().is_some_and(|d| d.has_backend());
    let page = match app.setup.page {
        MODELS if backend => models(app),
        OPTIONS => start_options(app, engine),
        _ => general(app, engine),
    };
    let page = col().key(("korat-details-page", app.setup.page)).w_full().flex1().min_h(0.0).scroll_y().child(col().w_full().px(PAGE_X).pt(46.0).pb(18.0).child(page));
    let side = col().flex1().min_w(0.0).h_full().child(col().w_full().flex1().min_h(0.0).child(page).turns(app.setup.page)).child(foot(app));
    let x = tool("korat-conn-close", "X", "关闭", 28.0, 14.0).absolute().top(8.0).right(12.0).on_click(close);
    row().key("korat-details").w_full().h(height()).child(rail(app, backend)).child(side).child(x)
}

fn rail(app: &App, backend: bool) -> E {
    let (p, t) = (palette(), theme());
    let name = app.editing.and_then(|id| app.instance(id)).map(|i| i.name.clone()).unwrap_or_default();
    let mut c = col()
        .key("korat-details-rail")
        .w(RAIL_W)
        .h_full()
        .shrink0()
        .px(9.0)
        .gap(2.0)
        .bg(t.card_secondary)
        .radii([SHEET_CORNER, 0.0, 0.0, SHEET_CORNER])
        .border_right(t.divider)
        .role(Role::TabList)
        .child(row().h(48.0).px(9.0).items_center().shrink0().child(raw_text(name).ty(BODY_SMALL_STRONG).color(p.text).ellipsis()));
    for (i, (ic, name)) in PAGES.into_iter().enumerate() {
        let i = i as u8;
        if i == MODELS && !backend {
            continue;
        }
        let on = app.setup.page == i;
        let color = if on { p.text } else { p.sub };
        c = c.child(
            row()
                .key(("korat-details-tab", i))
                .w_full()
                .h(36.0)
                .px(9.0)
                .gap(8.0)
                .items_center()
                .shrink0()
                .radius(CORNER + 1.0)
                .when(on, |e| e.bg(p.press))
                .at_once()
                .hover_bg(p.hover)
                .role(Role::Tab)
                .aria_selected(on)
                .child(icon(ic, 16.0).color(color))
                .child(raw_text(crate::i18n::many(name)).ty(if on { BODY_SMALL_STRONG } else { BODY_SMALL }).color(color).ellipsis().flex1().min_w(0.0))
                .on_click(move |app: &mut App| {
                    app.setup.page = i;
                    repaint();
                }),
        );
    }
    c
}

/// What keeps it and what leaves it, and what keeping it does to an instance that runs; how far the work is.
fn foot(app: &App) -> E {
    let (p, t) = (palette(), theme());
    let mut left = col().flex1().min_w(0.0).child(work_state(app));
    if !app.setup.busy && machine::restarts(app) {
        left = left.child(row().gap(8.0).items_center().child(icon("RefreshCw", 13.0).color(p.amber)).child(text("保存后会重启").ty(CAPTION).color(t.text_secondary).nowrap()));
    }
    let can = !app.setup.busy && machine::unsaved(app);
    let buttons = super::media::dialog_foot("korat-details", "保存", can, machine::save, close);
    row().w_full().h(60.0).px(PAGE_X).gap(8.0).items_center().shrink0().border_top_faded(t.divider).child(left).children(buttons)
}

fn named(name: &'static str, control: E) -> E {
    let label = row().w(NAME_W).h(FIELD_H).items_center().shrink0().child(text(name).ty(BODY_SMALL).color(palette().sub).ellipsis());
    row().w_full().gap(12.0).items_start().child(label).child(div().flex1().min_w(0.0).child(control))
}

fn lines(all: Vec<E>) -> E {
    col().w_full().gap(10.0).children(all)
}

/// A path there, with the button that picks a folder for it.
fn path_field(key: impl std::hash::Hash + Clone + 'static, value: String, hint: String, to: PathFor, set: impl Fn(&mut App, String) + 'static, idle: bool) -> E {
    let start = if value.trim().is_empty() { hint.clone() } else { value.clone() };
    let f = field::<App>(key.clone(), value).ty(MONO_BODY).bare().placeholder(hint).on_change(move |app, v| {
        set(app, v);
        repaint();
    });
    let pick = plain_icon(("korat-details-pick", hash_key(key)), "FolderOpen", "选择文件夹…", idle, move |app| pick_path(app, to, start.clone())).h(FIELD_H);
    row().w_full().gap(6.0).items_center().child(div().flex1().min_w(0.0).child(well(f.build()))).child(pick)
}

// ---------------------------------------------------------------- the pages

fn general(app: &App, engine: bool) -> E {
    let p = palette();
    let Some(d) = app.draft.clone() else { return div() };
    let idle = !app.setup.busy;
    let was = app.editing.and_then(|id| app.instance(id)).map(|i| i.name.clone()).unwrap_or_default();
    let name = field::<App>("korat-details-name", app.draft_name.clone())
        .ty(BODY_SMALL)
        .bare()
        .placeholder(was)
        .on_change(|app, v| {
            app.draft_name = v;
            repaint();
        })
        .on_submit(|app, _| machine::save(app))
        .build();
    let machine = match d.mode {
        Mode::Ssh => raw_text(d.ssh_command()).ty(MONO_BODY),
        _ => text(d.machine()).ty(BODY_SMALL),
    };
    let mut all = vec![named("名称", well(name)), named("机器", row().h(FIELD_H).items_center().child(machine.color(p.text).ellipsis().selectable()))];
    if !engine {
        return lines(all);
    }
    let set = |app: &mut App, v: String| {
        if let Some(d) = app.draft.as_mut() {
            d.home = v;
        }
    };
    all.push(named("安装位置", path_field("korat-details-home", d.home.clone(), "~/.korat".into(), PathFor::Home, set, idle)));
    let mut more = None;
    match app.setup.probe.clone() {
        None => {}
        Some(Err(reach)) => more = Some(reach_help(app, reach, &d)),
        Some(Ok(probe)) => {
            let (state, controls) = version_controls(app, &probe, true);
            more = state;
            all.extend(controls.into_iter().map(|(name, control)| named(name, control)));
        }
    }
    col().w_full().gap(10.0).child(lines(all)).child(more)
}

/// The model directories, one under the other as the backend goes through them: another one, one fewer.
fn models(app: &App) -> E {
    let p = palette();
    let Some(d) = app.draft.clone() else { return div() };
    let idle = !app.setup.busy;
    let gone = match &app.setup.probe {
        None => return div(),
        Some(Err(reach)) => return reach_help(app, reach.clone(), &d),
        Some(Ok(probe)) => probe.instance(&d.name).map(|i| i["model_dirs"].as_array().into_iter().flatten().filter(|m| m["exists"] == false).filter_map(|m| m["path"].as_str().map(str::to_owned)).collect::<Vec<_>>()).unwrap_or_default(),
    };
    let dirs = app.setup.model_dir_rows();
    let n = dirs.len();
    let add = tool("korat-details-add-dir", "Plus", "添加模型目录", 28.0, 15.0).on_click(move |app: &mut App| {
        app.setup.add_model_dir();
        focus_request(("field", ("korat-details-dir", n)));
        repaint();
    });
    let all = dirs
        .into_iter()
        .enumerate()
        .map(|(i, dir)| {
            let lost = gone.contains(&dir);
            // (none named: its own home's)
            let hint = if n == 1 { default_models(&d) } else { String::new() };
            let mut r = row().w_full().gap(6.0).items_center();
            if lost {
                r = r.child(row().size(20.0, FIELD_H).center().shrink0().tip("那台机器上没有这个文件夹").child(icon("TriangleAlert", 14.0).color(p.amber)));
            }
            r = r.child(div().flex1().min_w(0.0).child(path_field(("korat-details-dir", i), dir, hint, PathFor::ModelDir(i), move |app, v| app.setup.set_model_dir(i, v), idle)));
            if n > 1 {
                r = r.child(tool(("korat-details-drop-dir", i), "X", "移除", FIELD_H, 14.0).on_click(move |app: &mut App| {
                    app.setup.drop_model_dir(i);
                    repaint();
                }));
            }
            r
        })
        .collect();
    col().w_full().gap(4.0).child(section("模型目录", vec![add])).child(lines(all))
}

fn set_args(app: &mut App, args: String) {
    if let Some(d) = app.draft.as_mut() {
        d.args = args;
    }
    repaint();
}

/// The command line, then its options by what they are about: either says what the other does.
fn start_options(app: &App, engine: bool) -> E {
    let args = app.draft.as_ref().map(|d| d.args.clone()).unwrap_or_default();
    let typed = field::<App>("korat-details-args", args.clone()).ty(MONO_BODY).bare().placeholder("--disable-metadata").on_change(set_args).on_submit(|app, _| machine::save(app)).build();
    let mut c = col().w_full().gap(6.0).child(row().w_full().pb(6.0).child(well(row().w_full().gap(9.0).items_center().child(icon("Terminal", 14.0).color(palette().dim)).child(div().flex1().min_w(0.0).child(typed)))));
    let mut first = true;
    for (group, all) in options::GROUPS {
        let here: Vec<E> = all.iter().filter(|o| engine || o.plain).map(|o| option_row(&args, o)).collect();
        if here.is_empty() {
            continue;
        }
        if !std::mem::take(&mut first) {
            c = c.child(line());
        }
        c = c.child(col().w_full().child(section(group, Vec::new())).children(here));
    }
    c
}

fn option_row(args: &str, o: &'static Opt) -> E {
    let p = palette();
    let now = options::value(args, o);
    let on = now.is_some();
    let of = |args: &str| args.to_owned();
    let typed = |hint: &'static str, now: String, keeps: bool| {
        let was = of(args);
        let wide = if o.flag.ends_with("-directory") { PATH_W } else { VALUE_W };
        let f = field::<App>(("korat-details-option", o.flag), now).ty(MONO_BODY).bare().ph(hint).on_change(move |app, v| {
            let v = Some(v.as_str()).filter(|v| keeps || !v.trim().is_empty());
            set_args(app, options::with(&was, o, v));
        });
        div().w(wide).shrink0().child(well(f.build()))
    };
    let flip = |on: bool| {
        let was = of(args);
        switch::<App>(on, move |app: &mut App| set_args(app, options::with(&was, o, (!on).then_some("")))).key(("korat-details-switch", o.flag)).aria_label(crate::i18n::tr(o.name).to_string())
    };
    let control = match o.takes {
        Takes::Nothing => row().child(flip(on)),
        Takes::Value(hint) => row().child(typed(hint, now.unwrap_or_default(), false)),
        Takes::Maybe(hint) => row().gap(10.0).items_center().child(on.then(|| typed(hint, now.unwrap_or_default(), true))).child(flip(on)),
        Takes::One(all) => {
            let was = of(args);
            // (there by itself, or with one there is none of: as the line says it)
            let at = now.as_deref().and_then(|v| all.iter().position(|(is, _)| *is == v)).unwrap_or(0);
            let names = all.iter().map(|(_, name)| crate::i18n::tr(name)).collect();
            row().child(super::settings::pick(("korat-details-option", o.flag), names, at, VALUE_W, move |app, i| set_args(app, options::with(&was, o, (i > 0).then_some(all[i].0)))))
        }
    };
    row()
        .key(("korat-details-row", o.flag))
        .w_full()
        .min_h(40.0)
        .gap(10.0)
        .items_center()
        .child(text(o.name).ty(BODY_SMALL).color(p.text).nowrap())
        .child(raw_text(o.flag).ty(MONO_SMALL).color(p.dim).ellipsis().flex1().min_w(0.0))
        .child(control.shrink0())
}
