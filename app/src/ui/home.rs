//! The instance manager: every instance the app knows, which one is open; making one, opening one (the one open before
//! closes), going back to the open one, closing it, moving one to another backend version, deleting one.

use super::el::*;
use fluent::theme::*;

use crate::app::{App, Instance};
use crate::conn::Mode;
use crate::instances;

use super::widgets::{E, tool};
use super::{BAR_H, drag_area, lights_area};

pub fn view(app: &mut App) -> E {
    let t = theme();
    let ground = t.mica_base.mix(t.layer, 0.35);
    let mut top = row().key("korat-home-bar").w_full().h(BAR_H).shrink0().items_center().gap(6.0).bg(ground).border_bottom(t.divider).pr(10.0);
    top = top.child(lights_area());
    top = top.child(text("实例").ty(BODY_STRONG).color(t.text_primary)).child(drag_area());
    top = top.child(app_version(app));
    top = top.child(lang_toggle(app));
    top = top.child(theme_toggle(app));
    top = top.child(accent_button("新建实例").on_click(|app: &mut App| super::connect::open_new(app)));
    let mut list = col().w_full().max_w(880.0).gap(8.0).px(16.0).py(16.0);
    if app.saved.instances.is_empty() {
        list = list.child(
            col()
                .w_full()
                .py(40.0)
                .gap(10.0)
                .items_center()
                .child(icon("Server", 28.0).color(t.text_tertiary))
                .child(text("还没有实例").ty(BODY_STRONG).color(t.text_secondary))
                .child(accent_button("新建实例").on_click(|app: &mut App| super::connect::open_new(app))),
        );
    }
    for inst in app.saved.instances.clone() {
        list = list.child(card(app, &inst));
    }
    col().key("korat-home").w_full().h_full().child(top).child(col().key("korat-home-scroll").w_full().flex1().min_h(0.0).scroll_y().items_center().child(list))
}

/// This app's version; when the release index has a newer one, the button that puts it in: a click downloads it (the
/// percentage shows), the next one restarts into it.
fn app_version(app: &App) -> E {
    use crate::update::State;
    let t = theme();
    let mut r = row().gap(8.0).items_center();
    let note = |words: String| text(words).ty(FINE).color(t.text_secondary);
    match &app.update.state {
        State::Downloading { got, total, .. } => {
            let percent = if *total > 0 { (got * 100 / total).min(100) } else { 0 };
            r = r.child(super::widgets::spinner(13.0)).child(note(format!("下载更新 {percent}%")));
        }
        State::Ready { version, .. } => r = r.child(accent_button("重启更新").tip(format!("换成 {version} 并重新打开")).on_click(crate::update::restart)),
        State::Applying { .. } => r = r.child(super::widgets::spinner(13.0)).child(note("正在更新…".into())),
        State::Idle | State::Failed(_) => {
            if let State::Failed(e) = &app.update.state {
                r = r.child(text("更新失败").ty(FINE).color(t.critical).tip(e.clone()));
            }
            if let Some(up) = crate::update::offered(app) {
                let rel = &up.release;
                let tip = format!("{}（{}）{}", rel.version, rel.channel_name(), if rel.notes.is_empty() { String::new() } else { format!("：{}", rel.notes) });
                r = r.child(button(format!("新版本 {}", rel.version)).tip(tip).on_click(crate::update::start));
            }
        }
    }
    // (GPL-3.0 §5(d): the copyright, no warranty, the license and where it is)
    let legal = "Copyright (C) 2026 The Korat Authors · GPL-3.0-or-later\n不提供任何担保；可按这份许可证再发布、修改（全文：随附的 LICENSE）";
    r.child(text(format!("Korat {}", crate::releases::APP_VERSION)).ty(FINE).color(t.text_tertiary).selectable().tip(legal))
}

/// The interface's language: the system's, Chinese, English, in turn.
fn lang_toggle(app: &App) -> E {
    let (tip, next) = match app.saved.lang.as_str() {
        "zh" => ("语言：中文", "en"),
        "en" => ("语言：English", ""),
        _ => ("语言：跟随系统", "zh"),
    };
    super::widgets::svg_tool("korat-lang", "Languages", tip, 28.0, 14.0, false).on_click(move |app: &mut App| {
        app.saved.lang = next.to_owned();
        crate::i18n::set(crate::i18n::of_setting(next));
        app.save();
        repaint();
    })
}

fn theme_toggle(app: &App) -> E {
    let (name, next, tip) = match app.saved.theme.as_str() {
        "light" => ("Sun", "dark", "浅色（点一下换深色）"),
        "dark" => ("Moon", "system", "深色（点一下跟随系统）"),
        _ => ("SunMoon", "light", "跟随系统（点一下换浅色）"),
    };
    super::widgets::svg_tool("korat-theme", name, tip, 28.0, 14.0, false).on_click(move |app: &mut App| {
        app.saved.theme = next.to_owned();
        app.save();
        repaint();
    })
}

fn card(app: &App, inst: &Instance) -> E {
    let t = theme();
    let id = inst.id;
    let open = app.open == Some(id);
    let place = match inst.conn.mode {
        Mode::Local => "这台电脑".to_owned(),
        Mode::Ssh => format!("SSH {}", inst.conn.machine()),
    };
    let place = if inst.conn.name != inst.name { format!("{place} · {}", inst.conn.name) } else { place };
    let (dot, state) = if open { (t.success, "开着") } else { (t.control_strong_stroke, "没在运行") };
    let tabs = inst.tabs.iter().map(|t| t.title.clone()).collect::<Vec<_>>().join("、");
    let mut info = col()
        .flex1()
        .min_w(0.0)
        .gap(3.0)
        .child(row().gap(8.0).items_center().child(div().size(8.0, 8.0).radius(4.0).bg(dot).shrink0()).child(text(inst.name.clone()).ty(BODY_STRONG).color(t.text_primary).ellipsis().min_w(0.0)))
        .child(text(place).ty(CAPTION).color(t.text_secondary).ellipsis())
        .child(text(state).ty(CAPTION).color(t.text_tertiary).ellipsis());
    if !tabs.is_empty() {
        info = info.child(text(format!("标签页：{tabs}")).ty(FINE).color(t.text_tertiary).ellipsis());
    }
    let confirm = use_state(("korat-delete-confirm", id), || false);
    let mut actions = row().gap(6.0).items_center().shrink0();
    if confirm.get() {
        let c = confirm.clone();
        actions = actions
            .child(text("停掉它，删掉那台机器上的这个实例、它的后端和这里的工作流？（模型不动）").ty(FINE).color(t.critical).max_w(260.0))
            .child(subtle_button("取消").on_click(move |_| c.set(false)))
            .child(danger_button("删除").on_click(move |app: &mut App| instances::delete(app, id)));
    } else {
        let c = confirm.clone();
        actions = actions.child(tool(("korat-inst-version", id), "Settings2", "后端版本", 30.0, 15.0).on_click(move |app: &mut App| super::connect::open_version(app, id)));
        actions = actions.child(tool(("korat-inst-del", id), "Trash2", "删除这个实例", 30.0, 15.0).on_click(move |_| c.set(true)));
        if open {
            actions = actions.child(tool(("korat-inst-close", id), "Square", "关掉（停掉它）", 30.0, 15.0).on_click(instances::close));
        }
        actions = actions.child(accent_button(if open { "回到它" } else { "打开" }).on_click(move |app: &mut App| instances::open(app, id)));
    }
    col().key(("korat-inst", id)).w_full().p(14.0).gap(10.0).radius(10.0).bg(t.card).border(if open { t.accent.fade(0.6) } else { t.card_stroke }).child(row().w_full().gap(12.0).items_start().child(info).child(actions))
}
