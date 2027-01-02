//! The queue, as ComfyUI has it: a panel under the run bar, at the canvas's top right, with every run of the open instance's tabs, what runs
//! first, then what waits, then what ended, the last first. Each that is not over has a stop of its own; one that made something opens it, one that
//! failed opens what was said. Folded, only how many are not over stays, on its button in the bar; Run opens it.

use super::el::*;
use fluent::theme::*;
use fluent::rect;

use crate::app::{App, Dialog};
use crate::brand::palette;
use crate::compress::{self, Compression, State};
use crate::graph::{self, Finished, Graph, Node, Wrong};
use crate::instances;
use crate::pics;
use crate::store::{self, Task};
use crate::ui::assets::{self, Look};

use super::widgets::{E, fade_line, sheet, sheet_head, sheet_line, spinner, svg_tool, tool};

/// The panel's key (the canvas takes no pointer under it).
pub const PANEL: &str = "korat-queue";
const WIDTH: f32 = 320.0;
/// Under the run bar, which ends at 48.
const TOP: f32 = 54.0;
const ROW: f32 = 52.0;
const FACE: f32 = 38.0;

/// The open instance's workflows: their tabs, names and runs.
fn graphs(app: &App) -> Vec<(u64, String, &Graph)> {
    let of = |tab: u64| if app.graph.tab == tab { Some(&app.graph) } else { app.parked.get(&tab) };
    app.current().into_iter().flat_map(|i| &i.tabs).filter_map(|t| Some((t.id, t.title.clone(), of(t.id)?))).collect()
}

/// How many runs are not over: the one under way and those that wait; models being compressed or fetched too.
pub fn active(app: &App) -> usize {
    graphs(app).iter().map(|(.., g)| g.queue.len() + usize::from(g.run.is_some())).sum::<usize>() + compress::here(app).filter(|c| !c.over()).count() + store::downloads(app).filter(|t| !t.over()).count()
}

/// Queues runs as somebody asked for them, and opens the panel to show how they go.
pub fn run(app: &mut App, targets: &[u64], force: Option<u64>, count: u32) {
    // (open first: what goes wrong at once is said in it. With nothing to run it stays as it was)
    let was = std::mem::replace(&mut app.queue_open, true);
    graph::enqueue_to(app, targets, force, count);
    if app.graph.note.is_some() {
        app.queue_open = was;
    }
}

/// Run as its button has it: everything, as often as the batch says.
pub fn run_all(app: &mut App) {
    let batch = app.graph.batch;
    run(app, &[], None, batch);
}

fn fold(app: &mut App) {
    app.queue_open = !app.queue_open;
    repaint();
}

/// Its button in the run bar.
pub(super) fn chip(app: &App) -> E {
    let t = theme();
    let (n, open) = (active(app), app.queue_open);
    let going = graph::running_tab(app).is_some() || compress::here(app).any(|c| !c.over()) || store::downloads(app).any(|t| !t.over());
    row()
        .key("korat-queue-chip")
        .h(28.0)
        .px(7.0)
        .gap(6.0)
        .items_center()
        .radius(CORNER)
        .shrink0()
        .hover_bg(t.subtle_hover)
        .when(open, |e| e.bg(t.subtle_pressed))
        .role(Role::Button)
        .aria_pressed(open)
        .tip("任务队列")
        .child(if going { spinner(15.0) } else { icon("ListChecks", 15.0).color(t.text_secondary) })
        .when(n > 0, |e| e.child(raw_text(n.to_string()).ty(CAPTION).color(t.text_primary)))
        .on_click(fold)
}

enum What<'a> {
    Runs(&'a graph::Run),
    Waits,
    Over(&'a Finished),
}

struct Row<'a> {
    tab: u64,
    no: u64,
    /// Whose it is, where there are several workflows.
    title: Option<String>,
    label: &'a str,
    graph: &'a Graph,
    what: What<'a>,
}

fn rows(app: &App) -> Vec<Row<'_>> {
    let all = graphs(app);
    let several = all.len() > 1;
    let (mut runs, mut waits, mut over) = (Vec::new(), Vec::new(), Vec::new());
    for (tab, title, graph) in all {
        let row = |no, label, what| Row { tab, no, title: several.then(|| title.clone()), label, graph, what };
        runs.extend(graph.run.as_ref().map(|r| row(r.no, &r.label, What::Runs(r))));
        waits.extend(graph.queue.iter().map(|q| row(q.no, &q.label, What::Waits)));
        over.extend(graph.done.iter().map(|d| (d.ended, row(d.no, &d.label, What::Over(d)))));
    }
    over.sort_by_key(|(ended, _)| std::cmp::Reverse(*ended));
    runs.into_iter().chain(waits).chain(over.into_iter().map(|o| o.1)).collect()
}

/// The panel, while it is open.
pub(super) fn panel(app: &App) -> Option<E> {
    if !app.queue_open {
        return None;
    }
    let t = theme();
    let all = rows(app);
    let packs: Vec<&Compression> = compress::here(app).collect();
    let files: Vec<&Task> = store::downloads(app).collect();
    let (waits, over) = (all.iter().any(|r| matches!(r.what, What::Waits)), all.iter().any(|r| matches!(r.what, What::Over(_))) || packs.iter().any(|c| c.over()) || files.iter().any(|t| t.over()));
    let each = |f: fn(&mut App)| {
        move |app: &mut App| {
            let tabs: Vec<u64> = graphs(app).iter().map(|g| g.0).collect();
            for tab in tabs {
                app.in_tab(tab, f);
            }
        }
    };
    let head = row()
        .w_full()
        .h(36.0)
        .pl(12.0)
        .pr(5.0)
        .gap(2.0)
        .items_center()
        .shrink0()
        .child(text("任务队列").ty(CAPTION_STRONG).color(t.text_secondary).flex1().min_w(0.0))
        .when(waits, |e| e.child(tool("korat-queue-clear", "ListX", "清空排队中的任务", 26.0, 14.0).on_click(each(graph::clear_queue))))
        .when(over, |e| e.child(tool("korat-queue-forget", "Trash2", "清除已结束的任务", 26.0, 13.0).on_click({
            let runs = each(graph::clear_done);
            move |app: &mut App| {
                compress::forget(app);
                store::forget(app);
                runs(app);
            }
        })))
        .child(tool("korat-queue-fold", "ChevronUp", "收起", 26.0, 14.0).on_click(fold));
    let list = if all.is_empty() && packs.is_empty() && files.is_empty() {
        row().w_full().h(ROW).center().child(text("队列为空").ty(CAPTION).color(t.text_tertiary))
    } else {
        let mut list = col().w_full();
        // (what is not over stands first, the last that ended behind it)
        for c in packs.iter().filter(|c| !c.over()) {
            list = list.child(fade_line()).child(compression(c));
        }
        for t in files.iter().filter(|t| !t.over()) {
            list = list.child(fade_line()).child(download(t));
        }
        for r in all {
            list = list.child(fade_line()).child(line(app, r));
        }
        for c in packs.iter().rev().filter(|c| c.over()) {
            list = list.child(fade_line()).child(compression(c));
        }
        for t in files.iter().rev().filter(|t| t.over()) {
            list = list.child(fade_line()).child(download(t));
        }
        list
    };
    let most = (window_size().1 - 200.0).clamp(160.0, 520.0);
    Some(
        col()
            .key(PANEL)
            .absolute()
            .top(TOP)
            .right(14.0)
            .w(WIDTH)
            .max_h(most)
            .radius(9.0)
            .clip()
            .bg(palette().tile)
            .on_click(|_: &mut App| {})
            .on_double_click(|_: &mut App| {})
            .arrives()
            .child(head)
            .child(div().key("korat-queue-list").w_full().min_h(0.0).scroll_y().child(list)),
    )
}

/// `1:05`, `1:02:05`.
fn clock(secs: u64) -> String {
    let (h, m, s) = (secs / 3600, secs / 60 % 60, secs % 60);
    if h > 0 { format!("{h}:{m:02}:{s:02}") } else { format!("{m}:{s:02}") }
}

/// One run.
fn line(app: &App, r: Row<'_>) -> E {
    let t = theme();
    let (tab, no) = (r.tab, r.no);
    let mut name = row().w_full().gap(6.0).items_center().child(raw_text(format!("#{no}")).ty(CAPTION_STRONG).color(t.text_primary).shrink0());
    if let Some(title) = r.title {
        name = name.child(raw_text(title).ty(CAPTION).color(t.text_secondary).ellipsis().min_w(0.0));
    }
    // (all of a workflow: nothing to add)
    if r.label != "全部" {
        name = name.child(text(r.label.to_owned()).ty(CAPTION).color(t.text_secondary).ellipsis().min_w(0.0));
    }
    let said = |words: String, color: Color| text(words).ty(FINE).color(color).ellipsis().w_full();
    let (face, under, bar) = match &r.what {
        What::Runs(run) => {
            let node = run.order.get(run.at).and_then(|id| r.graph.node(*id));
            let job = node.and_then(|n| n.job).and_then(|j| app.jobs.get(&j));
            // (the steps of what makes them, else which of the nodes it is at)
            let steps = job.filter(|j| j.total > 0).map(|j| (j.step, j.total));
            let packs = job.is_some_and(|j| j.stage == "compress");
            let (at, all) = steps.unwrap_or((run.at as u64 + 1, run.order.len() as u64));
            let words = row()
                .w_full()
                .gap(6.0)
                .items_center()
                .child(text(if packs { "压缩中".into() } else { node.map(Node::name).unwrap_or_default() }).ty(FINE).color(palette().eye).ellipsis().flex1().min_w(0.0))
                .child(raw_text(if packs { format!("{:.0}%", at as f64 / all as f64 * 100.0) } else { format!("{at}/{all}") }).ty(FINE).color(t.text_secondary).shrink0())
                .child(raw_text(clock(run.started.elapsed().as_secs())).ty(FINE).color(t.text_tertiary).shrink0())
                // (its time goes on by itself)
                .child(custom::<App>(|_, ui, _| ui.wake_after(1.0)).size(1.0, 1.0).pass_through());
            let seen = job.and_then(|j| j.preview);
            let face = match seen {
                Some(pic) => custom::<App>(move |_, ui, r| pics::draw(ui, pic, inside(pic, r), 4.0, 1.0, pics::Spot::Node)).size(FACE, FACE).shrink0().pass_through(),
                None => row().size(FACE, FACE).center().shrink0().child(spinner(16.0)),
            };
            (face, words, steps.map(|(s, n)| s as f32 / n as f32))
        }
        What::Waits => {
            let words = if crate::services::in_line(app) { "等待 Agent 的回答完成" } else { "排队中" };
            (mark("Hourglass", t.text_tertiary), said(words.into(), t.text_tertiary), None)
        }
        What::Over(d) => match (&d.wrong, d.made.first()) {
            (Some(w), _) => (mark("CircleAlert", t.critical), said(format!("{}：{}", w.name, w.why.lines().next().unwrap_or("")), t.critical), None),
            (None, _) if d.stopped => (mark("Ban", t.text_tertiary), said(d.words.clone(), t.text_tertiary), None),
            (None, Some(f)) => (thumbnail(f.clone()), said(d.words.clone(), t.text_secondary), None),
            (None, None) => (mark("Check", t.text_secondary), said(d.words.clone(), t.text_secondary), None),
        },
    };
    let mut e = row()
        .key(("korat-queue-row", tab, no))
        .w_full()
        .h(ROW)
        .pl(8.0)
        .pr(7.0)
        .gap(9.0)
        .items_center()
        .shrink0()
        .child(face)
        .child(col().flex1().min_w(0.0).gap(3.0).child(name).child(under));
    match &r.what {
        What::Over(d) => {
            if let Some(w) = d.wrong.clone() {
                e = e.hover_bg(t.subtle_hover).role(Role::Button).tip("查看错误").on_click(move |app: &mut App| read(app, tab, w.clone()));
            } else if !d.made.is_empty() {
                let files = d.made.clone();
                e = e.hover_bg(t.subtle_hover).role(Role::Button).tip("查看结果").on_click(move |app: &mut App| super::gallery::open_files(app, files.clone()));
            }
        }
        _ => {
            e = e.child(svg_tool(("korat-queue-stop", tab, no), "Stop", "停止", 26.0, 13.0, false).on_click(move |app: &mut App| {
                app.in_tab(tab, |app| graph::withdraw(app, no));
                repaint();
            }));
        }
    }
    match bar {
        Some(part) => e.child(bar_of(part)),
        None => e,
    }
}

/// A model being fetched, or that was.
fn download(t: &Task) -> E {
    let th = theme();
    let id = t.id;
    let gb = |b: u64| format!("{:.1} GB", b as f64 / 1e9);
    let said = |words: String, color: Color| text(words).ty(FINE).color(color).ellipsis().w_full();
    let (face, under) = match t.state.as_str() {
        "queued" => (mark("Hourglass", th.text_tertiary), said("排队中".into(), th.text_tertiary)),
        "done" => (mark("Download", th.text_secondary), said(gb(t.bytes), th.text_secondary)),
        "stopped" => (mark("Ban", th.text_tertiary), said("已中断".into(), th.text_tertiary)),
        "failed" => (mark("CircleAlert", th.critical), said(crate::i18n::from_backend(&t.error), th.critical)),
        _ => {
            let words = row()
                .w_full()
                .gap(6.0)
                .items_center()
                .child(raw_text(format!("{} / {}", gb(t.got), gb(t.bytes))).ty(FINE).color(palette().eye).ellipsis().flex1().min_w(0.0))
                .child(raw_text(format!("{:.0}%", t.part() * 100.0)).ty(FINE).color(th.text_secondary).shrink0());
            (row().size(FACE, FACE).center().shrink0().child(spinner(16.0)), words)
        }
    };
    let name = raw_text(t.name.clone()).ty(CAPTION_STRONG).color(th.text_primary).ellipsis().w_full();
    let mut e = row().key(("korat-queue-download", id)).w_full().h(ROW).pl(8.0).pr(7.0).gap(9.0).items_center().shrink0().child(face).child(col().flex1().min_w(0.0).gap(3.0).child(name).child(under));
    if t.state == "failed" {
        e = e.tip(crate::i18n::from_backend(&t.error));
    }
    if t.over() {
        return e;
    }
    e.child(svg_tool(("korat-queue-download-stop", id), "Stop", "停止", 26.0, 13.0, false).on_click(move |app: &mut App| store::stop(app, id))).child(bar_of(t.part()))
}

/// A model being compressed, or that was.
fn compression(c: &Compression) -> E {
    let t = theme();
    let no = c.no;
    let gb = |b: u64| format!("{:.1} GB", b as f64 / 1e9);
    let said = |words: String, color: Color| text(words).ty(FINE).color(color).ellipsis().w_full();
    let mut part = None;
    let (face, under) = match &c.state {
        State::Waits => (mark("Hourglass", t.text_tertiary), said("排队中".into(), t.text_tertiary)),
        State::Runs(since, done) => {
            part = Some(*done);
            let words = row()
                .w_full()
                .gap(6.0)
                .items_center()
                .child(text("压缩中").ty(FINE).color(palette().eye).ellipsis().flex1().min_w(0.0))
                .child(raw_text(format!("{:.0}%", done * 100.0)).ty(FINE).color(t.text_secondary).shrink0())
                .child(raw_text(clock(since.elapsed().as_secs())).ty(FINE).color(t.text_tertiary).shrink0())
                .child(custom::<App>(|_, ui, _| ui.wake_after(1.0)).size(1.0, 1.0).pass_through());
            (row().size(FACE, FACE).center().shrink0().child(spinner(16.0)), words)
        }
        State::Done(from, to) => (mark("Shrink", t.text_secondary), said(format!("{} → {}", gb(*from), gb(*to)), t.text_secondary)),
        State::Stopped => (mark("Ban", t.text_tertiary), said("已中断".into(), t.text_tertiary)),
        State::Failed(why) => (mark("CircleAlert", t.critical), said(why.clone(), t.critical)),
    };
    let name = raw_text(graph::file_label(&c.name).rsplit('/').next().unwrap_or(&c.name).to_owned()).ty(CAPTION_STRONG).color(t.text_primary).ellipsis().w_full();
    let mut e = row().key(("korat-queue-compression", no)).w_full().h(ROW).pl(8.0).pr(7.0).gap(9.0).items_center().shrink0().child(face).child(col().flex1().min_w(0.0).gap(3.0).child(name).child(under));
    if let State::Failed(why) = &c.state {
        // (its line has room for the beginning alone)
        e = e.tip(why.clone());
    }
    if !c.over() {
        e = e.child(svg_tool(("korat-queue-compression-stop", no), "Stop", "停止", 26.0, 13.0, false).on_click(move |app: &mut App| compress::stop(app, no)));
    }
    match part {
        Some(part) => e.child(bar_of(part)),
        None => e,
    }
}

/// How far something is, along the foot of its row.
pub(super) fn bar_of(part: f32) -> E {
    let ink = palette().eye;
    custom::<App>(move |_, ui, r| ui.fill(rect(r.x, r.y, r.w * part.clamp(0.0, 1.0), r.h), 1.0, ink)).absolute().left(0.0).right(0.0).bottom(0.0).h(2.0).pass_through()
}

fn mark(name: &'static str, color: Color) -> E {
    row().size(FACE, FACE).center().shrink0().child(icon(name, 16.0).color(color))
}

/// A picture's place in a square: all of it.
fn inside(pic: pics::Pic, r: fluent::Rect) -> fluent::Rect {
    let s = (r.w / pic.w as f32).min(r.h / pic.h as f32);
    let (w, h) = (pic.w as f32 * s, pic.h as f32 * s);
    rect(r.x + (r.w - w) * 0.5, r.y + (r.h - h) * 0.5, w, h)
}

/// What a run made first, small.
fn thumbnail(file: std::path::PathBuf) -> E {
    let ink = theme().text_tertiary;
    let video = crate::outputs::plays(&file);
    custom::<App>(move |app, ui, r| match assets::small_look(app, &file) {
        Look::Loading => {}
        Look::Ready(p, _, sheet) => {
            pics::draw(ui, p, inside(p, r), if sheet { 4.0 } else { 0.0 }, 1.0, pics::Spot::Node);
            if video {
                assets::played(ui, r.x + r.w * 0.5, r.y + r.h * 0.5, 0.5);
            }
        }
        Look::Page(p, _) => super::pages::paint(ui, &p, r, 0.4, ink, ink),
        Look::None(_) => ui.named_icon(if video { "MonitorPlay" } else { "File" }, r.x + r.w * 0.5, r.y + r.h * 0.5, 16.0, ink, 0.0),
    })
    .size(FACE, FACE)
    .shrink0()
    .pass_through()
}

// ---------------------------------------------------------------- what went wrong

fn read(app: &mut App, tab: u64, wrong: Wrong) {
    app.failed = Some((tab, wrong));
    app.dialog = Some(Dialog::RunError);
    repaint();
}

fn close(app: &mut App) {
    (app.failed, app.dialog) = (None, None);
    repaint();
}

/// All that was said of a run that failed, and the way to the node it failed at.
pub(super) fn error_dialog(app: &App) -> E {
    let Some((tab, w)) = app.failed.clone() else { return div() };
    let there = graphs(app).iter().any(|(id, _, g)| *id == tab && g.node(w.node).is_some());
    let (words, id) = (w.why.clone(), w.node);
    let mut tools = vec![tool("korat-run-error-copy", "Copy", "复制", 28.0, 14.0).on_click(move |_: &mut App| crate::pick::put_text(crate::i18n::tr(&words).to_string()))];
    if there {
        tools.push(tool("korat-run-error-node", "Crosshair", "转到节点", 28.0, 14.0).on_click(move |app: &mut App| {
            close(app);
            instances::switch_tab(app, tab);
            super::flow::show_node(app, id);
        }));
    }
    tools.push(tool("korat-run-error-close", "X", "关闭", 28.0, 14.0).on_click(close));
    let said = text(w.why).ty(BODY_SMALL).color(theme().text_primary).selectable().w_full();
    let body = col()
        .w_full()
        .child(sheet_head("错误", w.name, tools))
        .child(sheet_line())
        .child(div().key("korat-run-error").w_full().min_h(0.0).max_h((window_size().1 - 200.0).clamp(120.0, 480.0)).scroll_y().px(20.0).py(14.0).child(said));
    sheet(560.0, body, Some(std::rc::Rc::new(close)))
}

#[cfg(test)]
#[path = "queue_tests.rs"]
mod tests;
