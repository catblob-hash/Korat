//! Plugin store and workflow dependency dialogs.

use std::rc::Rc;

use super::el::*;
use super::queue::bar_of;
use super::widgets::{E, sheet, sheet_line, spinner, svg_tool, tool};
use crate::app::App;
use crate::brand::palette;
use crate::conn::Mode;
use crate::store::{self, How, Line, Page, Shelf, Sort};
use fluent::theme::*;
use korat_plugin_host::source::Model;

fn size(bytes: u64) -> String {
    if bytes >= 1_000_000_000 {
        format!("{:.1} GB", bytes as f64 / 1e9)
    } else {
        format!("{:.1} MB", (bytes as f64 / 1e6).max(0.1))
    }
}

/// A line of small facts, apart by dots.
fn facts(all: Vec<String>) -> E {
    raw_text(all.into_iter().filter(|w| !w.is_empty()).collect::<Vec<_>>().join(" · "))
        .ty(CAPTION)
        .color(palette().dim)
        .ellipsis()
}

fn title(words: String, dim: bool) -> E {
    let p = palette();
    raw_text(words)
        .ty(BODY_SMALL)
        .color(if dim { p.dim } else { p.text })
        .ellipsis()
        .min_w(0.0)
}

/// The addresses a plugin asks that are not on Korat's list.
fn addresses(sites: &[String]) -> Option<E> {
    let one = |s: &String| raw_text(s.clone()).ty(MONO_SMALL).color(palette().sub).ellipsis().tip(s.clone());
    (!sites.is_empty()).then(|| col().w_full().pt(2.0).gap(1.0).children(sites.iter().map(one).collect::<Vec<_>>()))
}

// ---------------------------------------------------------------- the manager

mod art;
mod inspector;
mod mine;

fn change(app: &mut App, f: impl FnOnce(&mut store::Shelf)) {
    if let Some(s) = &mut app.store.shelf {
        f(s);
        s.removing = None;
        repaint();
    }
}

const PAGES: [(Page, &str, &str); 5] = [
    (Page::All, "全部", "ListChecks"),
    (Page::Installed, "已安装", "Package"),
    (Page::Workflow, "当前工作流", "Workflow"),
    (Page::Missing, "缺失", "CircleAlert"),
    (Page::Updates, "可更新", "RefreshCw"),
];

fn navigation(app: &App, s: &Shelf, all: &[Line], scoped: &[&Line], width: f32, height: f32) -> E {
    let p = palette();
    let mut pages = col().w_full().shrink0().gap(3.).p(10.);
    for (page, label, symbol) in PAGES {
        let count = all.iter().filter(|l| page.includes(l)).count();
        let on = s.page == page;
        let color = if on { p.text } else { p.sub };
        let tint = match page {
            Page::Missing if count > 0 => p.amber,
            Page::Updates if count > 0 => p.eye,
            _ => color,
        };
        pages = pages.child(
            row()
                .key(("store-page", page))
                .w_full()
                .h(34.)
                .px(9.)
                .items_center()
                .gap(9.)
                .radius(CORNER)
                .role(Role::Button)
                .aria_pressed(on)
                .aria_label(format!("{}  {count}", crate::i18n::tr(label)))
                .when(on, |e| e.bg(p.eye.with_alpha(0.12)))
                .when(!on, |e| e.hover_bg(p.hover))
                .child(icon(symbol, 15.).color(if on { p.eye } else { color }).shrink0())
                .child(
                    text(label)
                        .ty(if on { BODY_SMALL_STRONG } else { BODY_SMALL })
                        .color(color)
                        .ellipsis()
                        .flex1()
                        .min_w(0.),
                )
                .child(raw_text(count.to_string()).ty(CAPTION).color(tint).shrink0())
                .on_click(move |app: &mut App| change(app, |s| s.switch_page(page))),
        );
    }
    let tags = Shelf::tag_counts(scoped);
    let mut cloud = row().w_full().wrap().gap(6.).p(11.).items_start();
    for (tag, count) in &tags {
        cloud = cloud.child(chip(tag, *tag == s.tag, Some(*count), width - 24.));
    }
    let mut nav = col().w(width).h_full().shrink0().border_right(theme().divider);
    let short = height < 360.;
    let mut scroll = col().key(("store-tags", s.page)).w_full().flex1().min_h(0.).scroll_y();
    if short {
        scroll = scroll.child(pages);
    } else {
        nav = nav.child(pages);
    }
    if !tags.is_empty() {
        scroll = scroll.child(sheet_line()).child(cloud.shrink0());
    }
    let mut foot = row().w_full().shrink0().p(9.).items_center().gap(3.).border_top(theme().divider);
    foot = foot.child(
        subtle_button("我的插件")
            .key("store-mine")
            .flex1()
            .h(30.)
            .px(4.)
            .on_click(|app: &mut App| change(app, |s| s.switch_page(Page::Mine))),
    );
    if width >= 160. && app.instance(s.of).is_some_and(|i| i.conn.mode != Mode::Ssh) {
        let id = s.of;
        foot = foot.child(
            tool("korat-plugins-folder", "FolderOpen", "插件文件夹", 28., 15.).on_click(move |app: &mut App| {
                let folder = crate::plugins::folder(app, id);
                let _ = std::fs::create_dir_all(&folder);
                crate::jobs::open_path(&folder);
            }),
        );
    }
    nav.child(scroll).child(foot)
}

fn search(shelf: &store::Shelf) -> E {
    let p = palette();
    let field = field::<App>("korat-plugins-search", shelf.query.clone())
        .ty(BODY_SMALL)
        .bare()
        .ph("搜索")
        .on_change(|app, v| {
            change(app, |s| {
                s.query = v;
                s.select("");
            })
        })
        .on_key(|app, k: &fluent::KeyPress| {
            if k.key != fluent::Key::Escape {
                return false;
            }
            if app.store.shelf.as_ref().is_some_and(|s| !s.query.is_empty()) {
                change(app, |s| s.query.clear());
            } else {
                store::close(app);
            }
            true
        })
        .build();
    row()
        .flex1()
        .min_w(0.0)
        .h(34.0)
        .pl(11.0)
        .pr(4.0)
        .gap(8.0)
        .items_center()
        .radius(CORNER)
        .bg(p.card)
        .field_box(false)
        .child(icon("Search", 15.0).color(p.dim))
        .child(div().flex1().min_w(0.0).child(field))
        .child(
            (!shelf.query.is_empty())
                .then(|| tool("store-clear-search", "X", "清空搜索", 24.0, 13.0).on_click(|app: &mut App| change(app, |s| s.query.clear()))),
        )
}

fn chip(tag: &str, on: bool, count: Option<usize>, width: f32) -> E {
    let p = palette();
    let id = tag.to_owned();
    let key = if count.is_some() { "store-filter" } else { "store-info-tag" };
    let label = format!("#{tag}");
    row()
        .key((key, id.clone()))
        .h(25.)
        .max_w(width)
        .px(8.)
        .gap(6.)
        .items_center()
        .radius(7.)
        .bg(if on { p.eye.with_alpha(0.14) } else { p.hover })
        .hover_bg(p.press)
        .role(Role::Button)
        .aria_pressed(on)
        .aria_label(count.map_or_else(|| label.clone(), |n| format!("{label} {n}")))
        .child(
            raw_text(label.clone())
                .ty(CAPTION)
                .color(if on { p.eye } else { p.sub })
                .ellipsis()
                .min_w(0.)
                .tip(label),
        )
        .child(count.map(|n| {
            raw_text(n.to_string())
                .ty(FINE_STRONG)
                .color(if on { p.eye } else { p.dim })
                .shrink0()
        }))
        .on_click(move |app: &mut App| {
            change(app, |s| {
                s.tag = if on { String::new() } else { id.clone() };
                s.select("");
            })
        })
}

fn selector<T: Copy + PartialEq + 'static>(key: &'static str, items: &[(T, &str)], value: T, pick: impl Fn(&mut Shelf, T) + 'static) -> E {
    let names = items.iter().map(|(_, s)| crate::i18n::tr(s).to_string().into()).collect::<Vec<_>>();
    let choices = items.iter().map(|(v, _)| *v).collect::<Vec<_>>();
    let at = choices.iter().position(|v| *v == value).unwrap_or(0);
    div()
        .w(116.)
        .shrink0()
        .child(select(key, names, at, move |app: &mut App, i| change(app, |s| pick(s, choices[i]))))
}

fn close_button() -> E {
    tool("korat-plugins-x", "X", "关闭", 28., 15.).on_click(store::close)
}

fn toolbar(s: &Shelf, width: f32, updates: Vec<String>, detail: bool) -> E {
    let mut bar = row().w_full().h(57.).px(13.).gap(8.).items_center().shrink0();
    if s.page == Page::Mine {
        bar = bar
            .child(tool("store-back", "ArrowLeft", "返回", 28., 15.).on_click(|app: &mut App| {
                change(app, |s| {
                    s.author.cancel();
                    s.switch_page(Page::All);
                })
            }))
            .child(div().flex1());
    } else {
        bar = bar.child(search(s));
        if width >= 380. {
            bar = bar.child(selector(
                "store-sort",
                &[
                    (Sort::Relevance, "相关度"),
                    (Sort::Downloads, "下载量"),
                    (Sort::Name, "名称排序"),
                    (Sort::Recent, "最近发布"),
                    (Sort::Size, "文件大小"),
                ],
                s.sort,
                |s, v| s.sort = v,
            ));
        }
        if updates.len() > 1 {
            let update = if width > 505. {
                subtle_button("全部更新").h(30.).px(8.)
            } else {
                tool("korat-plugins-all", "Download", "全部更新", 28., 15.)
            };
            bar = bar.child(update.key("korat-plugins-all").on_click(move |app: &mut App| {
                for name in &updates {
                    store::act(app, "update", name);
                }
            }));
        }
    }
    let loading = if s.page == Page::Mine { s.author.busy() } else { s.loading };
    bar.child(if loading {
        row().size(28., 28.).center().child(spinner(15.))
    } else {
        tool("korat-market-reload", "RefreshCw", "刷新商店", 28., 15.).on_click(|app: &mut App| {
            if app.store.shelf.as_ref().is_some_and(|s| s.page == Page::Mine) {
                store::author::refresh(app)
            } else {
                store::read(app, true)
            }
        })
    })
    .child((!detail).then(close_button))
}

fn headline(l: &Line, centered: bool) -> E {
    let name = l.display_title().to_owned();
    // Keep the manifest's English name intact in every UI language. On narrow
    // cards, break at the suffix instead of hiding the identifying part.
    if let Some(base) = name.strip_suffix(" Model Executor").filter(|_| l.official) {
        let split = base.len();
        let title = name.clone();
        return custom::<App>(move |_, ui, bounds| {
            let mut ty = BODY_STRONG;
            while ty.size > CAPTION_STRONG.size && ui.measure(&title, &ty) > bounds.w {
                ty.size -= 1.;
            }
            let fits = ui.measure(&title, &ty) <= bounds.w;
            if !fits {
                ty = CAPTION_STRONG;
            }
            let mut line = |text: &str, offset: f32| {
                let pad = if centered { (bounds.w - ui.measure(text, &ty)).max(0.) / 2. } else { 0. };
                ui.label_ellipsis(bounds.x + pad, bounds.y + (bounds.h - ty.line) / 2. + offset, bounds.w, text, &ty, palette().text);
            };
            if fits {
                line(&title, 0.);
            } else {
                line(&title[..split], -ty.line / 2.);
                line(&title[split + 1..], ty.line / 2.);
            }
        })
        .h(CAPTION_STRONG.line * 2.).min_w(0.).aria_label(name.clone()).tip(name).pass_through();
    }
    raw_text(name.clone())
        .ty(BODY_STRONG)
        .color(palette().text)
        .ellipsis()
        .min_w(0.)
        .tip(name)
        .when(centered, |e| e.text_center())
}

fn node_name(n: &store::NodeInfo) -> String {
    if !n.en.is_empty() { n.en.clone() } else { n.title.clone() }
}

fn downloads(l: &Line) -> E {
    let mut digits = l.downloads.map_or_else(|| "—".to_owned(), |n| n.to_string());
    if l.downloads.is_some() {
        let len = digits.len();
        for offset in (3..len).step_by(3) {
            digits.insert(len - offset, ',');
        }
    }
    let tip = if l.downloads.is_none() {
        "未提供下载统计"
    } else if l.downloads_partial {
        digits.push('+');
        "部分仓库未提供下载统计"
    } else {
        "下载量"
    };
    raw_text(digits)
        .ty(CAPTION)
        .color(palette().sub)
        .ellipsis()
        .min_w(0.)
        .tip(crate::i18n::tr(tip))
}

fn enabled(s: &Shelf, l: &Line, key: &'static str) -> E {
    let name = l.called().to_owned();
    let on = l.plugin.enabled;
    let action = if on { "停用" } else { "启用" };
    let busy = s.busy.contains(&name);
    let id = name.clone();
    let tint = if on { palette().eye } else { palette().dim };
    tinted_switch(on, tint, move |app: &mut App| {
        store::act(app, if on { "disable" } else { "enable" }, &id)
    })
    .key((key, name))
    .aria_label(format!("{} {}", crate::i18n::tr(action), l.display_title()))
    .tip(crate::i18n::tr(action))
    .disabled(busy)
}

fn state_label(l: &Line) -> (&'static str, Color) {
    let p = palette();
    if l.plugin.wrong.is_some() && l.here {
        ("加载失败", p.red)
    } else if !l.here {
        if l.missing { ("缺失", p.amber) } else { ("未安装", p.dim) }
    } else if l.plugin.enabled {
        ("已启用", p.eye)
    } else {
        ("已停用", p.dim)
    }
}

const CARD_BODY: f32 = 176.;
const CARD_GAP: f32 = 12.;

/// Wrap with the same font metrics as the inspector. Only the last visible line may need an ellipsis.
fn excerpt(words: &str, lines: usize) -> E {
    let words = words.to_owned();
    custom::<App>(move |_, ui, bounds| {
        let visible = bounds.intersect(&ui.clip);
        if visible.w < 1. || visible.h < 1. || words.is_empty() {
            return;
        }
        let color = palette().sub;
        let mut doc = fluent::Doc::new(bounds.w * ui.scale);
        doc.push(ui.text, &words, CAPTION, color);
        if doc.lines.len() <= lines {
            ui.doc(&mut doc, bounds.x, bounds.y);
        } else {
            let last = doc.lines[lines - 1];
            let at = doc.hit(0., last.y + last.h * 0.5);
            let h = last.y / ui.scale;
            ui.with_clip(fluent::rect(bounds.x, bounds.y, bounds.w, h), |ui| {
                ui.doc(&mut doc, bounds.x, bounds.y)
            });
            ui.label_ellipsis(bounds.x, bounds.y + h, bounds.w, &doc.text()[at..], &CAPTION, color);
        }
    })
    .h(CAPTION.line * lines as f32)
    .w_full()
    .shrink0()
    .pass_through()
}

fn card(app: &App, shelf: &Shelf, l: &Line, height: f32) -> E {
    let p = palette();
    let name = l.called().to_owned();
    let selected = shelf.selected == name;
    let busy = shelf.busy.contains(&name);
    let mut heading = row().w_full().h(CAPTION_STRONG.line * 2.).gap(4.).items_center().child(headline(l, false).flex1());
    if l.missing && l.here {
        heading = heading.child(icon("CircleAlert", 14.).shrink0().color(p.amber).tip(crate::i18n::tr("缺失插件")));
    }
    let matched = l.nodes.iter().find(|n| n.matches(&shelf.query));
    let mut summary = col().h(48.).w_full().shrink0().clip();
    if let Some(n) = matched {
        summary = summary.child(raw_text(node_name(n)).ty(CAPTION_STRONG).color(p.eye).ellipsis().shrink0());
    }
    let description = l.plugin.wrong.as_ref().unwrap_or(&l.about);
    summary = summary.child(excerpt(description, if matched.is_some() { 2 } else { 3 }));
    let nodes = format!("{} 个节点", l.nodes.len());
    let version = if l.plugin.version.is_empty() {
        String::new()
    } else {
        format!("v{}", l.plugin.version)
    };
    let mut facts = row().w_full().items_center().gap(8.);
    if !l.nodes.is_empty() {
        facts = facts.child(text(nodes).ty(FINE_STRONG).color(p.sub).shrink0());
    }
    if !version.is_empty() {
        facts = facts.child(raw_text(version.clone()).ty(FINE).color(p.sub).min_w(0.).ellipsis().tip(version));
    }
    facts = facts.child(
        raw_text(l.date.clone())
            .ty(FINE)
            .color(p.dim)
            .min_w(0.)
            .flex1()
            .ellipsis()
            .text_end(),
    );
    let mut footer = row()
        .w_full()
        .h(40.)
        .border_top(theme().divider)
        .shrink0()
        .px(11.)
        .gap(6.)
        .items_center()
        .child(icon("Download", 13.).color(p.dim).shrink0())
        .child(downloads(l).flex1());
    if busy {
        footer = footer.child(spinner(14.));
    } else if l.here && l.plugin.wrong.is_none() {
        if let Some(newer) = &l.newer {
            let tip = format!("{}  v{newer}", crate::i18n::tr("可更新"));
            footer = footer.child(
                icon("ArrowUpCircle", 16.)
                    .color(p.eye)
                    .key(("store-update", name.clone()))
                    .aria_label(tip.clone())
                    .tip(tip)
                    .shrink0(),
            );
        }
        footer = footer.child(enabled(shelf, l, "store-card-switch"));
    } else {
        let (label, color) = state_label(l);
        footer = footer.child(text(label).ty(CAPTION).color(color).shrink0());
    }
    let mut card = col()
        .key(("korat-plugins-line", name.clone()))
        .flex1()
        .min_w(0.)
        .h(height + CARD_BODY)
        .radius(9.)
        .clip()
        .border(if selected { p.eye } else { theme().divider })
        .bg(if selected { p.tile } else { p.card })
        .hover_bg(p.tile)
        .role(Role::Button)
        .aria_label(l.display_title().to_owned())
        .aria_pressed(selected)
        .child(art::cover(l, height).key(("store-preview", name.clone())))
        .child(
            col()
                .w_full()
                .px(11.)
                .pt(4.)
                .pb(10.)
                .gap(4.)
                .shrink0()
                .child(heading)
                .child(summary)
                .child(facts)
                .child(raw_text(l.plugin.author.clone()).ty(CAPTION).color(p.dim).h(16.).ellipsis()),
        )
        .child(footer);
    if let Some(t) = app
        .store
        .tasks
        .iter()
        .find(|t| t.name == name && t.what != "model" && !t.over() && t.bytes > 0)
    {
        card = card.child(bar_of(t.part()));
    }
    card.on_click(move |app: &mut App| {
        let source = app
            .plugin_choices
            .get(&name)
            .map(|choice| choice.source.clone())
            .unwrap_or_default();
        change(app, |s| {
            s.select(if selected { "" } else { &name });
            if !selected {
                s.choice.source = source;
            }
        })
    })
}

fn results(app: &App, shelf: &Shelf, filtered: &[&Line], width: f32) -> E {
    let p = palette();
    let mut content = col().w_full().px(14.).pb(14.).gap(CARD_GAP);
    if shelf.stale || shelf.unavailable {
        let error = if shelf.unavailable {
            "商店暂时不可用"
        } else {
            "离线目录，联网刷新后可安装"
        };
        content = content.child(text(error).ty(CAPTION).color(p.amber));
    }
    if filtered.is_empty() && !shelf.unavailable {
        let empty = match shelf.page {
            _ if !shelf.query.is_empty() => "没有匹配的插件",
            Page::Missing => "没有缺失的插件",
            Page::Updates => "没有可更新的插件",
            Page::Installed => "没有已安装的插件",
            Page::Workflow => "当前工作流未使用插件",
            _ => "没有匹配的插件",
        };
        content = content.child(row().w_full().py(40.).center().child(if shelf.loading {
            spinner(18.)
        } else {
            text(empty).ty(BODY_SMALL).color(p.sub)
        }));
    }
    let available = width - 28. + CARD_GAP;
    let cols = ((available / (192. + CARD_GAP)) as usize).clamp(1, 5);
    let height = (available / cols as f32 - CARD_GAP) * 0.35;
    for group in filtered.chunks(cols) {
        let mut cards = row().w_full().gap(CARD_GAP).shrink0().items_start();
        for l in group {
            cards = cards.child(card(app, shelf, l, height));
        }
        for _ in group.len()..cols {
            cards = cards.child(div().flex1().min_w(0.));
        }
        content = content.child(cards);
    }
    let key = ("korat-plugins", shelf.page, shelf.query.clone(), shelf.tag.clone(), shelf.sort);
    // Opening the inspector can move the selected card several rows down.
    let anchor = use_state("store-grid-selection", || (String::new(), 0usize));
    let current = (shelf.selected.clone(), cols);
    if anchor.get() != current {
        if let Some(at) = filtered.iter().position(|l| l.called() == shelf.selected) {
            let h = height + CARD_BODY;
            scroll_request(
                &key,
                ScrollRequest::Reveal {
                    y: (at / cols) as f32 * (h + CARD_GAP),
                    h: h + CARD_GAP,
                },
            );
        }
        anchor.set(current);
    }
    div().key(key).flex1().min_h(0.).w_full().scroll_y().child(content)
}

pub fn plugins(app: &App) -> E {
    let Some(s) = &app.store.shelf else { return div() };
    let (w, h) = window_size();
    let width = (w - 48.).clamp(280., 1550.);
    let height = (h - 64.).clamp(250., 930.);
    let mut body = row().w_full().h(height).bg(palette().ground);
    if s.page == Page::Mine {
        body = body.child(
            col()
                .w_full()
                .h_full()
                .child(toolbar(s, width, vec![], false))
                .child(sheet_line())
                .child(mine::render(s, width)),
        );
    } else {
        let all = s.catalog(Some(app));
        let scoped = s.scoped(&all);
        let filtered = s.results(&scoped, &s.query);
        let current = filtered.iter().copied().find(|l| l.called() == s.selected);
        let split = width >= 535.;
        let side = if current.is_some() && width < 750. {
            0.
        } else {
            (width * 0.179).clamp(178., 224.).min((width - 224.).max(110.))
        };
        let pane = if current.is_none() {
            0.
        } else if split {
            (width * 0.25).clamp(278., 338.)
        } else {
            width
        };
        let center = width - side - pane;
        if side > 0. {
            body = body.child(navigation(app, s, &all, &scoped, side, height));
        }
        if current.is_none() || split {
            let updates = filtered
                .iter()
                .filter(|l| s.page == Page::Updates && l.newer.is_some() && !s.busy.contains(&l.plugin.name))
                .map(|l| l.plugin.name.clone())
                .collect();
            body = body.child(
                col()
                    .flex1()
                    .min_w(0.)
                    .h_full()
                    .child(toolbar(s, center, updates, current.is_some()))
                    .child(results(app, s, &filtered, center)),
            );
        }
        if let Some(l) = current {
            body = body.child(inspector::render(app, s, l, pane));
        }
    }
    sheet(width, body, Some(Rc::new(store::close)))
}

// ---------------------------------------------------------------- what a workflow needs

/// What is done with a thing that is needed, at the end of its line.
fn end(key: (&'static str, String), how: How, go: impl Fn(&mut App) + 'static) -> Option<E> {
    let p = palette();
    Some(match how {
        How::Can(label) => button(label).key(key).h(28.0).px(12.0).shrink0().on_click(go),
        How::Comes(part, stop) => {
            let mut r = row().key(key.clone()).h(28.0).gap(4.0).items_center().shrink0();
            r = if part > 0.0 {
                r.child(raw_text(format!("{:.0}%", part * 100.0)).ty(CAPTION).color(p.sub).nowrap())
            } else {
                r.child(spinner(14.0))
            };
            r.child(
                stop.map(|id| svg_tool((key, "stop"), "Stop", "停止", 26.0, 12.0, false).on_click(move |app: &mut App| store::stop(app, id))),
            )
        }
        How::Here => row().size(28.0, 28.0).center().shrink0().child(icon("Check", 15.0).color(p.text)),
        How::Named => return None,
    })
}

fn needed(key: &str, words: E, how: &How, end: Option<E>) -> E {
    let r = row()
        .key(("korat-missing-line", key.to_owned()))
        .w_full()
        .min_h(46.0)
        .py(6.0)
        .gap(10.0)
        .items_center()
        .child(words.flex1().min_w(0.0))
        .child(end);
    match how {
        How::Comes(part, _) if *part > 0.0 => r.child(bar_of(*part)),
        _ => r,
    }
}

fn model_line(app: &App, m: &Model) -> E {
    let p = palette();
    let how = store::how_model(app, m);
    let name = title(m.leaf().to_owned(), false).tip(m.name.clone());
    let mut second = row().w_full().gap(6.0).items_center();
    // (what Korat does not hold is named, with its folder)
    let rest = match store::held(app, m) {
        None => vec![m.folder.clone()],
        Some(h) if h.noncommercial => {
            let licence = raw_text(crate::i18n::tr(&format!("{}（不可商用）", h.licence)).to_string());
            second = second.child(licence.ty(CAPTION).color(p.amber).nowrap().shrink0());
            vec![size(h.bytes)]
        }
        Some(h) => vec![size(h.bytes), h.licence.clone()],
    };
    second = second.child(facts(rest).flex1().min_w(0.0));
    let it = m.clone();
    let e = end(
        ("korat-missing-model", format!("{}/{}", m.folder, m.leaf())),
        how.clone(),
        move |app| store::fetch_model(app, &it),
    );
    needed(
        &format!("{}/{}", m.folder, m.leaf()),
        col().gap(1.0).child(name).child(second),
        &how,
        e,
    )
}

pub fn missing(app: &App) -> E {
    let Some(w) = &app.store.wanted else { return div() };
    let words = |s: &'static str| crate::i18n::tr(s).to_string();
    let mut list = col().w_full();
    for (i, m) in w.models.iter().enumerate() {
        if i > 0 {
            list = list.child(super::widgets::fade_line());
        }
        list = list.child(model_line(app, m));
    }
    let title = crate::library::meta(app).map(|t| t.title.clone()).unwrap_or_default();
    let sheet = Sheet::new("korat-missing", 640., words("缺少模型"), words("关闭"), store::close_wanted)
        .about(title)
        .child([list]);
    let mut foot = Vec::new();
    if w.missing_plugins
        && !cfg!(feature = "web")
        && let Some(id) = app.open
    {
        foot.push(subtle_button("缺失插件").key("missing-manager").on_click(move |app: &mut App| {
            store::close_wanted(app);
            store::open(app, id);
            change(app, |s| s.switch_page(Page::Missing));
        }));
    }
    if w.models.iter().any(|m| w.held.contains_key(&m.sha256)) {
        let any = w.models.iter().any(|m| matches!(store::how_model(app, m), How::Can(_)));
        foot.push(
            accent_button("全部下载")
                .key("korat-missing-all")
                .disabled(!any)
                .on_click(store::fetch_all),
        );
    }
    sheet.foot(foot).build()
}
