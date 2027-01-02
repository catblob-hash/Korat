//! Inline details for the selected plugin. The install controls stay below the scroll area.
use super::*;
use crate::ui::connect::version_select;

fn readme(app: &App, l: &Line) -> E {
    let p = palette();
    let mut view = col().w_full().gap(9.);
    let content = if l.media.document.is_empty() {
        std::sync::Arc::<str>::from(l.readme.as_str())
    } else if let Some(doc) = app.store.assets.text(app, &l.media.document) {
        doc
    } else {
        return view.child(row().w_full().py(24.).center().child(spinner(16.)));
    };
    if content.trim().is_empty() {
        return view;
    }
    let mut code = false;
    for line in content.lines().take(200) {
        let line = line.trim();
        if line.starts_with("```") || line.starts_with("~~~") {
            code = !code;
            continue;
        }
        if line.is_empty() || line.starts_with("![") || line.starts_with('<') {
            continue;
        }
        let heading = !code && line.starts_with('#');
        let mut words = line.chars().take(900).collect::<String>();
        if !code {
            words = words.trim_start_matches('#').trim().replace("**", "").replace('`', "");
            while let Some(at) = words.find("](") {
                let Some(end) = words[at + 2..].find(')') else {
                    break;
                };
                words.replace_range(at..at + 3 + end, "");
                if let Some(start) = words[..at].rfind('[') {
                    words.remove(start);
                }
            }
        }
        if let Some(bullet) = words.strip_prefix("- ") {
            words = format!("• {bullet}");
        }
        view = view.child(
            raw_text(words)
                .ty(if code {
                    MONO_SMALL
                } else if heading {
                    BODY_STRONG
                } else {
                    BODY_SMALL
                })
                .color(if heading { p.text } else { p.sub })
                .selectable(),
        );
    }
    view
}

fn nodes(app: &App, s: &Shelf, l: &Line, nodes: &[store::NodeInfo]) -> E {
    let p = palette();
    let mut list = col().w_full().gap(5.);
    let mut entries = nodes
        .iter()
        .map(|n| (n, !s.query.trim().is_empty() && n.matches(&s.query)))
        .collect::<Vec<_>>();
    entries.sort_by_key(|(_, hit)| !*hit);
    for (n, hit) in entries {
        let key = n.key.clone();
        let lib = crate::graph::library::active();
        let add = lib.op_of(&key).filter(|_| {
            l.here
                && l.plugin.enabled
                && l.plugin.wrong.is_none()
                && app.open == Some(s.of)
                && !app.home
                && app.graph.instance == s.of
                && lib.plugin_of(&key) == Some(l.called())
        });
        let mut item = row()
            .w_full()
            .px(8.)
            .py(7.)
            .radius(6.)
            .when(hit, |e| e.bg(p.eye.with_alpha(0.10)))
            .gap(4.)
            .items_center()
            .child(
                col()
                    .flex1()
                    .min_w(0.)
                    .gap(3.)
                    .child(
                        raw_text(node_name(n))
                            .ty(BODY_SMALL_STRONG)
                            .color(if hit { p.eye } else { p.text })
                            .ellipsis()
                            .tip(node_name(n)),
                    )
                    .child(raw_text(key.clone()).ty(MONO_SMALL).color(p.dim).ellipsis().tip(key.clone())),
            )
            .child(
                tool(("plugin-node-copy", key.clone()), "Copy", "复制节点 ID", 25., 13.).on_click(move |app: &mut App| {
                    crate::graph::copy_text(app, key.clone());
                    toast_note("已复制节点 ID");
                }),
            );
        if let Some(op) = add {
            item = item.child(
                tool(("plugin-node-add", n.key.clone()), "Plus", "添加到工作流", 25., 15.).on_click(move |app: &mut App| {
                    store::close(app);
                    crate::graph::add_node(app, op, None);
                }),
            );
        }
        list = list.child(item);
    }
    list
}

fn picker(label: &'static str, control: E) -> E {
    row()
        .w_full()
        .items_center()
        .gap(8.)
        .child(text(label).ty(BODY_SMALL).color(palette().sub).w(69.).shrink0())
        .child(control.flex1().min_w(0.).aria_label(crate::i18n::tr(label)))
}

fn install(app: &App, s: &Shelf, l: &Line, edition: Option<&store::Edition>) -> E {
    let name = l.called().to_owned();
    let mut foot = col().w_full().shrink0().p(15.).gap(9.);
    if s.busy.contains(&name) {
        let mut status = row().w_full().h(34.).center().gap(9.).child(spinner(15.));
        if let Some(task) = app.store.tasks.iter().find(|t| t.name == name && t.what != "model" && !t.over()) {
            if task.bytes > 0 {
                status = status.child(raw_text(format!("{:.0}%", task.part() * 100.)).ty(CAPTION));
            }
            let id = task.id;
            status = status.child(
                subtle_button("停止")
                    .key(("store-stop", id))
                    .on_click(move |app| store::stop(app, id)),
            );
        }
        return foot.child(status);
    }
    if s.removing.as_ref() == Some(&name) {
        let prompt = if l.plugin.wrong.is_some() {
            "删除这个文件？"
        } else {
            "删除这个插件和它的文件夹？"
        };
        return foot.child(text(prompt).ty(BODY_SMALL).color(palette().red)).child(
            row()
                .w_full()
                .gap(8.)
                .child(
                    subtle_button("取消")
                        .key("korat-plugins-ask-no")
                        .flex1()
                        .h(35.)
                        .on_click(|app| change(app, |_| {})),
                )
                .child(
                    danger_button("删除")
                        .key("korat-plugins-ask-yes")
                        .flex1()
                        .h(35.)
                        .on_click(move |app| store::act(app, "remove", &name)),
                ),
        );
    }
    if !l.here && l.does() != Some("install") {
        return div();
    }
    if let Some(v) = edition {
        foot = foot.child(pickers(app, s, l, v));
    }
    let mut actions = row().w_full().gap(8.);
    let primary = accent_button(if l.here { "更新" } else { "安装" })
        .flex1()
        .h(35.)
        .key(("store-install", name.clone()));
    let id = name.clone();
    let primary = if l.here && !l.can_update(edition) {
        primary.disabled(true)
    } else if let Some(v) = edition {
        let source = s.choice.host(v).to_owned();
        let version = v.version.clone();
        primary.on_click(move |app| store::install_version(app, &id, &version, &source))
    } else {
        let action = if l.here { "update" } else { "install" };
        primary.on_click(move |app| store::act(app, action, &id))
    };
    actions = actions.child(primary);
    if l.here {
        actions = actions.child(
            danger_button("删除")
                .flex1()
                .h(35.)
                .key(("korat-plugins-remove", name.clone()))
                .on_click(move |app: &mut App| {
                    if let Some(s) = app.store.shelf.as_mut() {
                        s.removing = Some(name.clone());
                    }
                    repaint();
                }),
        );
    }
    foot.child(actions)
}

fn pickers(app: &App, s: &Shelf, l: &Line, v: &store::Edition) -> E {
    let mut foot = col().w_full().gap(9.);
    let previous = app.plugin_choices.get(l.called());
    let source = s.choice.host(v).to_owned();
    let sources: Vec<_> = v
        .sources
        .iter()
        .map(|host| {
            let label = match host.as_str() {
                "github" => "GitHub",
                "gitlab" => "GitLab",
                "codeberg" => "Codeberg",
                _ => "Korat CDN",
            };
            (host.clone(), label.to_owned())
        })
        .collect();
    if !sources.is_empty() {
        foot = foot.child(picker(
            "仓库源",
            version_select("store-source", &sources, &source, |app, value| {
                if let Some(s) = &app.store.shelf {
                    app.plugin_choices.entry(s.selected.clone()).or_default().source = value.clone();
                }
                change(app, |s| s.choice.source = value)
            }),
        ));
    }
    let version = v.version.clone();
    let versions: Vec<_> = l
        .versions
        .iter()
        .map(|v| {
            let mut label = if v.channel == "beta" {
                format!("{} β", v.version)
            } else {
                v.version.clone()
            };
            if v.version != version && previous.is_some_and(|c| c.version == v.version) {
                label.push_str(&format!(" · {}", crate::i18n::tr("上次选择")));
            }
            (v.version.clone(), label)
        })
        .collect();
    foot = foot.child(picker(
        "版本",
        version_select("store-version", &versions, &version, |app, value| {
            if let Some(s) = &app.store.shelf {
                app.plugin_choices.entry(s.selected.clone()).or_default().version = value.clone();
            }
            change(app, |s| s.choice.version = value)
        }),
    ));
    foot
}

fn property(label: &'static str, value: E) -> E {
    row()
        .w_full()
        .min_h(21.)
        .items_center()
        .gap(9.)
        .child(text(label).ty(CAPTION).color(palette().dim).w(94.).shrink0())
        .child(value)
}

fn value(words: &str) -> E {
    raw_text(words.to_owned())
        .ty(CAPTION)
        .color(palette().text)
        .min_w(0.)
        .ellipsis()
        .tip(words.to_owned())
}

fn metadata(l: &Line) -> E {
    let mut info = col().w_full().gap(4.).shrink0();
    if !l.plugin.author.is_empty() {
        info = info.child(property("作者", value(&l.plugin.author)));
    }
    if !l.repositories.is_empty() || l.downloads.is_some() {
        info = info.child(property("下载量", downloads(l)));
    }
    if !l.date.is_empty() {
        info = info.child(property("发布日期", value(&l.date)));
    }
    if l.here && !l.plugin.version.is_empty() {
        info = info.child(property("当前版本", value(&l.plugin.version)));
    }
    info
}

fn description(app: &App, s: &Shelf, l: &Line, width: f32) -> E {
    let p = palette();
    let mut body = col().w_full().gap(11.);
    if !l.about.is_empty() {
        body = body.child(raw_text(l.about.clone()).ty(BODY_SMALL).color(p.sub).selectable());
    }
    if !l.tags.is_empty() {
        body = body.child(
            row()
                .w_full()
                .gap(5.)
                .wrap()
                .children(l.tags.iter().map(|t| chip(t, s.tag == *t, None, width - 30.))),
        );
    }
    if !l.home.is_empty() {
        let url = l.home.clone();
        body = body.child(
            col().w_full().gap(4.).child(text("仓库").ty(CAPTION_STRONG).color(p.text)).child(
                row()
                    .key("store-repository")
                    .w_full()
                    .gap(6.)
                    .items_center()
                    .role(Role::Button)
                    .child(icon("ExternalLink", 13.).color(p.sub).shrink0())
                    .child(
                        raw_text(url.trim_start_matches("https://").to_owned())
                            .ty(CAPTION)
                            .color(p.sub)
                            .min_w(0.)
                            .flex1()
                            .ellipsis(),
                    )
                    .tip(url.clone())
                    .on_click(move |_| crate::jobs::open_url(&url)),
            ),
        );
    }
    let licence = l.licence_for(s.choice.edition(&l.versions));
    if !licence.is_empty() {
        body = body.child(property("许可证", value(licence)));
    }
    if !l.readme.is_empty() || !l.media.document.is_empty() {
        let document = use_state(("store-readme", l.called().to_owned()), || false);
        let on = document.get();
        body = body
            .child(
                subtle_button("README")
                    .self_start()
                    .key("store-readme")
                    .h(26.)
                    .px(6.)
                    .aria_pressed(on)
                    .child(icon(if on { "ChevronDown" } else { "ChevronRight" }, 13.).color(p.dim))
                    .on_click(move |_: &mut App| {
                        document.set(!on);
                        repaint();
                    }),
            )
            .child(on.then(|| readme(app, l)));
    }
    body
}

pub(super) fn render(app: &App, s: &Shelf, l: &Line, width: f32) -> E {
    let p = palette();
    let name = l.called().to_owned();
    let edition = s.choice.edition(&l.versions);
    let head = row()
        .w_full()
        .h(48.)
        .shrink0()
        .px(10.)
        .gap(5.)
        .items_center()
        .child(tool("plugin-back", "ArrowLeft", "返回列表", 28., 15.).on_click(|app| change(app, |s| s.select(""))))
        .child(headline(l, true).flex1())
        .child(close_button());
    let mut body = col()
        .w_full()
        .px(15.)
        .pb(15.)
        .gap(11.)
        .child(art::cover(l, (width - 30.) * 0.35).key("store-detail-preview"));
    if let Some(t) = app
        .store
        .tasks
        .iter()
        .rev()
        .find(|t| app.open == Some(s.of) && t.name == name && t.what != "model")
        .filter(|t| t.state == "failed" && !s.busy.contains(&name))
    {
        body = body.child(
            raw_text(crate::i18n::from_backend(&t.error))
                .ty(BODY_SMALL)
                .color(p.red)
                .selectable(),
        );
    }
    if let Some(error) = &l.plugin.wrong {
        body = body.child(raw_text(error.clone()).ty(BODY_SMALL).color(p.red).selectable());
    }
    body = body.child(metadata(l));
    let sites = edition.map_or(l.plugin.sites.as_slice(), |v| &v.sites);
    body = body.child(addresses(sites));
    let list = edition.filter(|v| !v.nodes.is_empty()).map_or(l.nodes.as_slice(), |v| &v.nodes);
    let tab = use_state(("store-tab", name.clone(), s.query.clone()), || {
        list.iter().any(|n| n.matches(&s.query))
    });
    let show_nodes = tab.get() && !list.is_empty();
    if !list.is_empty() {
        let mut tabs = row().w_full().gap(15.).border_bottom(theme().divider).shrink0();
        for (on, key, label) in [
            (false, "store-overview", crate::i18n::tr("描述").to_string()),
            (true, "store-nodes", format!("{}  {}", crate::i18n::tr("节点"), list.len())),
        ] {
            let selected = show_nodes == on;
            let tab = tab.clone();
            tabs = tabs.child(
                row()
                    .key(key)
                    .h(31.)
                    .px(3.)
                    .items_center()
                    .role(Role::Button)
                    .aria_pressed(selected)
                    .when(selected, |e| e.border_bottom(p.eye))
                    .child(raw_text(label).ty(BODY_SMALL_STRONG).color(if selected { p.eye } else { p.sub }))
                    .on_click(move |_: &mut App| {
                        tab.set(on);
                        repaint();
                    }),
            );
        }
        body = body.child(tabs);
    }
    body = body.child(if show_nodes {
        nodes(app, s, l, list)
    } else {
        description(app, s, l, width)
    });
    col()
        .key("store-detail")
        .w(width)
        .h_full()
        .shrink0()
        .border_left(theme().divider)
        .child(head)
        .child(
            div()
                .key(("store-description", name))
                .w_full()
                .flex1()
                .min_h(0.)
                .scroll_y()
                .child(body),
        )
        .child(install(app, s, l, edition))
}
