//! Account management is kept in the local desktop dialog.
use super::*;
use store::accounts::Listing;
use store::author::{self, Session};

const HOSTS: &[(&str, &str)] = &[
    ("github", "GitHub"),
    ("gitlab", "GitLab"),
    ("codeberg", "Codeberg"),
];

fn host(key: &str) -> &'static str {
    HOSTS
        .iter()
        .find(|(id, _)| key == *id)
        .map_or("—", |(_, name)| *name)
}

fn section() -> E {
    col().w_full().shrink0().gap(10.)
}

fn note(words: &'static str) -> E {
    text(words).ty(BODY_SMALL).color(palette().sub)
}

fn connect(s: &Shelf, small: bool) -> E {
    let p = palette();
    let a = &s.author;
    let mut block = section();
    for user in &a.accounts {
        let (platform, id) = (user.platform.clone(), user.id);
        block = block.child(
            row()
                .w_full()
                .items_center()
                .gap(8.)
                .child(icon("Check", 15.).color(p.eye))
                .child(
                    raw_text(format!("{}  @{}", host(&platform), user.login))
                        .ty(BODY_SMALL_STRONG)
                        .color(p.text)
                        .ellipsis()
                        .flex1()
                        .min_w(0.),
                )
                .child(
                    subtle_button("退出登录")
                        .key(("author-out", platform.clone(), id))
                        .h(28.)
                        .px(9.)
                        .disabled(a.busy())
                        .on_click(move |app: &mut App| {
                            change(app, |s| s.author.sign_out(&platform, id))
                        }),
                ),
        );
    }
    let picker = selector("author-provider", HOSTS, a.provider(), |s, v| {
        s.author.cancel();
        s.author.platform = v;
        s.author.error = None;
    });
    let link = match a.provider() {
        "gitlab" => "https://gitlab.com/-/user_settings/personal_access_tokens",
        "codeberg" => "https://codeberg.org/user/settings/applications",
        _ => "https://github.com/settings/tokens",
    };
    let get = subtle_button("获取令牌")
        .key("author-token-help")
        .h(30.)
        .px(10.)
        .on_click(move |_: &mut App| crate::jobs::open_url(link));
    let input = field::<App>(("author-token", a.provider()), a.token.clone())
        .ty(BODY_SMALL)
        .ph("个人访问令牌")
        .obscure(true)
        .on_change(|app, v| change(app, |s| s.author.token = v))
        .on_submit(|app, _| author::login(app))
        .build();
    let action = button("登录")
        .key("author-login")
        .h(30.)
        .px(14.)
        .disabled(a.busy() || a.token.trim().is_empty())
        .on_click(author::login);
    let edit = row()
        .items_center()
        .gap(8.)
        .child(div().flex1().min_w(0.).child(input))
        .child(action);
    if small {
        block
            .child(row().items_center().gap(8.).child(picker).child(get))
            .child(edit.w_full())
    } else {
        block.child(
            row()
                .w_full()
                .gap(8.)
                .items_center()
                .child(picker)
                .child(edit.flex1().min_w(0.))
                .child(get),
        )
    }
}

fn registration(a: &Session, small: bool) -> E {
    let input = field::<App>("author-address", a.repo.clone())
        .ty(BODY_SMALL)
        .ph("https://github.com/owner/project")
        .on_change(|app, v| {
            change(app, |s| {
                s.author.repo = v;
                s.author.pending = None;
            })
        })
        .build();
    let next = accent_button("登记仓库")
        .key("author-register")
        .h(30.)
        .px(14.)
        .disabled(!a.github() || a.busy() || a.repo.trim().is_empty())
        .on_click(|app: &mut App| {
            change(app, |s| {
                s.author.pending = Some(("register", s.author.repo.trim().to_string()))
            })
        });
    if small {
        section().child(input).child(row().child(next))
    } else {
        row().w_full().items_center().gap(8.).child(div().flex1().min_w(0.).child(input)).child(next)
    }
}

fn item(a: &Session, l: &Listing) -> E {
    let p = palette();
    let mut accounts = row().w_full().wrap().gap(10.);
    for (platform, id, login) in &l.owners {
        let ok = a.has(platform, *id);
        let color = if ok { p.eye } else { p.dim };
        accounts = accounts.child(
            row()
                .items_center()
                .gap(4.)
                .child(icon(if ok { "Check" } else { "KeyRound" }, 13.).color(color))
                .child(
                    raw_text(format!("{} @{}", host(platform), login))
                        .ty(CAPTION)
                        .color(color),
                ),
        );
    }
    let (action, target, caption) = if l.unlisted {
        ("register", l.home.clone(), "重新上架")
    } else {
        ("unlist", l.name.clone(), "下架")
    };
    let key = target.clone();
    let button = button(caption)
        .key(("author-action", key))
        .px(10.)
        .h(28.)
        .disabled(a.busy() || !a.covers(l))
        .on_click(move |app: &mut App| {
            change(app, |s| s.author.pending = Some((action, target.clone())))
        });
    let heading = row()
        .w_full()
        .items_center()
        .gap(8.)
        .child(
            raw_text(l.title.clone())
                .ty(BODY_STRONG)
                .color(p.text)
                .ellipsis()
                .min_w(0.)
                .flex1(),
        )
        .child(
            text(if l.unlisted { "已下架" } else { "已上架" })
                .ty(CAPTION)
                .color(p.dim),
        )
        .child(button);
    section()
        .child(heading)
        .child(
            raw_text(l.home.clone())
                .ty(CAPTION)
                .color(p.sub)
                .ellipsis()
                .selectable(),
        )
        .child(accounts)
}

fn confirmation(action: &str, target: &str) -> E {
    let p = palette();
    let unlist = action == "unlist";
    let yes = if unlist {
        danger_button("确认下架")
    } else {
        accent_button("确认提交")
    };
    section()
        .child(text(if unlist { "从商店下架这个插件？" } else { "提交仓库登记？" }).ty(BODY_STRONG).color(p.text))
        .child(
            raw_text(target.to_string())
                .ty(BODY_SMALL_STRONG)
                .color(p.text)
                .selectable(),
        )
        .child(note(
            "会在 Korat 创建公开 Issue，必要时也会在相关仓库创建公开授权 Issue。",
        ))
        .child(unlist.then(|| note("下架后不再提供安装和更新，已安装的副本会保留。")))
        .child(
            row()
                .gap(8.)
                .wrap()
                .child(
                    subtle_button("取消")
                        .key("author-cancel")
                        .px(12.)
                        .h(30.)
                        .on_click(|app: &mut App| change(app, |s| s.author.cancel())),
                )
                .child(
                    yes.key("author-confirm")
                        .h(30.)
                        .px(14.)
                        .on_click(author::confirm),
                ),
        )
}

pub(super) fn render(s: &Shelf, width: f32) -> E {
    let a = &s.author;
    let p = palette();
    let small = width < 640.;
    let mut body = col().w_full().gap(14.).p(if small { 12. } else { 22. });
    if let Some((action, target)) = &a.pending {
        return div()
            .key("author-check")
            .flex1()
            .min_w(0.)
            .scroll_y()
            .child(body.child(confirmation(action, target)));
    } else {
        body = body.child(connect(s, small)).child(registration(a, small));
        if let Some(error) = &a.error {
            body = body.child(
                raw_text(error.clone())
                    .ty(BODY_SMALL)
                    .color(p.red)
                    .selectable(),
            );
        }
        if let Some(receipt) = a.receipt.clone() {
            body = body.child(
                row()
                    .w_full()
                    .items_center()
                    .gap(8.)
                    .wrap()
                    .child(
                        button("查看请求")
                            .key("author-result")
                            .px(12.)
                            .h(28.)
                            .on_click(move |_: &mut App| crate::jobs::open_url(&receipt)),
                    ),
            );
        }
        for l in a.mine() {
            body = body.child(sheet_line()).child(item(a, l));
        }
    }
    div()
        .key("author-shelf")
        .flex1()
        .min_w(0.)
        .scroll_y()
        .child(body)
}
