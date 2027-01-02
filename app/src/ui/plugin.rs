//! The question about a plugin that names addresses outside Korat's list: which they are, and whether its user wants it. What stands here is the app's
//! own: of the plugin's there are its name and the addresses, which its file has written out.

use super::el::*;
use super::*;
use crate::plugins;

pub fn dialog(app: &App) -> E {
    let Some((name, sites)) = plugins::asks(app) else { return div() };
    let always = use_state(("korat-plugin-always", name), || false);
    let p = palette();
    let words = |w: &'static str| crate::i18n::tr(w).to_string();
    let list = sites.iter().map(|s| {
        // (the host as it is read first, and what follows it)
        let host = korat_plugin_host::address(s).unwrap_or(s);
        let rest = s.strip_prefix("https://").and_then(|r| r.strip_prefix(host)).unwrap_or("");
        row().w_full().items_center().child(raw_text(host.to_owned()).ty(MONO_BODY).color(p.text).shrink0()).child(raw_text(rest.to_owned()).ty(MONO_BODY).color(p.sub).ellipsis().min_w(0.0)).tip(s.clone())
    });
    let (set, on) = (always.clone(), always.get());
    let tick = row().gap(8.0).items_center().child(checkbox(on, move |_: &mut App| set.set(!on)).key("korat-plugin-always")).child(text("总是启用").ty(BODY_SMALL).color(p.text));
    // (neither of the two stands out: it is a question, not a step to be got through)
    let foot = vec![
        button("不启用").key("korat-plugin-off").on_click(|app: &mut App| plugins::answer(app, false, false)),
        button("启用").key("korat-plugin-on").on_click(move |app: &mut App| plugins::answer(app, true, on)),
    ];
    Sheet::new("korat-plugin", 480.0, words("启用插件"), words("关闭"), |app: &mut App| plugins::answer(app, false, false))
        .about(name)
        .child([sheet_words(words("这些网址不在 Korat 的名单里，在它的节点上填的内容会发过去：")), col().w_full().gap(6.0).children(list.collect::<Vec<_>>())])
        .foot_start([tick])
        .foot(foot)
        .build()
}
