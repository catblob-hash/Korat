//! `AdvancedToolsPage.tsx`, `WebSearchBehaviorSettings.tsx`, `SearchProviderField.tsx`, `FetchProviderField.tsx`, `SearchResultShapingFields.tsx`,
//! `SearchDomainFilterRow.tsx` and `SearchDomainRulesWindow.tsx`.
//!
//! One page for every surface that asks these questions, a conversation, a preset in its window and a role, so a row added here lands on all of
//! them. A surface that cannot answer a section leaves it out, and the section is not drawn: that is the only way the three differ.

use std::collections::HashMap;

use agent_client::model::{ConversationWebSearchSettings, FetchProviderSelection, HostMessageContainer, NativeFetchTool, NativeSearchTool, NativeWeb, SearchDomainFilterMode, SearchProviderKind, SearchProviderSelection, WebSearchAssets};
use agent_client::prelude::*;
use agent_ui_common::popover_menu::{option_box, option_label, PopoverMenu, PopoverMenuItem, PopoverMenuSection};

use crate::lock::LockTone;
use crate::web::*;
use crate::widgets::*;

/// A change to the web settings, as a function so it lands on the settings as they are when it is applied.
pub type WebPatch = Rc<dyn Fn(&mut ConversationWebSearchSettings)>;

/// What the conversation says about a web backend selector.
#[derive(Clone, Debug, PartialEq)]
pub enum BackendLock {
    /// Orange. The selector moves through the caller's cache-break warning.
    Cache { note: String },
    /// A native backend a run has already used. A fact about the transcript, so the selector is held and says why.
    Settled { note: String },
}

impl BackendLock {
    fn tone(lock: Option<&Self>) -> Option<LockTone> {
        matches!(lock, Some(Self::Cache { .. })).then_some(LockTone::Cache)
    }

    fn settled_note(lock: Option<&Self>) -> Option<String> {
        match lock {
            Some(Self::Settled { note }) => Some(note.clone()),
            _ => None,
        }
    }
}

/// Said of a native backend a run has already used. Nothing is being withheld: the choice is settled.
pub fn settled_backend_hint() -> &'static str {
    t(
        "本对话已经用原生后端跑过了；它的结果封在只有该提供商的模型才读得回的块里，所以不能中途换人。开一段新对话可以重选。",
        "This conversation has already run on the native backend. Its results are sealed in blocks only that provider's models can read back, so it cannot be swapped part-way through — start a new conversation to choose again.",
    )
}

/// Whose web settings a picker is drawn for, so its standing advice names the right model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WebSubject {
    Conversation,
    Role,
}

pub struct WebSection {
    pub scope: String,
    pub value: ConversationWebSearchSettings,
    pub on_change: Rc<dyn Fn(&mut App, WebPatch)>,
    /// The surface's web access switch and how a flip writes it with the backends in one change. A role's caller decides this, so it has none.
    pub web_access: Option<(bool, Rc<dyn Fn(&mut App, bool, WebLegPatch)>)>,
    pub web_search_assets: WebSearchAssets,
    pub subject: WebSubject,
    /// What the model at hand does of the web by itself. `None` where there is none at hand: a preset, or a role that runs on whichever model calls it.
    pub native: Option<NativeWeb>,
    pub search_lock: Option<BackendLock>,
    pub fetch_lock: Option<BackendLock>,
    pub search_tone: Option<LockTone>,
    pub fetch_tone: Option<LockTone>,
    /// Whose switches these are, so a leg turned off keeps the backend it had across leaving the page.
    pub remember_key: Option<String>,
    /// What `remembered_legs` has for that key: a leg that is off still names the backend it would come back on.
    pub remembered: RememberedWebLegs,
}

#[derive(Default)]
struct RememberedLegs(HashMap<String, RememberedWebLegs>);

/// The backends the legs under `key` were switched off from.
pub fn remembered_legs(app: &mut App, key: &str) -> RememberedWebLegs {
    app.local::<RememberedLegs>().0.get(key).cloned().unwrap_or_default()
}

impl WebSection {
    fn write_remembered(app: &mut App, key: String, next: RememberedWebLegs) {
        app.local::<RememberedLegs>().0.insert(key, next);
    }

    pub fn view(self) -> E {
        let access = self.web_access.as_ref().map(|(on, _)| *on);
        let search_on = web_leg_on(WebLeg::Search, access, &self.value);
        let fetch_on = web_leg_on(WebLeg::Fetch, access, &self.value);
        let role = self.subject == WebSubject::Role;
        // A surface with no key of its own keeps set-aside backends only while the page is open.
        let remember_key = self.remember_key.clone().unwrap_or_else(|| format!("page:{}", self.scope));

        let flip: Rc<dyn Fn(&mut App, WebLeg, bool)> = {
            let (value, web_access, on_change, key) = (self.value.clone(), self.web_access.clone(), self.on_change.clone(), remember_key);
            Rc::new(move |app, leg, on| {
                let remembered = remembered_legs(app, &key);
                let access = web_access.as_ref().map(|(enabled, _)| *enabled);
                let next = switch_web_leg(leg, on, access, &value, &remembered);
                Self::write_remembered(app, key.clone(), next.remembered);
                match (&web_access, next.web_access) {
                    (Some((_, write)), Some(enabled)) => write(app, enabled, next.patch),
                    _ => {
                        let patch = next.patch;
                        on_change(app, Rc::new(move |w| patch.apply(w)));
                    }
                }
            })
        };

        let mut out = Vec::new();
        // A native backend a run has used is settled: its switch is held with the selector beside it, since turning the leg off would move the backend too.
        let search_settled = BackendLock::settled_note(self.search_lock.as_ref());
        let flip_search = flip.clone();
        out.push(
            SwitchRow {
                key: format!("{}:web-search", self.scope),
                title: t("网页搜索", "Web search").to_owned(),
                description: if role { t("让这个角色搜索网页。", "Lets this role search the web.") } else { t("让模型用关键词搜索网页。", "Lets the model search the web by keyword.") }.to_owned(),
                checked: search_on,
                label: if search_on { t("网页搜索已开启", "Web search enabled") } else { t("网页搜索已关闭", "Web search disabled") }.to_owned(),
                tone: self.search_tone.or(BackendLock::tone(self.search_lock.as_ref())),
                disabled: search_settled.is_some(),
                disabled_note: search_settled,
                control: Some(search_backend_menu(&self, search_on)),
                on_change: Rc::new(move |app, on| flip_search(app, WebLeg::Search, on)),
            }
            .view(),
        );
        if search_on {
            out.extend(search_leg_params(&self));
        }
        let fetch_settled = BackendLock::settled_note(self.fetch_lock.as_ref());
        let flip_fetch = flip;
        out.push(
            SwitchRow {
                key: format!("{}:web-fetch", self.scope),
                title: t("网页抓取", "Web fetch").to_owned(),
                description: if role { t("让这个角色读取指定网址的页面。", "Lets this role read pages at given addresses.") } else { t("让模型读取指定网址的页面。", "Lets the model read pages at given addresses.") }.to_owned(),
                checked: fetch_on,
                label: if fetch_on { t("网页抓取已开启", "Web fetch enabled") } else { t("网页抓取已关闭", "Web fetch disabled") }.to_owned(),
                tone: self.fetch_tone.or(BackendLock::tone(self.fetch_lock.as_ref())),
                disabled: fetch_settled.is_some(),
                disabled_note: fetch_settled,
                control: Some(fetch_backend_menu(&self, fetch_on)),
                on_change: Rc::new(move |app, on| flip_fetch(app, WebLeg::Fetch, on)),
            }
            .view(),
        );
        if fetch_on {
            out.extend(fetch_leg_params(&self));
        }
        if search_on || fetch_on {
            out.push(domain_filter_row(&self.scope, &self.value, self.on_change.clone()));
        }
        lined(out)
    }
}

/// The word beside a web leg's switch that names its backend, and the menu that picks another: the reasoning effort's, under the composer.
struct BackendMenu {
    key: String,
    /// What the word is the value of.
    name: &'static str,
    value: String,
    /// The version of the native tool that is sent.
    version: Option<String>,
    /// What the native choice means: said on its row.
    standing: String,
    error: bool,
    /// Dark and inert: the leg is off, or its backend is settled.
    disabled: bool,
    items: Vec<PopoverMenuItem>,
}

impl BackendMenu {
    fn view(self) -> E {
        let t_ = theme();
        let Self { key, name, value, version, standing, error, disabled, mut items } = self;
        say(&value);
        say(&standing);
        if let Some(version) = &version {
            say(version);
        }
        // A closed menu still says its rows to the tests' reader, as an option list in the DOM would.
        for item in &items {
            say(&format!("option:{}", item.label));
            for child in &item.children {
                say(&format!("option:{}", child.label));
            }
        }
        let shown = version.as_ref().map_or_else(|| value.clone(), |version| format!("{value} · {version}"));
        let native = items.iter_mut().find(|item| item.id == "native");
        let named = tf("{name}：{value}", "{name}: {value}", &[("name", &name), ("value", &shown)]);
        let tip = if native.is_some() { named.clone() } else { standing.clone() };
        if let Some(native) = native {
            native.title = Some(standing);
        }
        PopoverMenu::new(("web-backend-menu", key.as_str()), named, move |open| option_box(open, disabled).child(option_label(value, disabled).when(error && !disabled, |e| e.color(t_.critical))))
            .title(tip)
            .disabled(disabled)
            .menu_label(name)
            .width(232.0)
            .align_end()
            .sections(move || vec![PopoverMenuSection::new("backends").items(items)])
            .build()
    }
}

/// What native comes to here, for the word beside a leg's switch and its row in the menu.
#[derive(Default)]
struct NativeWords {
    /// The version of the tool that is sent. It is a Messages model's to read, and is chosen all the same: the settings are for any model.
    version: Option<String>,
    /// The provider that does it instead.
    by: Option<&'static str>,
    standing: String,
    /// Nobody can.
    nobody: bool,
}

fn native_words(s: &WebSection, leg: WebLeg, version: &str) -> NativeWords {
    let role = s.subject == WebSubject::Role;
    let own = match leg {
        WebLeg::Search if role => t("原生用这个角色所跑模型自带的搜索；模型没有的，由已启用的提供商代替。", "Native uses the built-in search of the model this role runs on; for a model without one, a provider that is switched on does it."),
        WebLeg::Search => t("原生用模型自带的搜索；模型没有的，由已启用的提供商代替。", "Native uses the model's own search; for a model without one, a provider that is switched on does it."),
        WebLeg::Fetch if role => t("原生用这个角色所跑模型自带的抓取；模型没有的，由已启用的提供商代替。", "Native uses the built-in fetch of the model this role runs on; for a model without one, a provider that is switched on does it."),
        WebLeg::Fetch => t("原生用模型自带的抓取；模型没有的，由已启用的提供商代替。", "Native uses the model's own fetch; for a model without one, a provider that is switched on does it."),
    };
    let versioned = |words: &str| NativeWords { version: Some(version.to_owned()), standing: words.to_owned(), ..NativeWords::default() };
    let Some(native) = s.native else { return versioned(own) };
    match native_run(leg, native, &s.value, &s.web_search_assets) {
        NativeRun::Own => versioned(own),
        NativeRun::InSearch => NativeWords { standing: t("这个模型在搜索时自己读网页。", "This model reads pages inside its own search.").to_owned(), ..NativeWords::default() },
        NativeRun::StandIn(name) => NativeWords { by: Some(name), standing: tf("这个模型没有自带的，由 {name} 代替。", "This model has none of its own; {name} does it.", &[("name", &name)]), ..NativeWords::default() },
        NativeRun::Nobody => NativeWords { nobody: true, standing: t("这个模型没有自带的，也没有启用能代替的提供商，调用会失败。", "This model has none of its own and no provider that could do it is switched on, so calls fail.").to_owned(), ..NativeWords::default() },
    }
}

/// Search-backend picker. It is a menu because the native choice has a second step: which version of the server tool a Messages model is sent.
fn search_backend_menu(s: &WebSection, on: bool) -> E {
    let value = resumed_search_backend(&s.value, &s.remembered);
    let enabled_providers: Vec<_> = search_providers().iter().filter(|p| p.search.is_some() && s.web_search_assets.providers.iter().any(|a| a.kind == p.kind && a.enabled)).collect();
    let unavailable = selected_provider_problem(WebBackendChoice::from(&value), &s.web_search_assets, SearchCapability::SearchKeywords).is_some();
    let native_label = t("原生", "Native");
    let is_native = matches!(value, SearchProviderSelection::Native);
    let selected_version = s.value.native_search_tool;
    let words = native_words(s, WebLeg::Search, selected_version.wire_type());
    let name = match &value {
        _ if unavailable && !on => t("不启用", "Off").to_owned(),
        _ if unavailable => t("请修复搜索提供商", "Repair search provider").to_owned(),
        SearchProviderSelection::Explicit { provider_kind } => enabled_providers.iter().find(|p| p.kind == *provider_kind).map_or(String::new(), |p| p.label.to_owned()),
        _ => words.by.map_or_else(|| native_label.to_owned(), |by| format!("{native_label} · {by}")),
    };
    let version_shown = words.version.filter(|_| is_native);
    let on_change = s.on_change.clone();
    let native = PopoverMenuItem::new("native", native_label)
        .checked(is_native)
        .maybe_hint(version_shown.clone().or(words.by.map(str::to_owned)))
        .on({
            let on_change = on_change.clone();
            move |app: &mut App| on_change(app, Rc::new(|w| w.provider = SearchProviderSelection::Native))
        })
        .children(
            NativeSearchTool::ALL
                .iter()
                .map(|version| {
                    let version = *version;
                    let on_change = on_change.clone();
                    // Checked by the version this conversation carries, not by whether native is the backend right now: it keeps its answer while another backend searches.
                    PopoverMenuItem::new(version.wire_type(), version.wire_type()).checked(selected_version == version).on(move |app: &mut App| {
                        on_change(
                            app,
                            Rc::new(move |w| {
                                w.provider = SearchProviderSelection::Native;
                                w.native_search_tool = version;
                            }),
                        );
                    })
                })
                .collect(),
        );
    let mut items = vec![native];
    for p in enabled_providers {
        let (kind, on_change) = (p.kind, on_change.clone());
        items.push(PopoverMenuItem::new(p.slug, p.label).checked(matches!(value, SearchProviderSelection::Explicit { provider_kind } if provider_kind == p.kind)).on(move |app: &mut App| on_change(app, Rc::new(move |w| w.provider = SearchProviderSelection::Explicit { provider_kind: kind }))));
    }
    BackendMenu { key: format!("{}:search-provider", s.scope), name: t("搜索提供商", "Search provider"), value: name, version: version_shown, standing: words.standing, error: unavailable || (is_native && words.nobody), disabled: !on || matches!(s.search_lock, Some(BackendLock::Settled { .. })), items }.view()
}

/// Fetch-backend picker: the twin of the search one, and its own function because a role picks its fetch backend on the same terms.
fn fetch_backend_menu(s: &WebSection, on: bool) -> E {
    let enabled_providers: Vec<_> = search_providers().iter().filter(|p| p.fetch.is_some() && s.web_search_assets.providers.iter().any(|a| a.kind == p.kind && a.enabled)).collect();
    let value = resumed_fetch_backend(&s.value, &s.remembered);
    let native_label = t("原生", "Native");
    let is_native = matches!(value, FetchProviderSelection::Native);
    let unavailable = selected_provider_problem(WebBackendChoice::from(&value), &s.web_search_assets, SearchCapability::FetchUrls).is_some();
    let selected_version = s.value.native_fetch_tool;
    let words = native_words(s, WebLeg::Fetch, selected_version.wire_type());
    let name = match &value {
        _ if unavailable && !on => t("不启用", "Off").to_owned(),
        _ if unavailable => t("请修复抓取提供商", "Repair fetch provider").to_owned(),
        FetchProviderSelection::Explicit { provider_kind } => enabled_providers.iter().find(|p| p.kind == *provider_kind).map_or(String::new(), |p| p.label.to_owned()),
        _ => words.by.map_or_else(|| native_label.to_owned(), |by| format!("{native_label} · {by}")),
    };
    let version_shown = words.version.filter(|_| is_native);
    let on_change = s.on_change.clone();
    let native = PopoverMenuItem::new("native", native_label)
        .checked(is_native)
        .maybe_hint(version_shown.clone().or(words.by.map(str::to_owned)))
        .on({
            let on_change = on_change.clone();
            move |app: &mut App| on_change(app, Rc::new(|w| w.fetch_provider = FetchProviderSelection::Native))
        })
        .children(
            NativeFetchTool::ALL
                .iter()
                .map(|version| {
                    let version = *version;
                    let on_change = on_change.clone();
                    PopoverMenuItem::new(version.wire_type(), version.wire_type()).checked(selected_version == version).on(move |app: &mut App| {
                        on_change(
                            app,
                            Rc::new(move |w| {
                                w.fetch_provider = FetchProviderSelection::Native;
                                w.native_fetch_tool = version;
                            }),
                        );
                    })
                })
                .collect(),
        );
    let mut items = vec![native];
    for p in enabled_providers {
        let (kind, on_change) = (p.kind, on_change.clone());
        items.push(PopoverMenuItem::new(p.slug, p.label).checked(matches!(value, FetchProviderSelection::Explicit { provider_kind } if provider_kind == p.kind)).on(move |app: &mut App| on_change(app, Rc::new(move |w| w.fetch_provider = FetchProviderSelection::Explicit { provider_kind: kind }))));
    }
    BackendMenu { key: format!("{}:fetch-provider", s.scope), name: t("抓取提供商", "Fetch provider"), value: name, version: version_shown, standing: words.standing, error: unavailable || (is_native && words.nobody), disabled: !on || matches!(s.fetch_lock, Some(BackendLock::Settled { .. })), items }.view()
}

/// A whole-number row edited in place. It cannot render the committed number back while being typed: clearing it to type another would put the
/// old value straight back under the cursor. So a keystroke that reads as a number commits, and one that does not leaves the last value alone.
fn number_row(key: String, name: &str, hint: Hint, value: u32, normalize: impl Fn(u32) -> u32 + 'static, on_change: impl Fn(&mut App, u32) + 'static) -> E {
    say(&value.to_string());
    let control = field(("number", key.as_str()), value.to_string())
        .on_change(move |app: &mut App, text| {
            let Ok(next) = text.trim().parse::<u64>() else { return };
            let next = u32::try_from(next).unwrap_or(u32::MAX);
            on_change(app, normalize(next));
        })
        .build()
        .tooltip(name.to_owned())
        .w(72.0);
    setting_row(("number-row", key.as_str()), setting_lead(name.to_owned(), hint), control)
}

/// The search leg's parameters: only the rows the selected backend actually has, because these numbers are that backend's request parameters.
fn search_leg_params(s: &WebSection) -> Vec<E> {
    let SearchProviderSelection::Explicit { provider_kind: kind } = s.value.provider else { return Vec::new() };
    let Some(spec) = search_provider_capability(kind, SearchCapability::SearchKeywords) else { return Vec::new() };
    let mut rows: Vec<E> = Vec::new();
    if let Some(ceiling) = spec.max_results {
        let hint = if kind == SearchProviderKind::Searxng {
            tf("读取的结果页数，最多 {max}；0 为全部。", "Result pages to read, up to {max}; 0 reads all.", &[("max", &ceiling)])
        } else {
            tf("最多 {max}；0 使用后端默认值。", "Up to {max}; 0 uses the backend's default.", &[("max", &ceiling)])
        };
        let on_change = s.on_change.clone();
        // The stored number is the user's answer and the ceiling the backend's: a stored 30 on a backend that takes 20 is shown as 20 without rewriting the 30.
        rows.push(number_row(format!("{}:max-results", s.scope), t("搜索结果数", "Search result count"), Hint::new(hint), s.value.max_results.min(ceiling), move |n| n.min(ceiling), move |app, n| on_change(app, Rc::new(move |w| w.max_results = n))));
    }
    if let Some(floor) = spec.min_content_tokens {
        let on_change = s.on_change.clone();
        let value = s.value.compression_cutoff;
        let hint = Hint::new(t("每条结果最多保留多少 token；0 不设限。", "Most tokens kept per result; 0 means no limit."));
        rows.push(compression_row(format!("{}:search-compression", s.scope), t("搜索结果压缩", "Search result compression"), value, floor, hint, move |app, n| on_change(app, Rc::new(move |w| w.compression_cutoff = n))));
    }
    rows
}

/// How many tokens of one result's or page's text are kept. 0 is "no cap" and is never raised to the floor.
fn compression_row(key: String, name: &str, value: u32, floor: u32, hint: Hint, on_change: impl Fn(&mut App, u32) + 'static) -> E {
    let shown = if value == 0 { 0 } else { value.max(floor) };
    number_row(key, name, hint, shown, move |n| if n == 0 { 0 } else { n.max(floor).min(SEARCH_COMPRESSION_CUTOFF_CEILING) }, on_change)
}

/// The fetch leg's one parameter, which the model's own fetch tool and the providers read alike.
fn fetch_leg_params(s: &WebSection) -> Option<E> {
    let floor = match s.value.fetch_provider {
        FetchProviderSelection::Native => 1,
        FetchProviderSelection::Explicit { provider_kind } => search_provider_capability(provider_kind, SearchCapability::FetchUrls)?.min_content_tokens?,
        _ => return None,
    };
    let hint = Hint::new(t("每个页面最多保留多少 token；0 不设限。", "Most tokens kept per page; 0 means no limit."));
    let on_change = s.on_change.clone();
    Some(compression_row(format!("{}:fetch-compression", s.scope), t("抓取结果压缩", "Fetch result compression"), s.value.fetch_compression_cutoff, floor, hint, move |app, n| on_change(app, Rc::new(move |w| w.fetch_compression_cutoff = n))))
}

/// The domain-filter row: the way in to writing both lists, then which of them is in effect. Shared by all surfaces so a role filters by its own lists.
fn domain_filter_row(scope: &str, value: &ConversationWebSearchSettings, on_change: Rc<dyn Fn(&mut App, WebPatch)>) -> E {
    let window = use_state(("domain-window", scope), || false);
    let mode = value.domain_filter;
    let open = window.clone();
    let options = vec![
        Segment { id: "exclude", value: SearchDomainFilterMode::Exclude, label: t("黑名单", "Blocklist"), tip: t("丢掉命中黑名单的结果。", "Drops results that match the blocklist.").into() },
        Segment { id: "include", value: SearchDomainFilterMode::Include, label: t("白名单", "Allowlist"), tip: t("只保留命中白名单的结果。", "Keeps only results that match the allowlist.").into() },
        Segment { id: "off", value: SearchDomainFilterMode::Off, label: t("不启用", "Off"), tip: t("不按域名筛选。", "Does not filter by domain.").into() },
    ];
    let select = on_change.clone();
    let control = row()
        .wrap()
        .items_center()
        .justify_end()
        .gap(6.0)
        .child(btn(("domain-edit", scope), Look::Subtle, t("编辑名单", "Edit lists")).on_click(move |_| open.set(true)))
        .child(segmented(("domain-filter", scope), options, mode, None, Rc::new(move |app, m| select(app, Rc::new(move |w| w.domain_filter = m)))).aria_label(t("域名过滤", "Domain filter")));
    let lead = setting_lead(t("域名过滤", "Domain filter"), Hint::new(t("按域名筛选检索结果。", "Filters results by domain.")));
    let mut out = col().min_w(0.0).child(setting_row(("domain-row", scope), lead, control));
    if window.get() {
        // The window opens on the list the selector has in effect; with filtering off, on the blocklist a person reaching for this row almost always means.
        let initial = if mode == SearchDomainFilterMode::Include { DomainList::Include } else { DomainList::Exclude };
        let close = window.clone();
        out = out.child(domain_rules_window(scope, value, initial, on_change, Rc::new(move |_| close.set(false))));
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DomainList {
    Exclude,
    Include,
}

/// One rule per line, in the order they were written. Nothing is sorted or de-duplicated: a list that rearranges itself under an edit is one a user
/// cannot keep. Both lists are always editable here, so the one that is off can be written before it is switched on.
pub fn parse_domain_rules(text: &str) -> Vec<String> {
    text.split('\n').map(str::trim).filter(|r| !r.is_empty()).map(str::to_owned).collect()
}

fn domain_rules_window(scope: &str, value: &ConversationWebSearchSettings, initial: DomainList, on_change: Rc<dyn Fn(&mut App, WebPatch)>, on_close: Rc<dyn Fn(&mut App)>) -> E {
    let page = use_state(("domain-rules-page", scope), || initial);
    let list = page.get();
    let names = |l: DomainList| if l == DomainList::Exclude { t("黑名单", "Blocklist") } else { t("白名单", "Allowlist") };
    let page_set = page.clone();
    let options = [DomainList::Exclude, DomainList::Include].map(|l| Segment { id: if l == DomainList::Exclude { "exclude" } else { "include" }, value: l, label: names(l), tip: names(l).into() });
    let which = segmented(("domain-list", scope), options.into(), list, None, Rc::new(move |_, l| page_set.set(l))).aria_label(t("域名名单", "Domain lists"));
    let rules = if list == DomainList::Include { &value.include_domains } else { &value.exclude_domains };
    let help = if list == DomainList::Exclude { t("命中的结果会被丢掉，一行一条规则。", "Matching results are dropped; one rule per line.") } else { t("只保留命中的结果，空名单什么都不留。", "Only matching results are kept; an empty list keeps nothing.") };
    // The field keeps exactly what was typed while focused, so a blank line typed between two rules is not swallowed the moment it appears.
    let editor = field(("domain-rules", scope, list), rules.join("\n"))
        .placeholder("*://ads.example/*\n*://*.example.com/*\n/\\/(login|signup)$/")
        .ty(MONO_BODY)
        .multiline(300.0, 480.0)
        .on_change(move |app: &mut App, text| {
            let parsed = parse_domain_rules(&text);
            on_change(
                app,
                Rc::new(move |w| match list {
                    DomainList::Exclude => w.exclude_domains = parsed.clone(),
                    DomainList::Include => w.include_domains = parsed.clone(),
                }),
            );
        })
        .build()
        .tooltip(names(list));
    conv_sheet(("domain-rules-window", scope), 560.0, t("域名名单", "Domain lists"), on_close).tool(which.tip(help)).child([editor]).build()
}

/// A switch this page draws: its value, tone and writer.
pub struct Flag {
    pub enabled: bool,
    pub tone: Option<LockTone>,
    pub on_change: Rc<dyn Fn(&mut App, bool)>,
}

pub struct AdvancedPage {
    pub scope: String,
    pub web: WebSection,
    /// (global, project). Omitted where memory is not a switch of this surface.
    pub memory: Option<(Flag, Flag)>,
    pub file_write_guards: Option<Flag>,
    pub subagent_messaging: Option<Flag>,
    pub environment_prompt: Option<Flag>,
    pub host_messages: Option<(HostMessageContainer, Option<LockTone>, Rc<dyn Fn(&mut App, HostMessageContainer)>)>,
}

fn flag_row(scope: &str, id: &str, title: &str, description: &str, on_label: &str, off_label: &str, flag: Flag) -> E {
    flag_row_with(scope, id, title, description, on_label, off_label, flag, None)
}

/// [`flag_row`] with something before its switch, for what the switch turns on.
#[allow(clippy::too_many_arguments)]
fn flag_row_with(scope: &str, id: &str, title: &str, description: &str, on_label: &str, off_label: &str, flag: Flag, control: Option<E>) -> E {
    SwitchRow {
        key: format!("{scope}:{id}"),
        title: title.to_owned(),
        description: description.to_owned(),
        checked: flag.enabled,
        label: if flag.enabled { on_label } else { off_label }.to_owned(),
        tone: flag.tone,
        disabled: false,
        disabled_note: None,
        control,
        on_change: flag.on_change,
    }
    .view()
}

impl AdvancedPage {
    pub fn view(self) -> E {
        let scope = self.scope;
        let mut out = vec![self.web.view()];
        if let Some((global, project)) = self.memory {
            out.push(memory_rows(&scope, global, project, None, None));
        }
        if let Some(flag) = self.file_write_guards {
            out.push(guards_row(&scope, flag));
        }
        if let Some(flag) = self.subagent_messaging {
            out.push(messaging_row(&scope, flag));
        }
        if let Some(flag) = self.environment_prompt {
            out.push(environment_row(&scope, flag));
        }
        if let Some((value, tone, on_change)) = self.host_messages {
            out.push(host_message_row(&scope, value, tone, on_change));
        }
        lined(out)
    }
}

/// The two memory switches: what is remembered across projects, and what this project remembers. Each with its way to manage it, where there is one.
pub fn memory_rows(scope: &str, global: Flag, project: Flag, manage_global: Option<E>, manage_project: Option<E>) -> E {
    lined([
        flag_row_with(scope, "global-memory", t("全局记忆", "Global memory"), t("跨项目记住的事，以及模型读写它的工具。", "What is remembered across projects, and the tools the model reads and writes it with."), t("全局记忆已开启", "Global memory enabled"), t("全局记忆已关闭", "Global memory disabled"), global, manage_global),
        flag_row_with(scope, "project-memory", t("项目记忆", "Project memory"), t("只属于这个项目的记忆，分别在它各个工作区的 .korat 里，以及读写它的工具。", "Memory that belongs to this project alone, kept in the .korat of each of its workspaces, and the tools that read and write it."), t("项目记忆已开启", "Project memory enabled"), t("项目记忆已关闭", "Project memory disabled"), project, manage_project),
    ])
}

/// Read before write, and no writing over a copy that has changed since.
pub fn guards_row(scope: &str, flag: Flag) -> E {
    flag_row(scope, "file-write-guards", t("文件写入保护", "File write guards"), t("改文件前必须先读过；文件在别处被改过时拒绝写入。", "A file must be read before it is written, and a write over a copy changed elsewhere is refused."), t("文件写入保护已开启", "File write guards enabled"), t("文件写入保护已关闭", "File write guards disabled"), flag)
}

pub fn messaging_row(scope: &str, flag: Flag) -> E {
    flag_row(scope, "subagent-messaging", t("子代理互发消息", "Subagent messaging"), t("主代理和子代理运行中可以互相发消息。", "The main agent and its subagents can message each other while they run."), t("子代理通信已开启", "Subagent communication enabled"), t("子代理通信已关闭", "Subagent communication disabled"), flag)
}

pub fn environment_row(scope: &str, flag: Flag) -> E {
    flag_row(scope, "environment-prompt", t("告诉模型运行环境", "Tell the model its environment"), t("在提示词开头写上工作目录、操作系统和日期。", "Opens the prompt with the working directory, the operating system and the date."), t("环境信息已拼接", "Environment info included"), t("环境信息未拼接", "Environment info left out"), flag)
}

/// The host-message container: one of two, so a pair of buttons rather than a switch: neither is the "off" of the other. What the chosen one costs
/// is said under the row, and the other's on its button. The wire names stay in the tips, where someone who knows them looks.
pub fn host_message_row(scope: &str, value: HostMessageContainer, tone: Option<LockTone>, on_change: Rc<dyn Fn(&mut App, HostMessageContainer)>) -> E {
    let cost = |container: HostMessageContainer| match container {
        HostMessageContainer::User => t("作为 user 消息，Claude Code 的做法；模型可能当成是你说的。", "As a user message, Claude Code's way; the model may take it for something you said."),
        HostMessageContainer::Box => t("作为 box 工具的结果；模型可能以为是自己调用的。", "As a result of the box tool; the model may think it made the call."),
    };
    let options = vec![
        Segment { id: "user", value: HostMessageContainer::User, label: t("用户消息", "User message"), tip: cost(HostMessageContainer::User).into() },
        Segment { id: "box", value: HostMessageContainer::Box, label: t("工具结果", "Tool result"), tip: cost(HostMessageContainer::Box).into() },
    ];
    let lead = col()
        .gap(1.0)
        .child(row().child(titled(t("通知的送达方式", "How notices arrive"), tone).tip(t("要告诉模型的事（文件被改、任务结束等）放在哪种消息里。", "Which kind of message carries what the model is told: a file changed, a task finished."))));
    let control = segmented(("host-message", scope), options, value, tone, on_change).aria_label(t("通知的送达方式", "How notices arrive"));
    setting_row(("host-message-row", scope), lead, control)
}
