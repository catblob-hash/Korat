//! `AddProviderDialog.tsx`, `ProviderOptionsDrawer.tsx`, `ModelManagerDrawer.tsx` and `ModelProfileDrawer.tsx`.

use std::collections::{BTreeSet, HashSet};

use agent_client::model::{ApiProvider, ModelCapability, ModelProfile, ProviderFamily, ReasoningContent};
use agent_client::prelude::*;
use agent_client::tool_lock::DEFAULT_CACHE_TTL_MINUTES;

use super::model_section::{capability_icons, capability_label, group_models};
use super::{add_custom_provider, discover_models, install_models, replace_provider, state, uninstall_models};
use crate::logic::codex_provider::{is_codex_provider, CODEX_DEFAULT_BASE_URL};
use crate::logic::endpoint_meta::{builtin_family_option, default_base_url, family_setting_meta, API_FORMAT_OPTIONS};
use crate::logic::model_caps::*;
use crate::widgets::*;
use agent_ui_common::sheet::sheet;

/// What drawer and dialog is up over the page.
pub fn overlays(app: &mut App, selected: Option<&ApiProvider>) -> Vec<E> {
    let mut out = Vec::new();
    if state(app).adding_provider {
        out.push(add_provider_dialog(app));
    }
    if let Some(provider) = selected {
        if state(app).options_open {
            out.push(provider_options_dialog(provider));
        }
        if state(app).model_manager_open {
            out.push(model_manager_dialog(app, provider));
        }
    }
    if let Some(editor) = state(app).model_editor.clone()
        && let Some(provider) = app.doc.assets.api_providers.iter().find(|p| p.id == editor.provider_id).cloned() {
            out.push(model_profile_dialog(&provider, &editor));
        }
    out
}

fn family_index(family: ProviderFamily) -> usize {
    API_FORMAT_OPTIONS.iter().position(|o| o.value == family).unwrap_or(0)
}

fn add_provider_dialog(app: &mut App) -> E {
    let s = state(app);
    let name = s.add_name.clone();
    // OpenAI Chat Completions is the default for relays and most upstream providers.
    let family = s.add_family.unwrap_or(ProviderFamily::OpenaiChat);
    let trimmed = name.trim().to_owned();
    let can_add = !trimmed.is_empty();
    let submit = move |app: &mut App, value: &str| {
        let value = value.trim();
        if !value.is_empty() {
            let family = state(app).add_family.unwrap_or(ProviderFamily::OpenaiChat);
            add_custom_provider(app, value, family);
        }
    };
    let close = |app: &mut App| {
        let s = state(app);
        s.adding_provider = false;
        s.add_name.clear();
        s.add_family = None;
    };
    let name_field = field::<App>("add-provider-name", name)
        .placeholder(t("例如 我的中转站", "Example: My relay"))
        .max_chars(32)
        .on_change(|app, v| state(app).add_name = v)
        .on_submit(move |app, v| submit(app, &v))
        .build()
        .aria_label(t("提供商名称", "Provider name"));
    let options: Vec<Arc<str>> = API_FORMAT_OPTIONS.iter().map(|o| Arc::from(o.label)).collect();
    let protocol = select::<App>("add-provider-family", options, family_index(family), |app, i| state(app).add_family = Some(API_FORMAT_OPTIONS[i].value)).aria_label(t("对话协议", "Chat protocol"));
    let foot = vec![button::<App>(t("取消", "Cancel")).key("add-provider-cancel").on_click(close), accent_button::<App>(t("添加", "Add")).key("add-provider-submit").disabled(!can_add).on_click(move |app: &mut App| submit(app, &trimmed))];
    sheet("add-provider", 480.0, t("添加提供商", "Add provider"), close).child([field_row(t("名称", "Name"), name_field), field_row(t("协议", "Protocol"), protocol)]).foot(foot).build()
}

fn provider_options_dialog(provider: &ApiProvider) -> E {
    let id = provider.id.clone();
    let family = provider.family;
    let settings = known_family_settings(family);
    let required = required_family_settings(family);
    let name_id = id.clone();
    let name_field = input(("provider-name", id.as_str()), provider.name.clone(), "", move |app, name| replace_provider(app, &name_id, |p| p.name = name, None)).aria_label(t("提供商名称", "Provider name"));
    let format_id = id.clone();
    let base_url = provider.base_url.clone();
    // (a built-in provider has the one format it speaks)
    let format = builtin_family_option(family).is_none().then(|| {
        let options: Vec<Arc<str>> = API_FORMAT_OPTIONS.iter().map(|o| Arc::from(o.label)).collect();
        select::<App>(("provider-format", id.as_str()), options, family_index(family), move |app, i| {
            let next = API_FORMAT_OPTIONS[i].value;
            // Preserve an entered URL when changing protocol; replace only an empty URL or the old default.
            let url = if base_url.trim().is_empty() || base_url == default_base_url(family) { default_base_url(next).to_owned() } else { base_url.clone() };
            // Remove identity fields irrelevant to the new family so they cannot be sent with its requests.
            let keep: Vec<_> = known_family_settings(next).to_vec();
            replace_provider(
                app,
                &format_id,
                move |p| {
                    p.family = next;
                    p.base_url = url;
                    p.family_settings.retain(|k, _| keep.contains(k));
                },
                None,
            );
        })
        .aria_label(t("API 格式", "API format"))
    });
    let mut body = vec![field_row(t("名称", "Name"), name_field)];
    body.extend(format.map(|format| field_row(t("API 格式", "API format"), format)));
    if !settings.is_empty() {
        for &setting in settings {
            let meta = family_setting_meta(setting);
            let label = if required.contains(&setting) { format!("{} *", meta.label) } else { meta.label.to_owned() };
            let value = provider.family_settings.get(&setting).cloned().unwrap_or_default();
            let sid = id.clone();
            let input_el = code_input(("provider-setting", id.as_str(), meta.label), value, meta.placeholder, move |app, value| {
                replace_provider(
                    app,
                    &sid,
                    |p| {
                        if value.trim().is_empty() {
                            p.family_settings.remove(&setting);
                        } else {
                            p.family_settings.insert(setting, value);
                        }
                    },
                    None,
                );
            })
            .aria_label(meta.label);
            body.push(field_row(label, input_el.tooltip(meta.hint)));
        }
    }
    // Codex's chat address belongs to the ChatGPT backend; this field exists only to point it at a local test stub.
    if is_codex_provider(family) {
        let cid = id.clone();
        let input_el = code_input(("provider-stub", id.as_str()), provider.base_url.clone(), CODEX_DEFAULT_BASE_URL, move |app, url| replace_provider(app, &cid, |p| p.base_url = url, None)).aria_label(t("本机测试桩地址", "Local test stub address"));
        body.push(field_row(t("本机测试桩", "Local test stub"), input_el));
    }
    sheet("provider-options", 480.0, t("提供商设置", "Provider settings"), |app| state(app).options_open = false).child(body).build()
}

#[derive(Default)]
pub struct ManagerState {
    pub query: String,
    pub collapsed: BTreeSet<String>,
    /// Row order is whatever this drawer saw first and is never re-derived, so clicking a row only recolours it.
    pub seen: Vec<ModelProfile>,
}

/// `catalog`: the installed records take precedence, to preserve curation, and existing rows keep their place.
pub fn merge_seen(seen: &mut Vec<ModelProfile>, discovered: &[ModelProfile], installed: &[ModelProfile]) {
    for model in discovered {
        if !seen.iter().any(|m| m.id == model.id) {
            seen.push(model.clone());
        }
    }
    for model in installed {
        match seen.iter_mut().find(|m| m.id == model.id) {
            Some(slot) => *slot = model.clone(),
            None => seen.push(model.clone()),
        }
    }
}

fn model_manager_dialog(app: &mut App, provider: &ApiProvider) -> E {
    let t_ = theme();
    let s = state(app);
    let discovering = s.busy_action == Some("models");
    let discovery_error = s.discovery_errors.get(&provider.id).cloned();
    let discovered = s.discovered.get(&provider.id).cloned().unwrap_or_default();
    merge_seen(&mut s.manager.seen, &discovered, &provider.models);
    let query = s.manager.query.clone();
    let collapsed = s.manager.collapsed.clone();
    let catalog = s.manager.seen.clone();
    let installed_ids: HashSet<&str> = provider.models.iter().map(|m| m.id.as_str()).collect();
    let needle = query.trim().to_lowercase();
    let visible: Vec<&ModelProfile> = catalog.iter().filter(|m| needle.is_empty() || m.id.to_lowercase().contains(&needle) || model_display_name(m).to_lowercase().contains(&needle)).collect();
    let groups = group_models(visible.iter().copied());
    let all_visible_installed = !visible.is_empty() && visible.iter().all(|m| installed_ids.contains(m.id.as_str()));
    let visible_owned: Vec<ModelProfile> = visible.iter().map(|m| (*m).clone()).collect();

    let toolbar = row()
        .gap(8.0)
        .items_center()
        .child(
            row()
                .min_h(32.0)
                .flex1()
                .min_w(0.0)
                .items_center()
                .gap(4.0)
                .pl(8.0)
                .pr(3.0)
                .radius(CONTROL_RADIUS)
                .bg(t_.control_fill)
                .field_box(false)
                .child(icon("Search", 13.0).color(t_.text_tertiary))
                .child(
                    field::<App>("manager-search", query.clone())
                        .bare()
                        .placeholder(t("按模型 ID 或名称搜索", "Search by model ID or name"))
                        .on_change(|app, v| state(app).manager.query = v)
                        .build()
                        .flex1()
                        .h(18.0)
                        .aria_label(t("搜索模型", "Search models"))
                        .on_key(|app: &mut App, k: &KeyPress| {
                            if k.key == Key::Escape && !state(app).manager.query.is_empty() {
                                state(app).manager.query.clear();
                                return true;
                            }
                            false
                        }),
                ),
        )
        .child((!visible_owned.is_empty()).then(|| {
            small_button(if all_visible_installed { t("移除全部结果", "Remove all results") } else { t("添加全部结果", "Add all results") }).key("manager-all").on_click(move |app: &mut App| {
                if all_visible_installed {
                    uninstall_models(app, visible_owned.iter().map(|m| m.id.clone()).collect());
                } else {
                    install_models(app, visible_owned.clone());
                }
            })
        }));

    let mut list = col();
    toast_while("manager-error", discovery_error.as_deref().filter(|_| !discovering));
    for (group, models) in &groups {
        let is_collapsed = collapsed.contains(group);
        let group_installed = models.iter().all(|m| installed_ids.contains(m.id.as_str()));
        let group_key = group.clone();
        let group_models_owned: Vec<ModelProfile> = models.iter().map(|m| (*m).clone()).collect();
        let head = row()
            .h(28.0)
            .items_center()
            .gap(6.0)
            .child(row().key(("manager-group", group.as_str())).flex1().min_w(0.0).h_full().items_center().gap(4.0).aria_expanded(!is_collapsed).on_click(move |app: &mut App| {
                let collapsed = &mut state(app).manager.collapsed;
                if !collapsed.remove(&group_key) {
                    collapsed.insert(group_key.clone());
                }
            }).child(icon("ChevronRight", 13.0).color(t_.text_tertiary).rotate(if is_collapsed { 0.0 } else { 90.0 })).child(text(group.clone()).ty(CAPTION_STRONG).ellipsis()).child(row().px(5.0).radius(8.0).bg(t_.subtle_hover).shrink0().child(text(models.len().to_string()).ty(FINE).color(t_.text_secondary).nowrap())))
            .child(small_subtle_button(if group_installed { t("整组移除", "Remove group") } else { t("整组添加", "Add group") }).key(("manager-group-action", group.as_str())).on_click(move |app: &mut App| {
                if group_installed {
                    uninstall_models(app, group_models_owned.iter().map(|m| m.id.clone()).collect());
                } else {
                    install_models(app, group_models_owned.clone());
                }
            }));
        let mut section = col().mb(8.0).child(head);
        if !is_collapsed {
            for model in models {
                let installed = installed_ids.contains(model.id.as_str());
                let display = model_display_name(model).to_owned();
                let owned = (*model).clone();
                let tip: Arc<str> = Arc::from(if installed { tf("从提供商移除 {id}", "Remove {id} from the provider", &[("id", &model.id)]) } else { tf("添加到提供商 {id}", "Add {id} to the provider", &[("id", &model.id)]) });
                section = section.child(
                    row()
                        .key(("manager-row", model.id.as_str()))
                        .min_h(36.0)
                        .px(8.0)
                        .gap(10.0)
                        .items_center()
                        .radius(t_.corner)
                        .tooltip(tip.clone())
                        .aria_label(tip)
                        .aria_pressed(installed)
                        .hover_bg(t_.subtle_hover)
                        .on_click(move |app: &mut App| {
                            if installed {
                                uninstall_models(app, [owned.id.clone()].into_iter().collect());
                            } else {
                                install_models(app, vec![owned.clone()]);
                            }
                        })
                        .child(row().size(16.0, 16.0).center().shrink0().child(installed.then(|| icon("Check", 14.0).color(t_.text_primary))))
                        .child(text(display.clone()).ty(BODY_SMALL).color(if installed { t_.text_primary } else { t_.text_secondary }).ellipsis().min_w(0.0))
                        .child((display != model.id).then(|| text(model.id.clone()).ty(MONO_SMALL).color(t_.text_tertiary).ellipsis().min_w(0.0)))
                        .child(div().flex1())
                        .child(capability_icons(model)),
                );
            }
        }
        list = list.child(section);
    }
    if groups.is_empty() {
        let has_query = !query.trim().is_empty();
        let title = if has_query { t("没有匹配的模型", "No matching model") } else { t("没有拿到模型", "No models") };
        list = list.child((!discovering).then(|| row().key("manager-empty").py(24.0).justify_center().child(text(title).ty(CAPTION).color(t_.text_tertiary))));
    }
    let refetch = if discovering { row().size(28.0, 28.0).center().shrink0().child(spinner(14.0)) } else { icon_button::<App>("RefreshCw", t("重新拉取", "Fetch again")).on_click(discover_models) };
    // Its query, disclosure and row order are its own: closing it lets them go, as unmounting does.
    let close = |app: &mut App| {
        let s = state(app);
        s.model_manager_open = false;
        s.manager = Default::default();
    };
    sheet("model-manager", 520.0, t("拉取模型", "Fetch models"), close).about(provider.name.clone()).tool(refetch.key("manager-refetch")).steady(620.0).child([toolbar, list]).build()
}

/// Blank or a duplicate of another model in this provider.
pub fn model_id_error(provider: &ApiProvider, draft_id: &str, original_id: Option<&str>) -> Option<&'static str> {
    let normalized = draft_id.trim();
    if normalized.is_empty() {
        return Some(t("模型 ID 不能为空", "Model ID is required"));
    }
    if provider.models.iter().any(|m| m.id.trim() == normalized && Some(m.id.as_str()) != original_id) {
        return Some(t("模型 ID 不能与同一提供商中的其他模型重复", "Model ID must be unique within this provider"));
    }
    None
}

/// `optionalPositiveInteger`.
pub fn optional_positive_integer(value: &str) -> Option<u64> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return None;
    }
    let parsed: f64 = trimmed.parse().ok()?;
    parsed.is_finite().then(|| parsed.floor().max(1.0) as u64)
}

fn known_hint(known: Option<bool>) -> &'static str {
    match known {
        None => t("Korat 不认得这个模型或这个端点（比如中转站），请按它的实际能力勾选。", "Korat doesn't know this model or this endpoint (a relay, say); tick it according to what the endpoint actually takes."),
        Some(true) => t("Korat 认得这个模型：支持，获取模型时会自动勾上。", "Korat knows this model: it takes it, and fetching the model ticks this."),
        Some(false) => t("Korat 认得这个模型：不支持。", "Korat knows this model: it does not take it."),
    }
}

const PROTOCOL_CAPABILITIES: [ModelCapability; 4] = [ModelCapability::ToolAppend, ModelCapability::SystemAppend, ModelCapability::AsyncTools, ModelCapability::NativeCompaction];

fn update_editor(app: &mut App, f: impl FnOnce(&mut super::ModelEditor)) {
    if let Some(editor) = state(app).model_editor.as_mut() {
        f(editor);
    }
}

/// What one capability switch's hint says. Sentences run on without a space in Chinese and with one in English.
fn capability_hint(capability: ModelCapability, family: ProviderFamily, base_url: &str, model_id: &str) -> String {
    let known = |f: fn(ProviderFamily, &str, &str) -> Option<bool>| (!model_id.is_empty()).then(|| f(family, base_url, model_id));
    let with_known = |summary: &str, known: Option<Option<bool>>| match known {
        Some(k) => format!("{summary}{}{}", t("", " "), known_hint(k)),
        None => summary.to_owned(),
    };
    match capability {
        ModelCapability::ImageRecognition => t("允许把图片作为输入发给这个模型。", "Lets images be sent to this model as input.").to_owned(),
        ModelCapability::ToolAppend => {
            if tool_append_takes_effect(family) {
                with_known(t("让工具能在对话中途加入，且不丢提示词缓存。", "Lets tools join mid-conversation, keeping the prompt cache."), known(known_tool_append))
            } else {
                t("此项无效：这个协议不能中途追加工具。", "No effect: this protocol can't add tools mid-conversation.").to_owned()
            }
        }
        ModelCapability::SystemAppend => {
            if system_append_takes_effect(family) {
                with_known(t("让中途生效的指令以 system 消息送达。", "Sends mid-conversation instructions as system messages."), known(known_system_append))
            } else {
                t("此项无效：这个协议不能中途带 system 消息。", "No effect: this protocol can't take system messages mid-conversation.").to_owned()
            }
        }
        ModelCapability::AsyncTools => {
            if async_tools_take_effect(family) {
                with_known(t("子代理和工作流运行时，模型无需等待。", "The model needn't wait while subagents and workflows run."), known(known_async_tools))
            } else {
                t("此项无效：这个协议没有异步工具调用。", "No effect: this protocol has no asynchronous tool calls.").to_owned()
            }
        }
        ModelCapability::NativeCompaction => {
            if native_compaction_takes_effect(family) {
                with_known(t("超过阈值时，由模型自己压缩上下文。", "Past the threshold, the model compacts the context itself."), known(known_native_compaction))
            } else {
                t("此项无效：这个协议没有原生压缩。", "No effect: this protocol has no native compaction.").to_owned()
            }
        }
    }
}

/// A switch of a model's: a line, what it does in its tooltip.
fn switch_row(name: &'static str, hint: impl Into<Arc<str>>, control: E) -> E {
    row().h(36.0).gap(12.0).items_center().child(text(name).ty(BODY_SMALL).color(theme().text_secondary).tooltip(hint)).child(div().flex1()).child(control)
}

fn model_profile_dialog(provider: &ApiProvider, editor: &super::ModelEditor) -> E {
    let family = provider.family;
    let base_url = provider.base_url.clone();
    let draft = &editor.draft;
    let id_error = model_id_error(provider, &draft.id, editor.original_id.as_deref());
    let model_id = draft.id.trim().to_owned();
    // (a new one not written yet is no mistake; there is only nothing to save)
    let id_error = id_error.filter(|_| !model_id.is_empty() || editor.original_id.is_some());
    toast_while("model-id-error", id_error);

    let id_base = base_url.clone();
    let id_field = code_input("model-id", draft.id.clone(), t("例如 gpt-5", "For example, gpt-5"), move |app, id| {
        let base = id_base.clone();
        update_editor(app, move |e| {
            // A model being added takes Korat's protocol declarations as its ID is typed, until a switch is moved.
            if !e.append_touched {
                e.draft.capabilities.retain(|c| !PROTOCOL_CAPABILITIES.contains(c));
                e.draft.capabilities.extend(known_protocol_capabilities(family, &base, id.trim()));
            }
            e.draft.id = id;
        });
    })
    .aria_label(t("模型 ID", "Model ID"))
    .aria_invalid(id_error.is_some());
    let number = |key: &'static str, label: &'static str, value: Option<u64>, placeholder: String, set: fn(&mut ModelProfile, Option<u64>)| {
        input(key, value.map_or(String::new(), |v| v.to_string()), placeholder, move |app, v| {
            let parsed = optional_positive_integer(&v);
            update_editor(app, |e| set(&mut e.draft, parsed));
        })
        .aria_label(label)
    };
    let blank = String::new;
    let mut rows = vec![
        field_row(t("模型 ID", "Model ID"), id_field),
        field_row(t("名称", "Name"), input("model-name", draft.name.clone(), draft.id.clone(), |app, v| update_editor(app, |e| e.draft.name = v)).aria_label(t("显示名", "Display name"))),
        field_row(t("分组", "Group"), input("model-group-name", draft.group.clone(), "", |app, v| update_editor(app, |e| e.draft.group = v)).aria_label(t("分组", "Group"))),
        field_row(t("上下文", "Context"), number("model-context", t("上下文窗口", "Context window"), draft.context_window, blank(), |m, v| m.context_window = v)),
        field_row(t("最大输出", "Max output"), number("model-output", t("最大输出 Token", "Maximum output tokens"), draft.max_output_tokens, blank(), |m, v| m.max_output_tokens = v)),
        field_row(t("缓存（分钟）", "Cache (min)"), number("model-cache-ttl", t("缓存失效时间（分钟）", "Cache lifetime (minutes)"), draft.cache_ttl_minutes.map(u64::from), DEFAULT_CACHE_TTL_MINUTES.to_string(), |m, v| m.cache_ttl_minutes = v.map(|n| n.min(u32::MAX as u64) as u32))),
    ];

    let switch_name = if draft.id.is_empty() { t("新模型", "New model") } else { draft.id.as_str() };
    let switch_label = |capability: &str| tf("{name} {capability}", "{name} {capability}", &[("name", &switch_name), ("capability", &capability)]);
    let mut switches = Vec::new();
    for capability in [ModelCapability::ImageRecognition, ModelCapability::ToolAppend, ModelCapability::SystemAppend, ModelCapability::AsyncTools, ModelCapability::NativeCompaction] {
        let hint_text = capability_hint(capability, family, &base_url, &model_id);
        let on = draft.capabilities.contains(&capability);
        let control = labeled_switch(("model-capability", capability as u8), on, false, move |app| {
            update_editor(app, |e| {
                if PROTOCOL_CAPABILITIES.contains(&capability) {
                    e.append_touched = true;
                }
                if on {
                    e.draft.capabilities.remove(&capability);
                } else {
                    e.draft.capabilities.insert(capability);
                }
            });
        })
        .aria_label(switch_label(capability_label(capability)));
        switches.push(switch_row(capability_label(capability), hint_text, control));
    }
    // Only the Messages protocol takes client-placed cache breakpoints; elsewhere the value is stored but idle.
    let cache_on = draft.prompt_cache;
    if prompt_cache_takes_effect(family) {
        let name = t("提示词缓存", "Prompt caching");
        switches.push(switch_row(name, t("为请求打缓存断点；关闭后完全不缓存。", "Marks cache breakpoints; turning it off means no caching."), labeled_switch("model-prompt-cache", cache_on, false, move |app| update_editor(app, |e| e.draft.prompt_cache = !cache_on)).aria_label(switch_label(name))));
    }

    // The form never changes what is asked for: it only decides how the thinking that streams back is read and shown.
    let reasoning_options: Vec<Arc<str>> = vec![Arc::from(t("明文思考字段", "Plaintext reasoning field")), Arc::from(t("加密思考字段", "Encrypted reasoning field"))];
    let reasoning_index = if draft.reasoning_content == ReasoningContent::Plaintext { 0 } else { 1 };
    let reasoning = select::<App>("model-reasoning", reasoning_options, reasoning_index, |app, i| update_editor(app, |e| e.draft.reasoning_content = if i == 0 { ReasoningContent::Plaintext } else { ReasoningContent::Encrypted })).aria_label(t("思考字段形态", "Reasoning field form"));

    if reasoning_content_takes_effect(family) {
        rows.push(field_row(t("思考字段", "Reasoning field"), reasoning));
    }
    let close = |app: &mut App| state(app).model_editor = None;
    let foot = vec![button::<App>(t("取消", "Cancel")).key("model-cancel").on_click(close), accent_button::<App>(t("保存", "Save")).key("model-save").disabled(id_error.is_some() || draft.id.trim().is_empty()).on_click(save_model_draft)];
    sheet("model-editor", 520.0, if editor.create { t("添加模型", "Add model") } else { t("编辑模型", "Edit model") }, close).about(provider.name.clone()).child(rows).child([col().children(switches)]).foot(foot).build()
}

pub fn save_model_draft(app: &mut App) {
    let Some(editor) = state(app).model_editor.clone() else { return };
    let Some(provider) = app.doc.assets.api_providers.iter().find(|p| p.id == editor.provider_id).cloned() else { return };
    if model_id_error(&provider, &editor.draft.id, editor.original_id.as_deref()).is_some() {
        return;
    }
    let id = editor.draft.id.trim().to_owned();
    let saved = ModelProfile { id: id.clone(), ..editor.draft.clone() };
    if editor.create {
        let new_id = id.clone();
        replace_provider(
            app,
            &editor.provider_id,
            move |p| {
                p.models.push(saved);
                if p.active_model_id.is_none() {
                    p.active_model_id = Some(new_id);
                }
            },
            None,
        );
    } else if let Some(original) = editor.original_id.clone() {
        let matched = original.clone();
        replace_provider(
            app,
            &editor.provider_id,
            move |p| {
                if let Some(slot) = p.models.iter_mut().find(|m| m.id == matched) {
                    *slot = saved;
                }
            },
            Some((original, Some(id))),
        );
    }
    state(app).model_editor = None;
}
