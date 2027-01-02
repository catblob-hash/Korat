use std::{
    collections::{HashMap, HashSet},
    fs::{self, File, OpenOptions},
    io::Write,
    path::Path,
    sync::atomic::{AtomicU64, Ordering},
};

use chrono::Utc;

use crate::{
    catalog::default_document,
    file_attachments::validate_file_list,
    image_attachments::validate_image_list,
    model::{
        AgentDefinitionBinding, AgentDefinitionMemory, AgentDefinitionSource, AppDocument,
        ContextItem, Conversation, ConversationPresetSettings, ConversationSettings,
        ForkModelBinding, Workspace, WorkspaceKind,
    },
    state::AppState,
    ui_text::{self, ui_text},
};

/// Current persisted document schema version.
///
/// Documents at any other version are rejected rather than migrated: old data is
/// archived and rebuilt by the startup recovery path, or wiped explicitly via
/// `npm run reset:data`. There is no migration ladder and no compatibility shim;
/// adding one is a bug unless it is an adjacent-version in-place upgrade whose
/// newer schema only adds keys with serde defaults, reviewed as such, and naming
/// its source version as a literal. Fields removed in past schemas must not be
/// resurrected through serde defaults when this version changes.
pub const SCHEMA_VERSION: u32 = 6;
const TEMPORARY_WORKSPACE_ID: &str = "__temporary__";
const MAX_DOCUMENT_BYTES: usize = 16 * 1024 * 1024;
pub(crate) const MAX_WEB_SEARCHES_PER_CALL: u32 = 99_999;
const MAX_AGENT_DEFINITION_SOURCE_KEY_CHARS: usize = 256;
/// How many workspaces' variable tables one document may hold, and separately
/// how many workspaces' sandboxes: one per workspace rather than per machine,
/// so the bound leaves room for many projects of up to sixteen workspaces each.
const MAX_WORKSPACE_TABLES: usize = 1024;
/// Limits prevent malformed documents from causing unbounded startup work.
const MAX_ENVIRONMENT_TOOLS: usize = 128;
const MAX_ENVIRONMENT_TOOL_NAME_CHARS: usize = 64;
const MAX_ENVIRONMENT_TOOL_ARGUMENTS: usize = 8;
static TEMP_SEQUENCE: AtomicU64 = AtomicU64::new(0);

/// What the loaders do with the conversation bodies they read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Bodies {
    /// Check each body, note what it references, and drop it: the document
    /// comes back without bodies, and at most two are ever alive while it is
    /// assembled (see [`scan_bodies`]). What the app loads.
    Discard,
    /// Keep every body on the document, for tests that read them back.
    #[cfg(test)]
    Keep,
}

/// A document as a loader hands it over, with what the bodies it read
/// referenced — the document snapshot keeps no bodies, and attachment
/// reclamation needs to know them (`attachment_refs`).
pub(crate) struct LoadedDocument {
    pub document: AppDocument,
    pub refs: crate::attachment_refs::AttachmentRefs,
    /// Conversations whose main timeline ends in a user message.
    unanswered: Vec<String>,
    /// Whether the file held another build's tool catalog, which this load
    /// replaced with this build's ([`adopt_tool_catalog`]).
    catalog_adopted: bool,
}

impl LoadedDocument {
    /// Forgets what was noted about conversations a later pass dropped.
    fn retain_present(&mut self) {
        let present = self
            .document
            .workspaces
            .iter()
            .flat_map(|workspace| workspace.conversations.iter())
            .map(|conversation| conversation.id.clone())
            .collect::<HashSet<_>>();
        self.refs.retain_conversations(&present);
        self.unanswered.retain(|id| present.contains(id));
    }
}

/// [`load_or_initialize`] as the app runs it: the document without bodies.
pub(crate) fn load_or_initialize_scanned(path: &Path) -> Result<LoadedDocument, String> {
    load_or_initialize_with(path, Bodies::Discard)
}

#[cfg(test)]
pub fn load_or_initialize(path: &Path) -> Result<AppDocument, String> {
    load_or_initialize_with(path, Bodies::Keep).map(|loaded| loaded.document)
}

fn load_or_initialize_with(path: &Path, bodies: Bodies) -> Result<LoadedDocument, String> {
    if !path.exists() {
        let store = crate::conversation_store::store_for(path)?;
        let has_existing_conversations = store
            .conversation_workspaces()
            .map(|owners| !owners.is_empty())
            .unwrap_or(false);
        let mut document = default_document();
        if has_existing_conversations {
            // A recovery conversation needs an ID that cannot collide with stored history.
            if let Some(conversation) = document
                .workspaces
                .first_mut()
                .and_then(|workspace| workspace.conversations.first_mut())
            {
                conversation.id = format!("conv_recovery_{}", uuid::Uuid::new_v4().simple());
                conversation.title = recovery_title();
                conversation.contexts = vec![ContextItem::System {
                    id: format!("ctx_recovery_{}", uuid::Uuid::new_v4().simple()),
                    content: ui_text!(
                        "数据锚文件缺失；已重建锚，并按对话库里记录的工作区绑定收养现存对话（原工作区不存在时移入临时工作区）。",
                        "The settings file was missing, so it was rebuilt; your conversations were put back in the workspaces they were recorded in (or in the Temporary project, where that workspace no longer exists)."
                    ),
                    local_only: true,
                    hook_execution: None,
                    tools_added: Vec::new(),
                    native_compaction: None,
                    created_at: Utc::now()
                        .to_rfc3339_opts(chrono::SecondsFormat::Millis, true),
                }];
            }
        }
        seed_conversations(&store, &document)?;
        install_builtin_preset(path, &mut document)?;
        save_unchecked(path, &document)?;
        return read_document_with(path, bodies);
    }
    read_document_with(path, bodies).map_err(|load_error| {
        // No document is read yet, so this follows the system language.
        match preserve_corrupt_document(path) {
            Ok(()) => ui_text!(
                "文档加载失败（{load_error}）；原文件未修改；已另外复制诊断副本",
                "The settings could not be loaded ({load_error}); the file was left unchanged and a copy was saved beside it"
            ),
            Err(_) => ui_text!(
                "文档加载失败（{load_error}）；原文件未修改；无法复制诊断副本",
                "The settings could not be loaded ({load_error}); the file was left unchanged, and no copy could be saved beside it"
            ),
        }
    })
}

/// The title of the conversation a recovery leaves its notice in, in the
/// language of the moment: the system's, since no settings are loaded yet.
fn recovery_title() -> String {
    ui_text::pick("数据恢复", "Data recovery").to_owned()
}

/// Brings the built-in preset in `document` to this build's definition and
/// removes the presets earlier builds seeded in its place, together with the
/// templates they and the built-in used to open with. Returns whether the
/// document changed, so a start that finds everything current writes nothing.
///
/// Runs on every start, not only the first: the preset is part of the build
/// (see [`crate::catalog::BUILTIN_PRESET_ID`]), so whatever an earlier build
/// left is replaced rather than merged. The one part only this machine can
/// supply is filled in here: the one shell, which takes a probe. A result that
/// would not validate leaves `document` as it was.
pub fn install_builtin_preset(path: &Path, document: &mut AppDocument) -> Result<bool, String> {
    let local = crate::machine_shells::probe_local();
    let shell = seeded_shell(local.os, &local.backends());
    let mut installed = document.clone();
    let changed = put_builtin_preset(&mut installed, shell);
    if changed {
        validate_shape(&installed).map_err(|error| {
            ui_text!(
                "内置对话预设无法写入文档：{error}",
                "The built-in conversation preset could not be written: {error}"
            )
        })?;
        *document = installed;
    }
    let store = crate::conversation_store::store_for(path)?;
    let templates = store
        .templates()?
        .into_iter()
        .map(|template| template.id)
        .collect::<HashSet<_>>();
    // Nothing else cites these bodies: a template belongs to exactly one
    // preset, and the preset is gone or no longer opens with it.
    let retired = crate::catalog::RETIRED_SEEDED_PRESETS
        .iter()
        .map(|(_, template_id)| *template_id)
        .chain([crate::catalog::RETIRED_BUILTIN_PRESET_TEMPLATE_ID]);
    for template_id in retired {
        if templates.contains(template_id) {
            store.delete_template(template_id)?;
        }
    }
    Ok(changed)
}

/// The document half of [`install_builtin_preset`]: puts this build's preset
/// where the old one was (first, when there was none), drops the retired
/// seeded presets, and points a default that no longer resolves at it.
fn put_builtin_preset(
    document: &mut AppDocument,
    shell: Option<crate::shell_backend::ShellBackend>,
) -> bool {
    let before = document.presets.clone();
    let preset = crate::catalog::builtin_preset(&document.tools, shell);
    let library = &mut document.presets;
    library.conversation_presets.retain(|preset| {
        !crate::catalog::RETIRED_SEEDED_PRESETS
            .iter()
            .any(|(id, _)| preset.id == *id)
    });
    match library
        .conversation_presets
        .iter()
        .position(|candidate| candidate.id == crate::catalog::BUILTIN_PRESET_ID)
    {
        Some(index) => library.conversation_presets[index] = preset,
        None => library.conversation_presets.insert(0, preset),
    }
    if !library
        .conversation_presets
        .iter()
        .any(|preset| preset.id == library.default_conversation_preset_id)
    {
        library.default_conversation_preset_id = crate::catalog::BUILTIN_PRESET_ID.into();
    }
    document.presets != before
}

/// The one shell the built-in preset turns on: the first backend in `os`'s
/// priority order that `available` has. A machine where the probe found none
/// still gets its OS's first: the tool list hides a shell the machine lacks,
/// and the user's own install can supply it later.
fn seeded_shell(
    os: crate::shell_backend::MachineOs,
    available: &[crate::shell_backend::ShellBackend],
) -> Option<crate::shell_backend::ShellBackend> {
    crate::shell_backend::preferred_backend(os, available)
        .or_else(|| crate::shell_backend::backends_for(os).first().copied())
}

/// Holds a save to the built-in preset the host installed: the renderer can
/// neither edit nor delete it, so whatever the proposal says about that id is
/// replaced by what `previous` had.
///
/// Its tool list is the one part recomputed here. The renderer's save is what
/// brings a new build's tool catalog into the document, and a preset naming a
/// tool the catalog no longer lists fails validation; so the list is drawn
/// again from the proposed catalog, keeping the shell `previous` chose. A
/// document with no built-in preset (the test library) is left as it is.
fn keep_builtin_preset(previous: &AppDocument, canonical: &mut AppDocument) {
    let Some(kept) = previous
        .presets
        .conversation_presets
        .iter()
        .find(|preset| preset.id == crate::catalog::BUILTIN_PRESET_ID)
    else {
        return;
    };
    let mut kept = kept.clone();
    // One shell means the probe chose it; several mean nothing narrowed the
    // list yet (a document built without a machine to ask), so all stay.
    let shells = kept
        .settings
        .enabled_tools
        .iter()
        .filter_map(|name| crate::shell_backend::ShellBackend::of_tool(name))
        .collect::<HashSet<_>>();
    let shell = match shells.len() {
        1 => shells.into_iter().next(),
        _ => None,
    };
    kept.settings.enabled_tools =
        crate::catalog::builtin_preset_enabled_tools(&canonical.tools, shell);
    let presets = &mut canonical.presets.conversation_presets;
    match presets
        .iter()
        .position(|preset| preset.id == crate::catalog::BUILTIN_PRESET_ID)
    {
        Some(index) => presets[index] = kept,
        None => {
            // Put back where it stood, so a delete does not also reorder.
            let index = previous
                .presets
                .conversation_presets
                .iter()
                .position(|preset| preset.id == crate::catalog::BUILTIN_PRESET_ID)
                .unwrap_or(0)
                .min(presets.len());
            presets.insert(index, kept);
        }
    }
}

/// Seeds the conversation store only for initialization and recovery.
fn seed_conversations(
    store: &crate::conversation_store::ConversationStore,
    document: &AppDocument,
) -> Result<(), String> {
    for workspace in &document.workspaces {
        for conversation in &workspace.conversations {
            store.put_conversation(&workspace.id, conversation)?;
        }
        let ids = workspace
            .conversations
            .iter()
            .map(|conversation| conversation.id.clone())
            .collect::<Vec<_>>();
        store.set_workspace_order(&workspace.id, &ids)?;
    }
    Ok(())
}

/// [`load_or_recover`] as the app runs it: the document without bodies.
pub(crate) fn load_or_recover_scanned(path: &Path) -> Result<LoadedDocument, String> {
    load_or_recover_with(path, Bodies::Discard)
}

/// Loads at startup, rebuilding from a seed document after banking any failed load.
#[cfg(test)]
pub fn load_or_recover(path: &Path) -> Result<AppDocument, String> {
    load_or_recover_with(path, Bodies::Keep).map(|loaded| loaded.document)
}

fn load_or_recover_with(path: &Path, bodies: Bodies) -> Result<LoadedDocument, String> {
    let load_error = match load_or_initialize_with(path, bodies) {
        Ok(mut loaded) => {
            // Startup cannot have an in-flight run; mark an unanswered trailing user message.
            mark_unanswered_conversations(path, &mut loaded);
            let lifted = lift_conversation_sandboxes(&mut loaded.document);
            // Every start, because each build ships its own version of the
            // preset. A failure here keeps the preset the document already had
            // rather than failing the start over it.
            let installed = match install_builtin_preset(path, &mut loaded.document) {
                Ok(changed) => changed,
                Err(error) => {
                    eprintln!("Could not update the built-in conversation presets: {error}");
                    false
                }
            };
            if lifted || installed || loaded.catalog_adopted {
                if let Err(error) = save_unchecked(path, &loaded.document) {
                    eprintln!("Could not write the startup update of the document; the next save writes it: {error}");
                }
            }
            return Ok(loaded);
        }
        Err(error) => error,
    };
    let timestamp = Utc::now().format("%Y%m%dT%H%M%S%.3fZ");
    let banked = path.with_file_name(format!("document.v1.rejected-{timestamp}.json"));
    if let Err(error) = fs::rename(path, &banked) {
        // Rebuilding is unsafe unless the failed anchor can be banked.
        return Err(ui_text!(
            "文档加载失败（{load_error}），且无法封存原文件以重建：{error}",
            "The settings could not be loaded ({load_error}), and the file could not be set aside to start over: {error}"
        ));
    }
    let mut document = default_document();
    let banked_path = banked.display();
    let notice = ui_text!(
        "应用数据锚文件无法加载（{load_error}），已封存为 {banked_path} 并以初始数据重建。\
         原有对话仍在对话库里，已按其记录的工作区绑定收养（原工作区不存在时移入临时工作区）。",
        "The settings file could not be loaded ({load_error}); it was set aside as {banked_path} and the settings started over. \
         Your conversations are still there, back in the workspaces they were recorded in (or in the Temporary project, where that workspace no longer exists)."
    );
    eprintln!("{notice}");
    // Keep historical conversations and add a uniquely identified recovery notice.
    let mut notice_conversation = document
        .workspaces
        .first()
        .and_then(|workspace| workspace.conversations.first())
        .cloned();
    for workspace in &mut document.workspaces {
        workspace.conversations.clear();
    }
    if let Some(conversation) = notice_conversation.as_mut() {
        conversation.id = format!("conv_recovery_{}", uuid::Uuid::new_v4().simple());
        conversation.title = recovery_title();
        conversation.contexts = vec![ContextItem::System {
            id: format!("ctx_recovery_{}", uuid::Uuid::new_v4().simple()),
            content: notice,
            local_only: true,
            hook_execution: None,
            tools_added: Vec::new(),
            native_compaction: None,
            created_at: Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, true),
        }];
        conversation.branches.clear();
        conversation.queued_messages.clear();
        conversation.user_aborted_tasks.clear();
        if let Some(workspace) = document.workspaces.first_mut() {
            workspace.conversations.push(conversation.clone());
        }
    }
    let store = crate::conversation_store::store_for(path)?;
    seed_conversations(&store, &document)?;
    install_builtin_preset(path, &mut document)?;
    save_unchecked(path, &document)?;
    read_document_with(path, bodies)
}

/// [`read_document`] as the app runs it: the document without bodies.
pub(crate) fn read_document_scanned(path: &Path) -> Result<LoadedDocument, String> {
    read_document_with(path, Bodies::Discard)
}

#[cfg(test)]
pub fn read_document(path: &Path) -> Result<AppDocument, String> {
    read_document_with(path, Bodies::Keep).map(|loaded| loaded.document)
}

fn read_document_with(path: &Path, bodies: Bodies) -> Result<LoadedDocument, String> {
    let file = File::open(path).map_err(|error| {
        ui_text!(
            "无法打开数据文档: {error}",
            "Could not open the settings file: {error}"
        )
    })?;
    if file
        .metadata()
        .map_err(|error| {
            ui_text!(
                "无法读取数据文档元数据: {error}",
                "Could not read the settings file's details: {error}"
            )
        })?
        .len()
        > MAX_DOCUMENT_BYTES as u64
    {
        return Err(document_too_large());
    }
    // Read whole, then parsed: `from_reader` on a bare `File` reads it a byte at a time, one system call each.
    let mut bytes = Vec::new();
    std::io::Read::read_to_end(&mut &file, &mut bytes).map_err(|error| {
        ui_text!(
            "无法读取数据文档: {error}",
            "Could not read the settings file: {error}"
        )
    })?;
    let mut value: serde_json::Value =
        serde_json::from_slice(&bytes).map_err(document_json_invalid)?;
    drop(bytes);
    let original_schema = value
        .get("schemaVersion")
        .and_then(serde_json::Value::as_u64)
        .and_then(|version| u32::try_from(version).ok())
        .unwrap_or_default();
    if original_schema > SCHEMA_VERSION {
        return Err(ui_text!(
            "数据由更新版本写入（schema {original_schema}），当前仅支持 schema {SCHEMA_VERSION}",
            "A newer version of Korat wrote these settings (schema {original_schema}); this version reads only schema {SCHEMA_VERSION}"
        ));
    }
    // The accepted older formats differ only by additions: schema 1 lacks a
    // host-owned SQLite fork-intent table, schema 2 lacks the model
    // `promptCache` key, which `migrate_persisted_models` fills with its
    // default below, schema 3 lacks the `tool_append` / `system_append`
    // capabilities, schema 4 the `async_tools` one and schema 5 the
    // `native_compaction` one (and native compaction's settings, which load
    // with their defaults), each declared once below from what Korat knows.
    // Their anchor configuration remains unchanged, so preserve it in place.
    if (1..=5).contains(&original_schema) {
        value["schemaVersion"] = serde_json::json!(SCHEMA_VERSION);
        declare_known_protocol_capabilities(&mut value, original_schema);
    } else if original_schema < SCHEMA_VERSION {
        return Err(ui_text!(
            "数据由旧版 schema {original_schema} 写入，历史迁移已在未发布阶段删除，当前仅支持 schema {SCHEMA_VERSION}",
            "A pre-release version of Korat wrote these settings (schema {original_schema}), which this version can no longer read; it reads only schema {SCHEMA_VERSION}"
        ));
    }
    // Runs before the anchor is parsed, unconditionally: neither `ReasoningContent`
    // nor `ModelCapability` can still read every value older archives wrote, and a
    // retired capability slug fails the whole document rather than one field.
    migrate_persisted_models(&mut value);
    // Plan mode used to be a security level; presets and a workspace's last
    // settings may still say so.
    crate::model::migrate_legacy_plan_level(&mut value);
    let mut loaded = assemble_layout(path, value, bodies)?;
    let document = &mut loaded.document;
    canonicalize_temporary_workspace(document);
    canonicalize_provider_model_ids(document);

    // Bodies were checked one by one as the scan read them; this pass checks
    // what every conversation keeps, after the document-level shaping above.
    isolate_invalid_loaded_conversations(document);
    canonicalize_draft_conversations(document);
    let migrated = match path.parent() {
        Some(app_data) => migrate_loaded_settings(document, app_data),
        None => Vec::new(),
    };
    validate_shape(document)?;
    if !migrated.is_empty() {
        match crate::conversation_store::store_for(path) {
            Ok(store) => persist_migrated_settings(&store, &migrated),
            Err(error) => eprintln!("Could not open the conversation store ({error}); the migrated conversation settings are written back on the next load"),
        }
    }
    loaded.retain_present();
    prime_layout_write_cache(path);
    Ok(loaded)
}

/// Translates what conversations, presets and remembered settings were last
/// written with into what this build reads — hook ids that hashed a
/// handler's position (`capabilities::migrate_legacy_hook_ids`), roles kept in
/// settings before roles were files
/// (`agent_roles::migrate_legacy_agent_definitions`), the built-in roles
/// earlier builds shipped (`agent_roles::drop_retired_builtin_roles`) — and
/// returns each
/// conversation whose settings changed, by id, with its settings as they are
/// now, for [`persist_migrated_settings`].
fn migrate_loaded_settings(
    document: &mut AppDocument,
    app_data: &Path,
) -> Vec<(String, crate::model::ConversationSettings)> {
    // Only the three fields the translations touch, which is cheap enough to
    // take on every load: they only ever rewrite the two id lists and only
    // ever shorten the legacy list.
    let fields = |settings: &crate::model::ConversationSettings| {
        (
            settings.hook_ids.clone(),
            settings.agent_ids.clone(),
            settings.agent_definitions.len(),
        )
    };
    let before = document
        .workspaces
        .iter()
        .flat_map(|workspace| workspace.conversations.iter())
        .map(|conversation| (conversation.id.clone(), fields(&conversation.settings)))
        .collect::<HashMap<_, _>>();
    crate::capabilities::migrate_legacy_hook_ids(document, app_data);
    crate::agent_roles::migrate_legacy_agent_definitions(
        document,
        app_data,
        crate::agent_roles::user_agents_dir(app_data).as_deref(),
    );
    crate::agent_roles::drop_retired_builtin_roles(document);
    document
        .workspaces
        .iter()
        .flat_map(|workspace| workspace.conversations.iter())
        .filter(|conversation| {
            before
                .get(&conversation.id)
                .is_some_and(|was| *was != fields(&conversation.settings))
        })
        .map(|conversation| (conversation.id.clone(), conversation.settings.clone()))
        .collect()
}

/// Writes the settings [`migrate_loaded_settings`] translated back to the
/// conversation store, so each row is translated once.
///
/// The translations change only the document they run on, and the store is
/// what other paths read a conversation from: a workspace re-read after a
/// reorder, a fork or a handoff copying its source. Left untranslated there,
/// a row would bring its legacy role list back and lose its selected role
/// ids — or, translated again on the next start, select a role the user had
/// deselected since. Writing them back ends that; with nothing left to
/// translate, the next load writes nothing. A write that fails is logged and
/// tried again on the next load, which still finds the row untranslated.
fn persist_migrated_settings(
    store: &crate::conversation_store::ConversationStore,
    migrated: &[(String, crate::model::ConversationSettings)],
) {
    for (conversation_id, settings) in migrated {
        if let Err(error) = store.put_conversation_settings(conversation_id, settings) {
            eprintln!("Could not write the migrated settings of conversation {conversation_id} back to the store; retrying on the next load: {error}");
        }
    }
    // Which roles a conversation offers is authority, stored durably before
    // it is relied on, as every other write of it is.
    if let Err(error) = store.flush_durable() {
        eprintln!("Could not write the migrated conversation settings: {error}");
    }
}

/// Hands the sandbox each conversation had on to the workspaces it works in.
///
/// The sandbox was a setting of each conversation; it is a setting of each
/// workspace now. A conversation that had it on gives a copy to every
/// workspace it works in — its project's, then those it attached — that has
/// no sandbox entry yet, so commands that ran confined stay confined. Where
/// two conversations disagree the first one read wins; either is a sandbox. A
/// temporary project has no workspace to hold one, so its conversations'
/// sandboxes end here.
///
/// Each conversation's copy is cleared in memory and never written back, but
/// its stored settings keep the old key until the conversation is next
/// written, so this runs on every start. It only fills entries that are
/// missing — and the settings page records "off" as an entry, not as none —
/// so a workspace whose sandbox has been decided is never given another.
/// Returns whether any workspace was given one.
fn lift_conversation_sandboxes(document: &mut AppDocument) -> bool {
    let sandboxes = &mut document.assets.execution_environments.sandboxes;
    let mut lifted = false;
    for project in &mut document.workspaces {
        let directory = project.kind == WorkspaceKind::Directory;
        let registered: Vec<crate::model::AttachedWorkspace> =
            std::iter::once(crate::model::AttachedWorkspace {
                machine: project.machine.clone(),
                path: project.path.clone(),
            })
            .chain(project.member_workspaces().iter().cloned())
            .collect();
        for conversation in &mut project.conversations {
            let sandbox = std::mem::take(&mut conversation.settings.legacy_sandbox);
            // An invalid copy would fail the next save of the whole document.
            if !directory || !sandbox.enabled || validate_sandbox_settings("", &sandbox).is_err() {
                continue;
            }
            for workspace in registered
                .iter()
                .cloned()
                .chain(conversation.effective_attached_workspaces())
            {
                let key = crate::run_environment::workspace_env_key(
                    workspace.machine.as_ref(),
                    &workspace.path,
                );
                if !valid_workspace_key(&key)
                    || sandboxes.contains_key(&key)
                    || sandboxes.len() >= MAX_WORKSPACE_TABLES
                {
                    continue;
                }
                sandboxes.insert(key, sandbox.clone());
                lifted = true;
            }
        }
    }
    lifted
}

fn canonicalize_temporary_workspace(document: &mut AppDocument) {
    let mut migrated_conversations = Vec::new();
    document.workspaces.retain_mut(|workspace| {
        let retired = workspace.kind == WorkspaceKind::Unsupported
            || (workspace.id.starts_with("__") && workspace.id != TEMPORARY_WORKSPACE_ID);
        if retired {
            migrated_conversations.append(&mut workspace.conversations);
        }
        !retired
    });

    let temporary_index = document
        .workspaces
        .iter()
        .position(|workspace| workspace.id == TEMPORARY_WORKSPACE_ID);

    if temporary_index.is_none() {
        document.workspaces.push(Workspace {
            id: TEMPORARY_WORKSPACE_ID.into(),
            name: "临时工作区".into(),
            kind: WorkspaceKind::Temporary,
            path: String::new(),
            machine: None,
            additional_workspaces: Vec::new(),
            created_at: Utc::now().to_rfc3339(),
            default_conversation_preset_id: String::new(),
            last_conversation_settings: None,
            default_conversation_template_id: None,
            last_conversation_template_id: String::new(),
            draft_conversation: None,
            conversations: Vec::new(),
        });
    }

    let temporary = document
        .workspaces
        .iter_mut()
        .find(|workspace| workspace.id == TEMPORARY_WORKSPACE_ID)
        .expect("temporary workspace is inserted above");
    temporary.name = "临时工作区".into();
    temporary.kind = WorkspaceKind::Temporary;
    temporary.path.clear();
    temporary.conversations.append(&mut migrated_conversations);
}

/// Test-only convenience: production code writes conversations through the
/// conversation commands (`crate::conversations`) and the anchor through the
/// document store. This helper does both in one call so a test can assert a
/// full round trip without standing up the command layer.
/// Test-only convenience: production code writes conversations through the
/// conversation commands (`crate::conversations`) and the anchor through the
/// document store. This helper does both in one call so a test can assert a
/// full round trip without standing up the command layer.
#[cfg(test)]
fn save_all(path: &Path, document: &AppDocument) -> Result<(), String> {
    let store = crate::conversation_store::store_for(path)?;
    let live = document
        .workspaces
        .iter()
        .flat_map(|workspace| workspace.conversations.iter())
        .map(|conversation| conversation.id.clone())
        .collect::<HashSet<_>>();
    for (id, _) in store.conversation_workspaces()? {
        if !live.contains(&id) {
            store.delete_conversation(&id)?;
        }
    }
    seed_conversations(&store, document)?;
    save_unchecked(path, document)
}

#[cfg(test)]
pub fn validate_and_save(
    path: &Path,
    previous: &AppDocument,
    document: &AppDocument,
    state: &AppState,
) -> Result<(), String> {
    save_all(path, document)?;
    let store = crate::conversation_store::store_for(path)?;
    // Read back the just-seeded conversations as the authoritative baseline.
    let mut authority = previous.clone();
    for workspace in &mut authority.workspaces {
        workspace.conversations = store.workspace_conversations(&workspace.id)?.into_iter().map(Into::into).collect();
    }
    let canonical = prepare_save_transition(&authority, document, state)?;
    save_unchecked(path, &canonical)?;
    Ok(())
}

/// Read-only validation helper for the transition tests below. Production
/// lifecycle code validates a conversation at its own write command
/// (`crate::conversations`) and the configuration domains here; this helper
/// runs both against one proposed document so a test can assert either.
#[cfg(test)]
pub fn validate_save_transition(
    previous: &AppDocument,
    document: &AppDocument,
    state: &AppState,
) -> Result<AppDocument, String> {
    let mut proposal = document.clone();
    for index in 0..proposal.workspaces.len() {
        let workspace_id = proposal.workspaces[index].id.clone();
        let mut conversations = std::mem::take(&mut proposal.workspaces[index].conversations);
        for conversation in &mut conversations {
            validate_incoming_conversation(previous, &workspace_id, conversation, None, state)?;
        }
        proposal.workspaces[index].conversations = conversations;
    }
    let mut canonical = prepare_save_transition(previous, &proposal, state)?;
    // Return the individually validated proposal for this test helper.
    for workspace in &mut canonical.workspaces {
        if let Some(proposed) = proposal
            .workspaces
            .iter()
            .find(|candidate| candidate.id == workspace.id)
        {
            workspace.conversations = proposed.conversations.clone();
        }
    }
    Ok(canonical)
}

pub(crate) fn prepare_save_transition(
    previous: &AppDocument,
    document: &AppDocument,
    state: &AppState,
) -> Result<AppDocument, String> {
    let mut canonical = document.clone();
    canonicalize_provider_model_ids(&mut canonical);
    canonicalize_temporary_workspace(&mut canonical);

    // Conversation bodies are host-authoritative; retain only renderer-owned configuration.
    adopt_authoritative_conversations(previous, &mut canonical);
    // The built-in preset is the host's, not the renderer's.
    keep_builtin_preset(previous, &mut canonical);
    // Legacy role lists are migration input, never the renderer's to write.
    keep_committed_legacy_agent_definitions(previous, &mut canonical);
    canonicalize_draft_conversations(&mut canonical);
    validate_shape(&canonical)?;
    validate_workspace_authorizations(previous, &canonical, state)?;
    Ok(canonical)
}

/// Uses host-authoritative conversation bodies to prevent stale renderer snapshots from overwriting output.
fn adopt_authoritative_conversations(previous: &AppDocument, canonical: &mut AppDocument) {
    let authoritative = previous
        .workspaces
        .iter()
        .map(|workspace| (workspace.id.as_str(), &workspace.conversations))
        .collect::<HashMap<_, _>>();
    for workspace in &mut canonical.workspaces {
        workspace.conversations = authoritative
            .get(workspace.id.as_str())
            .map(|conversations| (*conversations).clone())
            .unwrap_or_default();
    }
    drop_retired_enabled_tools(canonical);
}

/// Keeps each project's stored new-task draft from failing the document it rides in.
///
/// A draft is disposable, unlike a conversation: retired tool names leave it the
/// way they leave conversations, and a draft that still does not validate is
/// discarded rather than making the whole document unloadable or unsaveable.
fn canonicalize_draft_conversations(document: &mut AppDocument) {
    let tool_names = document
        .tools
        .iter()
        .map(|tool| tool.name.as_str())
        .collect::<HashSet<_>>();
    for workspace in &mut document.workspaces {
        let Some(draft) = workspace.draft_conversation.as_mut() else {
            continue;
        };
        let mut seen = HashSet::new();
        draft
            .settings
            .enabled_tools
            .retain(|name| tool_names.contains(name.as_str()) && seen.insert(name.clone()));
        let invalid = draft.preset_id.len() > 128
            || validate_conversation_settings_shape("", &draft.settings, &tool_names).is_err();
        if invalid {
            workspace.draft_conversation = None;
        }
    }
}

/// Drops enabled-tool names that no longer exist in the catalog so archived conversations remain writable.
fn drop_retired_enabled_tools(canonical: &mut AppDocument) {
    let tool_names = canonical
        .tools
        .iter()
        .map(|tool| tool.name.clone())
        .collect::<HashSet<_>>();
    for workspace in &mut canonical.workspaces {
        for conversation in &mut workspace.conversations {
            conversation
                .settings
                .enabled_tools
                .retain(|name| tool_names.contains(name));
        }
    }
}

/// Puts this build's tool catalog in place of the one the file holds, and takes
/// the names this build does not have out of the enabled lists the anchor
/// keeps: the presets', and each workspace's remembered settings and unsent
/// draft. Returns whether anything changed.
///
/// The file only keeps a copy of the catalog, and nothing else brings a build's
/// own into it, so whichever build wrote the folder last decides what it says:
/// an older or newer Korat, or another app built from this code that was
/// pointed at this folder. Left as it is, the tools such a build named show
/// here while this build's own are gone, and so are the conversations that
/// enable them, which fail the load check (`validate_loaded_conversation`)
/// against a list without their tools. [`assemble_layout`] runs this before
/// any conversation is read, so each is checked against the adopted catalog.
fn adopt_tool_catalog(document: &mut AppDocument) -> bool {
    let catalog = crate::catalog::tool_catalog();
    if document.tools == catalog {
        return false;
    }
    let known = catalog
        .iter()
        .map(|tool| tool.name.clone())
        .collect::<HashSet<_>>();
    document.tools = catalog;
    let keep = |names: &mut Vec<String>| names.retain(|name| known.contains(name));
    for preset in &mut document.presets.conversation_presets {
        keep(&mut preset.settings.enabled_tools);
    }
    for workspace in &mut document.workspaces {
        if let Some(settings) = workspace.last_conversation_settings.as_mut() {
            keep(&mut settings.enabled_tools);
        }
        if let Some(draft) = workspace.draft_conversation.as_mut() {
            keep(&mut draft.settings.enabled_tools);
        }
    }
    true
}

/// Rewrites every persisted model into a shape the current enums can parse.
///
/// Two model vocabularies shrank, and they fail differently on read:
///
/// - `reasoningContent` used to be optional with an `auto` variant that a request
///   resolved by provider family. Both are gone, so an archive that omits the key
///   — or still carries `"auto"` — would otherwise load as plaintext and silently
///   change what Responses-family models put on the wire.
/// - `capabilities` used to carry eight slugs and now carries one. A retired slug
///   is an unknown enum *variant*, not an unknown field, so serde rejects the whole
///   document rather than skipping the entry — every pre-existing profile would be
///   quarantined and rebuilt empty.
/// - `familySettings` used to accept `claude_executable`, the path to the user's
///   own Claude Code. Korat now ships that executable, and the retired key is an
///   unknown variant in a map *key*, which fails the document just as hard.
///
/// A third key, `promptCache`, is newer than schema 2 and defaults on: an archive
/// that omits it, or carries a non-boolean, is made concrete here so the saved
/// document always spells the attribute out.
///
/// This runs on the raw JSON because the enums can no longer parse the retired
/// values, on every load rather than on a schema-version edge, and rewrites
/// nothing that already holds a surviving value.
fn migrate_persisted_models(value: &mut serde_json::Value) {
    let Some(providers) = value
        .pointer_mut("/assets/apiProviders")
        .and_then(serde_json::Value::as_array_mut)
    else {
        return;
    };
    for provider in providers {
        // `claude_executable` is retired: Korat ships the Claude Code build the
        // `claude_agent` family drives, so there is no path for the user to name.
        // A retired setting is an unknown enum *variant* in the key position of
        // `BTreeMap<FamilySetting, String>`, so serde rejects the whole document
        // rather than skipping the entry — every archive that ever showed that
        // field would be quarantined. Ask serde which keys still exist rather
        // than naming the survivors here.
        if let Some(settings) = provider
            .get_mut("familySettings")
            .and_then(serde_json::Value::as_object_mut)
        {
            settings.retain(|name, _| {
                serde_json::from_value::<crate::model::FamilySetting>(serde_json::Value::String(
                    name.clone(),
                ))
                .is_ok()
            });
        }
        // Single source of truth for which families return ciphertext.
        let encrypted = provider
            .get("family")
            .cloned()
            .and_then(|family| serde_json::from_value::<crate::model::ProviderFamily>(family).ok())
            .is_some_and(crate::model::ProviderFamily::reasoning_content_takes_effect);
        let Some(models) = provider
            .get_mut("models")
            .and_then(serde_json::Value::as_array_mut)
        else {
            continue;
        };
        for model in models {
            let Some(model) = model.as_object_mut() else {
                continue;
            };
            // Ask serde which slugs still exist rather than naming the survivors
            // here, so a later catalog change cannot leave this filter behind.
            if let Some(capabilities) = model
                .get_mut("capabilities")
                .and_then(serde_json::Value::as_array_mut)
            {
                capabilities.retain(|capability| {
                    serde_json::from_value::<crate::model::ModelCapability>(capability.clone())
                        .is_ok()
                });
            }
            if !matches!(
                model
                    .get("reasoningContent")
                    .and_then(serde_json::Value::as_str),
                Some("plaintext" | "encrypted")
            ) {
                let resolved = if encrypted { "encrypted" } else { "plaintext" };
                model.insert("reasoningContent".into(), serde_json::json!(resolved));
            }
            if !model
                .get("promptCache")
                .is_some_and(serde_json::Value::is_boolean)
            {
                model.insert("promptCache".into(), serde_json::json!(true));
            }
        }
    }
}

/// Declares the protocol capabilities a document written at `original_schema`
/// predates on its models — `tool_append` / `system_append` before schema 4,
/// `async_tools` before schema 5, `native_compaction` before schema 6 — from
/// what Korat knows of each model at its
/// provider's endpoint: what a fetch of the model would declare today
/// (`model_discovery::known_protocol_capabilities`). A model Korat does not
/// know, a relay's above all, declares none until the user ticks them.
///
/// Once, at the schema edge: after that the declaration is the model's, and
/// a capability the user took off stays off.
fn declare_known_protocol_capabilities(value: &mut serde_json::Value, original_schema: u32) {
    let Some(providers) = value
        .pointer_mut("/assets/apiProviders")
        .and_then(serde_json::Value::as_array_mut)
    else {
        return;
    };
    for provider in providers {
        let Some(family) = provider
            .get("family")
            .cloned()
            .and_then(|family| serde_json::from_value::<crate::model::ProviderFamily>(family).ok())
        else {
            continue;
        };
        let base_url = provider
            .get("baseUrl")
            .and_then(serde_json::Value::as_str)
            .unwrap_or_default()
            .to_owned();
        let Some(models) = provider
            .get_mut("models")
            .and_then(serde_json::Value::as_array_mut)
        else {
            continue;
        };
        for model in models.iter_mut().filter_map(serde_json::Value::as_object_mut) {
            let Some(id) = model.get("id").and_then(serde_json::Value::as_str) else {
                continue;
            };
            let appends = original_schema < 4;
            let tool = appends && crate::tool_append::known(family, &base_url, id) == Some(true);
            let system = appends && crate::system_append::known(family, &base_url, id) == Some(true);
            let asynchronous = original_schema < 5
                && crate::async_tools::known(family, &base_url, id) == Some(true);
            let compacting = crate::native_compaction::known(family, &base_url, id) == Some(true);
            let declared = [
                (tool, "tool_append"),
                (system, "system_append"),
                (asynchronous, "async_tools"),
                (compacting, "native_compaction"),
            ]
            .into_iter()
            .filter_map(|(known, slug)| known.then_some(slug))
            .collect::<Vec<_>>();
            if declared.is_empty() {
                continue;
            }
            let capabilities = model
                .entry("capabilities")
                .or_insert_with(|| serde_json::json!([]));
            let Some(capabilities) = capabilities.as_array_mut() else {
                continue;
            };
            for slug in declared {
                if !capabilities.iter().any(|existing| existing == slug) {
                    capabilities.push(serde_json::json!(slug));
                }
            }
        }
    }
}

fn canonicalize_provider_model_ids(document: &mut AppDocument) {
    document.global_settings.active_provider_id = document
        .global_settings
        .active_provider_id
        .take()
        .map(|id| id.trim().to_owned());
    for provider in &mut document.assets.api_providers {
        provider.id = provider.id.trim().to_owned();
        provider.active_model_id = provider
            .active_model_id
            .take()
            .map(|id| id.trim().to_owned());
        for model in &mut provider.models {
            model.id = model.id.trim().to_owned();
        }
    }
}

fn validate_workspace_authorizations(
    previous: &AppDocument,
    document: &AppDocument,
    state: &AppState,
) -> Result<(), String> {
    // A workspace's identity is its machine and its path: one machine's
    // `/srv/app` is not another's, and a remote path spelled like a local one
    // must not be read as the local grant.
    //
    // Every directory a previous project held counts as held — its workspace 1
    // and its further workspaces alike — so reordering a project's workspaces,
    // or moving one from one project to another, is not read as a new grant.
    let previous_directories = previous
        .workspaces
        .iter()
        .filter(|workspace| workspace.kind == WorkspaceKind::Directory)
        .flat_map(project_directories)
        .collect::<Vec<_>>();
    let previous_exact = previous_directories
        .iter()
        .map(|(machine, path)| (crate::run_environment::env_key(*machine), *path))
        .collect::<HashSet<_>>();
    // Only local directories have a canonical form this host can compute, and
    // only a proposal that misses `previous_exact` ever needs one.
    let previous_canonical = LazyCanonicalKeys::new(
        previous_directories
            .iter()
            .filter(|(machine, _)| machine.is_none())
            .map(|(_, path)| *path)
            .collect(),
    );
    let previous_by_id = previous
        .workspaces
        .iter()
        .map(|workspace| (workspace.id.as_str(), workspace))
        .collect::<HashMap<_, _>>();
    let previous_machine_by_id = previous
        .workspaces
        .iter()
        .filter(|workspace| workspace.kind == WorkspaceKind::Directory)
        .filter_map(|workspace| {
            workspace
                .machine
                .as_ref()
                .map(|machine| (workspace.id.as_str(), machine))
        })
        .collect::<HashMap<_, _>>();

    for workspace in &document.workspaces {
        if workspace.kind != WorkspaceKind::Directory {
            continue;
        }
        authorize_project_directory(
            workspace.machine.as_ref(),
            &workspace.path,
            &previous_exact,
            &previous_canonical,
            state,
        )
        .map_err(|error| {
            // The same workspace stood on another machine a moment ago and
            // now claims to be local at the same spelling: a load path
            // dropped `machine`, not a user re-picking a directory. Say so.
            // The local check that just failed would otherwise explain it
            // as a POSIX path not being "absolute" on Windows.
            match (
                &workspace.machine,
                previous_machine_by_id.get(workspace.id.as_str()),
            ) {
                (None, Some(machine)) => format!(
                    "Workspace {} is on another machine ({}), but this commit has no machine field; the host cannot treat {} as a local directory: {error}",
                    workspace.id,
                    crate::run_environment::env_key(Some(machine)),
                    workspace.path
                ),
                _ => format!("Workspace {} is not authorized: {error}", workspace.id),
            }
        })?;
        for (offset, member) in workspace.additional_workspaces.iter().enumerate() {
            let position = offset + 2;
            authorize_project_directory(
                member.machine.as_ref(),
                &member.path,
                &previous_exact,
                &previous_canonical,
                state,
            )
            .map_err(|error| {
                // The same rule as workspace 1: a member that was on another
                // machine at this spelling and now claims to be local lost its
                // `machine` on the way here.
                let dropped_machine = member
                    .machine
                    .is_none()
                    .then(|| previous_by_id.get(workspace.id.as_str()))
                    .flatten()
                    .and_then(|held| {
                        held.additional_workspaces.iter().find_map(|existing| {
                            (existing.path == member.path)
                                .then_some(existing.machine.as_ref())
                                .flatten()
                        })
                    });
                match dropped_machine {
                    Some(machine) => format!(
                        "Workspace {position} ({1}) of project {0} is on another machine ({2}), but this commit has no machine field; the host cannot treat it as a local directory: {error}",
                        workspace.id,
                        member.path,
                        crate::run_environment::env_key(Some(machine))
                    ),
                    None => format!(
                        "Workspace {position} ({1}) of project {0} is not authorized: {error}",
                        workspace.id, member.path
                    ),
                }
            })?;
        }
        reject_duplicate_project_workspaces(workspace)?;
    }

    validate_additional_directory_authorizations(previous, document, state)?;

    Ok(())
}

/// A project's directories in workspace order — workspace 1, then its further
/// workspaces — each as the machine it is on and the path recorded there.
fn project_directories(workspace: &Workspace) -> Vec<(Option<&crate::model::RunTarget>, &str)> {
    std::iter::once((workspace.machine.as_ref(), workspace.path.as_str()))
        .chain(
            workspace
                .additional_workspaces
                .iter()
                .map(|member| (member.machine.as_ref(), member.path.as_str())),
        )
        .collect()
}

/// The canonical keys of some held local directories, resolved on first use.
///
/// Resolving a path touches it, and every save walks every project and every
/// conversation, not only the one being edited. On macOS a touch under Desktop,
/// Documents, Downloads, iCloud Drive or a removable or network volume raises a
/// privacy prompt (again after every rebuild of an ad-hoc signed build), and a
/// disconnected network share can stall the save. An unchanged directory is
/// always re-proposed at the spelling it was held at, so the exact-text check
/// answers it without the filesystem; the keys are needed only when a proposal
/// misses that check, and then they are the same set an eager build would give.
///
/// The caller passes local paths only: a directory on another machine has no
/// canonical form on this one.
struct LazyCanonicalKeys<'a> {
    paths: Vec<&'a str>,
    keys: std::cell::OnceCell<HashSet<String>>,
}

impl<'a> LazyCanonicalKeys<'a> {
    fn new(paths: Vec<&'a str>) -> Self {
        Self {
            paths,
            keys: std::cell::OnceCell::new(),
        }
    }

    fn contains(&self, key: &str) -> bool {
        self.keys
            .get_or_init(|| {
                self.paths
                    .iter()
                    .filter_map(|path| AppState::workspace_key(Path::new(path)))
                    .collect()
            })
            .contains(key)
    }

    /// Whether the held paths have been resolved yet — what the tests check to
    /// show an exact match never reached the filesystem.
    #[cfg(test)]
    fn is_resolved(&self) -> bool {
        self.keys.get().is_some()
    }
}

/// Whether one directory may stand in a project: the previous document already
/// held it, or a picker of the host's own returned it in this session.
///
/// A local directory is compared by canonical key as well as by literal text, so
/// re-proposing one spelled differently is not read as a new grant. A directory
/// on another machine has no canonical form this host can compute, so its grant
/// is the machine plus the exact text the remote browser returned — the same
/// rule attached workspaces follow. The error is the picker check's own; the
/// caller says which workspace it was about.
///
/// The checks run cheapest first: the literal text, which needs no filesystem,
/// then the canonical key, which resolves the proposed path and, only if that
/// succeeds, the held ones.
fn authorize_project_directory(
    machine: Option<&crate::model::RunTarget>,
    path: &str,
    held_exact: &HashSet<(String, &str)>,
    held_canonical: &LazyCanonicalKeys<'_>,
    state: &AppState,
) -> Result<(), String> {
    let machine_key = crate::run_environment::env_key(machine);
    if held_exact.contains(&(machine_key.clone(), path)) {
        return Ok(());
    }
    if machine.is_some() {
        return state.require_remote_workspace_authorization(&machine_key, path);
    }
    if AppState::workspace_key(Path::new(path)).is_some_and(|key| held_canonical.contains(&key)) {
        return Ok(());
    }
    state.require_workspace_authorization(Path::new(path))
}

/// Refuses a project that lists one directory twice, workspace 1 included.
///
/// Two numbers for one directory would give the model two addresses for the
/// same files and make "which workspace is this" ambiguous in every path it is
/// shown. Local directories are compared by canonical key when the directory
/// resolves — two spellings of one checkout are one workspace — and by exact
/// text otherwise; a remote directory can only be compared by the machine and
/// the exact text, since only that machine can resolve its own paths.
///
/// A project with fewer than two local directories is not resolved at all: one
/// canonical key has nothing to collide with, so the answer is known without
/// touching the filesystem — which, run on every save for every project, would
/// otherwise reach into each one (see [`LazyCanonicalKeys`] for what that costs
/// on macOS).
fn reject_duplicate_project_workspaces(workspace: &Workspace) -> Result<(), String> {
    let directories = project_directories(workspace);
    let compare_canonical = directories
        .iter()
        .filter(|(machine, _)| machine.is_none())
        .count()
        > 1;
    let mut seen_exact = HashSet::new();
    let mut seen_canonical = HashSet::new();
    for (offset, (machine, path)) in directories.into_iter().enumerate() {
        let duplicate_text =
            !seen_exact.insert((crate::run_environment::env_key(machine), path.to_owned()));
        let duplicate_directory = compare_canonical
            && machine.is_none()
            && AppState::workspace_key(Path::new(path))
                .is_some_and(|key| !seen_canonical.insert(key));
        if duplicate_text || duplicate_directory {
            return Err(format!(
                "In project {}, workspace {} is the same directory as an earlier one: {path}",
                workspace.id,
                offset + 1
            ));
        }
    }
    Ok(())
}

/// Applies the workspace rule to the extra directories every conversation in the
/// document may work in.
fn validate_additional_directory_authorizations(
    previous: &AppDocument,
    document: &AppDocument,
    state: &AppState,
) -> Result<(), String> {
    let mut previous_by_id: HashMap<&str, &Conversation> = HashMap::new();
    for workspace in &previous.workspaces {
        for conversation in &workspace.conversations {
            previous_by_id.insert(conversation.id.as_str(), conversation);
        }
    }
    let held_worktrees = previous_by_id
        .values()
        .flat_map(|conversation| conversation.worktrees.iter())
        .collect::<Vec<_>>();
    for workspace in &document.workspaces {
        for conversation in &workspace.conversations {
            validate_additional_directories(
                conversation,
                previous_by_id.get(conversation.id.as_str()).copied(),
                state,
            )?;
            validate_worktree_records(
                conversation,
                previous_by_id.get(conversation.id.as_str()).copied(),
                &held_worktrees,
                state,
            )?;
        }
    }
    Ok(())
}

/// The number of workspaces one conversation may attach. It exists so a
/// malfunctioning renderer cannot grow the list without bound; the composer's
/// own chip row stops being readable long before this, and the number is also
/// the address space the model is given, which has to stay readable at a glance.
pub(crate) const MAX_ADDITIONAL_DIRECTORIES: usize = 32;

/// The most workspaces one project may hold, workspace 1 included (so fifteen
/// further ones). Every conversation in the project addresses all of them
/// before its own attached workspaces, so the bound keeps the shared prefix of
/// every conversation's numbered list short enough to read at a glance.
pub(crate) const MAX_PROJECT_WORKSPACES: usize = 16;

/// Holds one conversation's attached workspaces to the workspace rule.
///
/// They widen that conversation's reach exactly as its own workspace does, so
/// they are held to the same standard: an entry the renderer proposes is
/// accepted only if the conversation already had it, or if a picker of the
/// host's own returned it in this session — the native dialog for a directory
/// on this machine, the remote browser for one on another.
///
/// A local entry is compared by canonical key as well as by literal text, so
/// re-proposing a directory spelled differently is not read as a new grant. A
/// remote entry has no canonical form the host can compute — only that machine
/// can resolve its own paths — so its identity is the machine and the exact
/// text the browser returned.
pub(crate) fn validate_additional_directories(
    conversation: &Conversation,
    previous: Option<&Conversation>,
    state: &AppState,
) -> Result<(), String> {
    let proposed = conversation.effective_attached_workspaces();
    if proposed.len() > MAX_ADDITIONAL_DIRECTORIES {
        return Err(format!(
            "Conversation {} has more than {MAX_ADDITIONAL_DIRECTORIES} workspaces",
            conversation.id
        ));
    }
    let held = previous
        .map(Conversation::effective_attached_workspaces)
        .unwrap_or_default();
    // Resolved only for a local entry the exact comparison below misses: this
    // runs for every conversation on every save.
    let held_keys = LazyCanonicalKeys::new(
        held.iter()
            .filter(|workspace| workspace.machine.is_none())
            .map(|workspace| workspace.path.as_str())
            .collect(),
    );
    for workspace in &proposed {
        if held.iter().any(|existing| existing == workspace) {
            continue;
        }
        let Some(machine) = &workspace.machine else {
            if AppState::workspace_key(Path::new(&workspace.path))
                .is_some_and(|key| held_keys.contains(&key))
            {
                continue;
            }
            state
                .require_workspace_authorization(Path::new(&workspace.path))
                .map_err(|error| {
                    let dropped_machine = held.iter().find_map(|existing| {
                        (existing.path == workspace.path)
                            .then_some(existing.machine.as_ref())
                            .flatten()
                    });
                    match dropped_machine {
                        Some(machine) => format!(
                            "For conversation {}, workspace {} is on another machine ({}), but this commit has no machine field; the host cannot treat it as a local directory: {error}",
                            conversation.id,
                            workspace.path,
                            crate::run_environment::env_key(Some(machine))
                        ),
                        None => format!("The workspace of conversation {} is not authorized: {error}", conversation.id),
                    }
                })?;
            continue;
        };
        state
            .require_remote_workspace_authorization(
                &crate::run_environment::env_key(Some(machine)),
                &workspace.path,
            )
            .map_err(|error| format!("The workspace of conversation {} is not authorized: {error}", conversation.id))?;
    }
    Ok(())
}

/// Refuses a worktree record the host did not make.
///
/// A record is where the conversation's tools run in place of the workspace it
/// names, so writing one is as good as granting a directory: a record whose
/// path is anything but a worktree `create_conversation_worktree` checked out
/// in this process — which authorizes it, on its machine — is refused, unless
/// a conversation of the previous document already held that exact record. A
/// fork shares its source's worktree that way: the record grants it nothing
/// the source did not already have.
pub(crate) fn validate_worktree_records(
    conversation: &Conversation,
    previous: Option<&Conversation>,
    held_elsewhere: &[&crate::model::ConversationWorktree],
    state: &AppState,
) -> Result<(), String> {
    if conversation.worktrees.len() > MAX_PROJECT_WORKSPACES {
        return Err(format!(
            "Conversation {} has more than {MAX_PROJECT_WORKSPACES} isolated worktrees",
            conversation.id
        ));
    }
    let held = previous
        .map(|previous| previous.worktrees.as_slice())
        .unwrap_or_default();
    for worktree in &conversation.worktrees {
        if held.contains(worktree) || held_elsewhere.contains(&worktree) {
            continue;
        }
        let machine = worktree
            .workspace
            .as_ref()
            .and_then(|workspace| workspace.machine.as_ref());
        let authorized = match machine {
            Some(machine) => state.require_remote_workspace_authorization(
                &crate::run_environment::env_key(Some(machine)),
                &worktree.path,
            ),
            None => state.require_workspace_authorization(Path::new(&worktree.path)),
        };
        authorized.map_err(|error| {
            format!(
                "For conversation {}, the isolated worktree {} was not created by this app: {error}",
                conversation.id, worktree.path
            )
        })?;
    }
    Ok(())
}

// Anchor layout: configuration stays in the JSON anchor while the conversation store owns bodies, membership, and order.

/// Anchor representation of a workspace without conversations.
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
struct PersistedWorkspaceShell {
    id: String,
    name: String,
    #[serde(default)]
    kind: WorkspaceKind,
    path: String,
    /// Machine the directory lives on; absent is the host machine, which is what
    /// every anchor written before workspaces could be remote means.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    machine: Option<crate::model::RunTarget>,
    /// The project's workspaces after workspace 1. Absent in every anchor
    /// written before projects could hold more than one directory. This shell
    /// is rebuilt field by field in both directions, so a field left out here
    /// would be silently dropped on the next save.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    additional_workspaces: Vec<crate::model::AttachedWorkspace>,
    created_at: String,
    #[serde(default)]
    default_conversation_preset_id: String,
    #[serde(default)]
    last_conversation_settings: Option<ConversationSettings>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    default_conversation_template_id: Option<String>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    last_conversation_template_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    draft_conversation: Option<crate::model::DraftConversationSnapshot>,
}

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
struct PersistedAnchor {
    schema_version: u32,
    global_settings: crate::model::GlobalSettings,
    #[serde(default)]
    assets: crate::model::AssetLibrary,
    #[serde(default)]
    presets: crate::model::PresetLibrary,
    workspaces: Vec<PersistedWorkspaceShell>,
    tools: Vec<crate::model::ToolDescriptor>,
    capabilities: crate::model::CapabilityCatalog,
}

/// Validates the conversation ID used as both store key and filename-safe identifier.
fn validate_conversation_id(id: &str) -> Result<(), String> {
    if id.is_empty()
        || id.len() > 128
        || !id
            .chars()
            .all(|ch| ch.is_ascii_lowercase() || ch.is_ascii_digit() || ch == '_' || ch == '-')
    {
        return Err(format!(
            "A conversation ID must be lowercase ASCII letters, digits, underscores or hyphens that can serve as a file name: {id}"
        ));
    }
    Ok(())
}

/// Assembles an in-memory document from the anchor and conversation store.
///
/// Conversations with missing workspace owners move to the temporary workspace;
/// malformed ones are isolated. Every body is read once, straight from the
/// database rather than through the shared memory pool, and handed over one at
/// a time (see [`scan_bodies`]): each is canonicalized and checked, its
/// attachment references and trailing unanswered message noted, and — with
/// [`Bodies::Discard`] — dropped before the one after next is read.
fn assemble_layout(
    path: &Path,
    value: serde_json::Value,
    bodies: Bodies,
) -> Result<LoadedDocument, String> {
    let anchor: PersistedAnchor =
        serde_json::from_value(value).map_err(document_json_invalid)?;
    let store = crate::conversation_store::store_for(path)?;

    let workspaces = anchor
        .workspaces
        .into_iter()
        .map(|shell| Workspace {
            id: shell.id,
            name: shell.name,
            kind: shell.kind,
            path: shell.path,
            machine: shell.machine,
            additional_workspaces: shell.additional_workspaces,
            created_at: shell.created_at,
            default_conversation_preset_id: shell.default_conversation_preset_id,
            last_conversation_settings: shell.last_conversation_settings,
            default_conversation_template_id: shell.default_conversation_template_id,
            last_conversation_template_id: shell.last_conversation_template_id,
            draft_conversation: shell.draft_conversation,
            conversations: Vec::new(),
        })
        .collect::<Vec<_>>();
    let mut document = AppDocument {
        schema_version: anchor.schema_version,
        global_settings: anchor.global_settings,
        assets: anchor.assets,
        presets: anchor.presets,
        workspaces,
        tools: anchor.tools,
        capabilities: anchor.capabilities,
    };
    // Before anything is checked against it: the conversations below are read
    // against this build's tools, not the ones the file names.
    let catalog_adopted = adopt_tool_catalog(&mut document);

    // Where each conversation goes: every workspace's own, in sidebar order,
    // then the ones whose workspace is gone.
    let mut placement: Vec<(String, String)> = Vec::new();
    let mut seen = HashSet::new();
    for workspace in &document.workspaces {
        match store.workspace_conversation_ids(&workspace.id) {
            Ok(ids) => {
                for id in ids {
                    seen.insert(id.clone());
                    placement.push((workspace.id.clone(), id));
                }
            }
            Err(error) => eprintln!(
                "The conversations of workspace {} could not be assembled ({error}); using an empty list this time",
                workspace.id
            ),
        }
    }
    placement.extend(unowned_conversations(&store, &mut document, &seen));

    let tool_names_owned = document
        .tools
        .iter()
        .map(|tool| tool.name.clone())
        .collect::<Vec<_>>();
    let tool_names = tool_names_owned
        .iter()
        .map(String::as_str)
        .collect::<HashSet<_>>();
    let mut refs = crate::attachment_refs::AttachmentRefs::default();
    let mut unanswered = Vec::new();
    let ids = placement
        .iter()
        .map(|(_, id)| id.clone())
        .collect::<Vec<_>>();
    scan_bodies(
        &ids,
        |id| store.conversation_from_disk(id),
        |index, read| {
            let (workspace_id, id) = &placement[index];
            let mut conversation = match read {
                Ok(Some(conversation)) => conversation,
                Ok(None) => return,
                Err(error) => {
                    eprintln!("The contents of conversation {id} could not be assembled and were skipped: {error}");
                    return;
                }
            };
            if let Err(error) = validate_loaded_conversation(&conversation, &tool_names) {
                eprintln!("Conversation {id} failed its load check ({error}) and is not assembled this time");
                return;
            }
            refs.record(&conversation);
            if matches!(conversation.contexts.last(), Some(ContextItem::User { .. })) {
                unanswered.push(id.clone());
            }
            if bodies == Bodies::Discard {
                conversation = conversation.without_body();
            }
            if let Some(workspace) = document
                .workspaces
                .iter_mut()
                .find(|workspace| &workspace.id == workspace_id)
            {
                workspace.conversations.push(conversation.into());
            }
        },
    );
    Ok(LoadedDocument {
        document,
        refs,
        unanswered,
        catalog_adopted,
    })
}

/// Hands every body to `visit` in order, one at a time, each dropped before
/// the one after next is read.
///
/// Loading has to look at every body — its shape, the attachments it names,
/// whether it ends unanswered — but nothing needs two at once. So a reader
/// thread parses the next body while `visit` works on the current one, then
/// waits on a rendezvous channel until `visit` is done and takes it: double
/// buffering. At most two bodies are alive at any moment, however many the
/// store holds, and the peak is the two largest rather than the sum of all.
/// Without a thread to spare, the same happens one body at a time.
fn scan_bodies<T: Send>(
    ids: &[String],
    load: impl Fn(&str) -> T + Sync,
    mut visit: impl FnMut(usize, T),
) {
    let load = &load;
    std::thread::scope(|scope| {
        let (sender, receiver) = std::sync::mpsc::sync_channel::<(usize, T)>(0);
        let reader = std::thread::Builder::new()
            .name("korat-body-scan".into())
            .spawn_scoped(scope, move || {
                for (index, id) in ids.iter().enumerate() {
                    if sender.send((index, load(id))).is_err() {
                        break;
                    }
                }
            });
        match reader {
            Ok(_) => {
                for (index, value) in receiver {
                    visit(index, value);
                }
            }
            Err(error) => {
                eprintln!("Could not start a thread to scan contents ({error}); reading them one by one");
                for (index, id) in ids.iter().enumerate() {
                    visit(index, load(id));
                }
            }
        }
    });
}

/// Conversations the store holds under a workspace the anchor no longer has,
/// each with the workspace it is adopted into: the one it records if that
/// still exists, else the temporary workspace. This is the channel through
/// which a rebuilt anchor finds its conversations again.
fn unowned_conversations(
    store: &crate::conversation_store::ConversationStore,
    document: &mut AppDocument,
    seen: &HashSet<String>,
) -> Vec<(String, String)> {
    let Ok(owners) = store.conversation_workspaces() else {
        return Vec::new();
    };
    let mut orphans = owners
        .into_iter()
        .filter(|(id, _)| !seen.contains(id))
        .collect::<Vec<_>>();
    if orphans.is_empty() {
        return Vec::new();
    }
    orphans.sort();
    canonicalize_temporary_workspace(document);
    orphans
        .into_iter()
        .filter_map(|(id, workspace_id)| {
            let target = if document
                .workspaces
                .iter()
                .any(|workspace| workspace.id == workspace_id)
            {
                workspace_id
            } else if document
                .workspaces
                .iter()
                .any(|workspace| workspace.id == TEMPORARY_WORKSPACE_ID)
            {
                TEMPORARY_WORKSPACE_ID.to_owned()
            } else {
                return None;
            };
            eprintln!("Conversation {id} belonged to no existing workspace and was adopted through its recorded workspace binding");
            Some((target, id))
        })
        .collect()
}

/// Marks each conversation left ending in a user message nobody answered, so
/// the next turn is not a silent re-answer of a message a crash cut off. Only
/// at startup, when no run can be in flight. The marker is written to the
/// store; a body the document still carries gets it too.
fn mark_unanswered_conversations(path: &Path, loaded: &mut LoadedDocument) {
    if loaded.unanswered.is_empty() {
        return;
    }
    let store = match crate::conversation_store::store_for(path) {
        Ok(store) => store,
        Err(error) => {
            eprintln!("Could not store the orphaned message markers: {error}");
            return;
        }
    };
    for conversation_id in std::mem::take(&mut loaded.unanswered) {
        let marker = ContextItem::System {
            id: format!("ctx_orphan_{}", uuid::Uuid::new_v4().simple()),
            content: ui_text!(
                "上一次会话在此中断，上面这条消息尚未得到回答。",
                "Korat stopped here last time, before the message above was answered."
            ),
            local_only: true,
            hook_execution: None,
            tools_added: Vec::new(),
            native_compaction: None,
            created_at: Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, true),
        };
        if let Err(error) = store.upsert_contexts(
            &conversation_id,
            std::slice::from_ref(&marker),
            crate::conversation_store::ContextStatus::Settled,
        ) {
            eprintln!("Could not store the orphaned message markers: {error}");
            continue;
        }
        if let Some(conversation) = loaded
            .document
            .workspaces
            .iter_mut()
            .flat_map(|workspace| workspace.conversations.iter_mut())
            .find(|conversation| conversation.id == conversation_id)
        {
            if matches!(conversation.contexts.last(), Some(ContextItem::User { .. })) {
                conversation.contexts.push(marker);
            }
        }
    }
}

/// Re-reads every conversation from the store into an already-assembled
/// document, in place, without contexts, and returns the ids of those whose
/// contexts were left out.
///
/// This is what a renderer that (re)loads is handed. Its conversation list,
/// settings and queued messages come from here; a body comes separately, when
/// the renderer opens the conversation (`load_conversation`, read through the
/// shared memory pool). Re-reading from the store rather than serving the
/// snapshot matters: a run writes its rows — and drops the queued messages it
/// took — straight to the store without committing a snapshot.
///
/// A store that will not open, or a workspace that will not read, keeps the
/// snapshot's own entries, and every conversation then counts as having a
/// body: a renderer that believed one empty would hide it from the sidebar.
pub fn refresh_conversation_shells(path: &Path, document: &mut AppDocument) -> HashSet<String> {
    let every_conversation = |document: &AppDocument| {
        document
            .workspaces
            .iter()
            .flat_map(|workspace| workspace.conversations.iter())
            .map(|conversation| conversation.id.clone())
            .collect::<HashSet<_>>()
    };
    let store = match crate::conversation_store::store_for(path) {
        Ok(store) => store,
        Err(error) => {
            eprintln!("Could not open the conversation store ({error}); keeping the conversation list of the in-memory snapshot this time");
            return every_conversation(document);
        }
    };
    let mut seen = HashSet::new();
    for workspace in &mut document.workspaces {
        match store.workspace_conversation_shells(&workspace.id) {
            Ok(conversations) => workspace.conversations = conversations.into_iter().map(Into::into).collect(),
            Err(error) => eprintln!(
                "Could not read the conversations of workspace {} again ({error}); keeping the in-memory snapshot this time",
                workspace.id
            ),
        }
        for conversation in &workspace.conversations {
            seen.insert(conversation.id.clone());
        }
    }
    for (workspace_id, id) in unowned_conversations(&store, document, &seen) {
        match store.conversation_shell(&id) {
            Ok(Some(shell)) => {
                if let Some(workspace) = document
                    .workspaces
                    .iter_mut()
                    .find(|workspace| workspace.id == workspace_id)
                {
                    workspace.conversations.push(shell.into());
                }
            }
            Ok(None) => {}
            Err(error) => eprintln!("The shell of conversation {id} could not be assembled and was skipped: {error}"),
        }
    }
    isolate_invalid_loaded_conversations(document);
    // The settings just came from the store as they were last written, which
    // may predate today's hook ids, and roles kept as files. A load already
    // wrote back what it translated, so this normally finds nothing; a row
    // that slipped through is translated and written back now.
    if let Some(app_data) = path.parent() {
        let migrated = migrate_loaded_settings(document, app_data);
        if !migrated.is_empty() {
            persist_migrated_settings(&store, &migrated);
        }
    }
    match store.conversations_with_contexts() {
        Ok(with_contexts) => every_conversation(document)
            .into_iter()
            .filter(|id| with_contexts.contains(id))
            .collect(),
        Err(error) => {
            eprintln!("Could not tell which conversations have contents ({error}); treating all of them as having some this time");
            every_conversation(document)
        }
    }
}

/// The load-time check of one conversation: its shape.
fn validate_loaded_conversation(
    conversation: &Conversation,
    tool_names: &HashSet<&str>,
) -> Result<(), String> {
    validate_conversation_shape(conversation, tool_names)
}

/// Isolates malformed conversations after assembly while preserving their stored rows.
fn isolate_invalid_loaded_conversations(document: &mut AppDocument) {
    let tool_names_owned = document
        .tools
        .iter()
        .map(|tool| tool.name.clone())
        .collect::<Vec<_>>();
    let tool_names = tool_names_owned
        .iter()
        .map(String::as_str)
        .collect::<HashSet<_>>();
    let mut failures = Vec::new();
    for (workspace_index, workspace) in document.workspaces.iter().enumerate() {
        for (conversation_index, conversation) in workspace.conversations.iter().enumerate() {
            let result = validate_loaded_conversation(conversation, &tool_names);
            if let Err(error) = result {
                failures.push((
                    workspace_index,
                    conversation_index,
                    conversation.id.clone(),
                    error,
                ));
            }
        }
    }
    for (workspace_index, conversation_index, conversation_id, error) in failures.into_iter().rev()
    {
        document.workspaces[workspace_index]
            .conversations
            .remove(conversation_index);
        eprintln!("Conversation {conversation_id} failed its load check ({error}) and is not assembled this time");
    }
}

/// Primes the anchor content-fingerprint cache.
fn prime_layout_write_cache(path: &Path) {
    let mut prints = HashMap::new();
    if let Ok(bytes) = fs::read(path) {
        prints.insert(String::new(), content_fingerprint(&bytes));
    }
    let mut guard = LAYOUT_WRITE_CACHE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    guard
        .get_or_insert_with(HashMap::new)
        .insert(path.to_owned(), prints);
}

/// Per-anchor fingerprints of the last successful write. The process owns the application-data lease.
static LAYOUT_WRITE_CACHE: std::sync::Mutex<
    Option<HashMap<std::path::PathBuf, HashMap<String, u64>>>,
> = std::sync::Mutex::new(None);

fn content_fingerprint(bytes: &[u8]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    bytes.hash(&mut hasher);
    hasher.finish()
}

/// Writes only the configuration anchor; conversation bodies are persisted by `conversation_store`.
pub fn save_unchecked(path: &Path, document: &AppDocument) -> Result<(), String> {
    let anchor = PersistedAnchor {
        schema_version: document.schema_version,
        global_settings: document.global_settings.clone(),
        assets: document.assets.clone(),
        presets: document.presets.clone(),
        workspaces: document
            .workspaces
            .iter()
            .map(|workspace| PersistedWorkspaceShell {
                id: workspace.id.clone(),
                name: workspace.name.clone(),
                kind: workspace.kind,
                path: workspace.path.clone(),
                machine: workspace.machine.clone(),
                additional_workspaces: workspace.additional_workspaces.clone(),
                created_at: workspace.created_at.clone(),
                default_conversation_preset_id: workspace.default_conversation_preset_id.clone(),
                last_conversation_settings: workspace.last_conversation_settings.clone(),
                default_conversation_template_id: workspace.default_conversation_template_id.clone(),
                last_conversation_template_id: workspace.last_conversation_template_id.clone(),
                draft_conversation: workspace.draft_conversation.clone(),
            })
            .collect(),
        tools: document.tools.clone(),
        // Without the roles: they are a cache of what discovery read — whole
        // role files, which could be large and many — that the renderer
        // rescans at every start, and that the host resolves spawns against
        // the files for, never against the anchor. The renderer still
        // receives them with the rest of the catalog.
        capabilities: crate::model::CapabilityCatalog {
            hooks: document.capabilities.hooks.clone(),
            skills: document.capabilities.skills.clone(),
            mcps: document.capabilities.mcps.clone(),
            lsps: document.capabilities.lsps.clone(),
            tool_description_files: document.capabilities.tool_description_files.clone(),
            agents: Vec::new(),
            unreadable_levels: document.capabilities.unreadable_levels.clone(),
        },
    };
    let anchor_bytes = serde_json::to_vec_pretty(&anchor).map_err(|error| {
        ui_text!(
            "无法序列化数据文档: {error}",
            "Could not encode the settings: {error}"
        )
    })?;
    if anchor_bytes.len() > MAX_DOCUMENT_BYTES {
        return Err(document_too_large());
    }
    let anchor_print = content_fingerprint(&anchor_bytes);
    let mut cache_guard = LAYOUT_WRITE_CACHE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let cache = cache_guard
        .get_or_insert_with(HashMap::new)
        .entry(path.to_owned())
        .or_default();
    if cache.get("").copied() == Some(anchor_print) && path.exists() {
        return Ok(());
    }
    match atomic_write(path, &anchor_bytes) {
        Ok(()) => {
            cache.insert(String::new(), anchor_print);
            Ok(())
        }
        Err(error) => Err(ui_text!(
            "设置锚写入失败：{error}",
            "Writing the settings file failed: {error}"
        )),
    }
}

fn document_too_large() -> String {
    let limit = MAX_DOCUMENT_BYTES / 1024 / 1024;
    ui_text!(
        "数据文档超过 {limit} MiB 限制",
        "The settings are over the {limit} MiB limit"
    )
}

fn document_json_invalid(error: serde_json::Error) -> String {
    ui_text!(
        "数据文档 JSON 无效: {error}",
        "The settings file is not valid JSON: {error}"
    )
}

/// Deletes all conversation data for a full reset without affecting banked or diagnostic copies.
pub fn purge_conversation_bodies(path: &Path) -> Result<(), String> {
    if let Some(caches) = LAYOUT_WRITE_CACHE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .as_mut()
    {
        caches.remove(path);
    }
    // Close the store before deleting files: Windows handles block deletion and live connections can recreate WAL frames.
    crate::conversation_store::close_store_for(path);
    let database = crate::conversation_store::database_path(path);
    for suffix in ["", "-wal", "-shm"] {
        let mut candidate = database.as_os_str().to_owned();
        candidate.push(suffix);
        let candidate = std::path::PathBuf::from(candidate);
        if candidate.exists() {
            fs::remove_file(&candidate).map_err(|error| {
                format!("Could not delete the conversation store {} during the reset: {error}", candidate.display())
            })?;
        }
    }
    // Reset the independent token ledger as well.
    crate::token_ledger::close_store_for(path);
    let ledger = crate::token_ledger::database_path(path);
    for suffix in ["", "-wal", "-shm"] {
        let mut candidate = ledger.as_os_str().to_owned();
        candidate.push(suffix);
        let candidate = std::path::PathBuf::from(candidate);
        if candidate.exists() {
            fs::remove_file(&candidate).map_err(|error| {
                format!(
                    "Could not delete the token ledger {} during the reset: {error}",
                    candidate.display()
                )
            })?;
        }
    }
    // Remove the obsolete per-conversation directory during a full reset.
    if let Some(parent) = path.parent() {
        let legacy = parent.join("conversations");
        if legacy.is_dir() {
            let _ = fs::remove_dir_all(&legacy);
        }
    }
    Ok(())
}

pub fn validate_shape(document: &AppDocument) -> Result<(), String> {
    if document.schema_version != SCHEMA_VERSION {
        return Err(format!(
            "schemaVersion {} is not supported; only {} is",
            document.schema_version, SCHEMA_VERSION
        ));
    }

    let tool_names = unique_nonempty(
        document.tools.iter().map(|tool| tool.name.as_str()),
        "tool name",
    )?;
    if tool_names.is_empty() {
        return Err("The tool catalog cannot be empty".into());
    }
    let provider_ids = unique_trimmed_nonempty(
        document
            .assets
            .api_providers
            .iter()
            .map(|provider| provider.id.as_str()),
        "API provider ID",
    )?;
    for provider in &document.assets.api_providers {
        // This namespace is reserved because search-provider credentials are keyed only by provider ID.
        if provider
            .id
            .trim()
            .starts_with(crate::web_search::SEARCH_PROVIDER_ID_PREFIX)
        {
            return Err(format!(
                "An API provider ID cannot use the namespace reserved for search providers: {}",
                provider.id
            ));
        }
        let model_ids = unique_trimmed_nonempty(
            provider.models.iter().map(|model| model.id.as_str()),
            "model ID",
        )?;
        for model in &provider.models {
            crate::model::validate_model_id(&model.id)
                .map_err(|error| format!("Provider {} has an invalid model ID: {error}", provider.id))?;
        }
        if let Some(active_model_id) = &provider.active_model_id {
            if active_model_id.trim().is_empty() {
                return Err(format!("The active model ID of provider {} cannot be empty", provider.id));
            }
            if !model_ids.contains(active_model_id.trim()) {
                return Err(format!(
                    "The active model of provider {} does not exist: {active_model_id}",
                    provider.id
                ));
            }
        }
    }
    if let Some(active_provider_id) = &document.global_settings.active_provider_id {
        if active_provider_id.trim().is_empty() {
            return Err("The active API provider ID cannot be empty".into());
        }
        if !provider_ids.contains(active_provider_id.trim()) {
            return Err(format!("The active API provider does not exist: {active_provider_id}"));
        }
    }
    validate_web_search_assets(&document.assets.web_search)?;
    validate_execution_environments(&document.assets.execution_environments)?;
    validate_environment_tools(&document.global_settings.environment_tools)?;
    let conversation_preset_ids = unique_nonempty(
        document
            .presets
            .conversation_presets
            .iter()
            .map(|preset| preset.id.as_str()),
        "conversation preset ID",
    )?;
    if conversation_preset_ids.is_empty()
        && !document.presets.default_conversation_preset_id.is_empty()
    {
        return Err("Without conversation presets, the default preset ID for new conversations must be empty".into());
    }
    if !conversation_preset_ids.is_empty()
        && !conversation_preset_ids
            .contains(document.presets.default_conversation_preset_id.as_str())
    {
        return Err(format!(
            "The default preset for new conversations does not exist: {}",
            document.presets.default_conversation_preset_id
        ));
    }
    for preset in &document.presets.conversation_presets {
        validate_conversation_preset_settings(
            &format!("Conversation preset {}", preset.id),
            &preset.settings,
            &tool_names,
        )?;
    }

    unique_nonempty(
        document
            .capabilities
            .hooks
            .iter()
            .map(|item| item.id.as_str()),
        "hook ID",
    )?;
    unique_nonempty(
        document
            .capabilities
            .skills
            .iter()
            .map(|item| item.id.as_str()),
        "skill ID",
    )?;
    unique_nonempty(
        document
            .capabilities
            .mcps
            .iter()
            .map(|item| item.id.as_str()),
        "MCP ID",
    )?;
    // Roles are not checked: the anchor does not keep them, discovery already
    // lists each id once, and a stale copy the renderer sends back is no
    // reason to refuse a save.

    let mut workspace_ids = HashSet::new();
    let mut conversation_ids = HashSet::new();
    let mut temporary_workspace_count = 0usize;

    for workspace in &document.workspaces {
        insert_runtime_identity_unique(&mut workspace_ids, &workspace.id, "workspace ID")?;
        match workspace.kind {
            WorkspaceKind::Directory => {
                if workspace.id.starts_with("__") {
                    return Err(format!("The reserved workspace {} cannot be declared as an ordinary directory", workspace.id));
                }
                if workspace.path.trim().is_empty() {
                    return Err(format!("The path of workspace {} is empty", workspace.id));
                }
                validate_project_member_shape(workspace)?;
            }
            WorkspaceKind::Temporary => {
                if workspace.id != TEMPORARY_WORKSPACE_ID {
                    return Err(format!(
                        "The temporary workspace must use the reserved ID {TEMPORARY_WORKSPACE_ID}"
                    ));
                }
                if !workspace.path.is_empty() {
                    return Err("The temporary workspace cannot have a persistent path".into());
                }
                // The temporary project is one scratch directory per
                // conversation; there is no shared root for a second workspace
                // to sit beside.
                if !workspace.additional_workspaces.is_empty() {
                    return Err("The temporary workspace cannot have additional workspaces".into());
                }
                temporary_workspace_count += 1;
            }
            WorkspaceKind::Unsupported => {
                return Err(format!("Workspace {} uses an unsupported type", workspace.id));
            }
        }

        // Default preset IDs may be dangling; validate length but not catalog existence.
        if workspace.default_conversation_preset_id.len() > 128 {
            return Err(format!("The default conversation preset ID of workspace {} is too long", workspace.id));
        }
        // So may template IDs: an absent row reads as an empty body.
        if workspace
            .default_conversation_template_id
            .as_ref()
            .is_some_and(|id| id.len() > 128)
            || workspace.last_conversation_template_id.len() > 128
        {
            return Err(format!("The conversation template ID of workspace {} is too long", workspace.id));
        }
        if let Some(remembered) = &workspace.last_conversation_settings {
            validate_conversation_settings_shape(
                &format!("The conversation settings workspace {} remembers", workspace.id),
                remembered,
                &tool_names,
            )?;
        }
        // Checked like the remembered settings: a draft has not run, so its
        // roles meet the full check when it becomes a conversation.
        if let Some(draft) = &workspace.draft_conversation {
            validate_conversation_settings_shape(
                &format!("The conversation settings of the unsent new task in workspace {}", workspace.id),
                &draft.settings,
                &tool_names,
            )?;
            if draft.preset_id.len() > 128 {
                return Err(format!("The preset ID of the unsent new task in workspace {} is too long", workspace.id));
            }
        }

        for conversation in &workspace.conversations {
            insert_runtime_identity_unique(&mut conversation_ids, &conversation.id, "conversation ID")?;
            validate_conversation_shape(conversation, &tool_names)?;
        }
    }
    if temporary_workspace_count != 1 {
        return Err("The document must contain exactly one temporary workspace".into());
    }
    Ok(())
}

/// The shape a directory project's further workspaces must have: a bounded
/// list of non-blank paths. Whether each entry was granted, and whether two of
/// them name the same directory, needs the previous document and the
/// filesystem, so [`validate_workspace_authorizations`] decides that.
fn validate_project_member_shape(workspace: &Workspace) -> Result<(), String> {
    if workspace.additional_workspaces.len() + 1 > MAX_PROJECT_WORKSPACES {
        return Err(format!(
            "Project {} has more than {MAX_PROJECT_WORKSPACES} workspaces",
            workspace.id
        ));
    }
    for (offset, member) in workspace.additional_workspaces.iter().enumerate() {
        if member.path.trim().is_empty() {
            return Err(format!(
                "In project {}, the path of workspace {} is empty",
                workspace.id,
                offset + 2
            ));
        }
    }
    Ok(())
}

/// Validates one independent conversation failure domain, including IDs unique within that conversation.
fn validate_conversation_shape(
    conversation: &Conversation,
    tool_names: &HashSet<&str>,
) -> Result<(), String> {
    // Conversation IDs are body filenames and must meet the same safety rule.
    validate_conversation_id(&conversation.id)?;
    let mut context_ids = HashSet::new();
    let mut branch_ids = HashSet::new();
    let mut context_count = 0usize;
    validate_conversation_settings_shape(
        &format!("Conversation {}", conversation.id),
        &conversation.settings,
        tool_names,
    )?;

    // Applied preset IDs may be dangling; validate length but not catalog existence.
    if conversation.preset_id.len() > 128 {
        return Err(format!("The preset ID of conversation {} is too long", conversation.id));
    }

    // Validate only target shape; missing SSH machines are resolved at dispatch time.
    if let Some(target) = &conversation.run_target {
        match target {
            crate::model::RunTarget::Wsl { distro } => {
                crate::run_environment::validate_wsl_distro_name(distro)
                    .map_err(|error| format!("Where conversation {} runs is invalid: {error}", conversation.id))?;
            }
            crate::model::RunTarget::Ssh { machine_id } => {
                if machine_id.trim().is_empty() || machine_id.len() > 128 {
                    return Err(format!(
                        "Conversation {} runs on an SSH machine with an invalid ID",
                        conversation.id
                    ));
                }
            }
        }
    }

    if conversation.user_aborted_tasks.len() > 256 {
        return Err(format!(
            "Conversation {} has more than 256 records of tasks the user aborted",
            conversation.id
        ));
    }
    let mut aborted_task_ids = HashSet::new();
    for task in &conversation.user_aborted_tasks {
        if task.id.trim().is_empty()
            || task.id.len() > 128
            || !aborted_task_ids.insert(task.id.as_str())
        {
            return Err(format!(
                "Conversation {} has an aborted task whose ID is invalid or repeated",
                conversation.id
            ));
        }
        if !matches!(
            task.source_kind.as_str(),
            "subagent" | "workflow" | "terminal" | "shell" | "browser"
        ) {
            return Err(format!("Conversation {} has an aborted task of an invalid type", conversation.id));
        }
        if task.source_identity.trim().is_empty() || task.source_identity.len() > 256 {
            return Err(format!("Conversation {} has an aborted task from an invalid source", conversation.id));
        }
        if task.label.chars().count() > 512 || task.detail.chars().count() > 4096 {
            return Err(format!("Conversation {} has an aborted task whose text is too long", conversation.id));
        }
        if task.reason != "userAborted" {
            return Err(format!("Conversation {} has an aborted task with an invalid reason", conversation.id));
        }
        if !task.started_at.is_empty() {
            chrono::DateTime::parse_from_rfc3339(&task.started_at)
                .map_err(|_| format!("Conversation {} has an aborted task with an invalid start time", conversation.id))?;
        }
        chrono::DateTime::parse_from_rfc3339(&task.ended_at)
            .map_err(|_| format!("Conversation {} has an aborted task with an invalid end time", conversation.id))?;
    }

    if conversation.queued_messages.len() > 100 {
        return Err(format!(
            "Conversation {} has more than 100 queued messages",
            conversation.id
        ));
    }
    for message in &conversation.queued_messages {
        insert_nonempty_unique(&mut context_ids, &message.id, "queued message ID")?;
        if message.id.len() > 128 {
            return Err(format!("Conversation {} has a queued message whose ID is too long", conversation.id));
        }
        if message.content.trim().is_empty()
            && message.images.is_empty()
            && message.files.is_empty()
        {
            return Err(format!(
                "Conversation {} has a queued message without text, images or files",
                conversation.id
            ));
        }
        validate_image_list(
            &message.images,
            &format!("In conversation {}, queued message {}", conversation.id, message.id),
        )?;
        validate_file_list(
            &message.files,
            &format!("In conversation {}, queued message {}", conversation.id, message.id),
        )?;
        if message.content.chars().count() > 100_000 {
            return Err(format!(
                "Conversation {} has a queued message of more than 100000 characters",
                conversation.id
            ));
        }
        chrono::DateTime::parse_from_rfc3339(&message.created_at)
            .map_err(|_| format!("Conversation {} has a queued message with an invalid time", conversation.id))?;
    }

    validate_context_tree(&conversation.contexts, &mut context_ids, &mut context_count)?;

    let mut forkable_user_owners = HashMap::<&str, Option<&str>>::new();
    collect_forkable_user_owners(&conversation.contexts, None, &mut forkable_user_owners);
    let mut branch_groups = HashMap::<&str, (usize, usize)>::new();
    for branch in &conversation.branches {
        insert_nonempty_unique(&mut branch_ids, &branch.id, "branch ID")?;
        if branch.fork_context_id.trim().is_empty() {
            return Err(format!("A fork point of conversation {} has an empty ID", conversation.id));
        }
        if branch.active && !branch.contexts.is_empty() {
            return Err(format!(
                "In conversation {}, the active branch slot {} must not hold trailing contexts",
                conversation.id, branch.id
            ));
        }
        collect_forkable_user_owners(
            &branch.contexts,
            Some(branch.fork_context_id.as_str()),
            &mut forkable_user_owners,
        );
        validate_context_tree(&branch.contexts, &mut context_ids, &mut context_count)?;
        let group = branch_groups
            .entry(branch.fork_context_id.as_str())
            .or_insert((0, 0));
        group.0 += 1;
        group.1 += usize::from(branch.active);
    }
    for (&fork_context_id, &(branch_count, active_count)) in &branch_groups {
        if !forkable_user_owners.contains_key(fork_context_id) {
            return Err(format!(
                "In conversation {}, the fork point {} is not an ordinary user message on the same main timeline",
                conversation.id, fork_context_id
            ));
        }
        if branch_count < 2 || active_count != 1 {
            return Err(format!(
                "In conversation {}, the fork point {} must have at least two branches and exactly one active slot",
                conversation.id, fork_context_id
            ));
        }
    }
    let mut reachable_branch_groups = HashSet::<&str>::new();
    loop {
        let count_before = reachable_branch_groups.len();
        for &fork_context_id in branch_groups.keys() {
            let reachable = match forkable_user_owners.get(fork_context_id).copied() {
                Some(None) => true,
                Some(Some(parent_fork_context_id)) => {
                    reachable_branch_groups.contains(parent_fork_context_id)
                }
                None => false,
            };
            if reachable {
                reachable_branch_groups.insert(fork_context_id);
            }
        }
        if reachable_branch_groups.len() == count_before {
            break;
        }
    }
    if let Some(fork_context_id) = branch_groups
        .keys()
        .copied()
        .find(|fork_context_id| !reachable_branch_groups.contains(fork_context_id))
    {
        return Err(format!(
            "In conversation {}, the fork point {} is not in the branch tree reachable from the active timeline",
            conversation.id, fork_context_id
        ));
    }
    Ok(())
}

/// Every role selection in the document, tagged with where it is: each
/// preset's, each workspace's remembered last settings' and new-task draft's,
/// and each conversation's.
fn agent_id_lists(document: &AppDocument) -> HashMap<String, &[String]> {
    let mut lists = HashMap::new();
    for preset in &document.presets.conversation_presets {
        lists.insert(format!("preset:{}", preset.id), preset.settings.agent_ids.as_slice());
    }
    for workspace in &document.workspaces {
        if let Some(settings) = &workspace.last_conversation_settings {
            lists.insert(format!("last:{}", workspace.id), settings.agent_ids.as_slice());
        }
        if let Some(draft) = &workspace.draft_conversation {
            lists.insert(format!("draft:{}", workspace.id), draft.settings.agent_ids.as_slice());
        }
        for conversation in &workspace.conversations {
            lists.insert(
                format!("conversation:{}", conversation.id),
                conversation.settings.agent_ids.as_slice(),
            );
        }
    }
    lists
}

/// Whether any role selection, anywhere in the document, differs between two
/// snapshots. Deselecting a role is what revokes the children bound to it, so
/// a save that changes one is flushed to disk before it is reported done.
pub(crate) fn agent_ids_differ(previous: &AppDocument, next: &AppDocument) -> bool {
    agent_id_lists(previous) != agent_id_lists(next)
}

/// Keeps the legacy role lists (`agent_definitions`) a save proposes as the
/// committed document has them. They are migration input only
/// (`agent_roles::migrate_legacy_agent_definitions`), so nothing the renderer
/// writes there is ever taken: a preset, a workspace's last settings or its
/// draft keeps the list it had, and a new one has none.
fn keep_committed_legacy_agent_definitions(previous: &AppDocument, canonical: &mut AppDocument) {
    let presets = previous
        .presets
        .conversation_presets
        .iter()
        .map(|preset| (preset.id.as_str(), &preset.settings.agent_definitions))
        .collect::<HashMap<_, _>>();
    for preset in &mut canonical.presets.conversation_presets {
        preset.settings.agent_definitions = presets
            .get(preset.id.as_str())
            .map(|definitions| (*definitions).clone())
            .unwrap_or_default();
    }
    let committed = previous
        .workspaces
        .iter()
        .map(|workspace| (workspace.id.as_str(), workspace))
        .collect::<HashMap<_, _>>();
    for workspace in &mut canonical.workspaces {
        let previous = committed.get(workspace.id.as_str());
        if let Some(settings) = workspace.last_conversation_settings.as_mut() {
            settings.agent_definitions = previous
                .and_then(|previous| previous.last_conversation_settings.as_ref())
                .map(|settings| settings.agent_definitions.clone())
                .unwrap_or_default();
        }
        if let Some(draft) = workspace.draft_conversation.as_mut() {
            draft.settings.agent_definitions = previous
                .and_then(|previous| previous.draft_conversation.as_ref())
                .map(|committed| committed.settings.agent_definitions.clone())
                .unwrap_or_default();
        }
    }
}

/// Whether `machine` is a machine's key: `local`, `wsl:<distro>` or
/// `ssh:<id>`. An SSH key may dangle, so a removed machine does not invalidate
/// the document.
fn valid_machine_key(machine: &str) -> bool {
    machine == "local"
        || machine
            .strip_prefix("wsl:")
            .is_some_and(|distro| crate::run_environment::validate_wsl_distro_name(distro).is_ok())
        || machine
            .strip_prefix("ssh:")
            .is_some_and(|id| !id.trim().is_empty() && id.len() <= 128)
}

/// Whether `key` is a workspace's key: `<machine key>|<path>`, see
/// `run_environment::workspace_env_key`. Keys of removed workspaces may dangle.
fn valid_workspace_key(key: &str) -> bool {
    const MAX_PATH_FIELD_CHARS: usize = 4096;
    key.split_once('|').is_some_and(|(machine, path)| {
        valid_machine_key(machine)
            && !path.trim().is_empty()
            && path.chars().count() <= MAX_PATH_FIELD_CHARS
            && !path.chars().any(char::is_control)
    })
}

/// Validates execution-environment assets.
///
/// Limits prevent malformed documents from causing unbounded startup work.
fn validate_execution_environments(
    assets: &crate::model::ExecutionEnvironmentAssets,
) -> Result<(), String> {
    const MAX_SSH_MACHINES: usize = 64;
    const MAX_ENV_VARS_PER_TABLE: usize = 128;
    const MAX_ENV_VALUE_CHARS: usize = 8192;
    const MAX_HOST_CHARS: usize = 512;
    const MAX_PATH_FIELD_CHARS: usize = 4096;

    let ids = unique_trimmed_nonempty(
        assets
            .ssh_machines
            .iter()
            .map(|machine| machine.id.as_str()),
        "SSH machine ID",
    )?;
    if ids.len() > MAX_SSH_MACHINES {
        return Err(format!("There cannot be more than {MAX_SSH_MACHINES} SSH machines"));
    }
    for machine in &assets.ssh_machines {
        let name = machine.name.trim();
        if name.is_empty() {
            return Err(format!("The name of SSH machine {} cannot be empty", machine.id));
        }
        if name.chars().count() > 64 {
            return Err(format!("The name of SSH machine {} is too long", machine.id));
        }
        let host = machine.host.trim();
        if host.is_empty() {
            return Err(format!("The host address of SSH machine {name} cannot be empty"));
        }
        if host.chars().count() > MAX_HOST_CHARS {
            return Err(format!("The host address of SSH machine {name} is too long"));
        }
        // The host is one `ssh` argv argument; whitespace, control characters, and a leading dash are unsafe.
        if host.chars().any(|c| c.is_whitespace() || c.is_control()) {
            return Err(format!("The host address of SSH machine {name} cannot contain whitespace or control characters"));
        }
        if host.starts_with('-') {
            return Err(format!("The host address of SSH machine {name} cannot start with -"));
        }
        for (label, value) in [("identity file path", &machine.identity_file), ("ssh options", &machine.options)] {
            if value.chars().count() > MAX_PATH_FIELD_CHARS {
                return Err(format!("SSH machine {name}: the {label} is too long"));
            }
            if value.chars().any(char::is_control) {
                return Err(format!("SSH machine {name}: the {label} cannot contain control characters"));
            }
        }
    }
    if assets.env_vars.len() > MAX_WORKSPACE_TABLES {
        return Err(format!("There cannot be more than {MAX_WORKSPACE_TABLES} environment variable tables"));
    }
    for (key, table) in &assets.env_vars {
        // A bare machine key is a table from before variables moved onto
        // workspaces; the renderer spreads it over that machine's workspaces on
        // load, and until it saves, the key is tolerated but never read.
        let valid_key = valid_workspace_key(key) || (!key.contains('|') && valid_machine_key(key));
        if !valid_key {
            return Err(format!("The environment key {key:?} is not valid"));
        }
        if table.len() > MAX_ENV_VARS_PER_TABLE {
            return Err(format!(
                "Environment {key} cannot have more than {MAX_ENV_VARS_PER_TABLE} variables"
            ));
        }
        for (variable, value) in table {
            crate::run_environment::validate_env_var_name(variable)
                .map_err(|error| format!("Environment {key}: {error}"))?;
            // Environment variables reach remote command lines or local processes; reject control characters and private harness names.
            if crate::child_environment::is_private_child_environment_name(std::ffi::OsStr::new(
                variable,
            )) {
                return Err(format!("Environment {key}: the variable {variable} is reserved by the host"));
            }
            // Shell startup variables could execute unapproved scripts before each command.
            if crate::run_environment::is_shell_startup_env_name(variable) {
                return Err(format!(
                    "Environment {key}: the variable {variable} is reserved for starting the shell and cannot be set"
                ));
            }
            if value.chars().count() > MAX_ENV_VALUE_CHARS {
                return Err(format!("Environment {key}: the value of {variable} is too long"));
            }
            if value.chars().any(char::is_control) {
                return Err(format!(
                    "Environment {key}: the value of {variable} cannot contain control characters"
                ));
            }
        }
    }
    if assets.sandboxes.len() > MAX_WORKSPACE_TABLES {
        return Err(format!("There cannot be more than {MAX_WORKSPACE_TABLES} workspace sandbox settings"));
    }
    for (key, sandbox) in &assets.sandboxes {
        if !valid_workspace_key(key) {
            return Err(format!("The workspace sandbox key {key:?} is not valid"));
        }
        validate_sandbox_settings(&format!("Workspace {key}"), sandbox)?;
    }
    // A WSL distribution runs POSIX shells only, so its agent shell must be one.
    if assets.wsl_agent_shells.len() > 256 {
        return Err("There cannot be more than 256 agent shell settings for WSL distributions".into());
    }
    for (distro, backend) in &assets.wsl_agent_shells {
        crate::run_environment::validate_wsl_distro_name(distro)?;
        if !crate::shell_backend::is_registered(crate::shell_backend::MachineOs::Wsl, *backend) {
            return Err(format!(
                "The agent shell of WSL distribution {distro} cannot be {}",
                backend.display_name()
            ));
        }
    }
    Ok(())
}

/// Saving an MCP server does not judge whether it can be dialled.
///
/// Validates environment-tool definitions. Executables must be bare names because they are used to start processes.
fn validate_environment_tools(
    tools: &[crate::model::EnvironmentToolDefinition],
) -> Result<(), String> {
    if tools.len() > MAX_ENVIRONMENT_TOOLS {
        return Err(format!("There cannot be more than {MAX_ENVIRONMENT_TOOLS} dependencies"));
    }
    let mut names = std::collections::HashSet::new();
    for tool in tools {
        let name = tool.name.trim();
        if name.is_empty() || name.chars().count() > MAX_ENVIRONMENT_TOOL_NAME_CHARS {
            return Err("A dependency's name must be 1–64 characters".into());
        }
        if !names.insert(name.to_lowercase()) {
            return Err(format!("Two dependencies have the same name: {name}"));
        }
        let executable = tool.executable.trim();
        if executable.is_empty() {
            return Err(format!("The executable name of dependency {name} cannot be empty"));
        }
        if executable.contains('/')
            || executable.contains('\\')
            || executable.chars().any(char::is_control)
        {
            return Err(format!(
                "The executable name of dependency {name} must be a bare name, not a path"
            ));
        }
        if tool.version_args.len() > MAX_ENVIRONMENT_TOOL_ARGUMENTS {
            return Err(format!("Dependency {name} has too many version arguments"));
        }
        for argument in &tool.version_args {
            if argument.chars().any(char::is_control) {
                return Err(format!("The version arguments of dependency {name} cannot contain control characters"));
            }
        }
    }
    Ok(())
}

fn validate_web_search_assets(assets: &crate::model::WebSearchAssets) -> Result<(), String> {
    let mut seen = std::collections::HashSet::new();
    for entry in &assets.providers {
        if !seen.insert(entry.kind) {
            return Err(format!("The search provider is repeated: {}", entry.kind.slug()));
        }
        for (label, host) in [
            ("search endpoint", &entry.search_api_host),
            ("fetch endpoint", &entry.fetch_api_host),
        ] {
            if host.chars().count() > 2_048 {
                return Err(format!("Search provider {}: the {label} is too long", entry.kind.slug()));
            }
            if host
                .chars()
                .any(|character| character.is_control() || character.is_whitespace())
            {
                return Err(format!(
                    "Search provider {}: the {label} cannot contain whitespace or control characters",
                    entry.kind.slug()
                ));
            }
        }
        // Engine names enter the query string, so control characters are request-splitting primitives.
        if entry.engines.len() > 64 {
            return Err(format!("Search provider {} has too many engines", entry.kind.slug()));
        }
        for engine in &entry.engines {
            if engine.chars().count() > 128 || engine.chars().any(char::is_control) {
                return Err(format!("Search provider {} has an invalid engine name", entry.kind.slug()));
            }
        }
        // The username is sent in a Basic authentication header.
        if entry.basic_auth_username.chars().count() > 256
            || entry.basic_auth_username.chars().any(char::is_control)
        {
            return Err(format!(
                "Search provider {} has an invalid Basic Auth user name",
                entry.kind.slug()
            ));
        }
    }
    Ok(())
}

/// Validates per-conversation web-search limits. Credentials are read from the OS store only at request time.
fn validate_conversation_web_search(
    label: &str,
    settings: &crate::model::ConversationWebSearchSettings,
) -> Result<(), String> {
    let name = |allow_list: bool| if allow_list { "allowlist" } else { "blocklist" };
    match web_search_settings_problem(settings) {
        None => Ok(()),
        Some(WebSearchSettingsProblem::SearchesPerCall) => Err(format!(
            "{label}: the number of web searches in one call must be 0–{MAX_WEB_SEARCHES_PER_CALL} (0 means no limit)"
        )),
        Some(
            WebSearchSettingsProblem::MaxResults
            | WebSearchSettingsProblem::CompressionCutoff
            | WebSearchSettingsProblem::FetchCompressionCutoff,
        ) => validate_search_result_shaping(
            label,
            settings.max_results,
            settings.compression_cutoff,
            settings.fetch_compression_cutoff,
        ),
        Some(WebSearchSettingsProblem::TooManyDomainRules { allow_list }) => {
            Err(format!("{label}: the domain {} has too many entries", name(allow_list)))
        }
        Some(WebSearchSettingsProblem::InvalidDomainRule { allow_list }) => {
            Err(format!("{label}: the domain {} has an invalid rule", name(allow_list)))
        }
    }
}

/// The longest domain rule a web-search configuration may hold.
pub(crate) const MAX_SEARCH_DOMAIN_RULE_CHARS: usize = 512;

/// The first limit a web-search configuration breaks, if any — the same
/// limits for a conversation's (`validate_conversation_web_search`) and a
/// role file's (`agent_roles::validate_role`), each saying it in its own
/// words.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WebSearchSettingsProblem {
    SearchesPerCall,
    MaxResults,
    CompressionCutoff,
    FetchCompressionCutoff,
    /// `allow_list`: the include list rather than the exclude list.
    TooManyDomainRules { allow_list: bool },
    InvalidDomainRule { allow_list: bool },
}

pub(crate) fn web_search_settings_problem(
    settings: &crate::model::ConversationWebSearchSettings,
) -> Option<WebSearchSettingsProblem> {
    if settings.max_searches_per_call > MAX_WEB_SEARCHES_PER_CALL {
        return Some(WebSearchSettingsProblem::SearchesPerCall);
    }
    if settings.max_results > crate::model::MAX_SEARCH_MAX_RESULTS {
        return Some(WebSearchSettingsProblem::MaxResults);
    }
    if settings.compression_cutoff > crate::model::MAX_SEARCH_CUTOFF_LIMIT {
        return Some(WebSearchSettingsProblem::CompressionCutoff);
    }
    if settings.fetch_compression_cutoff > crate::model::MAX_SEARCH_CUTOFF_LIMIT {
        return Some(WebSearchSettingsProblem::FetchCompressionCutoff);
    }
    for (rules, allow_list) in [(&settings.include_domains, true), (&settings.exclude_domains, false)] {
        if rules.len() > crate::model::MAX_SEARCH_DOMAIN_RULES {
            return Some(WebSearchSettingsProblem::TooManyDomainRules { allow_list });
        }
        if rules.iter().any(|rule| {
            rule.chars().count() > MAX_SEARCH_DOMAIN_RULE_CHARS || rule.chars().any(char::is_control)
        }) {
            return Some(WebSearchSettingsProblem::InvalidDomainRule { allow_list });
        }
    }
    None
}

/// Validates the result-shaping numbers a conversation or a role carries: one
/// result count and one per-result token cap for each web leg.
///
/// 0 is inside every range rather than below them: it is the answer "no limit",
/// and refusing it would make the one setting that turns a limit off illegal to
/// save.
fn validate_search_result_shaping(
    label: &str,
    max_results: u32,
    compression_cutoff: u32,
    fetch_compression_cutoff: u32,
) -> Result<(), String> {
    if max_results > crate::model::MAX_SEARCH_MAX_RESULTS {
        return Err(format!(
            "{label}: the number of search results must be 0–{} (0 means no limit)",
            crate::model::MAX_SEARCH_MAX_RESULTS
        ));
    }
    if compression_cutoff > crate::model::MAX_SEARCH_CUTOFF_LIMIT {
        return Err(format!(
            "{label}: the truncation budget of search results must be 0–{} (0 means no compression)",
            crate::model::MAX_SEARCH_CUTOFF_LIMIT
        ));
    }
    if fetch_compression_cutoff > crate::model::MAX_SEARCH_CUTOFF_LIMIT {
        return Err(format!(
            "{label}: the truncation budget of fetched pages must be 0–{} (0 means no compression)",
            crate::model::MAX_SEARCH_CUTOFF_LIMIT
        ));
    }
    Ok(())
}

/// The longest tool-description id a selection may name, in bytes.
pub(crate) const MAX_TOOL_DESCRIPTION_ID_BYTES: usize = 256;

/// What is wrong with a tool-description selection, if anything — the same
/// rule for a conversation's (`validate_tool_description_selection`) and a
/// role file's (`agent_roles::validate_role`), each saying it in its own
/// words. Whether the id names a file is not asked: a dangling one is allowed,
/// and reads as the built-in when a run resolves it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ToolDescriptionSelectionProblem {
    Blank,
    TooLong,
}

pub(crate) fn tool_description_selection_problem(
    selection: Option<&str>,
) -> Option<ToolDescriptionSelectionProblem> {
    match selection {
        Some(id) if id.trim().is_empty() => Some(ToolDescriptionSelectionProblem::Blank),
        Some(id) if id.len() > MAX_TOOL_DESCRIPTION_ID_BYTES => {
            Some(ToolDescriptionSelectionProblem::TooLong)
        }
        _ => None,
    }
}

/// Validates inline tool-description selections.
fn validate_tool_description_selection(label: &str, selection: Option<&str>) -> Result<(), String> {
    match tool_description_selection_problem(selection) {
        Some(ToolDescriptionSelectionProblem::Blank) => Err(format!("{label}: the chosen tool descriptions cannot be an empty string")),
        Some(ToolDescriptionSelectionProblem::TooLong) => Err(format!("{label}: the tool description ID is too long")),
        None => Ok(()),
    }
}

/// Validates directly selected capability IDs without requiring a scan-time catalog entry.
fn validate_capability_ids(label: &str, kind: &str, ids: &[String]) -> Result<(), String> {
    let mut seen = HashSet::new();
    for id in ids {
        if id.trim().is_empty() {
            return Err(format!("{label}: a {kind} ID cannot be empty"));
        }
        if !seen.insert(id.as_str()) {
            return Err(format!("{label}: the {kind} is selected twice: {id}"));
        }
    }
    Ok(())
}

/// The workflows' tools of a conversation or a preset. Their names go to a model
/// beside the built-in tools', so no two may be the same.
fn validate_workflow_tools(
    label: &str,
    tools: &[crate::workflow_tools::WorkflowTool],
) -> Result<(), String> {
    let mut names = HashSet::new();
    for tool in tools {
        if tool.name.trim().is_empty() {
            return Err(format!("{label}: a workflow tool's name cannot be empty"));
        }
        if !names.insert(tool.name.as_str()) {
            return Err(format!("{label}: two workflow tools have one name: {}", tool.name));
        }
    }
    Ok(())
}

/// A workspace's sandbox. Its lists reach the machine's agent with every
/// command, so they are bounded.
fn validate_sandbox_settings(
    owner: &str,
    sandbox: &crate::model::SandboxSettings,
) -> Result<(), String> {
    const MAX_SANDBOX_ENTRIES: usize = 256;
    const MAX_PATH_FIELD_CHARS: usize = 4096;
    for (label, entries) in [
        ("sandbox network allowlist", &sandbox.network.allow),
        ("sandbox network blocklist", &sandbox.network.deny),
        ("sandbox's writable directories", &sandbox.writable),
        ("sandbox's unreadable paths", &sandbox.deny_read),
    ] {
        if entries.len() > MAX_SANDBOX_ENTRIES {
            return Err(format!("{owner}: the {label} cannot have more than {MAX_SANDBOX_ENTRIES} entries"));
        }
        for entry in entries {
            let entry = entry.trim();
            if entry.is_empty() || entry.chars().count() > MAX_PATH_FIELD_CHARS {
                return Err(format!("{owner}: the {label} have an entry that is empty or too long"));
            }
            if entry.chars().any(char::is_control) {
                return Err(format!("{owner}: the {label} have an entry with control characters"));
            }
        }
    }
    for (label, entries) in [("sandbox's writable directories", &sandbox.writable), ("sandbox's unreadable paths", &sandbox.deny_read)] {
        for entry in entries {
            let entry = entry.trim();
            let absolute = entry.starts_with('/')
                || entry.starts_with('~')
                || (entry.len() >= 3 && entry.as_bytes()[1] == b':' && entry.as_bytes()[0].is_ascii_alphabetic());
            if !absolute {
                return Err(format!("{owner}: in the {label}, {entry} must be an absolute path or start with ~"));
            }
        }
    }
    for pattern in sandbox.network.allow.iter().chain(&sandbox.network.deny) {
        if pattern.trim().chars().any(|c| c.is_whitespace() || c == '/') {
            return Err(format!(
                "{owner}: the sandbox network rule {pattern} must be a host name (with an optional :port), not a URL"
            ));
        }
    }
    Ok(())
}

fn validate_conversation_settings_shape(
    label: &str,
    settings: &ConversationSettings,
    tool_names: &HashSet<&str>,
) -> Result<(), String> {
    let mut enabled_tools = HashSet::new();
    for enabled in &settings.enabled_tools {
        if !tool_names.contains(enabled.as_str()) {
            return Err(format!("{label} refers to an unknown tool: {enabled}"));
        }
        if !enabled_tools.insert(enabled.as_str()) {
            return Err(format!("{label} enables a tool twice: {enabled}"));
        }
    }
    validate_tool_description_selection(label, settings.tool_description_file_id.as_deref())?;
    for (kind, ids) in [
        ("hook", &settings.hook_ids),
        ("skill", &settings.skill_ids),
        ("MCP", &settings.mcp_ids),
        ("role", &settings.agent_ids),
    ] {
        validate_capability_ids(label, kind, ids)?;
    }
    validate_workflow_tools(label, &settings.workflow_tools)?;
    // Document validation does not bind external selections to assets; runtime execution fails closed.
    validate_conversation_web_search(label, &settings.web_search)?;
    Ok(())
}

fn validate_conversation_preset_settings(
    label: &str,
    settings: &ConversationPresetSettings,
    tool_names: &HashSet<&str>,
) -> Result<(), String> {
    let mut enabled_tools = HashSet::new();
    for enabled in &settings.enabled_tools {
        if !tool_names.contains(enabled.as_str()) {
            return Err(format!("{label} refers to an unknown tool: {enabled}"));
        }
        if !enabled_tools.insert(enabled.as_str()) {
            return Err(format!("{label} enables a tool twice: {enabled}"));
        }
    }
    validate_tool_description_selection(label, settings.tool_description_file_id.as_deref())?;
    for (kind, ids) in [
        ("hook", &settings.hook_ids),
        ("skill", &settings.skill_ids),
        ("MCP", &settings.mcp_ids),
        ("role", &settings.agent_ids),
    ] {
        validate_capability_ids(label, kind, ids)?;
    }
    validate_workflow_tools(label, &settings.workflow_tools)?;
    // Preset web-search settings use the same numeric bounds as conversation settings.
    validate_conversation_web_search(label, &settings.web_search)?;
    Ok(())
}

fn collect_forkable_user_owners<'a>(
    roots: &'a [ContextItem],
    owner: Option<&'a str>,
    users: &mut HashMap<&'a str, Option<&'a str>>,
) {
    let mut pending = roots.iter().collect::<Vec<_>>();
    while let Some(context) = pending.pop() {
        match context {
            ContextItem::User { id, .. } => {
                users.insert(id.as_str(), owner);
            }
            _ => {}
        }
    }
}

fn validate_context_tree(
    roots: &[ContextItem],
    context_ids: &mut HashSet<String>,
    context_count: &mut usize,
) -> Result<(), String> {
    validate_context_source_metadata(roots)?;
    let mut fork_scopes = Vec::new();
    validate_context_scope(roots, context_ids, context_count, &mut fork_scopes)?;
    while let Some(fork_roots) = fork_scopes.pop() {
        let mut fork_context_ids = HashSet::new();
        validate_context_scope(
            fork_roots,
            &mut fork_context_ids,
            context_count,
            &mut fork_scopes,
        )?;
    }
    Ok(())
}

/// Checks a body about to be written back to a conversation template, as a
/// context tree standing on its own.
///
/// A template body belongs to no conversation, so the id ledger and the row
/// count start empty and are thrown away: this is the shape check the template
/// write path (`update_conversation_template`) runs, not a document migration.
/// What it stops is a renderer-edited body that would store and then fail to
/// load for every reader of it.
pub(crate) fn validate_template_contexts(contexts: &[ContextItem]) -> Result<(), String> {
    let mut context_ids = HashSet::new();
    let mut context_count = 0usize;
    validate_context_tree(contexts, &mut context_ids, &mut context_count)
}

fn validate_context_source_metadata(roots: &[ContextItem]) -> Result<(), String> {
    let mut scopes = vec![roots];
    while let Some(scope) = scopes.pop() {
        for context in scope {
            match context {
                ContextItem::Assistant { model_turn_id, .. }
                | ContextItem::Reasoning { model_turn_id, .. } => {
                    if let Some(source_id) = model_turn_id.as_deref() {
                        validate_model_turn_id(source_id)?;
                    }
                }
                ContextItem::Tool {
                    model_turn_id,
                    subagent,
                    ..
                } => {
                    if let Some(source_id) = model_turn_id.as_deref() {
                        validate_model_turn_id(source_id)?;
                    }
                    if let Some(subagent) = subagent {
                        scopes.push(&subagent.contexts);
                    }
                }
                ContextItem::System { .. } | ContextItem::User { .. } => {}
            }
        }
    }
    Ok(())
}

fn validate_model_turn_id(turn_id: &str) -> Result<(), String> {
    if turn_id.trim().is_empty() || turn_id.len() > 1024 {
        return Err("modelTurnId must be a non-empty string of at most 1024 characters".into());
    }
    Ok(())
}

fn validate_subagent_fork_binding(
    context_id: &str,
    binding: &ForkModelBinding,
) -> Result<(), String> {
    for (label, value) in [
        ("providerId", binding.provider_id.as_str()),
        ("modelId", binding.model_id.as_str()),
    ] {
        if value.is_empty()
            || value.trim() != value
            || value.len() > 512
            || value.chars().any(char::is_control)
        {
            return Err(format!(
                "Tool context {context_id}: the conversation fork's {label} is not a valid exact identifier"
            ));
        }
    }
    if binding.system_prompt_snapshot.is_empty()
        || binding.system_prompt_snapshot.len() > 1024 * 1024
        || binding.system_prompt_snapshot.contains('\0')
    {
        return Err(format!(
            "Tool context {context_id}: the conversation fork's system prompt snapshot is invalid"
        ));
    }
    // Accept either the complete current or complete retired memory-tool set; mixed sets have no valid source.
    let all_current_memory_tools = binding
        .memory_tool_names
        .iter()
        .all(|name| crate::korat_memory::is_memory_tool(name));
    let all_retired_memory_tools = binding.memory_tool_names.iter().all(|name| {
        matches!(
            name.as_str(),
            "memory_list" | "memory_read" | "memory_search" | "memory_upsert" | "memory_delete"
        )
    });
    if binding.memory_tool_names.len() > crate::korat_memory::MEMORY_TOOL_NAMES.len()
        || binding
            .memory_tool_names
            .windows(2)
            .any(|window| window[0].as_str() >= window[1].as_str())
        || !(all_current_memory_tools || all_retired_memory_tools)
    {
        return Err(format!(
            "Tool context {context_id}: the conversation fork's set of memory tools is invalid"
        ));
    }

    Ok(())
}

fn validate_subagent_definition_binding(
    context_id: &str,
    binding: &AgentDefinitionBinding,
) -> Result<(), String> {
    crate::model::validate_agent_type_name(&binding.name)
        .map_err(|error| format!("Tool context {context_id}: the named agent definition is invalid: {error}"))?;
    match binding.source {
        AgentDefinitionSource::User | AgentDefinitionSource::Managed
            if !binding.source_key.is_empty() =>
        {
            return Err(format!(
                "Tool context {context_id}: the sourceKey of a user/managed agent must be empty"
            ))
        }
        AgentDefinitionSource::Project | AgentDefinitionSource::Plugin
            if binding.source_key.is_empty()
                || binding.source_key.trim() != binding.source_key
                || binding.source_key.chars().count() > MAX_AGENT_DEFINITION_SOURCE_KEY_CHARS
                || binding.source_key.len() > 512
                || binding.source_key.chars().any(char::is_control) =>
        {
            return Err(format!(
                "Tool context {context_id}: the sourceKey of a project/plugin agent is invalid"
            ))
        }
        _ => {}
    }
    if binding.revision == 0 {
        return Err(format!(
            "Tool context {context_id}: the named agent's revision must be a positive integer"
        ));
    }
    if binding.memory_epoch == 0 {
        return Err(format!(
            "Tool context {context_id}: the named agent's memoryEpoch must be a positive integer"
        ));
    }

    for (label, value) in [
        ("providerId", binding.provider_id.as_str()),
        ("modelId", binding.model_id.as_str()),
    ] {
        if value.is_empty()
            || value.trim() != value
            || value.chars().count() > 512
            || value.chars().any(char::is_control)
        {
            return Err(format!(
                "Tool context {context_id}: the named agent's {label} must be an exact identifier without surrounding whitespace or control characters"
            ));
        }
    }
    match binding.memory {
        AgentDefinitionMemory::None | AgentDefinitionMemory::User
            if !binding.scope_key.is_empty() =>
        {
            return Err(format!(
                "Tool context {context_id}: the memory of a none/user agent cannot carry a workspace scope key"
            ))
        }
        AgentDefinitionMemory::Project | AgentDefinitionMemory::Local
            if binding.scope_key.is_empty()
                || binding.scope_key.trim() != binding.scope_key
                || binding.scope_key.chars().count() > 512
                || binding.scope_key.chars().any(char::is_control) =>
        {
            return Err(format!(
                "Tool context {context_id}: the memory of a project/local agent has no valid scope key"
            ))
        }
        _ => {}
    }
    Ok(())
}

fn validate_context_scope<'a>(
    roots: &'a [ContextItem],
    context_ids: &mut HashSet<String>,
    context_count: &mut usize,
    fork_scopes: &mut Vec<&'a [ContextItem]>,
) -> Result<(), String> {
    let mut pending = roots.iter().rev().collect::<Vec<_>>();
    while let Some(context) = pending.pop() {
        *context_count += 1;
        if *context_count > 100_000 {
            return Err("There are more than 100000 contexts".into());
        }
        insert_nonempty_unique(context_ids, context.id(), "context ID")?;
        match context {
            ContextItem::User {
                id,
                content,
                images,
                files,
                ..
            } => {
                if content.trim().is_empty() && images.is_empty() && files.is_empty() {
                    return Err(format!("User context {id} needs text, an image or a file"));
                }
                validate_image_list(images, &format!("User context {id}"))?;
                validate_file_list(files, &format!("User context {id}"))?;
            }
            ContextItem::Tool { id, result, .. } => {
                validate_image_list(&result.images, &format!("Tool context {id}"))?;
            }
            _ => {}
        }
        match context {
            ContextItem::Reasoning { .. } => {}
            ContextItem::Tool { id, subagent, .. } => {
                if let Some(subagent) = subagent {
                    if subagent.inherits_model_memory != subagent.fork_model_binding.is_some() {
                        return Err(format!(
                            "Tool context {id}: the conversation fork's inheritance marks do not match its exact bindings"
                        ));
                    }
                    if subagent.agent_definition.is_some()
                        && (subagent.inherits_model_memory || subagent.fork_model_binding.is_some())
                    {
                        return Err(format!(
                            "Tool context {id}: a subagent cannot declare both a conversation fork and a named agent definition"
                        ));
                    }
                    if let Some(binding) = subagent.fork_model_binding.as_ref() {
                        if subagent.name.is_none()
                            || subagent.kind != crate::model::SubagentRunKind::General
                        {
                            return Err(format!(
                                "Tool context {id}: the conversation fork has no ordinary addressable agent identity"
                            ));
                        }
                        validate_subagent_fork_binding(id, binding)?;
                    }
                    if let Some(binding) = subagent.agent_definition.as_ref() {
                        if subagent.name.is_none() {
                            return Err(format!(
                                "Tool context {id}: the named agent's record has no addressable runtime name"
                            ));
                        }
                        if subagent.kind != crate::model::SubagentRunKind::General {
                            return Err(format!(
                                "Tool context {id}: the record of a dedicated subagent cannot carry a named agent definition"
                            ));
                        }
                        validate_subagent_definition_binding(id, binding)?;
                    }
                    // A subagent record is a fork snapshot, not another archive location in the
                    // parent timeline. It may therefore retain the exact IDs it inherited from
                    // that timeline. Keep uniqueness strict inside each fork while sharing the
                    // global count limit. Queue the fork
                    // scope explicitly so a maliciously deep record tree cannot consume the call
                    // stack before the count limit rejects it.
                    fork_scopes.push(&subagent.contexts);
                }
            }
            ContextItem::System { .. }
            | ContextItem::User { .. }
            | ContextItem::Assistant { .. } => {}
        }
    }
    Ok(())
}

/// Validates a proposed conversation at the command boundary.
///
/// `stored` is the conversation as the store holds it; `None` falls back to the
/// snapshot's entry, which is right for a conversation that does not exist yet.
pub(crate) fn validate_incoming_conversation(
    document: &AppDocument,
    workspace_id: &str,
    conversation: &mut Conversation,
    stored: Option<&Conversation>,
    state: &AppState,
) -> Result<(), String> {
    // The legacy role list is migration input, never the renderer's to write:
    // it stays as committed, and a new conversation has none.
    conversation.settings.agent_definitions = document
        .workspaces
        .iter()
        .flat_map(|workspace| workspace.conversations.iter())
        .find(|candidate| candidate.id == conversation.id)
        .map(|candidate| candidate.settings.agent_definitions.clone())
        .unwrap_or_default();

    let tool_names = document
        .tools
        .iter()
        .map(|tool| tool.name.as_str())
        .collect::<HashSet<_>>();
    validate_conversation_shape(conversation, &tool_names)?;
    if !document
        .workspaces
        .iter()
        .any(|candidate| candidate.id == workspace_id)
    {
        return Err(format!("Workspace {workspace_id} does not exist"));
    }
    let previous = stored.or_else(|| {
        document
            .workspaces
            .iter()
            .flat_map(|workspace| workspace.conversations.iter())
            .map(|candidate| &**candidate)
            .find(|candidate| candidate.id == conversation.id)
    });
    // An extra working directory widens this conversation's filesystem boundary,
    // so the per-conversation write path enforces the same picker rule that
    // `validate_workspace_authorizations` applies to a whole-document save.
    validate_additional_directories(conversation, previous, state)?;
    let held_worktrees = document
        .workspaces
        .iter()
        .flat_map(|workspace| workspace.conversations.iter())
        .flat_map(|conversation| conversation.worktrees.iter())
        .collect::<Vec<_>>();
    validate_worktree_records(conversation, previous, &held_worktrees, state)
}

/// Reports whether a conversation update changes which roles it offers and so
/// requires durable persistence: deselecting a role revokes its children.
pub(crate) fn conversation_agent_ids_differ(
    previous: Option<&Conversation>,
    next: &Conversation,
) -> bool {
    previous.map(|conversation| conversation.settings.agent_ids.as_slice())
        != Some(next.settings.agent_ids.as_slice())
}

fn unique_nonempty<'a>(
    values: impl Iterator<Item = &'a str>,
    label: &str,
) -> Result<HashSet<&'a str>, String> {
    let mut unique = HashSet::new();
    for value in values {
        if value.trim().is_empty() {
            return Err(format!("The {label} cannot be empty"));
        }
        if !unique.insert(value) {
            return Err(format!("The {label} is repeated: {value}"));
        }
    }
    Ok(unique)
}

fn unique_trimmed_nonempty<'a>(
    values: impl Iterator<Item = &'a str>,
    label: &str,
) -> Result<HashSet<&'a str>, String> {
    let mut unique = HashSet::new();
    for value in values {
        let canonical = value.trim();
        if canonical.is_empty() {
            return Err(format!("The {label} cannot be empty"));
        }
        if !unique.insert(canonical) {
            return Err(format!("The {label} is repeated: {canonical}"));
        }
    }
    Ok(unique)
}

fn insert_nonempty_unique(
    values: &mut HashSet<String>,
    value: &str,
    label: &str,
) -> Result<(), String> {
    if value.trim().is_empty() {
        return Err(format!("The {label} cannot be empty"));
    }
    if !values.insert(value.to_owned()) {
        return Err(format!("The {label} is repeated: {value}"));
    }
    Ok(())
}

fn insert_runtime_identity_unique(
    values: &mut HashSet<String>,
    value: &str,
    label: &str,
) -> Result<(), String> {
    if value.trim().is_empty() {
        return Err(format!("The {label} cannot be empty"));
    }
    if value.trim() != value || value.len() > 256 || value.chars().any(char::is_control) {
        return Err(format!("The {label} must be an exact identifier without surrounding whitespace or control characters"));
    }
    if !values.insert(value.to_owned()) {
        return Err(format!("The {label} is repeated: {value}"));
    }
    Ok(())
}

fn preserve_corrupt_document(path: &Path) -> Result<(), String> {
    let parent = path
        .parent()
        .ok_or_else(|| "The data document has no parent directory".to_owned())?;
    let file_name = path
        .file_stem()
        .and_then(|name| name.to_str())
        .unwrap_or("document");
    let timestamp = Utc::now().format("%Y%m%dT%H%M%S%.3fZ");
    let backup = parent.join(format!("{file_name}.corrupt-{timestamp}.json"));
    fs::copy(path, &backup)
        .map_err(|error| format!("The data document is damaged and no copy could be saved to {}: {error}", backup.display()))?;
    Ok(())
}

pub(crate) fn atomic_write(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let parent = path
        .parent()
        .ok_or_else(|| "The path to write has no parent directory".to_owned())?;
    fs::create_dir_all(parent).map_err(|error| format!("Could not create the data directory: {error}"))?;

    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("document.json");
    let sequence = TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed);
    let temporary = parent.join(format!(
        ".{file_name}.tmp-{}-{sequence}",
        std::process::id()
    ));
    // Read before the temporary exists: it is the file being replaced whose
    // mode has to survive, and nothing of that file is left after the rename.
    let replaced_mode = replaced_file_mode(path);

    let result = (|| {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary)
            .map_err(|error| format!("Could not create the temporary data document: {error}"))?;
        file.write_all(bytes)
            .map_err(|error| format!("Could not write the temporary data document: {error}"))?;
        file.flush()
            .map_err(|error| format!("Could not flush the temporary data document: {error}"))?;
        carry_over_mode(&file, replaced_mode);
        file.sync_all()
            .map_err(|error| format!("Could not sync the temporary data document: {error}"))?;
        drop(file);
        replace_file(&temporary, path)
    })();

    if result.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    result
}

/// The permission bits of the regular file at `path`, if there is one.
///
/// The temporary file is created with the default mode, so renaming it over
/// an existing file would otherwise turn an executable script into a plain
/// one. A path that does not exist (a new file) has nothing to keep, and the
/// default mode applies, as it does for a data document written for the first
/// time.
#[cfg(unix)]
fn replaced_file_mode(path: &Path) -> Option<u32> {
    use std::os::unix::fs::PermissionsExt;
    let metadata = fs::metadata(path).ok()?;
    metadata
        .is_file()
        .then(|| metadata.permissions().mode() & 0o7777)
}

/// Windows needs no counterpart: `ReplaceFileW` keeps the replaced file's
/// attributes and ACL itself (see [`replace_file`]).
#[cfg(not(unix))]
fn replaced_file_mode(_path: &Path) -> Option<u32> {
    None
}

/// Gives the temporary file the mode of the file it is about to replace.
///
/// Best effort on purpose. The write itself has succeeded by now, and a
/// filesystem that cannot chmod (FAT, some network mounts) is better served by
/// the default mode than by a refusal to save.
#[cfg(unix)]
fn carry_over_mode(file: &File, mode: Option<u32>) {
    use std::os::unix::fs::PermissionsExt;
    if let Some(mode) = mode {
        let _ = file.set_permissions(fs::Permissions::from_mode(mode));
    }
}

#[cfg(not(unix))]
fn carry_over_mode(_file: &File, _mode: Option<u32>) {}

#[cfg(not(windows))]
fn replace_file(temporary: &Path, destination: &Path) -> Result<(), String> {
    fs::rename(temporary, destination).map_err(|error| format!("Could not replace the data document atomically: {error}"))?;
    if let Some(parent) = destination.parent() {
        File::open(parent)
            .and_then(|directory| directory.sync_all())
            .map_err(|error| format!("Could not sync the data directory: {error}"))?;
    }
    Ok(())
}

#[cfg(windows)]
fn replace_file(temporary: &Path, destination: &Path) -> Result<(), String> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Storage::FileSystem::{ReplaceFileW, REPLACEFILE_WRITE_THROUGH};

    if !destination.exists() {
        match fs::rename(temporary, destination) {
            Ok(()) => return Ok(()),
            Err(error) if error.kind() != std::io::ErrorKind::AlreadyExists => {
                return Err(format!("Could not install the data document: {error}"));
            }
            Err(_) => {}
        }
    }

    let destination_wide = destination
        .as_os_str()
        .encode_wide()
        .chain(Some(0))
        .collect::<Vec<_>>();
    let temporary_wide = temporary
        .as_os_str()
        .encode_wide()
        .chain(Some(0))
        .collect::<Vec<_>>();
    let replaced = unsafe {
        ReplaceFileW(
            destination_wide.as_ptr(),
            temporary_wide.as_ptr(),
            std::ptr::null(),
            REPLACEFILE_WRITE_THROUGH,
            std::ptr::null(),
            std::ptr::null(),
        )
    };
    if replaced == 0 {
        Err(format!(
            "Could not replace the data document atomically: {}",
            std::io::Error::last_os_error()
        ))
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{
        AgentDefinition, AgentDefinitionMemory, AgentModelSelection, ContextItem,
        ConversationBranch, ImageAttachment, ModelProfile, ModelUsage, QueuedMessage,
        ReasoningContent, SubagentRunRecord, SubagentRunStatus, ToolResult,
        UserAbortedTaskMetrics, UserAbortedTaskRecord,
    };

    /// The id the fixtures below select: a role file the document cannot see,
    /// standing in for one bound to a provider's model.
    const SELECTED_ROLE_ID: &str = "agent_user_mew_0000a11e";

    /// Builds a document whose presets and conversations select a role, with a
    /// provider carrying the model such a role would be bound to.
    fn document_with_bound_role(provider_id: &str, model_id: &str) -> AppDocument {
        let mut document = default_document();
        if let Some(provider) = document
            .assets
            .api_providers
            .iter_mut()
            .find(|provider| provider.id == provider_id)
        {
            provider.models = vec![test_model(model_id)];
        }
        for preset in &mut document.presets.conversation_presets {
            preset.settings.agent_ids = vec![SELECTED_ROLE_ID.into()];
        }
        for workspace in &mut document.workspaces {
            for conversation in &mut workspace.conversations {
                conversation.settings.agent_ids = vec![SELECTED_ROLE_ID.into()];
            }
        }
        document
    }

    /// Every role selection in the document, preset and conversation alike.
    fn selected_role_ids(document: &AppDocument) -> Vec<Vec<String>> {
        document
            .presets
            .conversation_presets
            .iter()
            .map(|preset| preset.settings.agent_ids.clone())
            .chain(
                document
                    .workspaces
                    .iter()
                    .flat_map(|workspace| workspace.conversations.iter())
                    .map(|conversation| conversation.settings.agent_ids.clone()),
            )
            .collect()
    }

    /// Disabling a provider leaves its existing role bindings intact; runtime availability is checked separately.
    #[test]
    fn disabling_a_bound_provider_keeps_the_binding_and_still_saves() {
        let previous = document_with_bound_role("openai_responses", "gpt-5");
        let state = AppState::default();
        assert!(validate_save_transition(&previous, &previous, &state).is_ok());

        let mut disabled = previous.clone();
        disabled
            .assets
            .api_providers
            .iter_mut()
            .find(|provider| provider.id == "openai_responses")
            .unwrap()
            .enabled = false;
        // Update the active provider as the UI does when disabling the bound provider.
        disabled.global_settings.active_provider_id = Some("openai_chat".into());

        let canonical = validate_save_transition(&previous, &disabled, &state)
            .expect("it must be possible to save with a provider turned off that a role is bound to");
        let selections = selected_role_ids(&canonical);
        assert!(!selections.is_empty(), "the fixture must really have the role chosen");
        for ids in selections {
            assert_eq!(ids, [SELECTED_ROLE_ID], "turning it off should not rewrite the role's choice");
        }
    }

    /// Removing a provider row leaves its bindings intact and permits saving.
    #[test]
    fn deleting_the_bound_provider_keeps_the_binding_instead_of_refusing_the_save() {
        let previous = document_with_bound_role("openai_responses", "gpt-5");
        let state = AppState::default();

        let mut removed = previous.clone();
        removed
            .assets
            .api_providers
            .retain(|provider| provider.id != "openai_responses");
        removed.global_settings.active_provider_id = Some("openai_chat".into());

        validate_save_transition(&previous, &removed, &state)
            .expect("it must be possible to save with a provider deleted that a role is bound to");

        // Assert against the host-canonical document produced at the true save boundary.
        let canonical = prepare_save_transition(&previous, &removed, &state)
            .expect("the save boundary must accept this deletion");
        let selections = selected_role_ids(&canonical);
        assert!(!selections.is_empty(), "both the preset and the conversation have to be asserted");
        for ids in &selections {
            assert_eq!(ids, &[SELECTED_ROLE_ID], "the choice must be kept as it is: signed out and gone for good look the same in the stored data");
        }

        // Saving again changes nothing further.
        let again = prepare_save_transition(&canonical, &canonical, &state)
            .unwrap();
        assert_eq!(selected_role_ids(&again), selections);
    }

    /// Adopting archived conversations drops retired enabled-tool names so configuration remains writable.
    #[test]
    fn adopting_a_conversation_that_enables_a_retired_tool_drops_the_name_instead_of_refusing() {
        let state = AppState::default();
        let retired = "goal";

        // The host-stored conversation enables a retired tool.
        let mut previous = default_document();
        let conversation = &mut previous.workspaces[0].conversations[0];
        conversation.settings.enabled_tools.push(retired.into());
        assert!(
            !previous.tools.iter().any(|tool| tool.name == retired),
            "premise: {retired} is no longer in the catalog, or this test proves nothing"
        );

        // Renderer proposals contain no conversations and use the current tool catalog.
        let mut proposal = previous.clone();
        for workspace in &mut proposal.workspaces {
            workspace.conversations = Vec::new();
        }

        let canonical = prepare_save_transition(&previous, &proposal, &state)
            .expect("an old conversation with a retired tool enabled must still be savable");

        let adopted = &canonical.workspaces[0].conversations[0];
        assert!(
            !adopted
                .settings
                .enabled_tools
                .iter()
                .any(|name| name == retired),
            "a retired tool's name must be dropped silently"
        );
        assert!(
            adopted
                .settings
                .enabled_tools
                .iter()
                .all(|name| canonical.tools.iter().any(|tool| &tool.name == name)),
            "the other enabled entries must be kept as they are"
        );
    }

    /// The unsent new task's settings round-trip through a save; a retired tool
    /// leaves them, and a draft that still does not validate is dropped rather
    /// than refusing the whole document.
    #[test]
    fn a_stored_draft_sheds_retired_tools_and_never_blocks_the_save() {
        let state = AppState::default();
        let retired = "goal";
        let previous = default_document();
        let mut settings = previous.workspaces[0].conversations[0].settings.clone();
        let kept = settings.enabled_tools.clone();
        settings.enabled_tools.push(retired.into());

        let mut proposal = previous.clone();
        proposal.workspaces[0].draft_conversation =
            Some(crate::model::DraftConversationSnapshot {
                settings: settings.clone(),
                preset_id: "preset_codex".into(),
            });
        let canonical = prepare_save_transition(&previous, &proposal, &state)
            .expect("a draft with a retired tool must not block the save");
        let draft = canonical.workspaces[0]
            .draft_conversation
            .clone()
            .expect("the draft's own settings must be kept");
        assert_eq!(draft.settings.enabled_tools, kept, "only retired tool names are dropped");
        assert_eq!(draft.preset_id, "preset_codex");

        let mut unusable = proposal.clone();
        unusable.workspaces[0].draft_conversation =
            Some(crate::model::DraftConversationSnapshot {
                settings,
                preset_id: "p".repeat(129),
            });
        let canonical = prepare_save_transition(&previous, &unusable, &state)
            .expect("a draft that does not validate is dropped, and the document is saved as usual");
        assert!(canonical.workspaces[0].draft_conversation.is_none());
    }

    /// What a project's new tasks open with is kept beside its preset. The anchor
    /// is rebuilt field by field, so a field left out of it would be lost here.
    #[test]
    fn a_projects_templates_survive_a_save() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("document.v1.json");
        let mut document = default_document();
        assert!(document.workspaces.len() > 1);
        document.workspaces[0].default_conversation_template_id = Some(String::new());
        document.workspaces[0].last_conversation_template_id = "template_a".into();
        save_all(&path, &document).unwrap();

        let loaded = load_or_recover(&path).unwrap();
        assert_eq!(
            loaded.workspaces[0].default_conversation_template_id.as_deref(),
            Some(""),
            "\"none\" and \"last used\" are two choices"
        );
        assert_eq!(loaded.workspaces[0].last_conversation_template_id, "template_a");
        assert_eq!(loaded.workspaces[1].default_conversation_template_id, None);

        document.workspaces[0].last_conversation_template_id = "t".repeat(129);
        assert!(validate_shape(&document).unwrap_err().contains("is too long"));
    }

    /// A folder another build wrote holds that build's tool catalog: here one
    /// without `read` and with a tool of its own, as an app built from this
    /// code leaves it when pointed at this folder. A start puts this build's
    /// catalog back, so the conversation that enables `read` loads again; the
    /// foreign name leaves the presets and the remembered settings, the
    /// built-in preset is drawn again from the whole catalog, and the file is
    /// rewritten, so the next start has nothing to adopt.
    #[test]
    fn a_start_adopts_this_builds_tool_catalog_over_another_builds() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("document.v1.json");
        let foreign = "market_quote";
        let catalog = crate::catalog::tool_catalog();

        let mut document = default_document();
        let conversation_id = document.workspaces[0].conversations[0].id.clone();
        assert!(
            document.workspaces[0].conversations[0]
                .settings
                .enabled_tools
                .iter()
                .any(|name| name == "read"),
            "premise: this conversation has read enabled"
        );
        let mut other = catalog[0].clone();
        other.name = foreign.into();
        document.tools.retain(|tool| tool.name != "read");
        document.tools.push(other);
        let mut own = crate::catalog::builtin_preset(&document.tools, None);
        own.id = "preset_own".into();
        own.settings.enabled_tools = vec!["ls".into(), foreign.into()];
        document.presets.conversation_presets.push(own);
        let mut remembered = document.workspaces[0].conversations[0].settings.clone();
        remembered.enabled_tools = vec![foreign.into(), "grep".into()];
        document.workspaces[0].last_conversation_settings = Some(remembered);
        save_all(&path, &document).unwrap();

        let loaded = load_or_recover(&path).unwrap();
        assert_eq!(loaded.tools, catalog);
        assert!(
            loaded
                .workspaces
                .iter()
                .flat_map(|workspace| workspace.conversations.iter())
                .any(|conversation| conversation.id == conversation_id),
            "a conversation with read enabled must be assembled again"
        );
        let own = loaded
            .presets
            .conversation_presets
            .iter()
            .find(|preset| preset.id == "preset_own")
            .unwrap();
        assert_eq!(own.settings.enabled_tools, vec!["ls".to_owned()]);
        assert_eq!(
            loaded.workspaces[0]
                .last_conversation_settings
                .as_ref()
                .unwrap()
                .enabled_tools,
            vec!["grep".to_owned()]
        );
        assert!(builtin_preset_of(&loaded)
            .settings
            .enabled_tools
            .iter()
            .any(|name| name == "read"));

        let on_disk: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        let names = on_disk["tools"]
            .as_array()
            .unwrap()
            .iter()
            .map(|tool| tool["name"].as_str().unwrap().to_owned())
            .collect::<Vec<_>>();
        assert_eq!(
            names,
            catalog.iter().map(|tool| tool.name.clone()).collect::<Vec<_>>()
        );
        assert!(!read_document_with(&path, Bodies::Keep).unwrap().catalog_adopted);
    }

    /// A conversation write keeps a role selection whose provider is gone, and
    /// never takes a legacy role list from the renderer: that list is
    /// migration input, kept as the host committed it.
    #[test]
    fn a_conversation_write_keeps_a_stale_binding_instead_of_being_refused() {
        let state = AppState::default();
        let mut committed = document_with_bound_role("openai_responses", "gpt-5");
        committed
            .assets
            .api_providers
            .retain(|provider| provider.id != "openai_responses");
        committed.global_settings.active_provider_id = Some("openai_chat".into());
        committed = prepare_save_transition(&committed.clone(), &committed, &state)
            .unwrap();

        // The renderer still selects the role, and smuggles a legacy role list
        // bound to the removed provider.
        let mut conversation = committed.workspaces[0].conversations[0].clone();
        let mut smuggled = test_agent_definition("mew");
        smuggled.model_selection = AgentModelSelection::Explicit {
            provider_id: "openai_responses".into(),
            model_id: "gpt-5".into(),
        };
        conversation.settings.agent_definitions = vec![smuggled];
        let workspace_id = committed.workspaces[0].id.clone();
        validate_incoming_conversation(&committed, &workspace_id, &mut conversation, None, &state)
            .expect("one stale binding should not block writing the whole conversation");
        assert_eq!(conversation.settings.agent_ids, [SELECTED_ROLE_ID]);
        assert!(
            conversation.settings.agent_definitions.is_empty(),
            "only the list the host committed counts as the old role list"
        );

        // Nor can a whole-document save write one into a preset.
        let mut proposal = committed.clone();
        proposal.presets.conversation_presets[0].settings.agent_definitions =
            vec![test_agent_definition("smuggled")];
        let saved = prepare_save_transition(&committed, &proposal, &state)
            .unwrap();
        assert!(saved.presets.conversation_presets[0].settings.agent_definitions.is_empty());
    }

    /// Writes an archive whose provider models carry `stored` verbatim as their
    /// `reasoningContent` (omitting the key entirely for `None`), then loads it.
    fn load_with_stored_reasoning_content(
        directory: &Path,
        provider_id: &str,
        stored: Option<&str>,
    ) -> ModelProfile {
        load_with_stored_model_key(
            directory,
            provider_id,
            "reasoningContent",
            stored.map(|value| serde_json::json!(value)),
            SCHEMA_VERSION,
        )
    }

    /// Writes an archive at `schema` whose provider models carry `stored`
    /// verbatim under `key` (omitting the key entirely for `None`), then loads it.
    fn load_with_stored_model_key(
        directory: &Path,
        provider_id: &str,
        key: &str,
        stored: Option<serde_json::Value>,
        schema: u32,
    ) -> ModelProfile {
        let mut document = default_document();
        let provider = document
            .assets
            .api_providers
            .iter_mut()
            .find(|provider| provider.id == provider_id)
            .expect("the seed document has this provider");
        provider.models = vec![test_model("m")];
        provider.active_model_id = Some("m".into());
        let path = directory.join("document.v1.json");
        save_all(&path, &document).unwrap();

        // Reach past the serializer: the struct can no longer express either of
        // the two shapes this migration exists for.
        let mut anchor: serde_json::Value =
            serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        anchor["schemaVersion"] = serde_json::json!(schema);
        for provider in anchor["assets"]["apiProviders"].as_array_mut().unwrap() {
            for model in provider["models"].as_array_mut().unwrap() {
                let model = model.as_object_mut().unwrap();
                match &stored {
                    Some(value) => {
                        model.insert(key.into(), value.clone());
                    }
                    None => {
                        model.remove(key);
                    }
                }
            }
        }
        fs::write(&path, serde_json::to_vec_pretty(&anchor).unwrap()).unwrap();

        let loaded = read_document(&path).expect("an old archive must still load");
        // Loading twice must land on the same value: the pre-pass runs on every
        // load, including the one that reads back what it just wrote.
        let reloaded = read_document(&path).unwrap();
        assert_eq!(loaded, reloaded, "the migration is not idempotent");
        loaded
            .assets
            .api_providers
            .iter()
            .find(|provider| provider.id == provider_id)
            .unwrap()
            .models[0]
            .clone()
    }

    /// `claude_executable` was where the user named their own Claude Code
    /// install. Korat ships that executable now, so the setting is gone — and a
    /// retired setting sits in the *key* position of a `BTreeMap<FamilySetting,
    /// String>`, where an unknown variant fails the whole document. An archive
    /// that carries one must still load, with the field dropped.
    #[test]
    fn an_archive_carrying_the_retired_claude_executable_setting_still_loads() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("document.v1.json");
        save_all(&path, &default_document()).unwrap();

        // Reach past the serializer twice over: the enum can no longer express
        // this key, and the built-in Claude Agent row is seeded by the renderer
        // rather than by `default_document`.
        let mut anchor: serde_json::Value =
            serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        let providers = anchor["assets"]["apiProviders"].as_array_mut().unwrap();
        providers.push(serde_json::json!({
            "id": "claude-agent-legacy",
            "name": "Claude Agent",
            "family": "claude_agent",
            "baseUrl": "",
            "familySettings": { "claude_executable": "C:\\Users\\me\\.local\\bin\\claude.exe" },
        }));
        // A surviving setting on another family must not be swept up with it.
        providers.push(serde_json::json!({
            "id": "bedrock-legacy",
            "name": "Bedrock",
            "family": "bedrock",
            "baseUrl": "",
            "familySettings": { "region": "us-east-1", "claude_executable": "/nonsense" },
        }));
        fs::write(&path, serde_json::to_vec_pretty(&anchor).unwrap()).unwrap();

        let loaded = read_document(&path).expect("an old archive must still load");
        let reloaded = read_document(&path).unwrap();
        assert_eq!(loaded, reloaded, "the migration is not idempotent");
        let find = |id: &str| {
            loaded
                .assets
                .api_providers
                .iter()
                .find(|provider| provider.id == id)
                .unwrap_or_else(|| panic!("the row of {id} must still be there"))
        };
        assert!(
            find("claude-agent-legacy").family_settings.is_empty(),
            "{:?}",
            find("claude-agent-legacy").family_settings
        );
        assert_eq!(
            find("bedrock-legacy")
                .family_settings
                .get(&crate::model::FamilySetting::Region)
                .map(String::as_str),
            Some("us-east-1"),
            "only retired keys should be dropped"
        );
        assert_eq!(
            find("bedrock-legacy").family_settings.len(),
            1,
            "retired keys are dropped on other families too"
        );
    }

    /// `promptCache` is newer than schema 2. A schema-2 archive that never had
    /// the key, or a hand-edited one carrying a non-boolean, loads as enabled —
    /// the default Claude Code applies — while an explicit `false` is the user's
    /// choice and survives. The family plays no part: a boolean has no
    /// family-derived default.
    #[test]
    fn an_archive_without_a_prompt_cache_flag_loads_as_enabled() {
        let directory = tempfile::tempdir().unwrap();
        let cases: [(&str, Option<serde_json::Value>, u32, bool); 5] = [
            ("missing-2", None, 2, true),
            ("missing-3", None, SCHEMA_VERSION, true),
            (
                "string",
                Some(serde_json::json!("yes")),
                SCHEMA_VERSION,
                true,
            ),
            ("false", Some(serde_json::json!(false)), 2, false),
            ("true", Some(serde_json::json!(true)), SCHEMA_VERSION, true),
        ];
        for (name, stored, schema, expected) in cases {
            for provider_id in ["anthropic_messages", "openai_chat"] {
                let case = directory.path().join(format!("{name}-{provider_id}"));
                std::fs::create_dir_all(&case).unwrap();
                let model = load_with_stored_model_key(
                    &case,
                    provider_id,
                    "promptCache",
                    stored.clone(),
                    schema,
                );
                assert_eq!(model.prompt_cache, expected, "{name} on {provider_id}");
            }
        }
    }

    /// The append capabilities are newer than schema 3. A schema-3 archive has
    /// them declared once on load, from what Korat knows of each model at its
    /// endpoint — never on a relay, whose user declares them — and a schema-4
    /// archive is the user's: a capability taken off stays off.
    #[test]
    fn an_archive_from_before_the_append_capabilities_declares_what_korat_knows_once() {
        use crate::model::ModelCapability::{ImageRecognition, SystemAppend, ToolAppend};
        let load = |base_url: &str, model_id: &str, schema: u32| {
            let directory = tempfile::tempdir().unwrap();
            let path = directory.path().join("document.v1.json");
            let mut document = default_document();
            let provider = document
                .assets
                .api_providers
                .iter_mut()
                .find(|provider| provider.id == "anthropic_messages")
                .expect("the seed document has this provider");
            provider.base_url = base_url.into();
            let mut model = test_model(model_id);
            model.capabilities = [ImageRecognition].into();
            provider.models = vec![model];
            provider.active_model_id = Some(model_id.into());
            save_all(&path, &document).unwrap();
            let mut anchor: serde_json::Value =
                serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
            anchor["schemaVersion"] = serde_json::json!(schema);
            fs::write(&path, serde_json::to_vec_pretty(&anchor).unwrap()).unwrap();
            read_document(&path)
                .unwrap()
                .assets
                .api_providers
                .into_iter()
                .find(|provider| provider.id == "anthropic_messages")
                .unwrap()
                .models
                .remove(0)
                .capabilities
        };
        let official = "https://api.anthropic.com/v1";
        assert_eq!(
            load(official, "claude-opus-5-5", 3),
            [ImageRecognition, ToolAppend, SystemAppend].into()
        );
        assert_eq!(load(official, "claude-sonnet-5", 3), [ImageRecognition].into());
        assert_eq!(
            load("https://relay.example.com/v1", "claude-opus-5-5", 3),
            [ImageRecognition].into()
        );
        assert_eq!(load(official, "claude-opus-5-5", 4), [ImageRecognition].into());
        assert_eq!(load(official, "claude-opus-5-5", SCHEMA_VERSION), [ImageRecognition].into());
    }

    /// `async_tools` is newer than schema 4 and `native_compaction` than
    /// schema 5. An older archive has each declared once on load where Korat
    /// knows the model has it — without touching the capabilities the archive
    /// is already new enough to hold, which are the user's — and a current
    /// archive is the user's entirely.
    #[test]
    fn an_archive_from_before_asynchronous_tools_declares_what_korat_knows_once() {
        use crate::model::ModelCapability::{
            AsyncTools, ImageRecognition, NativeCompaction, SystemAppend, ToolAppend,
        };
        let load = |base_url: &str, model_id: &str, schema: u32| {
            let directory = tempfile::tempdir().unwrap();
            let path = directory.path().join("document.v1.json");
            let mut document = default_document();
            let provider = document
                .assets
                .api_providers
                .iter_mut()
                .find(|provider| provider.id == "openai_responses")
                .expect("the seed document has a Responses provider");
            let provider_id = provider.id.clone();
            provider.base_url = base_url.into();
            let mut model = test_model(model_id);
            model.capabilities = [ImageRecognition].into();
            provider.models = vec![model];
            provider.active_model_id = Some(model_id.into());
            save_all(&path, &document).unwrap();
            let mut anchor: serde_json::Value =
                serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
            anchor["schemaVersion"] = serde_json::json!(schema);
            fs::write(&path, serde_json::to_vec_pretty(&anchor).unwrap()).unwrap();
            read_document(&path)
                .unwrap()
                .assets
                .api_providers
                .into_iter()
                .find(|provider| provider.id == provider_id)
                .unwrap()
                .models
                .remove(0)
                .capabilities
        };
        let official = "https://api.openai.com/v1";
        assert_eq!(
            load(official, "gpt-6-astra", 4),
            [ImageRecognition, AsyncTools, NativeCompaction].into()
        );
        assert_eq!(load(official, "gpt-5.5", 4), [ImageRecognition, NativeCompaction].into());
        assert_eq!(load("https://relay.example.com/v1", "gpt-6-astra", 4), [ImageRecognition].into());
        assert_eq!(
            load(official, "gpt-6-astra", 3),
            [ImageRecognition, ToolAppend, SystemAppend, AsyncTools, NativeCompaction].into()
        );
        // A schema-5 archive already holds `async_tools`: only native
        // compaction is new to it.
        assert_eq!(load(official, "gpt-6-astra", 5), [ImageRecognition, NativeCompaction].into());
        assert_eq!(load(official, "gpt-6-astra", SCHEMA_VERSION), [ImageRecognition].into());
    }

    /// `reasoningContent` used to be omissible and to have an `auto` variant that
    /// resolved by family at request time. Both are gone, so an archive written
    /// before this change has to be resolved on load or a Responses model
    /// silently stops asking for ciphertext.
    #[test]
    fn an_archive_without_an_explicit_reasoning_form_resolves_by_family_on_load() {
        let directory = tempfile::tempdir().unwrap();
        for (index, stored) in [None, Some("auto")].into_iter().enumerate() {
            let responses = directory.path().join(format!("responses-{index}"));
            std::fs::create_dir_all(&responses).unwrap();
            assert_eq!(
                load_with_stored_reasoning_content(&responses, "openai_responses", stored)
                    .reasoning_content,
                ReasoningContent::Encrypted,
                "{stored:?} of the Responses family must parse as ciphertext"
            );

            let chat = directory.path().join(format!("chat-{index}"));
            std::fs::create_dir_all(&chat).unwrap();
            assert_eq!(
                load_with_stored_reasoning_content(&chat, "openai_chat", stored).reasoning_content,
                ReasoningContent::Plaintext,
                "{stored:?} of the Chat family must parse as plaintext"
            );
        }
    }

    /// An explicit form is the user's own choice and outranks the family default.
    #[test]
    fn an_explicit_reasoning_form_survives_the_load_migration_untouched() {
        let directory = tempfile::tempdir().unwrap();
        let plaintext = directory.path().join("plaintext");
        std::fs::create_dir_all(&plaintext).unwrap();
        assert_eq!(
            load_with_stored_reasoning_content(&plaintext, "openai_responses", Some("plaintext"))
                .reasoning_content,
            ReasoningContent::Plaintext,
            "plaintext on the Responses family is the user's explicit choice; the migration should not rewrite it"
        );

        let encrypted = directory.path().join("encrypted");
        std::fs::create_dir_all(&encrypted).unwrap();
        assert_eq!(
            load_with_stored_reasoning_content(&encrypted, "openai_chat", Some("encrypted"))
                .reasoning_content,
            ReasoningContent::Encrypted,
            "the same goes for ciphertext on the Chat family"
        );
    }

    /// The capability catalog shrank to a single slug. A retired slug is an unknown
    /// enum *variant* rather than an unknown field, so serde rejects the entire
    /// anchor instead of skipping the entry — without the load-time prune the app
    /// quarantines the document and rebuilds it empty, and every provider the user
    /// had configured disappears.
    #[test]
    fn an_archive_carrying_retired_capability_slugs_still_loads() {
        let directory = tempfile::tempdir().unwrap();
        let mut document = default_document();
        let provider = document
            .assets
            .api_providers
            .iter_mut()
            .find(|provider| provider.id == "openai_responses")
            .expect("the seed document has this provider");
        provider.models = vec![test_model("m")];
        provider.active_model_id = Some("m".into());
        let path = directory.path().join("document.v1.json");
        save_all(&path, &document).unwrap();

        // Reach past the serializer: the enum can no longer express the retired slugs.
        let mut anchor: serde_json::Value =
            serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        for provider in anchor["assets"]["apiProviders"].as_array_mut().unwrap() {
            for model in provider["models"].as_array_mut().unwrap() {
                model.as_object_mut().unwrap().insert(
                    "capabilities".into(),
                    serde_json::json!([
                        "function_call",
                        "image_recognition",
                        "reasoning",
                        "image_generation",
                        "audio_generation",
                        "audio_transcript",
                        "embedding",
                        "rerank"
                    ]),
                );
            }
        }
        fs::write(&path, serde_json::to_vec_pretty(&anchor).unwrap()).unwrap();

        let loaded = read_document(&path).expect("an old archive with a retired capability slot must still load");
        let reloaded = read_document(&path).unwrap();
        assert_eq!(loaded, reloaded, "the migration is not idempotent");
        assert_eq!(
            loaded
                .assets
                .api_providers
                .iter()
                .find(|provider| provider.id == "openai_responses")
                .expect("the provider must still be there")
                .models[0]
                .capabilities,
            std::collections::BTreeSet::from([crate::model::ModelCapability::ImageRecognition]),
            "the retired slot must be dropped, leaving only the vision input that is still in the catalog"
        );
    }

    /// Loading keeps a dangling role selection instead of rejecting the
    /// document, and moves the roles a conversation kept before roles were
    /// files into role files it then selects — bound model included.
    #[test]
    fn loading_keeps_a_dangling_binding_instead_of_dropping_the_conversation() {
        let directory = tempfile::tempdir().unwrap();
        let mut document = document_with_bound_role("openai_responses", "gpt-5");
        let mut legacy = test_agent_definition("mew");
        legacy.model_selection = AgentModelSelection::Explicit {
            provider_id: "openai_responses".into(),
            model_id: "gpt-5".into(),
        };
        document.workspaces[0].conversations[0].settings.agent_definitions = vec![legacy];
        let conversation_id = document.workspaces[0].conversations[0].id.clone();
        let path = directory.path().join("document.v1.json");
        save_all(&path, &document).unwrap();

        // The stored conversation still contains the binding after its provider is removed.
        document
            .assets
            .api_providers
            .retain(|provider| provider.id != "openai_responses");
        document.global_settings.active_provider_id = Some("openai_chat".into());
        save_all(&path, &document).unwrap();

        let loaded = read_document(&path).expect("a dangling binding should not keep the document from loading");
        let conversation = loaded.workspaces[0]
            .conversations
            .iter()
            .find(|conversation| conversation.id == conversation_id)
            .expect("the conversation should not be dropped while loading");
        assert!(conversation.settings.agent_definitions.is_empty());
        assert_eq!(conversation.settings.agent_ids.len(), 2, "{:?}", conversation.settings.agent_ids);
        assert_eq!(conversation.settings.agent_ids[0], SELECTED_ROLE_ID);
        let agents = crate::agent_roles::user_agents_dir(directory.path()).unwrap();
        let exported: crate::agent_roles::AgentRoleFile =
            serde_json::from_slice(&fs::read(agents.join("mew.json")).unwrap()).unwrap();
        assert_eq!(
            exported.model_selection,
            AgentModelSelection::Explicit {
                provider_id: "openai_responses".into(),
                model_id: "gpt-5".into(),
            },
            "the role must recover by itself once this provider is back, so both ids must stay"
        );
        // The first load wrote the translation back to the store, so the next
        // finds the selection and nothing left to translate or export.
        let again = read_document(&path).unwrap();
        assert_eq!(
            again.workspaces[0].conversations[0].settings.agent_ids,
            conversation.settings.agent_ids
        );
        assert_eq!(fs::read_dir(&agents).unwrap().count(), 1);
    }

    /// What a load translates is written back to the conversation store. A
    /// path that reads the store rather than the loaded document — a
    /// workspace's re-read after a reorder or a delete, which commits the
    /// store's shells (`conversations::resync_workspace`), a fork or a
    /// handoff copying its source — then sees the role ids and no legacy
    /// list, and a role deselected since is not selected again by the next
    /// load.
    #[test]
    fn a_load_writes_translated_role_selections_back_to_the_store() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("document.v1.json");
        let mut document = default_document();
        document.workspaces[0].conversations[0].settings.agent_definitions =
            vec![test_agent_definition("mew")];
        let workspace_id = document.workspaces[0].id.clone();
        let conversation_id = document.workspaces[0].conversations[0].id.clone();
        save_all(&path, &document).unwrap();
        let store = crate::conversation_store::store_for(&path).unwrap();
        let stored = |store: &crate::conversation_store::ConversationStore| {
            store
                .workspace_conversation_shells(&workspace_id)
                .unwrap()
                .into_iter()
                .find(|conversation| conversation.id == conversation_id)
                .unwrap()
        };
        assert_eq!(stored(&store).settings.agent_definitions.len(), 1, "the store starts untranslated");

        let selected_before = document.workspaces[0].conversations[0].settings.agent_ids.len();
        let loaded = read_document(&path).unwrap();
        let ids = loaded.workspaces[0].conversations[0].settings.agent_ids.clone();
        assert_eq!(ids.len(), selected_before + 1, "{ids:?}");
        // What the workspace's re-read commits: the same ids, no legacy list.
        let shell = stored(&store);
        assert_eq!(shell.settings.agent_ids, ids);
        assert!(shell.settings.agent_definitions.is_empty());
        assert!(
            !serde_json::to_string(&shell.settings).unwrap().contains("agentDefinitions"),
            "the legacy key is gone from the row"
        );

        // Idempotent, and a deselection made since stays made.
        let mut deselected = shell.settings.clone();
        deselected.agent_ids.clear();
        store.put_conversation_settings(&conversation_id, &deselected).unwrap();
        let reloaded = read_document(&path).unwrap();
        assert!(reloaded.workspaces[0].conversations[0].settings.agent_ids.is_empty());
        assert!(stored(&store).settings.agent_ids.is_empty());
        let mut refreshed = reloaded.clone();
        refresh_conversation_shells(&path, &mut refreshed);
        assert!(refreshed.workspaces[0].conversations[0].settings.agent_ids.is_empty());
    }

    /// A conversation that selected a built-in role an earlier build shipped
    /// loads without it, and the store's row loses it too, so a re-read of
    /// the workspace cannot bring it back.
    #[test]
    fn a_load_drops_retired_built_in_roles_from_the_store() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("document.v1.json");
        let mut document = default_document();
        document.workspaces[0].conversations[0].settings.agent_ids =
            vec!["agent_builtin_sol".into(), "agent_user_reviewer_00000001".into()];
        let workspace_id = document.workspaces[0].id.clone();
        let conversation_id = document.workspaces[0].conversations[0].id.clone();
        save_all(&path, &document).unwrap();

        let loaded = read_document(&path).unwrap();
        assert_eq!(
            loaded.workspaces[0].conversations[0].settings.agent_ids,
            ["agent_user_reviewer_00000001"]
        );
        let store = crate::conversation_store::store_for(&path).unwrap();
        let shell = store
            .workspace_conversation_shells(&workspace_id)
            .unwrap()
            .into_iter()
            .find(|conversation| conversation.id == conversation_id)
            .unwrap();
        assert_eq!(shell.settings.agent_ids, ["agent_user_reviewer_00000001"]);
    }

    /// The anchor keeps no role rows: they are a scan the renderer repeats at
    /// every start, of files that may be large. A document whose catalog the
    /// renderer filled — even with one id twice — saves and loads.
    #[test]
    fn the_anchor_keeps_no_role_rows_and_never_refuses_a_save_over_them() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("document.v1.json");
        let mut document = default_document();
        let row = crate::agent_roles::AgentRoleDescriptor {
            descriptor: crate::model::ResourceDescriptor {
                id: "agent_user_reviewer_00000001".into(),
                name: "reviewer".into(),
                description: String::new(),
                location: "/home/.korat/agent/agents/reviewer.json".into(),
                source: crate::model::ResourceSource::User,
                available: true,
                workspace_key: None,
            },
            role: Some(serde_json::from_str(r#"{"name":"reviewer"}"#).unwrap()),
        };
        document.capabilities.agents = vec![row.clone(), row];
        validate_shape(&document).expect("role rows are no reason to refuse a save");
        save_all(&path, &document).unwrap();
        let anchor: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        assert_eq!(anchor["capabilities"]["agents"], serde_json::json!([]));
        let loaded = read_document(&path).unwrap();
        assert!(loaded.capabilities.agents.is_empty());
        assert_eq!(loaded.capabilities.skills, document.capabilities.skills);
    }

    /// A role bound to a model the provider has not fetched yet survives a full
    /// save/load cycle and starts resolving once the model row appears. This is
    /// the seeded-Codex-role case: signed out at first launch, working later.
    #[test]
    fn a_binding_to_an_unfetched_model_survives_and_recovers() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("document.v1.json");
        let mut document = document_with_bound_role("openai_responses", "not-fetched-yet");
        document
            .assets
            .api_providers
            .iter_mut()
            .find(|provider| provider.id == "openai_responses")
            .expect("the provider must be there")
            .models
            .clear();
        save_all(&path, &document).unwrap();

        let loaded = read_document(&path).expect("a model that was not fetched should not keep the document from loading");
        for ids in selected_role_ids(&loaded) {
            assert_eq!(ids, [SELECTED_ROLE_ID]);
        }
    }

    fn test_model(id: &str) -> ModelProfile {
        ModelProfile {
            id: id.into(),
            name: String::new(),
            group: String::new(),
            context_window: None,
            max_output_tokens: None,
            capabilities: Default::default(),
            reasoning_content: Default::default(),
            prompt_cache: true,
            cache_ttl_minutes: None,
        }
    }

    fn test_agent_definition(name: &str) -> AgentDefinition {
        AgentDefinition {
            enabled: true,
            deleted: false,
            name: name.into(),
            description: String::new(),
            source: AgentDefinitionSource::User,
            source_key: String::new(),
            revision: 1,
            memory_epoch: 1,
            model_selection: AgentModelSelection::Inherit,
            memory: AgentDefinitionMemory::None,
            effort: None,
            tools: None,
            disallowed_tools: Vec::new(),
            skill_ids: None,
            mcp_ids: None,
            hook_ids: None,
            search_provider: None,
            fetch_provider: None,
            max_results: crate::model::DEFAULT_SEARCH_MAX_RESULTS,
            compression_cutoff: crate::model::DEFAULT_SEARCH_CUTOFF_LIMIT,
            fetch_compression_cutoff: crate::model::DEFAULT_SEARCH_CUTOFF_LIMIT,
            domain_filter: None,
            include_domains: Vec::new(),
            exclude_domains: Vec::new(),
            max_searches_per_call: None,
            native_search_tool: None,
            native_fetch_tool: None,
            template_id: None,
            tool_description_file_id: None,
        }
    }

    fn default_conversation_preset_mut(
        document: &mut AppDocument,
    ) -> &mut ConversationPresetSettings {
        let id = document.presets.default_conversation_preset_id.clone();
        &mut document
            .presets
            .conversation_presets
            .iter_mut()
            .find(|preset| preset.id == id)
            .expect("default conversation preset must exist")
            .settings
    }

    fn user_context(id: &str) -> ContextItem {
        ContextItem::User {
            id: id.into(),
            content: format!("message from {id}"),
            images: Vec::new(),
            files: Vec::new(),
            created_at: "2026-01-01T00:00:00Z".into(),
        }
    }

    #[test]
    fn context_source_metadata_is_optional_and_does_not_define_timeline_structure() {
        let assistant = ContextItem::Assistant {
            id: "assistant-anchor".into(),
            content: String::new(),
            round: Some(1),
            model_turn_id: Some("turn-one".into()),
            interrupted: false,
            sources: Vec::new(),
            created_at: "2026-07-21T00:00:00Z".into(),
        };
        let tool = ContextItem::Tool {
            id: "local-tool-id".into(),
            tool_name: "read".into(),
            round: Some(1),
            model_turn_id: Some("turn-one".into()),
            provider_call_id: None,
            requested_input: None,
            input: serde_json::json!({"path":"a.txt"})
                .as_object()
                .unwrap()
                .clone(),
            result: ToolResult {
                success: true,
                output: "ok".into(),
                images: Vec::new(),
                diff: None,
                executed_at: "2026-07-21T00:00:01Z".into(),
                duration_ms: 1,
            },
            subagent: None,
            notice: None,
            created_at: "2026-07-21T00:00:01Z".into(),
        };

        assert!(validate_context_source_metadata(&[assistant.clone(), tool.clone()]).is_ok());
        assert!(validate_context_source_metadata(&[tool.clone()]).is_ok());

        let mut wrong_tool = tool;
        if let ContextItem::Tool { round, .. } = &mut wrong_tool {
            *round = Some(2);
        }
        assert!(validate_context_source_metadata(&[assistant.clone(), wrong_tool]).is_ok());
        assert!(validate_context_source_metadata(&[assistant.clone(), assistant]).is_ok());

        let invalid = ContextItem::Assistant {
            id: "invalid-source-id".into(),
            content: String::new(),
            round: None,
            model_turn_id: Some("   ".into()),
            interrupted: false,
            sources: Vec::new(),
            created_at: "2026-07-21T00:00:02Z".into(),
        };
        assert!(validate_context_source_metadata(&[invalid])
            .unwrap_err()
            .contains("modelTurnId"));
    }

    fn ask_user_tool_context(context_id: &str) -> ContextItem {
        ContextItem::Tool {
            id: context_id.into(),
            tool_name: "ask_user".into(),
            round: Some(1),
            model_turn_id: None,
            provider_call_id: None,
            requested_input: None,
            input: serde_json::from_value(serde_json::json!({
                "questions": [{
                    "question": "Continue?",
                    "header": "Choice",
                    "options": [
                        { "label": "Yes", "description": "Continue" },
                        { "label": "No", "description": "Stop" }
                    ],
                    "multiSelect": false
                }]
            }))
            .unwrap(),
            result: ToolResult {
                success: true,
                // What an `ask_user` result read like while answers still
                // arrived as the next user message.
                output: "Asked the user; this turn is paused.".into(),
                images: Vec::new(),
                diff: None,
                executed_at: "2026-01-01T00:02:00Z".into(),
                duration_ms: 0,
            },
            subagent: None,
            notice: None,
            created_at: "2026-01-01T00:02:00Z".into(),
        }
    }

    fn subagent_record_tool(id: &str, name: &str, contexts: Vec<ContextItem>) -> ContextItem {
        ContextItem::Tool {
            id: id.into(),
            tool_name: "agent_spawn".into(),
            round: Some(1),
            model_turn_id: None,
            provider_call_id: None,
            requested_input: None,
            input: serde_json::from_value(serde_json::json!({
                "prompt": format!("task for {name}"),
                "name": name
            }))
            .unwrap(),
            result: ToolResult {
                success: true,
                output: format!("子代理 {name} 已派生"),
                images: Vec::new(),
                diff: None,
                executed_at: "2026-01-01T00:02:00Z".into(),
                duration_ms: 1,
            },
            subagent: Some(SubagentRunRecord {
                kind: crate::model::SubagentRunKind::General,
                name: Some(name.into()),
                label: None,
                inherits_model_memory: false,
                fork_model_binding: None,
                agent_definition: None,
                task: format!("task for {name}"),
                status: SubagentRunStatus::Completed,
                contexts,
                updates: Vec::new(),
                structured_output: None,
                output_schema: None,
                usage: ModelUsage::default(),
            }),
            notice: None,
            created_at: "2026-01-01T00:02:00Z".into(),
        }
    }

    fn subagent_nested_tool(id: &str) -> ContextItem {
        ContextItem::Tool {
            id: id.into(),
            tool_name: "read".into(),
            round: Some(1),
            model_turn_id: Some("child-turn".into()),
            provider_call_id: None,
            requested_input: None,
            input: serde_json::from_value(serde_json::json!({
                "path": "README.md"
            }))
            .unwrap(),
            result: ToolResult {
                success: true,
                output: "trusted child output".into(),
                images: Vec::new(),
                diff: None,
                executed_at: "2026-07-24T00:00:00Z".into(),
                duration_ms: 2,
            },
            subagent: None,
            notice: None,
            created_at: "2026-07-24T00:00:00Z".into(),
        }
    }

    /// Validates registry shape at save time so unusable servers are rejected before model requests.
    #[test]
    fn validate_shape_bounds_execution_environments() {
        let base = default_document();

        let machine = crate::model::SshMachineConfig {
            id: "ssh_a".into(),
            name: "devbox".into(),
            host: "user@devbox.local".into(),
            port: 2222,
            ..Default::default()
        };

        let mut valid = base.clone();
        valid.assets.execution_environments.ssh_machines = vec![machine.clone()];
        valid.assets.execution_environments.env_vars.insert(
            "local|C:\\work\\app".into(),
            [("FOO".to_owned(), "bar".to_owned())].into(),
        );
        valid.assets.execution_environments.env_vars.insert(
            "wsl:Ubuntu|/home/dev/app".into(),
            [("A".to_owned(), "1".to_owned())].into(),
        );
        valid
            .assets
            .execution_environments
            .env_vars
            .insert("ssh:ssh_a|~/app".into(), Default::default());
        assert!(validate_shape(&valid).is_ok(), "a complete configuration must be accepted");

        // Dangling SSH environment tables remain valid, and so do tables from
        // before variables belonged to workspaces.
        let mut dangling = base.clone();
        for key in ["ssh:gone|/srv/app", "ssh:gone", "local", "wsl:Ubuntu"] {
            dangling
                .assets
                .execution_environments
                .env_vars
                .insert(key.into(), Default::default());
        }
        assert!(validate_shape(&dangling).is_ok());

        for key in ["local|", "local|  ", "docker:x|/srv", "wsl:bad;name|/srv", "local|a\nb"] {
            let mut bad_workspace_key = base.clone();
            bad_workspace_key
                .assets
                .execution_environments
                .env_vars
                .insert(key.into(), Default::default());
            assert!(
                validate_shape(&bad_workspace_key).is_err(),
                "workspace environment key {key:?} must be refused"
            );
        }

        let mut bad_host = base.clone();
        bad_host.assets.execution_environments.ssh_machines =
            vec![crate::model::SshMachineConfig {
                host: "devbox --evil".into(),
                ..machine.clone()
            }];
        assert!(validate_shape(&bad_host).is_err(), "a host address cannot contain whitespace");

        let mut option_host = base.clone();
        option_host.assets.execution_environments.ssh_machines =
            vec![crate::model::SshMachineConfig {
                host: "-oProxyCommand=calc".into(),
                ..machine.clone()
            }];
        assert!(
            validate_shape(&option_host).is_err(),
            "a host address cannot start with -"
        );

        let mut bad_key = base.clone();
        bad_key
            .assets
            .execution_environments
            .env_vars
            .insert("docker:x".into(), Default::default());
        assert!(validate_shape(&bad_key).is_err(), "an unknown environment key must be refused");

        let mut bad_name = base.clone();
        bad_name
            .assets
            .execution_environments
            .env_vars
            .insert("local".into(), [("1BAD".to_owned(), "x".to_owned())].into());
        assert!(validate_shape(&bad_name).is_err(), "an invalid variable name must be refused");

        let mut reserved = base.clone();
        reserved.assets.execution_environments.env_vars.insert(
            "local".into(),
            [("KORAT_BROWSER_DEV_TOKEN".to_owned(), "x".to_owned())].into(),
        );
        assert!(
            validate_shape(&reserved).is_err(),
            "a name private to the harness must be refused"
        );

        let mut control_value = base.clone();
        control_value.assets.execution_environments.env_vars.insert(
            "local".into(),
            [(
                "FOO".to_owned(),
                "a
b"
                .to_owned(),
            )]
            .into(),
        );
        assert!(
            validate_shape(&control_value).is_err(),
            "control characters in a value must be refused"
        );

        // Conversation targets validate shape only: dangling machine IDs pass, invalid distro names do not.
        let mut wsl_target = base.clone();
        if let Some(conversation) = wsl_target
            .workspaces
            .first_mut()
            .and_then(|workspace| workspace.conversations.first_mut())
        {
            conversation.run_target = Some(crate::model::RunTarget::Wsl {
                distro: "Ubuntu".into(),
            });
        }
        assert!(validate_shape(&wsl_target).is_ok());

        let mut bad_distro = base.clone();
        if let Some(conversation) = bad_distro
            .workspaces
            .first_mut()
            .and_then(|workspace| workspace.conversations.first_mut())
        {
            conversation.run_target = Some(crate::model::RunTarget::Wsl {
                distro: "Ubuntu; rm -rf /".into(),
            });
        }
        assert!(
            validate_shape(&bad_distro).is_err(),
            "an invalid distribution name must be refused"
        );

        let mut dangling_machine = base.clone();
        if let Some(conversation) = dangling_machine
            .workspaces
            .first_mut()
            .and_then(|workspace| workspace.conversations.first_mut())
        {
            conversation.run_target = Some(crate::model::RunTarget::Ssh {
                machine_id: "gone".into(),
            });
        }
        assert!(
            validate_shape(&dangling_machine).is_ok(),
            "a dangling machine binding passes the persistence layer; dispatch reports it"
        );
    }

    /// A workspace's sandbox is keyed like its variables, and its lists are
    /// held to the same rules a conversation's were.
    #[test]
    fn validate_shape_bounds_workspace_sandboxes() {
        let base = default_document();
        let on = crate::model::SandboxSettings {
            enabled: true,
            writable: vec!["~/shared".into()],
            ..Default::default()
        };
        let mut valid = base.clone();
        for key in ["local|/work/app", "wsl:Ubuntu|/home/dev/app", "ssh:gone|~/app"] {
            valid
                .assets
                .execution_environments
                .sandboxes
                .insert(key.into(), on.clone());
        }
        valid
            .assets
            .execution_environments
            .sandboxes
            .insert("local|/work/off".into(), Default::default());
        assert!(validate_shape(&valid).is_ok(), "{:?}", validate_shape(&valid));

        // A sandbox belongs to a workspace, never to a bare machine.
        for key in ["local", "ssh:gone", "local|", "docker:x|/srv", "local|a\nb"] {
            let mut bad_key = base.clone();
            bad_key
                .assets
                .execution_environments
                .sandboxes
                .insert(key.into(), on.clone());
            assert!(validate_shape(&bad_key).is_err(), "sandbox key {key:?} must be refused");
        }

        let mut relative = base.clone();
        relative.assets.execution_environments.sandboxes.insert(
            "local|/work/app".into(),
            crate::model::SandboxSettings {
                writable: vec!["build".into()],
                ..on.clone()
            },
        );
        assert!(validate_shape(&relative).is_err(), "a writable folder must be an absolute path");

        let mut url = base.clone();
        let mut network = crate::model::SandboxNetworkSettings::default();
        network.allow.push("https://example.com/".into());
        url.assets.execution_environments.sandboxes.insert(
            "local|/work/app".into(),
            crate::model::SandboxSettings { network, ..on },
        );
        assert!(validate_shape(&url).is_err(), "a network rule must be a host name");
    }

    /// The sandbox used to be a setting of each conversation. One that was on
    /// moves onto every workspace the conversation works in that has not been
    /// decided yet — and never onto one whose sandbox has been.
    #[test]
    fn a_conversations_old_sandbox_moves_onto_its_workspaces() {
        let ssh = Some(crate::model::RunTarget::Ssh { machine_id: "devbox".into() });
        let mut document = default_document();
        let template = document.workspaces[0].conversations[0].clone();
        document.workspaces[0].kind = WorkspaceKind::Directory;
        document.workspaces[0].path = "/work/app".into();
        document.workspaces[0].additional_workspaces = vec![crate::model::AttachedWorkspace {
            machine: ssh.clone(),
            path: "/srv/api".into(),
        }];
        let sandbox = crate::model::SandboxSettings {
            enabled: true,
            writable: vec!["~/shared".into()],
            ..Default::default()
        };
        let mut sandboxed = template.clone();
        sandboxed.id = "conv-sandboxed".into();
        sandboxed.settings.legacy_sandbox = sandbox.clone();
        sandboxed.attached_workspaces = vec![
            crate::model::AttachedWorkspace { machine: None, path: "/work/extra".into() },
            crate::model::AttachedWorkspace { machine: None, path: "/work/decided".into() },
        ];
        let mut unsandboxed = template.clone();
        unsandboxed.id = "conv-plain".into();
        unsandboxed.attached_workspaces = vec![crate::model::AttachedWorkspace {
            machine: None,
            path: "/work/plain".into(),
        }];
        document.workspaces[0].conversations = vec![unsandboxed, sandboxed];
        // A temporary project has no workspace to hold one.
        let mut temporary = template;
        temporary.id = "conv-temporary".into();
        temporary.settings.legacy_sandbox = sandbox.clone();
        document
            .workspaces
            .iter_mut()
            .find(|workspace| workspace.kind == WorkspaceKind::Temporary)
            .expect("the temporary project")
            .conversations
            .push(temporary);
        let decided = crate::model::SandboxSettings::default();
        document
            .assets
            .execution_environments
            .sandboxes
            .insert("local|/work/decided".into(), decided.clone());

        assert!(lift_conversation_sandboxes(&mut document));

        let sandboxes = &document.assets.execution_environments.sandboxes;
        assert_eq!(
            sandboxes.keys().map(String::as_str).collect::<Vec<_>>(),
            ["local|/work/app", "local|/work/decided", "local|/work/extra", "ssh:devbox|/srv/api"]
        );
        assert_eq!(sandboxes["local|/work/app"], sandbox);
        assert_eq!(sandboxes["ssh:devbox|/srv/api"], sandbox);
        assert_eq!(sandboxes["local|/work/extra"], sandbox);
        assert_eq!(sandboxes["local|/work/decided"], decided);
        assert!(document
            .workspaces
            .iter()
            .flat_map(|workspace| &workspace.conversations)
            .all(|conversation| conversation.settings.legacy_sandbox == Default::default()));
        assert!(validate_shape(&document).is_ok(), "{:?}", validate_shape(&document));
        // Nothing is left to move on the next start.
        assert!(!lift_conversation_sandboxes(&mut document));
    }

    /// The old key is read, and never written back.
    #[test]
    fn a_conversations_old_sandbox_is_read_and_not_written() {
        let settings: ConversationSettings = serde_json::from_value(serde_json::json!({
            "enabledTools": [],
            "sandbox": { "enabled": true, "network": { "mode": "open" } }
        }))
        .expect("settings with a sandbox");
        assert!(settings.legacy_sandbox.enabled);
        assert_eq!(
            settings.legacy_sandbox.network.mode,
            crate::model::SandboxNetworkMode::Open
        );
        assert!(serde_json::to_value(&settings).unwrap().get("sandbox").is_none());
    }

    #[test]
    fn validate_shape_bounds_environment_tools() {
        let base = default_document();

        // Environment-tool executables are bare names used for process startup.
        let mut path_executable = base.clone();
        path_executable.global_settings.environment_tools =
            vec![crate::model::EnvironmentToolDefinition {
                name: "evil".into(),
                executable: "../../bin/sh".into(),
                version_args: Vec::new(),
            }];
        assert!(
            validate_shape(&path_executable).is_err(),
            "an executable name cannot be a path"
        );
    }

    /// A runtime server carries only what dialing needs from a parsed `mcp.json` entry.
    #[test]
    fn a_runtime_server_mirrors_only_the_dialable_fields_of_its_config() {
        let config = crate::model::McpServerConfig {
            id: "mcp_files".into(),
            name: "Files".into(),
            description: "本地文件".into(),
            transport: crate::model::McpTransportKind::Stdio,
            command: "npx".into(),
            args: vec!["-y".into(), "server-filesystem".into()],
            env: [("TOKEN".to_owned(), "secret".to_owned())]
                .into_iter()
                .collect(),
            cwd: std::env::temp_dir().to_string_lossy().into_owned(),
            env_passthrough: vec!["GITHUB_TOKEN".into()],
            url: "https://ignored.example".into(),
            ..Default::default()
        };

        let runtime = crate::mcp::RuntimeMcpServer::from_config(&config);

        assert_eq!(runtime.server_id, "mcp_files");
        assert_eq!(runtime.artifact_id, "mcp_files");
        match &runtime.transport {
            crate::mcp::RuntimeMcpTransport::Stdio {
                command,
                args,
                env,
                cwd,
                env_passthrough,
                ..
            } => {
                assert_eq!(command, "npx");
                assert_eq!(args, &["-y".to_owned(), "server-filesystem".to_owned()]);
                assert_eq!(env.get("TOKEN").map(String::as_str), Some("secret"));
                assert_eq!(cwd.as_deref(), Some(config.cwd.as_str()));
                assert_eq!(env_passthrough, &config.env_passthrough);
            }
            other => panic!("a stdio configuration must map to a stdio transport, got {other:?}"),
        }

        // Redaction is required because command lines and environment variables can leak through logs and crash reports.
        let debug = format!("{runtime:?}");
        assert!(
            !debug.contains("secret"),
            "environment variables must not appear in the Debug output: {debug}"
        );
        assert!(
            !debug.contains("npx"),
            "the start command must not appear in the Debug output: {debug}"
        );

        let http = crate::mcp::RuntimeMcpServer::from_config(&crate::model::McpServerConfig {
            transport: crate::model::McpTransportKind::StreamableHttp,
            url: "https://example.test/mcp".into(),
            headers: [("Authorization".to_owned(), "Bearer x".to_owned())]
                .into_iter()
                .collect(),
            ..config
        });
        match &http.transport {
            crate::mcp::RuntimeMcpTransport::Http { url, headers, .. } => {
                assert_eq!(url, "https://example.test/mcp");
                assert_eq!(headers.len(), 1);
            }
            other => panic!("an HTTP configuration must map to an HTTP transport, got {other:?}"),
        }
    }

    /// Search-provider IDs share credential identity by provider ID, so the namespace must remain reserved.
    #[test]
    fn a_user_provider_cannot_claim_the_search_provider_namespace() {
        let document = default_document();
        for stolen in [
            "search-provider:tavily",
            "search-provider:searxng:basic-auth",
            "search-provider:",
            "search-provider:anything",
        ] {
            let mut colliding = document.clone();
            let mut provider = colliding.assets.api_providers[0].clone();
            provider.id = stolen.to_owned();
            colliding.assets.api_providers.push(provider);
            colliding.global_settings.active_provider_id = None;
            let error = validate_shape(&colliding).unwrap_err();
            assert!(
                error.contains("reserved for search providers"),
                "{stolen} must be refused for its namespace conflict: {error}"
            );
        }
        // Ordinary provider IDs remain valid.
        let mut ordinary = document;
        let mut extra = ordinary.assets.api_providers[0].clone();
        extra.id = "6f1d0b2c-6c1e-4a2f-9a4a-6c1e4a2f9a4a".into();
        ordinary.assets.api_providers.push(extra);
        validate_shape(&ordinary).expect("an ordinary provider ID still saves");
    }

    #[test]
    fn search_provider_rows_are_unique_per_catalog_kind_with_sane_overrides() {
        use crate::model::{SearchProviderConfig, SearchProviderKind};
        let document = default_document();
        let row = |document: &crate::model::AppDocument, kind: SearchProviderKind| {
            document
                .assets
                .web_search
                .providers
                .iter()
                .position(|entry| entry.kind == kind)
                .expect("the catalog has this row")
        };

        // One catalog kind maps to one credential-store identity.
        let mut duplicated = document.clone();
        duplicated
            .assets
            .web_search
            .providers
            .push(SearchProviderConfig::new(SearchProviderKind::Tavily));
        assert_eq!(
            validate_shape(&duplicated).unwrap_err(),
            "The search provider is repeated: tavily"
        );

        // Endpoint hosts enter request URLs; whitespace and control characters are injection vectors.
        let tavily = row(&document, SearchProviderKind::Tavily);
        for refused in ["https://example.com/ a", "https://example.com/\na"] {
            let mut invalid = document.clone();
            invalid.assets.web_search.providers[tavily].search_api_host = refused.to_owned();
            assert_eq!(
                validate_shape(&invalid).unwrap_err(),
                "Search provider tavily: the search endpoint cannot contain whitespace or control characters"
            );
        }

        // Fetch hosts use the same rule independently.
        let jina = row(&document, SearchProviderKind::Jina);
        let mut invalid_fetch = document.clone();
        invalid_fetch.assets.web_search.providers[jina].fetch_api_host =
            "h ttps://r.jina.ai".into();
        assert_eq!(
            validate_shape(&invalid_fetch).unwrap_err(),
            "Search provider jina: the fetch endpoint cannot contain whitespace or control characters"
        );

        // Engine names enter SearXNG query strings.
        let searxng = row(&document, SearchProviderKind::Searxng);
        let mut invalid_engine = document.clone();
        invalid_engine.assets.web_search.providers[searxng].engines = vec!["goo\ngle".into()];
        assert_eq!(
            validate_shape(&invalid_engine).unwrap_err(),
            "Search provider searxng has an invalid engine name"
        );

        // A valid override confirms the preceding rejection assertions are specific.
        let mut ordinary = document;
        ordinary.assets.web_search.providers[tavily].enabled = true;
        ordinary.assets.web_search.providers[tavily].search_api_host =
            "https://gateway.example/tavily".into();
        ordinary.assets.web_search.providers[searxng].engines = vec!["google".into()];
        ordinary.assets.web_search.providers[searxng].basic_auth_username = "searx".into();
        validate_shape(&ordinary).expect("an ordinary provider override still saves");
    }

    /// Result shaping belongs to the conversation, so its bounds are checked
    /// there — including that 0 saves, since 0 is the one value that turns each
    /// limit off.
    #[test]
    fn conversation_result_shaping_accepts_zero_and_rejects_only_the_ceiling() {
        let document = default_document();
        let shaped = |max_results, compression_cutoff, fetch_compression_cutoff| {
            let mut candidate = document.clone();
            for preset in &mut candidate.presets.conversation_presets {
                preset.settings.web_search.max_results = max_results;
                preset.settings.web_search.compression_cutoff = compression_cutoff;
                preset.settings.web_search.fetch_compression_cutoff = fetch_compression_cutoff;
            }
            candidate
        };

        validate_shape(&shaped(0, 0, 0)).expect("0 is the no-limit answer on all three");
        validate_shape(&shaped(
            crate::model::MAX_SEARCH_MAX_RESULTS,
            crate::model::MAX_SEARCH_CUTOFF_LIMIT,
            crate::model::MAX_SEARCH_CUTOFF_LIMIT,
        ))
        .expect("the ceilings themselves are legal, the largest backend's count included");
        assert!(validate_shape(&shaped(
            crate::model::MAX_SEARCH_MAX_RESULTS + 1,
            crate::model::DEFAULT_SEARCH_CUTOFF_LIMIT,
            crate::model::DEFAULT_SEARCH_CUTOFF_LIMIT
        ))
        .is_err());
        assert!(validate_shape(&shaped(
            crate::model::DEFAULT_SEARCH_MAX_RESULTS,
            crate::model::MAX_SEARCH_CUTOFF_LIMIT + 1,
            crate::model::DEFAULT_SEARCH_CUTOFF_LIMIT
        ))
        .is_err());
        // The fetch leg's cap is bounded by the same ceiling, on its own.
        assert!(validate_shape(&shaped(
            crate::model::DEFAULT_SEARCH_MAX_RESULTS,
            crate::model::DEFAULT_SEARCH_CUTOFF_LIMIT,
            crate::model::MAX_SEARCH_CUTOFF_LIMIT + 1
        ))
        .is_err());
    }

    #[test]
    fn persisted_workspace_and_conversation_ids_reject_whitespace_aliases() {
        let document = default_document();

        for value in [" workspace-id", "workspace-id ", "workspace\nid"] {
            let mut invalid = document.clone();
            invalid.workspaces[0].id = value.to_owned();
            let error = validate_shape(&invalid).unwrap_err();
            assert!(error.contains("workspace ID"), "{error}");
        }

        for value in [" conversation-id", "conversation-id ", "conversation\nid"] {
            let mut invalid = document.clone();
            invalid.workspaces[0].conversations[0].id = value.to_owned();
            let error = validate_shape(&invalid).unwrap_err();
            assert!(error.contains("conversation ID"), "{error}");
        }
    }

    #[test]
    fn image_only_contexts_and_queue_survive_reload_without_inline_or_present_bytes() {
        let directory = tempfile::tempdir().unwrap();
        let mut document = default_document();
        let image = ImageAttachment {
            id: "b".repeat(64),
            name: "missing-sidecar.png".into(),
            mime: "image/png".into(),
            width: 32,
            height: 16,
            bytes: 123,
            short_id: None,
        };
        let conversation = &mut document.workspaces[0].conversations[0];
        conversation.contexts.push(ContextItem::User {
            id: "image-only-user".into(),
            content: String::new(),
            images: vec![image.clone()],
            files: Vec::new(),
            created_at: "2026-07-24T00:00:00Z".into(),
        });
        conversation.queued_messages.push(QueuedMessage {
            id: "image-only-queued".into(),
            content: String::new(),
            images: vec![image],
            files: Vec::new(),
            created_at: "2026-07-24T00:00:01Z".into(),
        });
        assert!(validate_shape(&document).is_ok());
        let serialized = serde_json::to_string(&document).unwrap();
        assert!(!serialized.contains("data:image/"));
        assert!(!serialized.contains("iVBOR"));

        let path = directory.path().join("document.json");
        save_all(&path, &document).unwrap();
        let reloaded = read_document(&path).unwrap();
        assert_eq!(reloaded, document);

        let mut forged = document;
        let ContextItem::User { images, .. } = forged.workspaces[0].conversations[0]
            .contexts
            .last_mut()
            .unwrap()
        else {
            unreachable!()
        };
        images[0].width = 0;
        assert!(validate_shape(&forged)
            .unwrap_err()
            .contains("has an invalid image attachment"));
    }

    #[test]
    fn file_only_messages_persist_and_invalid_file_lists_are_refused() {
        let directory = tempfile::tempdir().unwrap();
        let file = crate::model::FileAttachment {
            id: "c".repeat(64),
            name: "notes.md".into(),
            format: crate::model::FileAttachmentFormat::Text,
            bytes: 12,
            tokens: 3,
            pages: None,
        };
        let mut document = default_document();
        let conversation = &mut document.workspaces[0].conversations[0];
        conversation.contexts.push(ContextItem::User {
            id: "file-only-user".into(),
            content: String::new(),
            images: Vec::new(),
            files: vec![file.clone()],
            created_at: "2026-07-24T00:00:00Z".into(),
        });
        conversation.queued_messages.push(QueuedMessage {
            id: "file-only-queued".into(),
            content: String::new(),
            images: Vec::new(),
            files: vec![file.clone()],
            created_at: "2026-07-24T00:00:01Z".into(),
        });
        assert!(validate_shape(&document).is_ok());
        let path = directory.path().join("document.json");
        save_all(&path, &document).unwrap();
        assert_eq!(read_document(&path).unwrap(), document);

        let mut duplicated = document.clone();
        let ContextItem::User { files, .. } = duplicated.workspaces[0].conversations[0]
            .contexts
            .last_mut()
            .unwrap()
        else {
            unreachable!()
        };
        files.push(file.clone());
        let error = validate_shape(&duplicated).unwrap_err();
        assert!(error.contains("User context file-only-user"), "{error}");

        let mut forged_queue = document;
        forged_queue.workspaces[0].conversations[0].queued_messages[0].files[0].bytes = 0;
        let error = validate_shape(&forged_queue).unwrap_err();
        assert!(error.contains("queued message file-only-queued"), "{error}");
        assert!(error.contains("invalid file attachment"), "{error}");

        let mut empty = default_document();
        empty.workspaces[0].conversations[0]
            .queued_messages
            .push(QueuedMessage {
                id: "empty-queued".into(),
                content: "  ".into(),
                images: Vec::new(),
                files: Vec::new(),
                created_at: "2026-07-24T00:00:01Z".into(),
            });
        assert!(validate_shape(&empty).unwrap_err().contains("without text, images or files"));
    }

    #[test]
    fn persisted_image_lists_are_not_budgeted_but_every_image_is_validated() {
        fn image(index: usize, bytes: u64, width: u32, height: u32) -> ImageAttachment {
            ImageAttachment {
                id: format!("{:064x}", index + 1),
                name: format!("image-{index}.png"),
                mime: "image/png".into(),
                width,
                height,
                bytes,
                short_id: None,
            }
        }
        // Past the old per-message budget of 20 images, 20 MiB and 64 MP.
        let many = (0..25)
            .map(|index| {
                image(
                    index,
                    crate::image_attachments::MAX_IMAGE_ATTACHMENT_BYTES as u64,
                    4096,
                    4096,
                )
            })
            .collect::<Vec<_>>();

        let mut document = default_document();
        let conversation = &mut document.workspaces[0].conversations[0];
        conversation.contexts.push(ContextItem::User {
            id: "many-user-images".into(),
            content: String::new(),
            images: many.clone(),
            files: Vec::new(),
            created_at: "2026-07-24T00:00:00Z".into(),
        });
        conversation.queued_messages.push(QueuedMessage {
            id: "many-queued-images".into(),
            content: String::new(),
            images: many.clone(),
            files: Vec::new(),
            created_at: "2026-07-24T00:00:00Z".into(),
        });
        let ContextItem::Tool { result, .. } = conversation
            .contexts
            .iter_mut()
            .find(|context| matches!(context, ContextItem::Tool { .. }))
            .unwrap()
        else {
            unreachable!()
        };
        result.images = (0..120).map(|index| image(index, 1, 1, 1)).collect();
        assert_eq!(validate_shape(&document), Ok(()));

        let mut invalid = default_document();
        invalid.workspaces[0].conversations[0]
            .contexts
            .push(ContextItem::User {
                id: "invalid-user-image".into(),
                content: String::new(),
                images: vec![image(0, 0, 1, 1)],
                files: Vec::new(),
                created_at: "2026-07-24T00:00:00Z".into(),
            });
        let error = validate_shape(&invalid).unwrap_err();
        assert!(error.contains("User context invalid-user-image"), "{error}");
        assert!(error.contains("has an invalid image attachment"), "{error}");
    }

    /// `atomic_write` replaces a file by renaming a temporary over it, and the
    /// temporary starts out with the default mode. The file tools write through
    /// it, so without the carry-over an edit would turn an executable script
    /// into a plain file.
    ///
    /// Unix only, and not run on the Windows development machine: Windows has no
    /// mode bits to compare (`ReplaceFileW` keeps the replaced file's attributes
    /// and ACL itself).
    #[cfg(unix)]
    #[test]
    fn atomic_write_keeps_the_mode_of_the_file_it_replaces() {
        use std::os::unix::fs::PermissionsExt;
        let mode_of = |path: &Path| fs::metadata(path).unwrap().permissions().mode() & 0o7777;
        let directory = tempfile::tempdir().unwrap();

        let script = directory.path().join("run.sh");
        fs::write(&script, "#!/bin/sh\necho old\n").unwrap();
        fs::set_permissions(&script, fs::Permissions::from_mode(0o755)).unwrap();
        atomic_write(&script, b"#!/bin/sh\necho new\n").unwrap();
        assert_eq!(fs::read(&script).unwrap(), b"#!/bin/sh\necho new\n");
        assert_eq!(mode_of(&script), 0o755, "the executable bit survives");

        let private = directory.path().join("secret.txt");
        fs::write(&private, "old").unwrap();
        fs::set_permissions(&private, fs::Permissions::from_mode(0o600)).unwrap();
        atomic_write(&private, b"new").unwrap();
        assert_eq!(mode_of(&private), 0o600, "a private file stays private");

        // A file that does not exist yet has nothing to keep: it gets what a
        // plain create gives under the same umask, as it always did.
        let fresh = directory.path().join("fresh.txt");
        atomic_write(&fresh, b"first").unwrap();
        let baseline = directory.path().join("baseline.txt");
        fs::File::create(&baseline).unwrap();
        assert_eq!(mode_of(&fresh), mode_of(&baseline));

        // A symlink at the destination is replaced by a regular file, as before;
        // the mode that carries over is the one the link led to.
        let target = directory.path().join("target.sh");
        fs::write(&target, "x").unwrap();
        fs::set_permissions(&target, fs::Permissions::from_mode(0o700)).unwrap();
        let link = directory.path().join("link.sh");
        std::os::unix::fs::symlink(&target, &link).unwrap();
        atomic_write(&link, b"through the link").unwrap();
        assert!(!fs::symlink_metadata(&link).unwrap().file_type().is_symlink());
        assert_eq!(mode_of(&link), 0o700);
        assert_eq!(fs::read(&target).unwrap(), b"x", "the link's old target is untouched");

        // Nothing is left behind next to the files.
        let leftovers: Vec<_> = fs::read_dir(directory.path())
            .unwrap()
            .filter_map(|entry| entry.ok())
            .filter(|entry| entry.file_name().to_string_lossy().contains(".tmp-"))
            .collect();
        assert!(leftovers.is_empty(), "{leftovers:?}");
    }

    /// The same promise on every platform: content replaced, no temporary
    /// left, a missing parent directory created. This is the part of the
    /// contract the Windows development machine can check.
    #[test]
    fn atomic_write_replaces_content_and_leaves_no_temporary() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("nested").join("document.json");
        atomic_write(&path, b"first").unwrap();
        assert_eq!(fs::read(&path).unwrap(), b"first");
        atomic_write(&path, b"second, longer").unwrap();
        assert_eq!(fs::read(&path).unwrap(), b"second, longer");
        let names: Vec<_> = fs::read_dir(path.parent().unwrap())
            .unwrap()
            .filter_map(|entry| entry.ok())
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(names, vec!["document.json".to_owned()]);
    }

    #[test]
    fn atomic_save_round_trips() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("state").join("document.v1.json");
        let document = default_document();
        let store = crate::conversation_store::store_for(&path).unwrap();
        seed_conversations(&store, &document).unwrap();
        save_all(&path, &document).unwrap();
        assert_eq!(read_document(&path).unwrap(), document);
    }

    #[test]
    fn a_row_written_after_the_last_command_reaches_a_refreshed_document() {
        // A run writes its rows straight to the conversation store and nothing
        // commits a whole-document snapshot for them, so the snapshot's idea of
        // a conversation stops at the user message that opened the round. A
        // renderer handed that document reloads a conversation whose answer is
        // missing — and goes on running from it.
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("state").join("document.v1.json");
        let document = default_document();
        let store = crate::conversation_store::store_for(&path).unwrap();
        seed_conversations(&store, &document).unwrap();
        save_all(&path, &document).unwrap();

        let conversation_id = document.workspaces[0].conversations[0].id.clone();
        let answer = ContextItem::Assistant {
            id: "ctx-settled-answer".into(),
            content: "回合的最后一条回答".into(),
            round: Some(1),
            model_turn_id: None,
            interrupted: false,
            sources: Vec::new(),
            created_at: "2026-09-19T02:00:00.000Z".into(),
        };
        store
            .upsert_contexts(
                &conversation_id,
                std::slice::from_ref(&answer),
                crate::conversation_store::ContextStatus::Settled,
            )
            .unwrap();

        let mut snapshot = document.clone();
        let unloaded = refresh_conversation_shells(&path, &mut snapshot);
        // The reload hands over the conversation without its body, marked as
        // having one; the body it then loads is the store's, answer included.
        assert!(unloaded.contains(&conversation_id));
        assert!(snapshot.workspaces[0].conversations[0].contexts.is_empty());
        assert_eq!(
            crate::conversations::load(&path, &conversation_id)
                .unwrap()
                .unwrap()
                .contexts
                .last()
                .map(ContextItem::id),
            Some(answer.id())
        );
        // Settings reach the renderer from the snapshot, which is the one
        // place they are ever edited.
        assert_eq!(snapshot.presets, document.presets);
        assert_eq!(snapshot.global_settings, document.global_settings);
    }

    #[test]
    fn a_reload_follows_the_store_for_queues_and_marks_only_nonempty_bodies() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("state").join("document.v1.json");
        let mut document = default_document();
        let mut empty = document.workspaces[0].conversations[0].clone();
        empty.id = "conv_empty".into();
        empty.contexts.clear();
        empty.branches.clear();
        document.workspaces[0].conversations.push(empty);
        document.workspaces[0].conversations[0]
            .queued_messages
            .push(crate::model::QueuedMessage {
                id: "q1".into(),
                content: "later".into(),
                images: Vec::new(),
                files: Vec::new(),
                created_at: "2026-09-19T02:00:00.000Z".into(),
            });
        let store = crate::conversation_store::store_for(&path).unwrap();
        seed_conversations(&store, &document).unwrap();
        save_all(&path, &document).unwrap();
        let conversation_id = document.workspaces[0].conversations[0].id.clone();
        // A run took the queued message: the store drops it, the snapshot does not.
        store
            .remove_queued_messages(&conversation_id, &["q1".into()])
            .unwrap();

        let mut snapshot = document.clone();
        let unloaded = refresh_conversation_shells(&path, &mut snapshot);
        assert!(snapshot.workspaces[0].conversations[0]
            .queued_messages
            .is_empty());
        assert!(unloaded.contains(&conversation_id));
        assert!(!unloaded.contains("conv_empty"), "an empty body is not unloaded");
    }

    #[test]
    fn a_reload_never_hands_back_the_snapshot_body() {
        // The store is authoritative, not longer: a user who deleted the tail
        // of a conversation must not have it handed back by the next reload.
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("state").join("document.v1.json");
        let document = default_document();
        let store = crate::conversation_store::store_for(&path).unwrap();
        seed_conversations(&store, &document).unwrap();
        save_all(&path, &document).unwrap();

        let conversation_id = document.workspaces[0].conversations[0].id.clone();
        let mut snapshot = document.clone();
        snapshot.workspaces[0].conversations[0]
            .contexts
            .push(ContextItem::Assistant {
                id: "ctx-deleted-answer".into(),
                content: "用户已经删掉的一条".into(),
                round: Some(1),
                model_turn_id: None,
                interrupted: false,
                sources: Vec::new(),
                created_at: "2026-09-19T02:00:00.000Z".into(),
            });

        refresh_conversation_shells(&path, &mut snapshot);
        assert!(snapshot.workspaces[0].conversations[0].contexts.is_empty());
        assert!(!store
            .conversation(&conversation_id)
            .unwrap()
            .unwrap()
            .contexts
            .iter()
            .any(|context| context.id() == "ctx-deleted-answer"));
    }

    #[test]
    fn conversation_preset_references_are_validated_and_settings_stand_alone() {
        let document = default_document();

        let mut missing_default = document.clone();
        missing_default.presets.default_conversation_preset_id = "missing".into();
        assert!(validate_shape(&missing_default)
            .unwrap_err()
            .contains("The default preset for new conversations does not exist"));

        let mut unknown_tool = document.clone();
        default_conversation_preset_mut(&mut unknown_tool)
            .enabled_tools
            .push("unknown-tool".into());
        assert!(validate_shape(&unknown_tool)
            .unwrap_err()
            .contains("refers to an unknown tool"));

        // Presets are templates; conversations may legitimately diverge from all of them.
        let mut diverged = document;
        diverged.workspaces[0].conversations[0]
            .settings
            .enabled_tools
            .pop();
        assert!(validate_shape(&diverged).is_ok());
    }

    #[test]
    fn zero_conversation_presets_use_an_empty_default_reference() {
        let mut document = default_document();
        document.presets.conversation_presets.clear();
        document.presets.default_conversation_preset_id.clear();
        assert!(validate_shape(&document).is_ok());

        document.presets.default_conversation_preset_id = "missing".into();
        assert!(validate_shape(&document).unwrap_err().contains("must be empty"));
    }

    #[test]
    fn user_aborted_task_records_round_trip_and_validate() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("document.json");
        let mut document = default_document();
        document.workspaces[0].conversations[0].user_aborted_tasks = vec![UserAbortedTaskRecord {
            id: "abort-1".into(),
            source_kind: "shell".into(),
            source_identity: "shell:task-1".into(),
            label: "bash".into(),
            detail: "npm test".into(),
            metrics: UserAbortedTaskMetrics {
                child_count: None,
                tokens: None,
                tool_count: None,
                elapsed_ms: Some(1000),
            },
            started_at: "2026-08-11T00:00:00Z".into(),
            ended_at: "2026-08-11T00:00:01Z".into(),
            reason: "userAborted".into(),
        }];

        validate_shape(&document).unwrap();
        save_all(&path, &document).unwrap();
        let restored = read_document(&path).unwrap();
        assert_eq!(
            restored.workspaces[0].conversations[0]
                .user_aborted_tasks
                .len(),
            1
        );

        let mut invalid = document;
        invalid.workspaces[0].conversations[0].user_aborted_tasks[0].reason = "failed".into();
        assert!(validate_shape(&invalid).unwrap_err().contains("an invalid reason"));
    }

    #[test]
    fn product_default_document_ships_no_conversations_and_round_trips() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("document.template-preset.json");
        let document = crate::catalog::product_default_document();

        // Product seeds contain no conversations; the renderer creates the first real conversation from the first message.
        assert!(document
            .workspaces
            .iter()
            .all(|workspace| workspace.conversations.is_empty()));

        validate_and_save(&path, &document, &document, &AppState::default()).unwrap();
        let restored = read_document(&path).unwrap();
        assert_eq!(restored.workspaces.len(), document.workspaces.len());
        // Assert the deprecated `localPreset` field is absent from every serialized conversation.
        let mut seeded = document.clone();
        seeded.workspaces[0].conversations = default_document().workspaces[0].conversations.clone();
        let canonical = serde_json::to_value(&seeded).unwrap();
        let serialized = &canonical["workspaces"][0]["conversations"][0];
        assert!(serialized.get("localPreset").is_none());
    }

    fn builtin_preset_of(document: &AppDocument) -> &crate::model::ConversationPreset {
        document
            .presets
            .conversation_presets
            .iter()
            .find(|preset| preset.id == crate::catalog::BUILTIN_PRESET_ID)
            .expect("the built-in preset must be there")
    }

    fn shells_of(preset: &crate::model::ConversationPreset) -> Vec<String> {
        preset
            .settings
            .enabled_tools
            .iter()
            .filter(|name| crate::shell_backend::ShellBackend::of_tool(name).is_some())
            .cloned()
            .collect()
    }

    /// The built-in preset keeps one shell: the first of the machine's OS order
    /// that its probe found, or the OS's first when it found none. Only shell
    /// tools leave the list.
    #[test]
    fn the_builtin_preset_keeps_the_machines_most_preferred_shell() {
        use crate::shell_backend::{MachineOs, ShellBackend};
        assert_eq!(
            seeded_shell(MachineOs::Macos, &[ShellBackend::Sh, ShellBackend::Bash]),
            Some(ShellBackend::Bash)
        );
        assert_eq!(
            seeded_shell(
                MachineOs::Windows,
                &[ShellBackend::Bash, ShellBackend::WindowsPowerShell]
            ),
            Some(ShellBackend::WindowsPowerShell)
        );
        // PowerShell 7 comes first where it is installed.
        assert_eq!(
            seeded_shell(
                MachineOs::Windows,
                &[ShellBackend::Bash, ShellBackend::WindowsPowerShell, ShellBackend::Pwsh]
            ),
            Some(ShellBackend::Pwsh)
        );
        assert_eq!(
            seeded_shell(MachineOs::Linux, &[ShellBackend::Zsh, ShellBackend::Sh]),
            Some(ShellBackend::Zsh)
        );
        assert_eq!(seeded_shell(MachineOs::Macos, &[]), Some(ShellBackend::Zsh));

        let product = crate::catalog::product_default_document();
        let every = builtin_preset_of(&product);
        assert_eq!(
            shells_of(every).len(),
            5,
            "without a probe the preset lists every backend's command tool"
        );
        let mut narrowed = product.clone();
        put_builtin_preset(&mut narrowed, Some(ShellBackend::Bash));
        let narrowed = builtin_preset_of(&narrowed);
        assert_eq!(shells_of(narrowed), vec!["bash"]);
        assert_eq!(
            narrowed.settings.enabled_tools.len(),
            every.settings.enabled_tools.len() - 4
        );
    }

    /// The built-in preset opens with no messages: it binds no template, and a
    /// start removes the system prompt an older build wrote behind the
    /// template it used to bind.
    ///
    /// Driven with the product document rather than through `load_or_recover`,
    /// because `hydrate_test_settings` replaces the preset library in test
    /// builds; the product document is what a real first launch starts from.
    #[test]
    fn the_builtin_preset_opens_with_no_messages() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("document.v1.json");
        let mut document = crate::catalog::product_default_document();
        let store = crate::conversation_store::store_for(&path).unwrap();
        // What an older build left: its built-in bound this template, which
        // held its system prompt.
        store
            .put_template(
                crate::catalog::RETIRED_BUILTIN_PRESET_TEMPLATE_ID,
                "",
                &[ContextItem::System {
                    id: "ctx_older_build".into(),
                    content: "上一个版本的提示词".into(),
                    local_only: false,
                    hook_execution: None,
                    tools_added: Vec::new(),
                    native_compaction: None,
                    created_at: Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, true),
                }],
            )
            .unwrap();
        document
            .presets
            .conversation_presets
            .iter_mut()
            .find(|preset| preset.id == crate::catalog::BUILTIN_PRESET_ID)
            .unwrap()
            .template_id = crate::catalog::RETIRED_BUILTIN_PRESET_TEMPLATE_ID.into();

        assert!(install_builtin_preset(&path, &mut document).unwrap());
        assert!(builtin_preset_of(&document).template_id.is_empty());
        assert!(store
            .template_contexts(crate::catalog::RETIRED_BUILTIN_PRESET_TEMPLATE_ID)
            .unwrap()
            .is_empty());
        assert!(!store
            .templates()
            .unwrap()
            .iter()
            .any(|template| template.id == crate::catalog::RETIRED_BUILTIN_PRESET_TEMPLATE_ID));

        // Nothing left to change.
        assert!(!install_builtin_preset(&path, &mut document).unwrap());
    }

    /// A start replaces whatever an earlier build left under the built-in id,
    /// removes the presets earlier builds seeded as user data together with
    /// their templates, points a default that no longer resolves at the
    /// built-in, and leaves the user's own presets alone.
    #[test]
    fn a_start_installs_this_builds_preset_in_place_of_the_seeded_ones() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("document.v1.json");
        let product = crate::catalog::product_default_document();
        let store = crate::conversation_store::store_for(&path).unwrap();

        // What an earlier build left: its two seeded presets, their templates,
        // an older built-in, and one of the user's own.
        let mut document = product.clone();
        let mut older = builtin_preset_of(&product).clone();
        older.name = "旧名字".into();
        older.settings.agent_ids = vec!["agent_builtin_opus".into()];
        older.settings.tool_description_file_id = None;
        older.settings.web_search_enabled = false;
        let mut own = older.clone();
        own.id = "preset_own".into();
        own.template_id = String::new();
        let mut seeded = Vec::new();
        for (preset_id, template_id) in crate::catalog::RETIRED_SEEDED_PRESETS {
            let mut preset = own.clone();
            preset.id = (*preset_id).into();
            preset.template_id = (*template_id).into();
            seeded.push(preset);
            store
                .put_template(
                    template_id,
                    "",
                    &[ContextItem::System {
                        id: format!("ctx_{template_id}"),
                        content: "出厂提示词".into(),
                        local_only: false,
                        hook_execution: None,
                        tools_added: Vec::new(),
                        native_compaction: None,
                        created_at: Utc::now()
                            .to_rfc3339_opts(chrono::SecondsFormat::Millis, true),
                    }],
                )
                .unwrap();
        }
        document.presets.conversation_presets = seeded;
        document.presets.conversation_presets.push(own.clone());
        document.presets.conversation_presets.push(older);
        document.presets.default_conversation_preset_id =
            crate::catalog::RETIRED_SEEDED_PRESETS[1].0.into();

        assert!(install_builtin_preset(&path, &mut document).unwrap());
        assert_eq!(
            document
                .presets
                .conversation_presets
                .iter()
                .map(|preset| preset.id.as_str())
                .collect::<Vec<_>>(),
            vec!["preset_own", crate::catalog::BUILTIN_PRESET_ID],
            "the old seeded presets go, the user's own stay, and the built-in one is replaced in place"
        );
        assert_eq!(document.presets.conversation_presets[0], own);
        let installed = builtin_preset_of(&document);
        assert_eq!(installed.name, "korat");
        assert!(installed.settings.agent_ids.is_empty());
        assert_eq!(installed.settings.tool_description_file_id, None);
        assert!(installed.settings.web_search_enabled);
        assert_eq!(
            document.presets.default_conversation_preset_id,
            crate::catalog::BUILTIN_PRESET_ID
        );
        let templates = store
            .templates()
            .unwrap()
            .into_iter()
            .map(|template| template.id)
            .collect::<Vec<_>>();
        for (_, template_id) in crate::catalog::RETIRED_SEEDED_PRESETS {
            assert!(!templates.iter().any(|id| id == template_id));
        }

        // Nothing left to change.
        assert!(!install_builtin_preset(&path, &mut document).unwrap());

        // A default the user chose is kept.
        document.presets.default_conversation_preset_id = "preset_own".into();
        assert!(!install_builtin_preset(&path, &mut document).unwrap());
        assert_eq!(document.presets.default_conversation_preset_id, "preset_own");
    }

    /// The app ships no skill, MCP server or hook, so the built-in preset
    /// selects none — including where an earlier build left ids selecting the
    /// ones it used to seed.
    #[test]
    fn the_builtin_preset_selects_no_capabilities() {
        let mut document = crate::catalog::product_default_document();
        let index = document
            .presets
            .conversation_presets
            .iter()
            .position(|preset| preset.id == crate::catalog::BUILTIN_PRESET_ID)
            .unwrap();
        let earlier = &mut document.presets.conversation_presets[index].settings;
        earlier.skill_ids = vec!["skill_user_demo_0000000a".into()];
        earlier.mcp_ids = vec!["mcp_user_demo_0000000b".into()];
        assert!(put_builtin_preset(&mut document, None));
        let installed = builtin_preset_of(&document);
        assert!(installed.settings.skill_ids.is_empty());
        assert!(installed.settings.mcp_ids.is_empty());
        assert!(installed.settings.hook_ids.is_empty());
    }

    /// The renderer can neither edit nor delete the built-in preset: a save
    /// that tries gets the preset back as the host installed it, where it
    /// stood. Its tool list follows the saved catalog, so a build that retires
    /// a tool cannot leave the preset naming it.
    #[test]
    fn a_save_cannot_edit_or_delete_the_builtin_preset() {
        let previous = crate::catalog::product_default_document();
        let installed = builtin_preset_of(&previous).clone();

        let mut edited = previous.clone();
        {
            let preset = edited
                .presets
                .conversation_presets
                .iter_mut()
                .find(|preset| preset.id == crate::catalog::BUILTIN_PRESET_ID)
                .unwrap();
            preset.name = "改名".into();
            preset.template_id = "template_user".into();
            preset.settings.agent_ids.clear();
            preset.settings.web_search_enabled = false;
        }
        let mut own = installed.clone();
        own.id = "preset_own".into();
        edited.presets.conversation_presets.push(own);
        let saved = validate_save_transition(&previous, &edited, &AppState::default()).unwrap();
        assert_eq!(builtin_preset_of(&saved), &installed);
        assert_eq!(saved.presets.conversation_presets.len(), 2);

        let mut deleted = previous.clone();
        deleted.presets.conversation_presets.clear();
        deleted.presets.default_conversation_preset_id = String::new();
        let error = validate_save_transition(&previous, &deleted, &AppState::default())
            .expect_err("a default preset that points nowhere is refused as before");
        assert!(error.contains("The default preset for new conversations does not exist"), "{error}");
        deleted.presets.default_conversation_preset_id = crate::catalog::BUILTIN_PRESET_ID.into();
        let saved = validate_save_transition(&previous, &deleted, &AppState::default()).unwrap();
        assert_eq!(saved.presets.conversation_presets, vec![installed.clone()]);

        let retired = "web_fetch";
        let mut shrunk = previous.clone();
        shrunk.tools.retain(|tool| tool.name != retired);
        let saved = validate_save_transition(&previous, &shrunk, &AppState::default()).unwrap();
        let tools = &builtin_preset_of(&saved).settings.enabled_tools;
        assert!(!tools.iter().any(|name| name == retired));
        assert_eq!(tools.len(), installed.settings.enabled_tools.len() - 1);

        // The one shell a probe chose survives the recomputation.
        let mut narrowed = previous.clone();
        put_builtin_preset(&mut narrowed, Some(crate::shell_backend::ShellBackend::Zsh));
        let saved = validate_save_transition(&narrowed, &narrowed, &AppState::default()).unwrap();
        assert_eq!(shells_of(builtin_preset_of(&saved)), vec!["zsh"]);
    }

    /// The built-in preset survives the real save boundary as the build
    /// defines it, beside the two built-in provider rows — neither of which
    /// lists a model yet: Codex lists nothing until the user signs in, and
    /// Claude Agent until its models are fetched.
    #[test]
    fn product_default_document_ships_the_builtin_preset() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("document.seed-presets.json");
        let document = crate::catalog::product_default_document();

        let presets = &document.presets.conversation_presets;
        assert_eq!(
            presets
                .iter()
                .map(|preset| preset.id.as_str())
                .collect::<Vec<_>>(),
            vec![crate::catalog::BUILTIN_PRESET_ID]
        );
        assert_eq!(
            document.presets.default_conversation_preset_id,
            crate::catalog::BUILTIN_PRESET_ID
        );

        validate_and_save(&path, &document, &document, &AppState::default()).unwrap();
        let restored = read_document(&path).unwrap();

        let codex_provider = restored
            .assets
            .api_providers
            .iter()
            .find(|provider| provider.family == crate::model::ProviderFamily::OpenaiCodex)
            .expect("the built-in Codex row must be in the seed");
        let claude_provider = restored
            .assets
            .api_providers
            .iter()
            .find(|provider| provider.family == crate::model::ProviderFamily::ClaudeAgent)
            .expect("the built-in Claude Agent row must be in the seed");

        // Neither ships a catalog.
        assert!(codex_provider.models.is_empty());
        assert!(!codex_provider.enabled);
        assert!(claude_provider.enabled);
        assert!(
            claude_provider.models.is_empty(),
            "Claude Agent's models come from the CLI; the seed has no built-in table"
        );
        assert_eq!(claude_provider.active_model_id, None);

        let preset = builtin_preset_of(&restored);
        assert_eq!(preset.name, "korat");
        // It selects no tool-description file: it renders with the built-in.
        assert_eq!(preset.settings.tool_description_file_id, None);
        // No role ships, so it selects none, and its children are anonymous
        // ones on the conversation's model.
        assert!(preset.settings.agent_ids.is_empty());
        assert!(preset.settings.agent_definitions.is_empty());
        assert!(preset.settings.allow_roleless_subagents);
        // Everything on except the names the host derives for itself. The
        // preview tools and `workflow` are on too.
        let withheld = |name: &str| {
            crate::korat_memory::is_memory_tool(name)
                || crate::agents::is_task_runtime_tool_name(name)
                || crate::agents::is_subagent_messaging_tool_name(name)
                || crate::plan_mode::is_plan_mode_tool_name(name)
                || crate::handoff::is_handoff_tool_name(name)
                || name == crate::capabilities::SKILL_TOOL
                || name == crate::capabilities::TOOL_SEARCH_TOOL
        };
        let enabled = &preset.settings.enabled_tools;
        assert!(enabled.iter().all(|name| !withheld(name)));
        let withheld_count = restored
            .tools
            .iter()
            .filter(|tool| withheld(&tool.name))
            .count();
        assert_eq!(enabled.len(), restored.tools.len() - withheld_count);
        assert!(enabled.iter().any(|name| name == "preview_start"));
        assert!(enabled
            .iter()
            .any(|name| name == crate::workflow::WORKFLOW_TOOL));
        // The memory tools come from the two switches, which are on.
        assert!(preset.settings.global_memory_enabled);
        assert!(preset.settings.project_memory_enabled);
        // Both capability surfaces load on demand rather than inlining every
        // body and schema into the system prompt.
        assert!(preset.settings.skill_tool_enabled);
        assert!(preset.settings.mcp_tool_discovery_enabled);
        // The app ships no skill, MCP server or hook, so the preset names none.
        assert!(preset.settings.hook_ids.is_empty());
        assert!(preset.settings.skill_ids.is_empty());
        assert!(preset.settings.mcp_ids.is_empty());
        // Both legs are native. Nothing is borrowed from a catalog provider by
        // default, and nothing resolves to a backend chosen somewhere else.
        assert_eq!(
            preset.settings.web_search.provider,
            crate::model::SearchProviderSelection::Native
        );
        assert_eq!(
            preset.settings.web_search.fetch_provider,
            crate::model::FetchProviderSelection::Native
        );
        // A shipped domain list would be this application deciding what the
        // web may say, so the filter is off and both lists are empty.
        assert_eq!(
            preset.settings.web_search.domain_filter,
            crate::model::SearchDomainFilterMode::Off
        );
        assert!(preset.settings.web_search.include_domains.is_empty());
        assert!(preset.settings.web_search.exclude_domains.is_empty());
        // It opens with no messages.
        assert!(preset.template_id.is_empty());
    }

    #[test]
    fn validate_shape_accepts_reachable_nested_branch_tree() {
        let mut document = default_document();
        let conversation = &mut document.workspaces[0].conversations[0];
        let root_fork_context_id = conversation
            .contexts
            .iter()
            .find_map(|context| match context {
                ContextItem::User { id, .. } => Some(id.clone()),
                _ => None,
            })
            .unwrap();
        conversation.branches = vec![
            ConversationBranch {
                id: "root-hidden".into(),
                fork_context_id: root_fork_context_id.clone(),
                active: false,
                contexts: vec![user_context("nested-fork")],
                created_at: "2026-07-20T00:00:00Z".into(),
                updated_at: "2026-07-20T00:00:01Z".into(),
            },
            ConversationBranch {
                id: "root-active".into(),
                fork_context_id: root_fork_context_id,
                active: true,
                contexts: Vec::new(),
                created_at: "2026-07-20T00:00:02Z".into(),
                updated_at: "2026-07-20T00:00:02Z".into(),
            },
            ConversationBranch {
                id: "nested-hidden".into(),
                fork_context_id: "nested-fork".into(),
                active: false,
                contexts: vec![user_context("nested-suffix")],
                created_at: "2026-07-20T00:00:03Z".into(),
                updated_at: "2026-07-20T00:00:03Z".into(),
            },
            ConversationBranch {
                id: "nested-active".into(),
                fork_context_id: "nested-fork".into(),
                active: true,
                contexts: Vec::new(),
                created_at: "2026-07-20T00:00:04Z".into(),
                updated_at: "2026-07-20T00:00:04Z".into(),
            },
        ];

        assert!(validate_shape(&document).is_ok());
    }

    #[test]
    fn validate_shape_rejects_unreachable_branch_cycles() {
        let mut self_cycle = default_document();
        self_cycle.workspaces[0].conversations[0].branches = vec![
            ConversationBranch {
                id: "self-hidden".into(),
                fork_context_id: "self-fork".into(),
                active: false,
                contexts: vec![user_context("self-fork")],
                created_at: "2026-07-20T00:00:00Z".into(),
                updated_at: "2026-07-20T00:00:01Z".into(),
            },
            ConversationBranch {
                id: "self-active".into(),
                fork_context_id: "self-fork".into(),
                active: true,
                contexts: Vec::new(),
                created_at: "2026-07-20T00:00:02Z".into(),
                updated_at: "2026-07-20T00:00:02Z".into(),
            },
        ];
        assert!(validate_shape(&self_cycle)
            .unwrap_err()
            .contains("is not in the branch tree reachable from the active timeline"));

        let mut two_group_cycle = default_document();
        two_group_cycle.workspaces[0].conversations[0].branches = vec![
            ConversationBranch {
                id: "cycle-a-hidden".into(),
                fork_context_id: "cycle-a".into(),
                active: false,
                contexts: vec![user_context("cycle-b")],
                created_at: "2026-07-20T00:00:00Z".into(),
                updated_at: "2026-07-20T00:00:01Z".into(),
            },
            ConversationBranch {
                id: "cycle-a-active".into(),
                fork_context_id: "cycle-a".into(),
                active: true,
                contexts: Vec::new(),
                created_at: "2026-07-20T00:00:02Z".into(),
                updated_at: "2026-07-20T00:00:02Z".into(),
            },
            ConversationBranch {
                id: "cycle-b-hidden".into(),
                fork_context_id: "cycle-b".into(),
                active: false,
                contexts: vec![user_context("cycle-a")],
                created_at: "2026-07-20T00:00:03Z".into(),
                updated_at: "2026-07-20T00:00:03Z".into(),
            },
            ConversationBranch {
                id: "cycle-b-active".into(),
                fork_context_id: "cycle-b".into(),
                active: true,
                contexts: Vec::new(),
                created_at: "2026-07-20T00:00:04Z".into(),
                updated_at: "2026-07-20T00:00:04Z".into(),
            },
        ];
        assert!(validate_shape(&two_group_cycle)
            .unwrap_err()
            .contains("is not in the branch tree reachable from the active timeline"));
    }

    #[test]
    fn branch_suffix_roundtrip_keeps_protected_contexts_in_the_same_trusted_scope() {
        let previous = default_document();
        let mut branched = previous.clone();
        let conversation = &mut branched.workspaces[0].conversations[0];
        let fork_index = conversation
            .contexts
            .iter()
            .position(|context| matches!(context, ContextItem::User { .. }))
            .unwrap();
        let fork_context_id = conversation.contexts[fork_index].id().to_owned();
        let old_suffix = conversation.contexts.split_off(fork_index + 1);
        conversation.branches = vec![
            ConversationBranch {
                id: "trusted-old".into(),
                fork_context_id: fork_context_id.clone(),
                active: false,
                contexts: old_suffix.clone(),
                created_at: "2026-07-20T00:00:00Z".into(),
                updated_at: "2026-07-20T00:00:01Z".into(),
            },
            ConversationBranch {
                id: "trusted-new".into(),
                fork_context_id,
                active: true,
                contexts: Vec::new(),
                created_at: "2026-07-20T00:00:02Z".into(),
                updated_at: "2026-07-20T00:00:02Z".into(),
            },
        ];
        let state = AppState::default();
        assert!(validate_save_transition(&previous, &branched, &state).is_ok());

        let mut restored = branched.clone();
        let conversation = &mut restored.workspaces[0].conversations[0];
        conversation.contexts.extend(old_suffix);
        conversation.branches[0].active = true;
        conversation.branches[0].contexts.clear();
        conversation.branches[1].active = false;
        assert!(validate_save_transition(&branched, &restored, &state).is_ok());
    }

    #[test]
    fn validate_shape_accepts_sibling_and_cumulative_fork_snapshots() {
        let mut document = default_document();
        let inherited = document.workspaces[0].conversations[0].contexts[1].clone();
        let conversation = &mut document.workspaces[0].conversations[0];
        conversation.contexts.push(subagent_record_tool(
            "fork-a-first",
            "a1",
            vec![inherited.clone()],
        ));
        conversation.contexts.push(subagent_record_tool(
            "fork-b",
            "b1",
            vec![inherited.clone()],
        ));
        conversation.contexts.push(subagent_record_tool(
            "fork-a-later",
            "a1",
            vec![inherited, user_context("a1-new-context")],
        ));

        assert!(validate_shape(&document).is_ok());
    }

    #[test]
    fn validate_shape_walks_deep_fork_scopes_without_recursion() {
        let mut document = default_document();
        let mut nested = user_context("deep-fork-leaf");
        for depth in 0..10_000 {
            nested = subagent_record_tool(
                &format!("deep-fork-{depth}"),
                &format!("agent-{depth}"),
                vec![nested],
            );
        }
        document.workspaces[0].conversations[0]
            .contexts
            .push(nested);

        assert!(validate_shape(&document).is_ok());

        // Dismantle the synthetic chain iteratively as well, so this test exercises the
        // validator rather than the recursive drop glue generated for the nested value.
        let mut current = document.workspaces[0].conversations[0]
            .contexts
            .pop()
            .unwrap();
        while let ContextItem::Tool {
            subagent: Some(mut subagent),
            ..
        } = current
        {
            let Some(next) = subagent.contexts.pop() else {
                break;
            };
            current = next;
        }
    }

    #[test]
    fn validate_shape_fork_memory_tool_names_accept_current_and_retired_sets_only() {
        let document_with_fork_tools = |names: &[&str]| {
            let mut document = default_document();
            let mut fork = subagent_record_tool(
                "fork-memory",
                "m1",
                vec![user_context("fork-memory-context")],
            );
            let ContextItem::Tool { subagent, .. } = &mut fork else {
                unreachable!("subagent_record_tool builds a Tool context");
            };
            let subagent = subagent.as_mut().unwrap();
            subagent.inherits_model_memory = true;
            subagent.fork_model_binding = Some(ForkModelBinding {
                provider_id: "anthropic".into(),
                model_id: "claude-opus-5".into(),
                memory_language: korat_lang::Lang::ZH,
                memory_tool_names: names.iter().map(|name| (*name).into()).collect(),
                system_prompt_snapshot: "快照提示词".into(),
            });
            document.workspaces[0].conversations[0].contexts.push(fork);
            document
        };

        // Current memory-tool names are persisted in BTreeSet order.
        let mut current = crate::korat_memory::MEMORY_TOOL_NAMES;
        current.sort_unstable();
        assert!(validate_shape(&document_with_fork_tools(&current)).is_ok());

        // Archived documents can retain the complete retired memory-tool set.
        let retired = [
            "memory_delete",
            "memory_list",
            "memory_read",
            "memory_search",
            "memory_upsert",
        ];
        assert!(validate_shape(&document_with_fork_tools(&retired)).is_ok());

        // Mixed and unknown tool-name sets have no valid source.
        let mixed = ["memory_read", "read_global_memory"];
        assert!(validate_shape(&document_with_fork_tools(&mixed)).is_err());
        assert!(validate_shape(&document_with_fork_tools(&["memory_write"])).is_err());
        let unsorted = ["read_global_memory", "create_global_memory"];
        assert!(validate_shape(&document_with_fork_tools(&unsorted)).is_err());
    }

    #[test]
    fn tool_round_is_optional_for_legacy_data_and_round_trips_when_present() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("state").join("document.json");
        let legacy_value = serde_json::to_value(default_document()).unwrap();
        assert!(
            legacy_value["workspaces"][0]["conversations"][0]["contexts"][3]
                .get("round")
                .is_none()
        );

        let mut document: AppDocument = serde_json::from_value(legacy_value).unwrap();
        let ContextItem::Tool { round, .. } =
            &mut document.workspaces[0].conversations[0].contexts[3]
        else {
            panic!("seed context must be a tool call");
        };
        assert_eq!(*round, None);
        *round = Some(2);

        save_all(&path, &document).unwrap();
        let restored = read_document(&path).unwrap();
        let ContextItem::Tool { round, .. } = &restored.workspaces[0].conversations[0].contexts[3]
        else {
            panic!("seed context must be a tool call");
        };
        assert_eq!(*round, Some(2));
        assert_eq!(restored.schema_version, SCHEMA_VERSION);
    }

    #[test]
    fn missing_document_is_initialized_once() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("state").join("document.json");
        assert!(!path.exists());

        let initialized = load_or_initialize(&path).unwrap();

        assert!(path.exists());
        assert_eq!(read_document(&path).unwrap(), initialized);
    }

    #[test]
    fn malformed_existing_document_is_preserved_and_reported() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("document.json");
        let original = b"{ definitely-not-json";
        fs::write(&path, original).unwrap();

        let error = load_or_initialize(&path).unwrap_err();

        assert!(error.contains("文档加载失败"));
        assert!(error.contains("原文件未修改"));
        assert_eq!(fs::read(&path).unwrap(), original);
        let backups = fs::read_dir(directory.path())
            .unwrap()
            .filter_map(Result::ok)
            .filter(|entry| {
                entry
                    .file_name()
                    .to_string_lossy()
                    .starts_with("document.corrupt-")
            })
            .collect::<Vec<_>>();
        assert_eq!(backups.len(), 1);
        assert_eq!(fs::read(backups[0].path()).unwrap(), original);
    }

    #[test]
    fn future_schema_document_is_preserved_and_reported() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("document.json");
        let mut value = serde_json::to_value(default_document()).unwrap();
        value["schemaVersion"] = serde_json::json!(SCHEMA_VERSION + 1);
        let original = serde_json::to_vec_pretty(&value).unwrap();
        fs::write(&path, &original).unwrap();

        let error = load_or_initialize(&path).unwrap_err();

        assert!(error.contains("更新版本"));
        assert!(error.contains("原文件未修改"));
        assert_eq!(fs::read(&path).unwrap(), original);

        // The load page shows this before any settings are read, in the
        // language host messages follow then.
        let english = crate::ui_text::with_language(korat_lang::Lang::EN, || {
            load_or_initialize(&path).unwrap_err()
        });
        assert!(
            english.starts_with("The settings could not be loaded (A newer version of Korat wrote these settings"),
            "{english}"
        );
        assert!(english.contains("the file was left unchanged"), "{english}");
    }

    #[test]
    fn outdated_schema_document_is_preserved_and_reported() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("document.json");
        let mut value = serde_json::to_value(default_document()).unwrap();
        // Test an explicitly old schema version. Zero is also what a document
        // with no `schemaVersion` at all reads as, so this covers both.
        value["schemaVersion"] = serde_json::json!(0);
        let original = serde_json::to_vec_pretty(&value).unwrap();
        fs::write(&path, &original).unwrap();

        let error = load_or_initialize(&path).unwrap_err();

        assert!(error.contains("旧版 schema"));
        assert!(error.contains("原文件未修改"));
        assert_eq!(fs::read(&path).unwrap(), original);
    }

    /// The accepted older anchor shapes preserve configuration: schema 1 gains
    /// only the host-owned fork-intent table, schema 2 only the model
    /// `promptCache` key with its default, schemas 3 to 5 nothing (the
    /// capabilities Korat does not know start unanswered, and native
    /// compaction's settings load with their defaults).
    #[test]
    fn released_older_schemas_preserve_configuration_in_place() {
        assert_eq!(SCHEMA_VERSION, 6, "a raised version decides again whether to migrate in place");
        for older in [1, 2, 3, 4, 5] {
            let directory = tempfile::tempdir().unwrap();
            let path = directory.path().join("document.json");
            let mut document = default_document();
            for preset in &mut document.presets.conversation_presets {
                preset.settings.web_search.max_results = 42;
            }
            let mut value = serde_json::to_value(&document).unwrap();
            value["schemaVersion"] = serde_json::json!(older);
            let original = serde_json::to_vec_pretty(&value).unwrap();
            fs::write(&path, &original).unwrap();

            let restored = load_or_initialize(&path).unwrap();
            assert_eq!(restored.schema_version, SCHEMA_VERSION, "schema {older}");
            for preset in &restored.presets.conversation_presets {
                assert_eq!(preset.settings.web_search.max_results, 42, "schema {older}");
            }
            assert_eq!(fs::read(&path).unwrap(), original, "schema {older}");
        }
    }

    /// A rejected conversation restores its full prior workspace membership.
    #[test]
    fn rejected_moved_conversation_returns_to_its_original_workspace() {
        let previous = default_document();
        let mut changed = previous.clone();
        let source_index = changed
            .workspaces
            .iter()
            .position(|workspace| workspace.id == "ws_default")
            .unwrap();
        let target_index = changed
            .workspaces
            .iter()
            .position(|workspace| workspace.id == TEMPORARY_WORKSPACE_ID)
            .unwrap();
        let mut moved = changed.workspaces[source_index].conversations.remove(0);
        moved.updated_at = "2099-08-24T00:00:00.000Z".into();
        let first = moved.contexts[0].id().to_owned();
        moved.contexts.push(ContextItem::User {
            id: first,
            content: "duplicate".into(),
            images: Vec::new(),
            files: Vec::new(),
            created_at: "2099-08-24T00:00:00.000Z".into(),
        });
        changed.workspaces[target_index].conversations.push(moved);

        let prepared = prepare_save_transition(&previous, &changed, &AppState::default()).unwrap();

        assert!(prepared.workspaces[source_index]
            .conversations
            .iter()
            .any(|conversation| conversation.id == "conv_welcome"));
        assert!(!prepared.workspaces[target_index]
            .conversations
            .iter()
            .any(|conversation| conversation.id == "conv_welcome"));
    }

    /// A corrupt conversation row is isolated while the anchor and other conversations load.
    #[test]
    fn a_corrupt_conversation_row_is_skipped_and_the_rest_loads() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("document.v1.json");
        let mut document = default_document();
        let welcome_id = document.workspaces[0].conversations[0].id.clone();
        let mut sibling = document.workspaces[0].conversations[0].clone();
        sibling.id = "conv_sibling".into();
        sibling.contexts.clear();
        document.workspaces[0].conversations.push(sibling);
        save_all(&path, &document).unwrap();

        let store = crate::conversation_store::store_for(&path).unwrap();
        store.corrupt_context_for_test(&welcome_id).unwrap();

        let loaded = read_document(&path).unwrap();
        let ids = loaded.workspaces[0]
            .conversations
            .iter()
            .map(|conversation| conversation.id.as_str())
            .collect::<Vec<_>>();
        assert_eq!(ids, vec!["conv_sibling"], "a bad row takes only itself along");
    }

    /// Deleted conversations must not be re-adopted after reload.
    #[test]
    fn a_deleted_conversation_does_not_come_back_after_reload() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("document.v1.json");
        let document = default_document();
        let welcome_id = document.workspaces[0].conversations[0].id.clone();
        save_all(&path, &document).unwrap();

        let store = crate::conversation_store::store_for(&path).unwrap();
        store.delete_conversation(&welcome_id).unwrap();

        let reloaded = read_document(&path).unwrap();
        assert!(reloaded
            .workspaces
            .iter()
            .flat_map(|workspace| workspace.conversations.iter())
            .all(|conversation| conversation.id != welcome_id));
    }

    /// Conversations whose workspace is missing move to the temporary workspace.
    #[test]
    fn a_conversation_bound_to_a_missing_workspace_is_adopted() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("document.v1.json");
        let document = default_document();
        save_all(&path, &document).unwrap();

        let store = crate::conversation_store::store_for(&path).unwrap();
        let mut orphan = document.workspaces[0].conversations[0].clone();
        orphan.id = "conv_orphan".into();
        store
            .put_conversation("workspace-that-no-longer-exists", &orphan)
            .unwrap();

        let loaded = read_document(&path).unwrap();
        let temporary = loaded
            .workspaces
            .iter()
            .find(|workspace| workspace.kind == WorkspaceKind::Temporary)
            .expect("temporary workspace");
        assert!(temporary
            .conversations
            .iter()
            .any(|conversation| conversation.id == "conv_orphan"));
    }

    /// Startup recovery banks a broken anchor, adopts conversation bodies, and records a notice.
    #[test]
    fn load_or_recover_banks_a_broken_anchor_and_keeps_conversation_bodies() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("document.v1.json");
        let document = default_document();
        let welcome_id = document.workspaces[0].conversations[0].id.clone();
        save_all(&path, &document).unwrap();
        fs::write(&path, b"{ definitely broken").unwrap();

        let recovered = load_or_recover(&path).unwrap();

        assert_eq!(recovered.schema_version, SCHEMA_VERSION);
        // The original anchor is banked.
        assert!(fs::read_dir(directory.path())
            .unwrap()
            .flatten()
            .any(|entry| entry
                .file_name()
                .to_string_lossy()
                .starts_with("document.v1.rejected-")));
        // The stored conversation is adopted without assuming its original workspace.
        assert!(recovered
            .workspaces
            .iter()
            .flat_map(|workspace| workspace.conversations.iter())
            .any(|conversation| conversation.id == welcome_id));
        // The recovery notice is stored on the first conversation.
        let has_notice = recovered.workspaces[0]
            .conversations
            .first()
            .into_iter()
            .flat_map(|conversation| conversation.contexts.iter())
            .any(|context| {
                matches!(
                    context,
                    ContextItem::System { content, .. } if content.contains("已封存")
                )
            });
        assert!(has_notice);
    }

    #[test]
    fn current_schema_empty_provider_catalog_is_not_reseeded() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("document.json");
        let mut document = default_document();
        document.assets.api_providers.clear();
        document.global_settings.active_provider_id = None;
        save_all(&path, &document).unwrap();

        let restored = read_document(&path).unwrap();

        assert!(restored.assets.api_providers.is_empty());
        assert!(restored.global_settings.active_provider_id.is_none());
    }

    #[test]
    fn workspace_kinds_require_valid_directory_and_temporary_shapes() {
        let document = default_document();
        assert!(validate_shape(&document).is_ok());
        assert!(!document
            .workspaces
            .iter()
            .any(|workspace| workspace.kind == WorkspaceKind::Unsupported));

        let mut invalid_directory = document.clone();
        invalid_directory
            .workspaces
            .iter_mut()
            .find(|workspace| workspace.kind == WorkspaceKind::Directory)
            .unwrap()
            .path
            .clear();
        assert!(validate_shape(&invalid_directory)
            .unwrap_err()
            .contains("is empty"));

        let mut unsupported = document.clone();
        unsupported.workspaces.push(Workspace {
            id: "unsupported-workspace".into(),
            name: "Unsupported".into(),
            kind: WorkspaceKind::Unsupported,
            path: String::new(),
            created_at: "2026-01-01T00:00:00Z".into(),
            default_conversation_preset_id: String::new(),
            last_conversation_settings: None,
            default_conversation_template_id: None,
            last_conversation_template_id: String::new(),
            draft_conversation: None,
            machine: None,
            additional_workspaces: Vec::new(),
            conversations: Vec::new(),
        });
        assert!(validate_shape(&unsupported)
            .unwrap_err()
            .contains("an unsupported type"));

        let mut missing_temporary = document;
        missing_temporary
            .workspaces
            .retain(|workspace| workspace.kind != WorkspaceKind::Temporary);
        assert!(validate_shape(&missing_temporary)
            .unwrap_err()
            .contains("exactly one temporary workspace"));
    }

    #[test]
    fn unknown_current_workspace_kind_is_normalized_in_memory() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("document.json");
        let document = default_document();
        save_all(&path, &document).unwrap();

        // Unknown workspace kinds normalize to the temporary workspace with their conversations.
        let store = crate::conversation_store::store_for(&path).unwrap();
        store
            .put_conversation("future-workspace", &document.workspaces[0].conversations[0])
            .unwrap();
        let mut anchor: serde_json::Value =
            serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        anchor["workspaces"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!({
                "id": "future-workspace",
                "name": "Future",
                "kind": "future_kind",
                "path": "",
                "createdAt": "2026-01-01T00:00:00Z"
            }));
        fs::write(&path, serde_json::to_vec_pretty(&anchor).unwrap()).unwrap();

        let normalized = read_document(&path).unwrap();
        assert!(!normalized
            .workspaces
            .iter()
            .any(|workspace| workspace.kind == WorkspaceKind::Unsupported));
        assert!(normalized
            .workspaces
            .iter()
            .find(|workspace| workspace.kind == WorkspaceKind::Temporary)
            .unwrap()
            .conversations
            .iter()
            .any(|conversation| conversation.id == "conv_welcome"));
    }

    #[test]
    fn incomplete_provider_connection_fields_do_not_block_document_saves() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("document.json");
        let previous = default_document();
        let mut changed = previous.clone();
        changed.assets.api_providers[0].name = "   ".into();
        changed.assets.api_providers[0].base_url = "not a URL yet".into();

        assert!(validate_shape(&changed).is_ok());
        validate_and_save(&path, &previous, &changed, &AppState::default()).unwrap();

        let restored = read_document(&path).unwrap();
        assert_eq!(restored.assets.api_providers[0].name, "   ");
        assert_eq!(restored.assets.api_providers[0].base_url, "not a URL yet");
    }

    /// The image, speech and transcription address overrides are retired. A
    /// provider that still carries them — even one whose override the old rules
    /// would have refused — opens, keeps its chat address, and saves without them.
    #[test]
    fn a_provider_with_retired_endpoint_overrides_still_opens() {
        let mut wire = serde_json::to_value(default_document()).expect("serializable");
        let provider = &mut wire["assets"]["apiProviders"][0];
        let base_url = provider["baseUrl"].clone();
        provider["endpointBaseUrls"] = serde_json::json!({
            "openai_image_generation": "https://images.example.com/v1",
            "openai_text_to_speech": "http://speech.example.com"
        });

        let document = serde_json::from_value::<AppDocument>(wire).expect("an old archive opens as before");
        validate_shape(&document).expect("a retired endpoint override is no longer validated");
        assert_eq!(
            serde_json::Value::String(document.assets.api_providers[0].base_url.clone()),
            base_url
        );
        let saved = serde_json::to_value(&document).expect("serializable");
        assert!(saved["assets"]["apiProviders"][0]
            .get("endpointBaseUrls")
            .is_none());
    }

    #[test]
    fn provider_and_model_ids_are_trimmed_for_uniqueness() {
        let mut duplicate_provider = default_document();
        let existing_provider_id = duplicate_provider.assets.api_providers[0].id.clone();
        duplicate_provider.assets.api_providers[1].id = format!("  {existing_provider_id}  ");
        let provider_error = validate_shape(&duplicate_provider).unwrap_err();
        assert!(provider_error.contains("API provider ID is repeated"));

        let mut duplicate_model = default_document();
        duplicate_model.assets.api_providers[0].models =
            vec![test_model("same-model"), test_model("  same-model  ")];
        let model_error = validate_shape(&duplicate_model).unwrap_err();
        assert!(model_error.contains("model ID is repeated"));

        let mut blank_provider = default_document();
        blank_provider.assets.api_providers[0].id = " \t ".into();
        assert!(validate_shape(&blank_provider)
            .unwrap_err()
            .contains("API provider ID cannot be empty"));

        let mut blank_model = default_document();
        blank_model.assets.api_providers[0].models = vec![test_model(" \t ")];
        assert!(validate_shape(&blank_model)
            .unwrap_err()
            .contains("model ID cannot be empty"));
    }

    #[test]
    fn chat_model_ids_share_the_exact_memory_owner_byte_contract() {
        let mut document = default_document();
        document.assets.api_providers[0].active_model_id = None;
        document.assets.api_providers[0].models = vec![
            test_model(&"a".repeat(512)),
            test_model(&"é".repeat(256)),
            test_model("vendor/kimi-k3:Reasoning"),
            test_model("vendor/kimi-k3:reasoning"),
        ];
        assert!(validate_shape(&document).is_ok());

        document.assets.api_providers[0].models = vec![test_model(&"a".repeat(513))];
        assert!(validate_shape(&document)
            .unwrap_err()
            .contains("512 UTF-8 bytes"));

        document.assets.api_providers[0].models = vec![test_model(&"é".repeat(257))];
        assert!(validate_shape(&document)
            .unwrap_err()
            .contains("512 UTF-8 bytes"));

        document.assets.api_providers[0].models = vec![test_model("kimi\u{0007}-k3")];
        assert!(validate_shape(&document).unwrap_err().contains("control characters"));
    }

    #[test]
    fn named_agent_definitions_reject_unknown_source_or_memory() {
        let definition = serde_json::to_value(test_agent_definition("reviewer")).unwrap();
        let mut invalid_source = definition.clone();
        invalid_source["source"] = serde_json::json!("remote");
        assert!(serde_json::from_value::<AgentDefinition>(invalid_source).is_err());
        let mut invalid_memory = definition;
        invalid_memory["memory"] = serde_json::json!("global");
        assert!(serde_json::from_value::<AgentDefinition>(invalid_memory).is_err());
    }

    /// A role selection is checked like a skill selection: an empty or
    /// repeated id refuses the save, a dangling one does not.
    #[test]
    fn role_selections_are_validated_like_the_other_capability_ids() {
        let state = AppState::default();
        let previous = default_document();
        let mut dangling = previous.clone();
        dangling.presets.conversation_presets[0].settings.agent_ids =
            vec!["agent_user_gone_00000000".into(), "agent_user_opus_00000003".into()];
        assert!(validate_save_transition(&previous, &dangling, &state).is_ok());
        for ids in [vec![" ".to_owned()], vec!["a".to_owned(), "a".to_owned()]] {
            let mut invalid = previous.clone();
            invalid.presets.conversation_presets[0].settings.agent_ids = ids;
            let error = validate_save_transition(&previous, &invalid, &state).unwrap_err();
            assert!(error.contains("role"), "{error}");
        }
        let mut conversation = previous.workspaces[0].conversations[0].clone();
        conversation.settings.agent_ids = vec!["a".into(), "a".into()];
        let workspace_id = previous.workspaces[0].id.clone();
        assert!(
            validate_incoming_conversation(&previous, &workspace_id, &mut conversation, None, &state)
                .is_err()
        );
    }

    /// Whether a save changed any role selection decides whether it is
    /// flushed before it is reported done.
    #[test]
    fn a_changed_role_selection_is_what_makes_a_save_durable() {
        let previous = default_document();
        assert!(!agent_ids_differ(&previous, &previous.clone()));
        let mut selected = previous.clone();
        selected.presets.conversation_presets[0].settings.agent_ids =
            vec!["agent_user_luna_00000004".into()];
        assert!(agent_ids_differ(&previous, &selected));
        let mut conversation = previous.workspaces[0].conversations[0].clone();
        assert!(!conversation_agent_ids_differ(Some(&previous.workspaces[0].conversations[0]), &conversation));
        conversation.settings.agent_ids.push("agent_user_luna_00000004".into());
        assert!(conversation_agent_ids_differ(Some(&previous.workspaces[0].conversations[0]), &conversation));
        // A project's new-task draft is a place a selection lives too.
        let mut drafted = previous.clone();
        drafted.workspaces[0].draft_conversation = Some(crate::model::DraftConversationSnapshot {
            settings: previous.workspaces[0].conversations[0].settings.clone(),
            preset_id: String::new(),
        });
        assert!(agent_ids_differ(&previous, &drafted));
        let mut reselected = drafted.clone();
        reselected.workspaces[0].draft_conversation.as_mut().unwrap().settings.agent_ids =
            vec!["agent_user_luna_00000004".into()];
        assert!(agent_ids_differ(&drafted, &reselected));
    }

    /// The legacy role list of a project's draft is host-owned like every
    /// other: a save keeps what the committed draft had, whatever it proposes.
    #[test]
    fn a_save_keeps_each_project_drafts_committed_legacy_roles() {
        let state = AppState::default();
        let mut previous = default_document();
        let legacy = test_agent_definition("kept");
        previous.workspaces[0].draft_conversation = Some(crate::model::DraftConversationSnapshot {
            settings: crate::model::ConversationSettings {
                agent_definitions: vec![legacy.clone()],
                ..previous.workspaces[0].conversations[0].settings.clone()
            },
            preset_id: String::new(),
        });
        let mut proposal = previous.clone();
        proposal.workspaces[0].draft_conversation.as_mut().unwrap().settings.agent_definitions =
            vec![test_agent_definition("smuggled")];
        let saved = validate_save_transition(&previous, &proposal, &state).expect("a draft save");
        let draft = &saved.workspaces[0].draft_conversation.as_ref().unwrap().settings;
        assert_eq!(draft.agent_definitions, vec![legacy]);
    }

    #[test]
    fn active_provider_and_model_references_use_and_persist_canonical_ids() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("document.json");
        let previous = default_document();
        let mut changed = previous.clone();
        {
            let provider = &mut changed.assets.api_providers[0];
            provider.id = "  custom-provider  ".into();
            provider.models = vec![test_model("  custom-model  ")];
            provider.active_model_id = Some(" custom-model ".into());
        }
        changed.global_settings.active_provider_id = Some(" custom-provider ".into());

        assert!(validate_shape(&changed).is_ok());
        validate_and_save(&path, &previous, &changed, &AppState::default()).unwrap();

        let restored = read_document(&path).unwrap();
        let provider = &restored.assets.api_providers[0];
        assert_eq!(provider.id, "custom-provider");
        assert_eq!(provider.active_model_id.as_deref(), Some("custom-model"));
        assert_eq!(provider.models[0].id, "custom-model");
        assert_eq!(
            restored.global_settings.active_provider_id.as_deref(),
            Some("custom-provider")
        );
    }

    #[test]
    fn provider_active_model_must_reference_its_own_catalog() {
        let mut document = default_document();
        let provider = &mut document.assets.api_providers[0];
        provider.models = vec![test_model("available")];
        provider.active_model_id = Some("missing".into());
        assert!(validate_shape(&document).is_err());

        document.assets.api_providers[0].active_model_id = Some("available".into());
        assert!(validate_shape(&document).is_ok());
    }

    #[test]
    fn new_workspace_path_requires_backend_authorization() {
        let directory = tempfile::tempdir().unwrap();
        let selected = directory.path().join("selected-workspace");
        fs::create_dir(&selected).unwrap();
        let previous = default_document();
        let mut changed = previous.clone();
        let mut workspace = changed.workspaces[0].clone();
        workspace.id = "ws_selected".into();
        workspace.path = selected.to_string_lossy().into_owned();
        workspace.conversations.clear();
        changed.workspaces.push(workspace);

        let state = AppState::default();
        assert!(validate_workspace_authorizations(&previous, &changed, &state).is_err());
        state.authorize_workspace(&selected).unwrap();
        assert!(validate_workspace_authorizations(&previous, &changed, &state).is_ok());
    }

    #[test]
    fn a_new_extra_working_directory_requires_backend_authorization() {
        let directory = tempfile::tempdir().unwrap();
        let picked = directory.path().join("shared-library");
        fs::create_dir(&picked).unwrap();
        let previous = default_document();
        let mut changed = previous.clone();
        changed.workspaces[0].conversations[0].additional_directories =
            vec![picked.to_string_lossy().into_owned()];

        let state = AppState::default();
        assert!(validate_workspace_authorizations(&previous, &changed, &state).is_err());
        state.authorize_workspace(&picked).unwrap();
        assert!(validate_workspace_authorizations(&previous, &changed, &state).is_ok());

        // Once held, the same directory survives a save in a session that never
        // opened the picker — reloading must not revoke a grant.
        let fresh = AppState::default();
        assert!(validate_workspace_authorizations(&changed, &changed, &fresh).is_ok());
        // But another conversation cannot borrow it.
        let mut borrowed = changed.clone();
        let mut sibling = borrowed.workspaces[0].conversations[0].clone();
        sibling.id = "conv_sibling".into();
        borrowed.workspaces[0].conversations.push(sibling);
        assert!(validate_workspace_authorizations(&changed, &borrowed, &fresh).is_err());
    }

    /// A worktree record is where a conversation's tools run, so only one the
    /// host made — local or on another machine — may be saved, besides one the
    /// conversation already held.
    #[test]
    fn only_worktrees_the_host_made_may_be_saved() {
        let directory = tempfile::tempdir().unwrap();
        let made = directory.path().join("made");
        fs::create_dir(&made).unwrap();
        let forged = directory.path().join("forged");
        fs::create_dir(&forged).unwrap();
        let state = AppState::default();
        state.authorize_workspace(&made).unwrap();
        state.authorize_remote_workspace("ssh:m1", "C:/repo/.korat/worktrees/conversations/a1");
        let record = |path: &str, machine: Option<crate::model::RunTarget>| {
            crate::model::ConversationWorktree {
                path: path.into(),
                branch: "korat/conv/a1".into(),
                base_oid: "abc1234".into(),
                base_branch: Some("main".into()),
                workspace: Some(crate::model::AttachedWorkspace {
                    machine,
                    path: "/repo".into(),
                }),
            }
        };
        let ssh = || Some(crate::model::RunTarget::Ssh { machine_id: "m1".into() });
        let mut conversation = default_document().workspaces[0].conversations[0].clone();
        conversation.worktrees = vec![
            record(&made.to_string_lossy(), None),
            record("C:/repo/.korat/worktrees/conversations/a1", ssh()),
        ];
        validate_worktree_records(&conversation, None, &[], &state).unwrap();

        let mut local_forgery = conversation.clone();
        local_forgery.worktrees = vec![record(&forged.to_string_lossy(), None)];
        assert!(validate_worktree_records(&local_forgery, None, &[], &state).is_err());
        let mut remote_forgery = conversation.clone();
        remote_forgery.worktrees = vec![record("C:/Windows", ssh())];
        assert!(validate_worktree_records(&remote_forgery, None, &[], &state).is_err());
        // A record the conversation already held survives a fresh process.
        let fresh = AppState::default();
        validate_worktree_records(&local_forgery, Some(&local_forgery), &[], &fresh).unwrap();
        // So does one another conversation held: a fork shares its source's.
        let shared = local_forgery.worktrees[0].clone();
        validate_worktree_records(&local_forgery, None, &[&shared], &fresh).unwrap();
    }

    #[test]
    fn attached_workspaces_are_bounded_and_survive_an_unchanged_save() {
        let directory = tempfile::tempdir().unwrap();
        let picked = directory.path().join("shared-library");
        fs::create_dir(&picked).unwrap();
        let state = AppState::default();
        state.authorize_workspace(&picked).unwrap();

        let mut conversation = default_document().workspaces[0].conversations[0].clone();
        conversation.attached_workspaces = vec![
            crate::model::AttachedWorkspace {
                machine: None,
                path: picked.to_string_lossy().into_owned(),
            };
            MAX_ADDITIONAL_DIRECTORIES + 1
        ];
        let error = validate_additional_directories(&conversation, None, &state)
            .expect_err("an unbounded list must be refused");
        assert!(error.contains("has more than"), "{error}");

        conversation.attached_workspaces.truncate(1);
        assert!(validate_additional_directories(&conversation, None, &state).is_ok());
    }

    /// A directory on another machine has no canonical form this host can
    /// compute, so its grant is the machine plus the exact text the remote
    /// browser returned — and nothing else may stand in for it.
    #[test]
    fn a_remote_workspace_needs_a_grant_from_the_remote_browser() {
        let state = AppState::default();
        let machine = crate::model::RunTarget::Ssh {
            machine_id: "m1".into(),
        };
        let mut conversation = default_document().workspaces[0].conversations[0].clone();
        conversation.attached_workspaces = vec![crate::model::AttachedWorkspace {
            machine: Some(machine.clone()),
            path: "/srv/app".into(),
        }];

        assert!(validate_additional_directories(&conversation, None, &state).is_err());
        // A grant for the same path on this machine is not a grant for that one.
        state.authorize_remote_workspace("local", "/srv/app");
        assert!(validate_additional_directories(&conversation, None, &state).is_err());
        state.authorize_remote_workspace("ssh:m1", "/srv/app");
        assert!(validate_additional_directories(&conversation, None, &state).is_ok());

        // Once held it survives a session that never opened the browser.
        let fresh = AppState::default();
        assert!(
            validate_additional_directories(&conversation, Some(&conversation), &fresh).is_ok()
        );
    }

    /// The workspace library follows the same rule as a conversation's attached
    /// list: a top-level workspace on another machine is authorized by the
    /// remote browser's grant, keyed by machine and exact path, and neither a
    /// local grant for the same spelling nor a previous workspace at that path
    /// on another machine stands in for it.
    #[test]
    fn a_remote_primary_workspace_needs_the_remote_grant() {
        let previous = default_document();
        let mut changed = previous.clone();
        let mut workspace = changed.workspaces[0].clone();
        workspace.id = "ws_remote".into();
        workspace.path = "/srv/app".into();
        workspace.machine = Some(crate::model::RunTarget::Ssh {
            machine_id: "m1".into(),
        });
        workspace.conversations.clear();
        changed.workspaces.push(workspace);

        let state = AppState::default();
        assert!(validate_workspace_authorizations(&previous, &changed, &state).is_err());
        state.authorize_remote_workspace("wsl:Ubuntu", "/srv/app");
        assert!(validate_workspace_authorizations(&previous, &changed, &state).is_err());
        state.authorize_remote_workspace("ssh:m1", "/srv/app");
        assert!(validate_workspace_authorizations(&previous, &changed, &state).is_ok());

        // A workspace the previous document already held keeps its standing
        // without any grant in this session — by machine and path together.
        let fresh = AppState::default();
        assert!(validate_workspace_authorizations(&changed, &changed, &fresh).is_ok());
        let mut relocated = changed.clone();
        relocated.workspaces.last_mut().unwrap().machine = Some(crate::model::RunTarget::Wsl {
            distro: "Ubuntu".into(),
        });
        assert!(validate_workspace_authorizations(&changed, &relocated, &fresh).is_err());
    }

    /// A load path that rebuilds a remote workspace without its machine has to
    /// be told apart from a user picking a new local directory. The local check
    /// used to answer "Workspace path must be absolute" — true of a POSIX path
    /// on Windows and silent about where the field went.
    #[test]
    fn a_remote_workspace_that_lost_its_machine_is_named_as_such() {
        let mut previous = default_document();
        let mut workspace = previous.workspaces[0].clone();
        workspace.id = "ws_remote".into();
        workspace.path = "/home/dev/app".into();
        workspace.machine = Some(crate::model::RunTarget::Ssh {
            machine_id: "m1".into(),
        });
        workspace.conversations.clear();
        previous.workspaces.push(workspace);

        let mut changed = previous.clone();
        changed.workspaces.last_mut().unwrap().machine = None;

        let error = validate_workspace_authorizations(&previous, &changed, &AppState::default())
            .expect_err("a remote path with no machine is not a local workspace");
        assert!(error.contains("ws_remote"), "{error}");
        assert!(error.contains("ssh:m1"), "{error}");
        assert!(error.contains("machine field"), "{error}");

        // The same rule for a conversation's attached list.
        let mut held = default_document().workspaces[0].conversations[0].clone();
        held.attached_workspaces = vec![crate::model::AttachedWorkspace {
            machine: Some(crate::model::RunTarget::Ssh {
                machine_id: "m1".into(),
            }),
            path: "/srv/app".into(),
        }];
        let mut proposed = held.clone();
        proposed.attached_workspaces[0].machine = None;
        let error = validate_additional_directories(&proposed, Some(&held), &AppState::default())
            .expect_err("a remote path with no machine is not a local workspace");
        assert!(error.contains("/srv/app"), "{error}");
        assert!(error.contains("ssh:m1"), "{error}");
    }

    fn host_member(path: &Path) -> crate::model::AttachedWorkspace {
        crate::model::AttachedWorkspace {
            machine: None,
            path: path.to_string_lossy().into_owned(),
        }
    }

    fn ssh_member(path: &str) -> crate::model::AttachedWorkspace {
        crate::model::AttachedWorkspace {
            machine: Some(crate::model::RunTarget::Ssh {
                machine_id: "m1".into(),
            }),
            path: path.into(),
        }
    }

    /// The anchor rebuilds each project field by field in both directions, so
    /// a field it forgets is dropped on the next save without any error.
    #[test]
    fn project_members_survive_the_anchor_round_trip() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("state").join("document.v1.json");
        let mut document = default_document();
        document.workspaces[0].additional_workspaces =
            vec![host_member(directory.path()), ssh_member("~/services")];
        let store = crate::conversation_store::store_for(&path).unwrap();
        seed_conversations(&store, &document).unwrap();
        save_all(&path, &document).unwrap();

        let loaded = read_document(&path).unwrap();
        assert_eq!(
            loaded.workspaces[0].additional_workspaces,
            document.workspaces[0].additional_workspaces
        );
        assert_eq!(loaded, document);

        // An anchor written before projects had members reads as none, and a
        // project without members writes no key at all.
        let anchor = fs::read_to_string(&path).unwrap();
        assert_eq!(
            anchor.matches("additionalWorkspaces").count(),
            1,
            "{anchor}"
        );
    }

    #[test]
    fn a_new_project_member_requires_a_picker_grant() {
        let directory = tempfile::tempdir().unwrap();
        let picked = directory.path().join("shared-library");
        fs::create_dir(&picked).unwrap();
        let previous = default_document();
        let mut changed = previous.clone();
        changed.workspaces[0].additional_workspaces = vec![host_member(&picked)];

        let state = AppState::default();
        let error = validate_workspace_authorizations(&previous, &changed, &state)
            .expect_err("an unpicked directory must not join a project");
        assert!(error.contains("orkspace 2"), "{error}");
        state.authorize_workspace(&picked).unwrap();
        assert!(validate_workspace_authorizations(&previous, &changed, &state).is_ok());

        // A member on another machine needs the remote browser's grant for that
        // machine and that exact text; a local grant at the same spelling or a
        // grant on another machine does not stand in for it.
        let mut remote = previous.clone();
        remote.workspaces[0].additional_workspaces = vec![ssh_member("/srv/app")];
        let state = AppState::default();
        assert!(validate_workspace_authorizations(&previous, &remote, &state).is_err());
        state.authorize_remote_workspace("local", "/srv/app");
        state.authorize_remote_workspace("wsl:Ubuntu", "/srv/app");
        assert!(validate_workspace_authorizations(&previous, &remote, &state).is_err());
        state.authorize_remote_workspace("ssh:m1", "/srv/app");
        assert!(validate_workspace_authorizations(&previous, &remote, &state).is_ok());
    }

    /// Reloading must not revoke a grant, and a directory the previous document
    /// held anywhere — as some project's workspace 1 or as a member — keeps its
    /// standing wherever it moves among the projects.
    #[test]
    fn a_previously_held_directory_needs_no_new_grant_as_a_member() {
        let directory = tempfile::tempdir().unwrap();
        let picked = directory.path().join("shared-library");
        fs::create_dir(&picked).unwrap();
        let fresh = AppState::default();

        let mut held = default_document();
        held.workspaces[0].additional_workspaces =
            vec![host_member(&picked), ssh_member("/srv/app")];
        assert!(validate_workspace_authorizations(&held, &held, &fresh).is_ok());

        // Reordering members is not a new grant.
        let mut reordered = held.clone();
        reordered.workspaces[0].additional_workspaces.reverse();
        assert!(validate_workspace_authorizations(&held, &reordered, &fresh).is_ok());

        // Another spelling of the same local directory is the same grant.
        let mut respelled = held.clone();
        respelled.workspaces[0].additional_workspaces[0] = host_member(&picked.join("."));
        assert!(validate_workspace_authorizations(&held, &respelled, &fresh).is_ok());

        // A member promoted to its own project's workspace 1 keeps its standing.
        let mut promoted = held.clone();
        let mut project = promoted.workspaces[0].clone();
        project.id = "ws_promoted".into();
        project.path = picked.to_string_lossy().into_owned();
        project.additional_workspaces.clear();
        project.conversations.clear();
        promoted.workspaces.push(project);
        assert!(validate_workspace_authorizations(&held, &promoted, &fresh).is_ok());

        // And a project's workspace 1 may join another project as a member.
        let mut primary_only = promoted.clone();
        primary_only.workspaces[0].additional_workspaces.clear();
        let mut joined = primary_only.clone();
        joined.workspaces[0].additional_workspaces = vec![host_member(&picked)];
        assert!(validate_workspace_authorizations(&primary_only, &joined, &fresh).is_ok());

        // The same text on another machine is not what was held.
        let mut relocated = held.clone();
        relocated.workspaces[0].additional_workspaces[1].machine =
            Some(crate::model::RunTarget::Wsl {
                distro: "Ubuntu".into(),
            });
        assert!(validate_workspace_authorizations(&held, &relocated, &fresh).is_err());

        // A remote member that lost its machine is named as such.
        let mut dropped = held.clone();
        dropped.workspaces[0].additional_workspaces[1].machine = None;
        let error = validate_workspace_authorizations(&held, &dropped, &fresh)
            .expect_err("a remote path with no machine is not a local directory");
        assert!(error.contains("ssh:m1"), "{error}");
        assert!(error.contains("machine field"), "{error}");
    }

    #[test]
    fn a_project_cannot_list_one_directory_twice() {
        let directory = tempfile::tempdir().unwrap();
        let picked = directory.path().join("shared-library");
        fs::create_dir(&picked).unwrap();
        let root = directory.path().join("app");
        fs::create_dir(&root).unwrap();
        let state = AppState::default();
        state.authorize_workspace(&picked).unwrap();
        state.authorize_workspace(&root).unwrap();
        state.authorize_remote_workspace("ssh:m1", "/srv/app");
        state.authorize_remote_workspace("wsl:Ubuntu", "/srv/app");
        let previous = default_document();

        let mut twice = previous.clone();
        twice.workspaces[0].additional_workspaces =
            vec![host_member(&picked), host_member(&picked)];
        let error = validate_workspace_authorizations(&previous, &twice, &state)
            .expect_err("the same directory twice is refused");
        assert!(error.contains("workspace 3"), "{error}");

        // Workspace 1 counts, and two spellings of one local directory are one.
        let mut shadowing = previous.clone();
        shadowing.workspaces[0].path = root.to_string_lossy().into_owned();
        shadowing.workspaces[0].additional_workspaces = vec![host_member(&root.join("."))];
        let error = validate_workspace_authorizations(&previous, &shadowing, &state)
            .expect_err("a member that is workspace 1 again is refused");
        assert!(error.contains("orkspace 2"), "{error}");

        // Remote directories compare by machine and exact text.
        let mut remote_twice = previous.clone();
        remote_twice.workspaces[0].additional_workspaces =
            vec![ssh_member("/srv/app"), ssh_member("/srv/app")];
        assert!(validate_workspace_authorizations(&previous, &remote_twice, &state).is_err());
        let mut two_machines = previous.clone();
        two_machines.workspaces[0].additional_workspaces = vec![
            ssh_member("/srv/app"),
            crate::model::AttachedWorkspace {
                machine: Some(crate::model::RunTarget::Wsl {
                    distro: "Ubuntu".into(),
                }),
                path: "/srv/app".into(),
            },
            host_member(&picked),
        ];
        assert!(validate_workspace_authorizations(&previous, &two_machines, &state).is_ok());
    }

    /// Every save re-checks every project's directories, so one proposed at the
    /// spelling it was held at must pass without resolving anything: on macOS
    /// resolving a path under Documents or on a network volume raises a privacy
    /// prompt or stalls. A miss still resolves the held set, and then accepts or
    /// refuses exactly what the eager check did.
    #[test]
    fn held_directories_are_resolved_only_when_the_exact_text_misses() {
        let directory = tempfile::tempdir().unwrap();
        let picked = directory.path().join("shared-library");
        fs::create_dir(&picked).unwrap();
        let other = directory.path().join("other");
        fs::create_dir(&other).unwrap();
        let picked_text = picked.to_string_lossy().into_owned();
        let respelled = picked.join(".").to_string_lossy().into_owned();
        let other_text = other.to_string_lossy().into_owned();
        let held_exact =
            HashSet::from([(crate::run_environment::env_key(None), picked_text.as_str())]);
        let remote = crate::model::RunTarget::Ssh {
            machine_id: "m1".into(),
        };
        let fresh = AppState::default();

        let held = LazyCanonicalKeys::new(vec![picked_text.as_str()]);
        assert!(
            authorize_project_directory(None, &picked_text, &held_exact, &held, &fresh).is_ok()
        );
        assert!(!held.is_resolved());
        // A directory on another machine never consults local keys, even at a
        // spelling that resolves here to what is held.
        assert!(authorize_project_directory(
            Some(&remote),
            &picked_text,
            &held_exact,
            &held,
            &fresh
        )
        .is_err());
        assert!(!held.is_resolved());
        // Another spelling of the held directory is the same grant.
        assert!(authorize_project_directory(None, &respelled, &held_exact, &held, &fresh).is_ok());
        assert!(held.is_resolved());

        // A directory nobody held is refused until a picker returns it.
        let held = LazyCanonicalKeys::new(vec![picked_text.as_str()]);
        assert!(
            authorize_project_directory(None, &other_text, &held_exact, &held, &fresh).is_err()
        );
        assert!(held.is_resolved());
        fresh.authorize_workspace(&other).unwrap();
        assert!(authorize_project_directory(None, &other_text, &held_exact, &held, &fresh).is_ok());
    }

    /// A held directory that has gone away — an unplugged drive, a network
    /// share that is not mounted — is still re-proposed at the same text, and
    /// that text alone keeps its standing, as a project's workspace and as a
    /// conversation's attached one. Proposed as new, it is refused as before.
    #[test]
    fn an_unchanged_save_keeps_held_directories_that_no_longer_resolve() {
        let directory = tempfile::tempdir().unwrap();
        let gone = directory
            .path()
            .join("unmounted-share")
            .to_string_lossy()
            .into_owned();
        let mut held = default_document();
        let mut project = held.workspaces[0].clone();
        project.id = "ws_gone".into();
        project.path = gone.clone();
        project.additional_workspaces = vec![host_member(Path::new(&gone).join("docs").as_path())];
        project.conversations.clear();
        held.workspaces.push(project);
        held.workspaces[0].conversations[0].attached_workspaces =
            vec![host_member(Path::new(&gone))];

        let fresh = AppState::default();
        assert!(validate_workspace_authorizations(&held, &held, &fresh).is_ok());
        assert!(validate_workspace_authorizations(&default_document(), &held, &fresh).is_err());
        let mut attached_only = default_document();
        attached_only.workspaces[0].conversations[0].attached_workspaces =
            vec![host_member(Path::new(&gone))];
        assert!(
            validate_workspace_authorizations(&default_document(), &attached_only, &fresh).is_err()
        );
    }

    #[test]
    fn a_project_holds_a_bounded_number_of_workspaces() {
        let mut document = default_document();
        document.workspaces[0].additional_workspaces = (0..MAX_PROJECT_WORKSPACES - 1)
            .map(|index| ssh_member(&format!("/srv/app-{index}")))
            .collect();
        assert!(validate_shape(&document).is_ok());

        document.workspaces[0]
            .additional_workspaces
            .push(ssh_member("/srv/one-too-many"));
        let error = validate_shape(&document).expect_err("an unbounded project is refused");
        assert!(
            error.contains(&format!("more than {MAX_PROJECT_WORKSPACES} workspaces")),
            "{error}"
        );

        let mut blank = default_document();
        blank.workspaces[0].additional_workspaces = vec![ssh_member("  ")];
        assert!(validate_shape(&blank).unwrap_err().contains("is empty"));
    }

    /// The temporary project is one scratch directory per conversation, so it
    /// has no root for a second workspace to sit beside — and the save-time
    /// canonicalization that clears its path must not quietly clear these.
    #[test]
    fn the_temporary_project_has_no_members() {
        let previous = default_document();
        let mut changed = previous.clone();
        changed
            .workspaces
            .iter_mut()
            .find(|workspace| workspace.kind == WorkspaceKind::Temporary)
            .unwrap()
            .additional_workspaces = vec![ssh_member("/srv/app")];

        let error = validate_shape(&changed).expect_err("a temporary project has no members");
        assert!(error.contains("additional workspaces"), "{error}");
        let state = AppState::default();
        state.authorize_remote_workspace("ssh:m1", "/srv/app");
        assert!(prepare_save_transition(&previous, &changed, &state).is_err());
    }

    /// Loading reads every body but never holds more than two: while one is
    /// checked the reader parses the next and waits for it to be taken.
    #[test]
    fn the_body_scan_holds_at_most_two_and_reads_ahead_of_the_check() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;

        struct Body {
            index: usize,
            live: Arc<AtomicUsize>,
        }
        impl Drop for Body {
            fn drop(&mut self) {
                self.live.fetch_sub(1, Ordering::SeqCst);
            }
        }

        let live = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let ids = (0..64).map(|index| index.to_string()).collect::<Vec<_>>();
        let mut order = Vec::new();
        let mut read_ahead = false;
        scan_bodies(
            &ids,
            |id| {
                let now = live.fetch_add(1, Ordering::SeqCst) + 1;
                peak.fetch_max(now, Ordering::SeqCst);
                Body {
                    index: id.parse().unwrap(),
                    live: Arc::clone(&live),
                }
            },
            |index, body| {
                assert_eq!(index, body.index);
                order.push(index);
                if index == 0 {
                    // The next body arrives while this one is still being checked.
                    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
                    while live.load(Ordering::SeqCst) < 2 && std::time::Instant::now() < deadline {
                        std::thread::yield_now();
                    }
                    read_ahead = live.load(Ordering::SeqCst) == 2;
                }
            },
        );
        assert_eq!(order, (0..64).collect::<Vec<_>>());
        assert!(read_ahead, "the reader works one body ahead");
        assert_eq!(peak.load(Ordering::SeqCst), 2, "never more than two bodies alive");
        assert_eq!(live.load(Ordering::SeqCst), 0, "every body is dropped after use");
    }

    /// The app's load hands over no bodies, and fills no cache with them: what
    /// it needed from each — attachment references, a trailing unanswered
    /// message — it noted while the body was in hand.
    #[test]
    fn the_app_loads_every_body_once_and_keeps_none() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("state").join("document.v1.json");
        let mut document = default_document();
        let image = crate::model::ImageAttachment {
            id: "a".repeat(64),
            name: "look.png".into(),
            mime: "image/png".into(),
            width: 1,
            height: 1,
            bytes: 68,
            short_id: None,
        };
        let mut answered = document.workspaces[0].conversations[0].clone();
        answered.id = "conv_answered".into();
        let asking = &mut document.workspaces[0].conversations[0];
        asking.contexts.push(ContextItem::User {
            id: "ctx_unanswered".into(),
            content: "look at this".into(),
            images: vec![image.clone()],
            files: Vec::new(),
            created_at: "2026-09-30T00:00:00.000Z".into(),
        });
        let asking_id = asking.id.clone();
        document.workspaces[0].conversations.push(answered);
        let store = crate::conversation_store::store_for(&path).unwrap();
        seed_conversations(&store, &document).unwrap();
        save_all(&path, &document).unwrap();

        let loaded = load_or_recover_scanned(&path).unwrap();
        let conversations = loaded
            .document
            .workspaces
            .iter()
            .flat_map(|workspace| workspace.conversations.iter())
            .collect::<Vec<_>>();
        assert_eq!(conversations.len(), 2);
        assert!(conversations
            .iter()
            .all(|conversation| !conversation.has_body()));
        assert!(loaded.refs.image_ids(&loaded.document).contains(&image.id));
        assert!(!store.body_is_cached("conv_answered"), "the load does not fill the pool");
        let stored = store.conversation_from_disk(&asking_id).unwrap().unwrap();
        assert!(
            matches!(stored.contexts.last(), Some(ContextItem::System { id, .. }) if id.starts_with("ctx_orphan_")),
            "the unanswered message is marked in the store"
        );
    }

    /// A body that fails its check is still isolated by the scan, as it was by
    /// the whole-document pass.
    #[test]
    fn the_scan_isolates_a_conversation_whose_body_fails_its_check() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("state").join("document.v1.json");
        let mut document = default_document();
        let mut broken = document.workspaces[0].conversations[0].clone();
        broken.id = "conv_broken".into();
        // A branch hung off a message the timeline does not have: a body shape
        // error the store keeps as written.
        broken.branches = vec![ConversationBranch {
            id: "orphan-branch".into(),
            fork_context_id: "no-such-message".into(),
            active: true,
            contexts: Vec::new(),
            created_at: "2026-07-20T00:00:00Z".into(),
            updated_at: "2026-07-20T00:00:00Z".into(),
        }];
        document.workspaces[0].conversations.push(broken);
        let store = crate::conversation_store::store_for(&path).unwrap();
        seed_conversations(&store, &document).unwrap();
        save_all(&path, &document).unwrap();
        let loaded = read_document_scanned(&path).unwrap();
        let ids = loaded
            .document
            .workspaces
            .iter()
            .flat_map(|workspace| workspace.conversations.iter())
            .map(|conversation| conversation.id.as_str())
            .collect::<Vec<_>>();
        assert!(!ids.contains(&"conv_broken"));
        assert_eq!(ids.len(), 1);
    }

    fn branched_document() -> AppDocument {
        let mut document = default_document();
        let conversation = &mut document.workspaces[0].conversations[0];
        let fork_context_id = conversation
            .contexts
            .iter()
            .find_map(|context| match context {
                ContextItem::User { id, .. } => Some(id.clone()),
                _ => None,
            })
            .unwrap();
        conversation.branches = vec![
            ConversationBranch {
                id: "hidden".into(),
                fork_context_id: fork_context_id.clone(),
                active: false,
                contexts: vec![user_context("hidden-suffix")],
                created_at: "2026-07-20T00:00:00Z".into(),
                updated_at: "2026-07-20T00:00:01Z".into(),
            },
            ConversationBranch {
                id: "active".into(),
                fork_context_id,
                active: true,
                contexts: Vec::new(),
                created_at: "2026-07-20T00:00:02Z".into(),
                updated_at: "2026-07-20T00:00:02Z".into(),
            },
        ];
        document
    }

    /// Branch records are body. Kept on a conversation whose timeline was
    /// stripped, each would point at a fork message that is not there, and the
    /// snapshot would fail every save's shape check.
    #[test]
    fn a_conversation_with_branches_survives_the_hollow_snapshot() {
        let directory = tempfile::tempdir().unwrap();
        let anchor = directory.path().join("document.v1.json");
        let state = AppState::default();
        state
            .document_store
            .acquire_process_authority(&anchor)
            .unwrap();
        state.document_store.commit(&anchor, branched_document()).unwrap();
        let snapshot = state.document_store.current_snapshot(&anchor).unwrap();
        let conversation = &snapshot.workspaces[0].conversations[0];
        assert!(conversation.contexts.is_empty() && conversation.branches.is_empty());
        validate_shape(&snapshot).expect("a hollow snapshot is a valid document");
        let mut proposal = (*snapshot).clone();
        for workspace in &mut proposal.workspaces {
            workspace.conversations.clear();
        }
        prepare_save_transition(&snapshot, &proposal, &state).expect("the renderer's save goes through");
    }

    /// A reload lists a branched conversation, marked as having a body.
    #[test]
    fn a_reload_keeps_a_branched_conversation() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("state").join("document.v1.json");
        let document = branched_document();
        let store = crate::conversation_store::store_for(&path).unwrap();
        seed_conversations(&store, &document).unwrap();
        save_all(&path, &document).unwrap();
        let id = document.workspaces[0].conversations[0].id.clone();
        let mut snapshot = document.clone();
        let unloaded = refresh_conversation_shells(&path, &mut snapshot);
        assert!(unloaded.contains(&id));
        let listed = snapshot.workspaces[0]
            .conversations
            .iter()
            .find(|conversation| conversation.id == id)
            .expect("not isolated");
        assert!(listed.branches.is_empty());
        assert_eq!(store.conversation(&id).unwrap().unwrap().branches.len(), 2);
    }
}
