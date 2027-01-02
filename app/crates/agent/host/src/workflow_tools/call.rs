//! A run's side of the workflows' tools: declaring them, and running a call in the workspace it names.

use std::path::Path;

use super::{Call, Files, Given, WorkflowTool};
use crate::image_attachments::ImageAttachmentStore;
use crate::model::{ImageAttachment, JsonObject, RunModelRequest, ToolCategory, ToolDescriptor, ToolExecutionRequest};
use crate::path_guard::{resolve_existing_with_scope, resolve_for_write_with_scope, ExecutionScope};
use crate::remote_files::{Confinement, RemoteWorkspace};
use crate::workspace_set::{ResolvedWorkspace, WorkspaceSet};

pub use korat_parts::tools::{place_numbered, OUTPUT_DIR, WORKSPACE};

/// Where results go when a call names no folder, in its workspace.
pub(crate) const OUTPUT_FOLDER: &str = ".korat/output";

/// Puts the conversation's tools (`tools`, its settings') into the request, as they were declared before or, never
/// declared, as their workflows have them now.
pub(crate) fn attach(request: &mut RunModelRequest, tools: &[WorkflowTool]) {
    let Some(runner) = super::runner() else { return };
    let offered = super::offered();
    let mut held = super::settled(tools, offered.as_deref());
    // (one never declared waits until the app has said what its workflow has; a name a newer build gave a tool of its own is
    // that tool's)
    held.retain(|t| t.on && (t.sent || offered.is_some()) && !request.tools.iter().any(|d| d.name == t.name));
    for tool in &held {
        let (about, schema) = runner.declare(&tool.spec, &request.prompt_profile.id);
        request.enabled_tools.push(tool.name.clone());
        request.tools.push(ToolDescriptor {
            name: tool.name.clone(),
            label: format!("{} / {}", tool.workflow, tool.name),
            description: crate::api::apply_profile_tool_override(&request.prompt_profile, &tool.name, about),
            category: ToolCategory::Workflow,
            dangerous: true,
            parameters: Vec::new(),
            input_schema: Some(schema),
            force_confirmation: false,
            approval_note: None,
        });
    }
    request.workflow_tools = held;
}

/// Whether a call reaches a file outside its workspace, which a standing allowance of the tool does not cover.
pub(crate) fn leaves_the_workspace(request: &RunModelRequest, tool: &WorkflowTool, input: &JsonObject) -> bool {
    let named = |name: &str| match input.get(name) {
        Some(serde_json::Value::String(one)) => vec![one.as_str()],
        Some(serde_json::Value::Array(all)) => all.iter().filter_map(serde_json::Value::as_str).collect(),
        _ => Vec::new(),
    };
    let files = tool.spec.params.iter().filter(|p| p.file).flat_map(|p| named(&p.name)).filter(|s| !is_address(s) && picture_number(s).is_none()).map(|path| ("read", path));
    let folder = named(OUTPUT_DIR).into_iter().map(|path| ("write", path));
    files.chain(folder).filter(|(_, path)| !path.trim().is_empty()).any(|(tool_name, path)| {
        let asked = file_call(request, tool_name, path, input.get(WORKSPACE));
        crate::security::classify_model_call_in_workspaces_at(
            crate::model::SecurityLevel::AllowEdits,
            &request.workspaces,
            Path::new(&request.workspace_path),
            Path::new(&request.app_data_path),
            &request.additional_directories,
            &asked,
            &|_: &ResolvedWorkspace| None,
        )
        .map_or(true, |decision| decision.requires_approval)
    })
}

/// The tool a call names, when it can run now: what would fail is not asked about first.
pub(crate) fn ready<'a>(request: &'a RunModelRequest, name: &str, input: &JsonObject) -> Result<&'a WorkflowTool, String> {
    let gone = || crate::tool_append::no_such_tool(name);
    let tool = request.workflow_tools.iter().find(|t| t.name == name).ok_or_else(gone)?;
    super::runner().ok_or_else(gone)?.ready(tool, &request.prompt_profile.id)?;
    let asked = crate::tool_executor::workspace_argument(input)?;
    if !request.workspaces.is_empty() {
        request.workspaces.select(asked)?;
    }
    Ok(tool)
}

/// Runs a call; what the model reads of it, and the pictures it sees.
pub(crate) fn run(request: &RunModelRequest, name: &str, input: &JsonObject) -> Result<(String, Vec<ImageAttachment>), String> {
    let tool = ready(request, name, input)?;
    let runner = super::runner().ok_or_else(|| crate::tool_append::no_such_tool(name))?;
    let alone;
    let workspaces = if request.workspaces.is_empty() {
        alone = WorkspaceSet::local_root(&request.workspace_path);
        &alone
    } else {
        &request.workspaces
    };
    let workspace = workspaces.select(crate::tool_executor::workspace_argument(input)?)?;
    let cancel = request.round_cancellation();
    let files = CallFiles { request, workspaces, workspace, cancel: &cancel };
    let mut input = input.clone();
    input.remove(WORKSPACE);
    let made = runner.call(Call { tool, input: &input, profile: &request.prompt_profile.id, files: &files, cancelled: &|| cancel.cancelled() })?;
    let store = ImageAttachmentStore::new(Path::new(&request.app_data_path));
    let mut images = Vec::new();
    let mut text = made.text;
    for (n, bytes) in made.pictures.iter().enumerate() {
        // (kept as a file all the same: a picture the model cannot be shown is no failed call)
        match store.import_compressed(&format!("{name}-{}", n + 1), bytes) {
            Ok(image) => images.push(image),
            Err(error) => text.push_str(&format!("\n{error}")),
        }
    }
    Ok((text, images))
}

fn is_address(s: &str) -> bool {
    ["http://", "https://", "data:"].iter().any(|start| s.trim_start().starts_with(start))
}

/// The number of a picture of the conversation, named as the transcript names it: `[Image #3]`.
fn picture_number(s: &str) -> Option<u32> {
    s.trim().strip_prefix("[Image #")?.strip_suffix(']')?.trim().parse().ok()
}

fn file_call(request: &RunModelRequest, tool_name: &str, path: &str, workspace: Option<&serde_json::Value>) -> ToolExecutionRequest {
    let mut input = JsonObject::new();
    input.insert("path".into(), path.into());
    if let Some(workspace) = workspace {
        input.insert(WORKSPACE.into(), workspace.clone());
    }
    ToolExecutionRequest { conversation_id: request.conversation_id.clone(), workspace_path: request.workspace_path.clone(), tool_name: tool_name.into(), input }
}

struct CallFiles<'a> {
    request: &'a RunModelRequest,
    workspaces: &'a WorkspaceSet,
    workspace: &'a ResolvedWorkspace,
    cancel: &'a crate::cancel::CancelSignal,
}

impl CallFiles<'_> {
    /// The sandbox keeps a call from the same files it keeps `read` and `write` from.
    fn check(&self, tool_name: &str, path: &str) -> Result<(), String> {
        let asked = file_call(self.request, tool_name, path, Some(&self.workspace.index.into()));
        match crate::tool_executor::sandbox_refusal(&asked, self.workspaces, None) {
            Some(refusal) => Err(refusal),
            None => Ok(()),
        }
    }

    fn remote(&self) -> RemoteWorkspace<'_> {
        RemoteWorkspace {
            workspace: self.workspace,
            machine_key: crate::run_environment::env_key(self.workspace.machine.as_ref()),
            confinement: Confinement::Machine,
            also: Vec::new(),
            sandbox: self.workspace.sandbox.as_ref(),
            profile: &self.request.prompt_profile,
            cancel: self.cancel,
        }
    }
}

impl Files for CallFiles<'_> {
    fn open(&self, path: &str) -> Result<Given, String> {
        if let Some(number) = picture_number(path) {
            let image = crate::api::conversation_image(self.request, number)?;
            return ImageAttachmentStore::new(Path::new(&self.request.app_data_path)).read_bytes(&image).map(Given::Bytes);
        }
        let path = path.trim();
        let path = path.strip_prefix("file://").unwrap_or(path);
        self.check("read", path)?;
        if !self.workspace.is_local() {
            return crate::remote_files::fetch(&self.remote(), path).map(Given::Bytes);
        }
        let found = resolve_existing_with_scope(Path::new(&self.workspace.root), path, &ExecutionScope::Unrestricted)?;
        if found.is_file() {
            Ok(Given::Here(found))
        } else {
            Err(format!("{path} is not a file"))
        }
    }

    fn save(&self, folder: Option<&str>, file: &Path, extension: &str) -> Result<String, String> {
        let folder = folder.map(str::trim).filter(|folder| !folder.is_empty()).unwrap_or(OUTPUT_FOLDER);
        self.check("write", folder)?;
        if !self.workspace.is_local() {
            let bytes = std::fs::read(file).map_err(|error| error.to_string())?;
            return crate::remote_files::place(&self.remote(), folder, extension, &bytes);
        }
        let folder = resolve_for_write_with_scope(Path::new(&self.workspace.root), folder, &ExecutionScope::Unrestricted)?;
        place_numbered(&folder, extension, |to| std::fs::copy(file, to).map(|_| ()))
            .map(|placed| placed.to_string_lossy().into_owned())
            .map_err(|error| error.to_string())
    }
}

