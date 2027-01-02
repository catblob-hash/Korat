//! Defines which tools enter a request and where their parameter schemas come from.
//!
//! This module contains only [`enabled_tools`] and [`tool_schema`]'s four-level
//! per-model schema-source precedence. Native server-side search has no
//! `ToolDescriptor`; its gate is in [`super::step`] and its sidecar definition
//! is in `search.ts`.
//!
//! Both are host policy, independent of wire format. The AI SDK sidecar wraps
//! `{name, description, inputSchema}` for each provider protocol.

use std::collections::HashSet;

use serde_json::{json, Map, Value};

use crate::model::{RunModelRequest, ToolDescriptor, ToolParameterType};
use crate::prompt_profile::PromptProfile;

pub(crate) fn enabled_tools(request: &RunModelRequest) -> Vec<&ToolDescriptor> {
    let enabled = request.enabled_tools.iter().collect::<HashSet<_>>();
    let supports_vision = request.model.supports_vision();
    // Derived here rather than read from `enabled_tools`: the plan pair follows
    // the conversation's plan-mode switch, never a name the renderer wrote.
    let plan_tools = crate::plan_mode::derived_tools(request.plan_tools, request.subagent_depth);
    // Same for the handoff tools, which the run arms mid-turn once the context
    // crosses the auto-compact threshold.
    let handoff_tools = crate::handoff::derived_tools(request);
    request
        .tools
        .iter()
        // Dangerous tools are advertised because every individual call is gated by the
        // native approval callback before execution. Orchestration tools are advertised
        // too: the run loop executes them itself (subagent/ask_user) or via the pure
        // host-side executor (Task*); subagent runs exclude them from this list.
        .filter(|tool| {
            enabled.contains(&tool.name)
                || plan_tools.contains(&tool.name.as_str())
                || handoff_tools.contains(&tool.name.as_str())
        })
        .filter(|tool| supports_vision || is_usable_without_vision(&tool.name))
        // A shell tool is advertised only where its shell is: the tool list a
        // conversation shows is the union of its machines' backends, and a
        // backend none of this run's machines has — PowerShell on a Mac, zsh
        // on Windows — has nowhere to run. Withdrawing it is the honest form:
        // the user may well have it enabled, and advertising it would buy one
        // wasted call and one error per turn until the model stopped trying.
        .filter(|tool| {
            crate::shell_backend::ShellBackend::of_tool(&tool.name)
                .map_or(true, |backend| runs_backend(&request.workspaces, backend))
        })
        .collect()
}

/// Whether a run's workspaces include one whose machine has `backend`.
///
/// A run that resolved no workspace set predates machine-bound workspaces, so it
/// is on the host machine and the host's own shells answer.
fn runs_backend(
    workspaces: &crate::workspace_set::WorkspaceSet,
    backend: crate::shell_backend::ShellBackend,
) -> bool {
    if workspaces.is_empty() {
        return crate::machine_shells::local()
            .get(backend)
            .is_some();
    }
    workspaces.runs(backend)
}

/// Whether a tool means anything to a model that cannot see images.
///
/// `preview_screenshot` hands back pixels and `preview_upload_image` sends an image the
/// conversation could only be carrying for such a model. Before this gate the host would capture
/// the screenshot and only then replace the result with "this model cannot see images" — the work
/// happened and the answer never arrived.
pub(crate) fn is_usable_without_vision(tool_name: &str) -> bool {
    crate::browser::PreviewTool::from_tool_name(tool_name)
        .is_none_or(|tool| !tool.requires_image_capability())
}

/// The schema a tool carries on the wire in `request`: [`tool_schema`] for
/// the variant the run's [`ToolSurface`](crate::tool_surface::ToolSurface)
/// selects, with every sentence about a tool `offered` lacks taken out
/// ([`crate::tool_mentions`]) and every empty description dropped from a
/// built-in one.
///
/// The one assembly both the step's tool set and `tool_search`'s
/// `<functions>` block use, so a tool reads the same wherever it reaches the
/// model. `offered` is [`OfferedTools::of`](crate::tool_mentions::OfferedTools::of)
/// the same request, computed once by the caller for all its tools.
pub(crate) fn wire_tool_schema(
    tool: &ToolDescriptor,
    surface: &crate::tool_surface::ToolSurface,
    offered: &crate::tool_mentions::OfferedTools,
    request: &RunModelRequest,
) -> Value {
    let mut schema = tool_schema(
        tool,
        surface.variant_of(&tool.name),
        &request.prompt_profile,
        &request.workspaces,
    );
    // A description the profile leaves empty is not sent at all. A
    // descriptor's own schema (MCP, `structured_output`) is passed through as
    // its owner wrote it; the role-specialised schema of `agent_spawn` or
    // `workflow` is the profile's, as any built-in's is.
    if tool.input_schema.is_none() || crate::api::carries_role_schema(&tool.name) {
        crate::tool_mentions::resolve_schema(&mut schema, offered);
        crate::builtin_schemas::without_empty_descriptions(schema)
    } else {
        schema
    }
}

/// `tool`'s schema in `variant`, the variant the run's surface selects for it
/// (a tool without variants takes the standard one).
pub(crate) fn tool_schema(
    tool: &ToolDescriptor,
    variant: crate::tool_surface::ToolVariant,
    profile: &PromptProfile,
    workspaces: &crate::workspace_set::WorkspaceSet,
) -> Value {
    // Schema-source precedence:
    // 1. Pass descriptor-provided `input_schema` through verbatim. The role
    //    injection built `agent_spawn`'s and `workflow`'s in the run's variant.
    // 2. Built-in catalog tools use authoritative hand-written schemas, whose
    //    root description is the run profile's text for that tool's variant.
    // 3. Derive schemas from typed parameters for remaining internal descriptors.
    //
    // The `workspace` parameter is applied on top of whichever rung answered: a
    // conversation's workspaces are a property of the run, not of the rung the
    // schema came from, and a descriptor injected with roles must still be able
    // to say which directory it acts in.
    if let Some(schema) = &tool.input_schema {
        if tool.category == crate::model::ToolCategory::Workflow {
            return crate::builtin_schemas::with_any_workspace(schema.clone(), workspaces, profile);
        }
        return crate::builtin_schemas::with_workspace_parameter(
            schema.clone(),
            &tool.name,
            workspaces,
            profile,
        );
    }
    if let Some(schema) = crate::builtin_schemas::builtin_tool_schema(&tool.name, variant, profile) {
        return crate::builtin_schemas::with_workspace_parameter(
            schema,
            &tool.name,
            workspaces,
            profile,
        );
    }

    let mut properties = Map::new();
    let mut required = Vec::new();
    for parameter in &tool.parameters {
        let mut schema = match parameter.parameter_type {
            ToolParameterType::String | ToolParameterType::Multiline => json!({"type": "string"}),
            ToolParameterType::Number => json!({"type": "number"}),
            ToolParameterType::Boolean => json!({"type": "boolean"}),
            ToolParameterType::Json => json!({}),
        };
        if let Some(help) = &parameter.help {
            schema["description"] = json!(help);
        }
        if let Some(default) = &parameter.default_value {
            schema["default"] = default.clone();
        }
        properties.insert(parameter.name.clone(), schema);
        if parameter.required {
            required.push(parameter.name.clone());
        }
    }
    json!({
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A text-only model must not be offered a tool whose whole point is an image. Before this
    /// gate the host would capture the screenshot and only then replace the result with "this
    /// model cannot see images" — the side effect happened and the model learned nothing.
    #[test]
    fn text_only_models_are_offered_none_of_the_image_tools() {
        let removed = ["preview_screenshot", "preview_upload_image"];
        for tool in crate::catalog::tool_catalog() {
            assert_eq!(
                is_usable_without_vision(&tool.name),
                !removed.contains(&tool.name.as_str()),
                "{}",
                tool.name
            );
        }
        // Everything else the preview surface can do is still offered.
        assert!(is_usable_without_vision("preview_snapshot"));
        assert!(is_usable_without_vision("preview_click"));
        assert!(is_usable_without_vision("read"));

        // The static catalog schema itself stays complete: it is the authoritative baseline, and
        // both tools keep their runtime dispatch and security policy.
        for name in removed {
            assert!(crate::builtin_schemas::builtin_tool_schema(
                name,
                crate::tool_surface::ToolVariant::Standard,
                &PromptProfile::builtin()
            )
            .is_some());
        }
    }

    /// A conversation whose machines lack a shell has nowhere to run that
    /// shell's tools, and advertising them there buys one wasted call and one
    /// error per turn until the model stops trying. The catalog stays complete
    /// either way: withdrawal is a property of the run, not of the tool.
    #[test]
    fn a_shell_is_offered_only_where_a_workspace_could_run_it() {
        use crate::model::{AttachedWorkspace, RunTarget, SshMachineConfig};
        use crate::shell_backend::ShellBackend;
        use crate::workspace_set::WorkspaceSet;

        let assets = crate::model::ExecutionEnvironmentAssets {
            ssh_machines: vec![SshMachineConfig {
                id: "m1".into(),
                name: "devbox".into(),
                host: "user@devbox".into(),
                ..Default::default()
            }],
            ..Default::default()
        };
        let remote = AttachedWorkspace {
            machine: Some(RunTarget::Ssh {
                machine_id: "m1".into(),
            }),
            path: "~/app".into(),
        };

        // An unprobed SSH machine has bash and nothing else.
        let set = WorkspaceSet::resolve(&assets, &remote, &[]).unwrap();
        assert!(!runs_backend(&set, ShellBackend::WindowsPowerShell));
        assert!(!runs_backend(&set, ShellBackend::Pwsh));
        assert!(runs_backend(&set, ShellBackend::Bash));
        // A host workspace brings back exactly the host's own shells.
        let local = crate::machine_shells::local();
        for backend in ShellBackend::ALL {
            assert_eq!(
                runs_backend(&WorkspaceSet::local_root("C:/work/app"), backend),
                local.get(backend).is_some(),
                "{backend}"
            );
            // A run that resolved no set predates machine-bound workspaces, so
            // the host's own shells answer rather than a silent withdrawal.
            assert_eq!(
                runs_backend(&WorkspaceSet::default(), backend),
                local.get(backend).is_some(),
                "{backend}"
            );
        }
        // Every Windows has Windows PowerShell; PowerShell 7 only where it was
        // installed.
        assert_eq!(
            runs_backend(&WorkspaceSet::default(), ShellBackend::WindowsPowerShell),
            crate::host_platform::host_platform().is_windows()
        );
    }
}
