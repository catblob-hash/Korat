//! Resolving a renderer-supplied conversation id against the persisted document.
//!
//! This module used to back the sidebar's file browser as well — a directory lister and a text
//! reader, both hardened against traversal, symlinks and oversized files. That page is gone, and
//! with it the only caller either function ever had. What remains is the lookup every *trusted*
//! workspace operation still starts from: the renderer names a conversation, and the host decides
//! which workspace that is by reading its own saved document rather than by believing a path the
//! renderer handed over.

use serde::Deserialize;

use crate::model::{
    AppDocument, AttachedWorkspace, Conversation, ConversationWorktree, Workspace, WorkspaceKind,
};

/// Identifies the persisted checkout for a Git request.
///
/// Both variants carry only IDs; the host derives paths from its persisted
/// document, so the renderer never supplies a repository path or Git directory.
/// Each variant needs `rename_all`: enum-level renaming affects variant names,
/// while fields require their own declaration.
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase", tag = "kind")]
pub enum GitTarget {
    /// A conversation's own checkout of one of its project's workspaces: the
    /// worktree it has of that workspace, or the workspace's directory.
    #[serde(rename_all = "camelCase")]
    Conversation {
        conversation_id: String,
        /// Which of the project's workspaces, 1-based, as in `Workspace`.
        #[serde(default)]
        member: Option<u32>,
    },
    /// A project (the `Workspace` row) addressed without a conversation.
    #[serde(rename_all = "camelCase")]
    Workspace {
        workspace_id: String,
        /// Which of the project's workspaces, 1-based: absent or `1` is
        /// workspace 1 (the project root), `k >= 2` is its `k - 2`th further
        /// workspace. A position, never a path, for the same reason the target
        /// carries only IDs.
        #[serde(default)]
        member: Option<u32>,
    },
}

/// A project workspace after the first, as a target named it.
#[derive(Clone, Copy)]
pub struct ProjectMember<'a> {
    /// Its 1-based position in the project, `>= 2`.
    pub position: usize,
    pub workspace: &'a AttachedWorkspace,
}

/// Resolved coordinates. Workspace targets have no conversation, so callers must
/// handle operations that belong to no conversation rather than inventing one.
pub enum ResolvedGitTarget<'a> {
    Conversation {
        workspace: &'a Workspace,
        conversation: &'a Conversation,
        /// `None` is workspace 1, as for `Workspace`.
        member: Option<ProjectMember<'a>>,
    },
    Workspace {
        workspace: &'a Workspace,
        /// `None` is workspace 1. `Some` is the project's further workspace the
        /// target's `member` named, whose directory — not `workspace.path` — is
        /// the one the request acts on.
        member: Option<ProjectMember<'a>>,
    },
}

pub fn resolve_git_target<'a>(
    document: &'a AppDocument,
    target: &GitTarget,
    request_label: &str,
) -> Result<ResolvedGitTarget<'a>, String> {
    match target {
        GitTarget::Conversation {
            conversation_id,
            member,
        } => {
            let (workspace, conversation) =
                find_workspace_for_conversation(document, conversation_id, request_label)?;
            let member = resolve_project_member(workspace, *member, request_label)?;
            Ok(ResolvedGitTarget::Conversation {
                workspace,
                conversation,
                member,
            })
        }
        GitTarget::Workspace {
            workspace_id,
            member,
        } => {
            let workspace = find_workspace_by_id(document, workspace_id, request_label)?;
            // Temporary workspaces are created per conversation and have no shared
            // root. Only directory workspaces may be addressed directly.
            if workspace.kind != WorkspaceKind::Directory {
                return Err(format!("The {request_label} can only address directory workspaces"));
            }
            if workspace.path.trim().is_empty() {
                return Err(format!("The path of workspace {} is empty", workspace.id));
            }
            let member = resolve_project_member(workspace, *member, request_label)?;
            Ok(ResolvedGitTarget::Workspace { workspace, member })
        }
    }
}

/// Looks a project workspace up by its 1-based position.
///
/// Out of range is an error rather than a fall back to workspace 1: a Git write
/// that lands in a different checkout than the one the user selected is the one
/// outcome no caller can undo.
fn resolve_project_member<'a>(
    workspace: &'a Workspace,
    position: Option<u32>,
    request_label: &str,
) -> Result<Option<ProjectMember<'a>>, String> {
    let position = match position {
        None | Some(1) => return Ok(None),
        Some(position) => position,
    };
    let count = workspace.member_workspaces().len() + 1;
    let entry = usize::try_from(position)
        .ok()
        .and_then(|position| position.checked_sub(2))
        .and_then(|offset| workspace.member_workspaces().get(offset))
        .ok_or_else(|| {
            format!(
                "In the {request_label}, project {} has no workspace {position} (it has {count})",
                workspace.id
            )
        })?;
    if entry.path.trim().is_empty() {
        return Err(format!(
            "In project {}, the path of workspace {position} is empty",
            workspace.id
        ));
    }
    Ok(Some(ProjectMember {
        position: position as usize,
        workspace: entry,
    }))
}

/// Resolves a renderer-supplied conversation ID against the persisted document. A caller must
/// never accept a workspace path from the renderer for trusted workspace access.
pub fn find_workspace_for_conversation<'a>(
    document: &'a AppDocument,
    conversation_id: &str,
    request_label: &str,
) -> Result<(&'a Workspace, &'a Conversation), String> {
    validate_requested_id(conversation_id, request_label, "conversation")?;
    let mut found = None;
    for workspace in &document.workspaces {
        for conversation in &workspace.conversations {
            if conversation.id != conversation_id {
                continue;
            }
            if found.is_some() {
                return Err(format!("The conversation ID of the {request_label} is in more than one workspace"));
            }
            found = Some((workspace, &**conversation));
        }
    }
    found.ok_or_else(|| format!("The conversation of the {request_label} is not in the document the backend saved"))
}

/// Resolves a renderer-supplied workspace ID against the persisted document.
///
/// Apply the same fail-closed validation as conversation IDs: renderer input
/// cannot select a default workspace when malformed or unknown.
pub fn find_workspace_by_id<'a>(
    document: &'a AppDocument,
    workspace_id: &str,
    request_label: &str,
) -> Result<&'a Workspace, String> {
    validate_requested_id(workspace_id, request_label, "workspace")?;
    let mut found = None;
    for workspace in &document.workspaces {
        if workspace.id != workspace_id {
            continue;
        }
        if found.is_some() {
            return Err(format!("The workspace ID of the {request_label} is repeated"));
        }
        found = Some(workspace);
    }
    found.ok_or_else(|| format!("The workspace of the {request_label} is not in the document the backend saved"))
}

/// A conversation's worktree, with the project workspace it was checked out
/// from: the repository a release acts on, on whichever machine it is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OwnedWorktree {
    pub registered: AttachedWorkspace,
    pub worktree: ConversationWorktree,
}

/// The worktrees that deleting the conversations in `deleted` leaves no
/// conversation using, each once.
///
/// One worktree can be several conversations' at once: a timeline fork, the
/// model's `fork` tool and an auto-compact continuation all copy their
/// source's records. So a record goes only when no conversation outside the
/// set — in any project — still holds one naming the same directory on the
/// same machine; the last conversation to go takes the worktree with it. A
/// record without its workspace predates every workspace having one and is
/// the project's workspace 1.
pub fn worktrees_released_by_deleting(
    document: &AppDocument,
    deleted: &std::collections::HashSet<&str>,
) -> Vec<OwnedWorktree> {
    let owned = |workspace: &Workspace, worktree: &ConversationWorktree| OwnedWorktree {
        registered: worktree.workspace.clone().unwrap_or_else(|| AttachedWorkspace {
            machine: workspace.machine.clone(),
            path: workspace.path.clone(),
        }),
        worktree: worktree.clone(),
    };
    let same = |left: &OwnedWorktree, right: &OwnedWorktree| {
        crate::run_environment::env_key(left.registered.machine.as_ref())
            == crate::run_environment::env_key(right.registered.machine.as_ref())
            && left.worktree.path.trim_end_matches(['/', '\\'])
                == right.worktree.path.trim_end_matches(['/', '\\'])
    };
    let mut released: Vec<OwnedWorktree> = Vec::new();
    let mut still_used: Vec<OwnedWorktree> = Vec::new();
    for workspace in &document.workspaces {
        if workspace.kind != WorkspaceKind::Directory {
            continue;
        }
        for conversation in &workspace.conversations {
            let records = conversation
                .worktrees
                .iter()
                .map(|worktree| owned(workspace, worktree));
            if deleted.contains(conversation.id.as_str()) {
                for record in records {
                    if !released.iter().any(|known| same(known, &record)) {
                        released.push(record);
                    }
                }
            } else {
                still_used.extend(records);
            }
        }
    }
    released.retain(|record| !still_used.iter().any(|used| same(used, record)));
    released
}

fn validate_requested_id(value: &str, request_label: &str, noun: &str) -> Result<(), String> {
    if value.trim().is_empty() {
        return Err(format!("The {noun} ID of the {request_label} cannot be empty"));
    }
    if value.trim() != value || value.len() > 256 || value.chars().any(char::is_control) {
        return Err(format!("The {noun} ID of the {request_label} is invalid"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::default_document;

    fn document_with_conversation(workspace_id: &str, conversation_id: &str) -> AppDocument {
        let mut document = default_document();
        let workspace = document
            .workspaces
            .first_mut()
            .expect("the default document has at least one workspace");
        workspace.id = workspace_id.to_owned();
        let conversation = workspace
            .conversations
            .first_mut()
            .expect("the default workspace has at least one conversation");
        conversation.id = conversation_id.to_owned();
        document
    }

    #[test]
    fn resolves_a_conversation_to_its_own_workspace() {
        let document = document_with_conversation("workspace-a", "conversation-a");
        let (workspace, conversation) =
            find_workspace_for_conversation(&document, "conversation-a", "测试请求")
                .expect("a saved conversation resolves");
        assert_eq!(workspace.id, "workspace-a");
        assert_eq!(conversation.id, "conversation-a");
    }

    /// Deleting conversations releases the worktrees only they used: one a
    /// fork still shares stays until the fork goes too, a legacy record is
    /// workspace 1's, and records the deleted conversations share are one
    /// worktree.
    #[test]
    fn deleting_conversations_releases_only_the_worktrees_no_one_else_uses() {
        let mut document = document_with_conversation("workspace-a", "source");
        let record = |path: &str, workspace: Option<AttachedWorkspace>| ConversationWorktree {
            path: path.into(),
            branch: format!("korat/conv/{path}"),
            base_oid: "0".repeat(40),
            base_branch: None,
            workspace,
        };
        let project = &mut document.workspaces[0];
        project.kind = WorkspaceKind::Directory;
        project.path = "/repo".into();
        let elsewhere = AttachedWorkspace {
            machine: Some(crate::model::RunTarget::Ssh {
                machine_id: "devbox".into(),
            }),
            path: "/srv/app".into(),
        };
        let mut source = project.conversations[0].clone();
        source.worktrees = vec![
            record("/repo/.korat/worktrees/conversations/source", None),
            record("/srv/app/.korat/worktrees/conversations/source", Some(elsewhere.clone())),
        ];
        let mut fork = source.clone();
        fork.id = "fork".into();
        fork.worktrees.truncate(1);
        let mut other = source.clone();
        other.id = "other".into();
        other.worktrees = vec![record("/repo/.korat/worktrees/conversations/other", None)];
        project.conversations = vec![source, fork, other];

        let released = |deleted: &[&str]| {
            worktrees_released_by_deleting(&document, &deleted.iter().copied().collect())
                .into_iter()
                .map(|owned| (owned.registered.machine.is_some(), owned.registered.path, owned.worktree.path))
                .collect::<Vec<_>>()
        };
        assert_eq!(
            released(&["source"]),
            [(true, "/srv/app".to_owned(), "/srv/app/.korat/worktrees/conversations/source".to_owned())],
            "the fork still uses workspace 1's worktree"
        );
        assert_eq!(
            released(&["source", "fork"]),
            [
                (false, "/repo".to_owned(), "/repo/.korat/worktrees/conversations/source".to_owned()),
                (true, "/srv/app".to_owned(), "/srv/app/.korat/worktrees/conversations/source".to_owned()),
            ]
        );
        assert!(released(&["fork"]).is_empty());
        assert_eq!(released(&["other"]).len(), 1);
    }

    /// The renderer is not trusted to name a real conversation, so every malformed or unknown id
    /// has to fail closed rather than fall through to some default workspace.
    #[test]
    fn rejects_blank_padded_control_and_unknown_ids() {
        let document = document_with_conversation("workspace-a", "conversation-a");
        for candidate in [
            "",
            "   ",
            " conversation-a",
            "conversation-\u{7}a",
            "missing",
        ] {
            assert!(
                find_workspace_for_conversation(&document, candidate, "测试请求").is_err(),
                "{candidate:?} should not resolve"
            );
        }
    }

    /// Workspace ID validation is fail-closed just like conversation ID
    /// validation; drafts use a different persisted coordinate, not weaker checks.
    #[test]
    fn rejects_blank_padded_control_and_unknown_workspace_ids() {
        let document = document_with_conversation("workspace-a", "conversation-a");
        for candidate in ["", "   ", " workspace-a", "workspace-\u{7}a", "missing"] {
            assert!(
                find_workspace_by_id(&document, candidate, "测试请求").is_err(),
                "{candidate:?} should not resolve"
            );
        }
    }

    #[test]
    fn resolves_a_workspace_target_to_the_workspace_row() {
        let mut document = document_with_conversation("workspace-a", "conversation-a");
        document
            .workspaces
            .first_mut()
            .expect("the default document has at least one workspace")
            .path = "C:/repo".to_owned();
        let target = GitTarget::Workspace {
            workspace_id: "workspace-a".to_owned(),
            member: None,
        };
        match resolve_git_target(&document, &target, "测试请求").expect("a folder workspace resolves")
        {
            ResolvedGitTarget::Workspace { workspace, member } => {
                assert_eq!(workspace.id, "workspace-a");
                assert!(member.is_none(), "without a member it points at workspace 1");
            }
            ResolvedGitTarget::Conversation { .. } => panic!("addressing a workspace should not resolve to a conversation"),
        }
    }

    /// Temporary workspaces have no shared root and cannot be addressed by workspace ID.
    #[test]
    fn rejects_a_workspace_target_that_is_not_a_directory_workspace() {
        let mut document = document_with_conversation("workspace-a", "conversation-a");
        let workspace = document
            .workspaces
            .first_mut()
            .expect("the default document has at least one workspace");
        workspace.kind = WorkspaceKind::Temporary;
        workspace.path = String::new();
        let target = GitTarget::Workspace {
            workspace_id: "workspace-a".to_owned(),
            member: None,
        };
        assert!(resolve_git_target(&document, &target, "测试请求").is_err());
    }

    /// Reject directory workspaces with empty paths so a request cannot target the process cwd.
    #[test]
    fn rejects_a_workspace_target_with_an_empty_path() {
        let mut document = document_with_conversation("workspace-a", "conversation-a");
        document
            .workspaces
            .first_mut()
            .expect("the default document has at least one workspace")
            .path = "   ".to_owned();
        let target = GitTarget::Workspace {
            workspace_id: "workspace-a".to_owned(),
            member: None,
        };
        assert!(resolve_git_target(&document, &target, "测试请求").is_err());
    }

    /// Renderer input is JSON, so the tagged wire shape is part of the contract.
    #[test]
    fn deserializes_both_target_shapes_from_the_renderer_wire() {
        let conversation: GitTarget =
            serde_json::from_str(r#"{"kind":"conversation","conversationId":"conv_1"}"#)
                .expect("addressing a conversation deserializes");
        assert!(matches!(
            conversation,
            GitTarget::Conversation { conversation_id, member: None } if conversation_id == "conv_1"
        ));
        let conversation_member: GitTarget = serde_json::from_str(
            r#"{"kind":"conversation","conversationId":"conv_1","member":3}"#,
        )
        .expect("addressing a conversation's project member deserializes");
        assert!(matches!(
            conversation_member,
            GitTarget::Conversation { member: Some(3), .. }
        ));
        let workspace: GitTarget =
            serde_json::from_str(r#"{"kind":"workspace","workspaceId":"ws_1"}"#)
                .expect("addressing a workspace deserializes");
        assert!(matches!(
            workspace,
            GitTarget::Workspace { workspace_id, member: None } if workspace_id == "ws_1"
        ));
        let member: GitTarget =
            serde_json::from_str(r#"{"kind":"workspace","workspaceId":"x","member":2}"#)
                .expect("addressing a project member deserializes");
        assert!(matches!(
            member,
            GitTarget::Workspace { ref workspace_id, member: Some(2) } if workspace_id == "x"
        ));
        let first: GitTarget =
            serde_json::from_str(r#"{"kind":"workspace","workspaceId":"x","member":1}"#)
                .expect("workspace 1 given explicitly deserializes");
        assert!(matches!(
            first,
            GitTarget::Workspace {
                member: Some(1),
                ..
            }
        ));
        assert!(serde_json::from_str::<GitTarget>(r#"{"conversationId":"conv_1"}"#).is_err());
        assert!(serde_json::from_str::<GitTarget>(
            r#"{"kind":"workspace","workspaceId":"x","member":-1}"#
        )
        .is_err());
    }

    fn document_with_members() -> AppDocument {
        let mut document = document_with_conversation("workspace-a", "conversation-a");
        let workspace = document
            .workspaces
            .first_mut()
            .expect("the default document has at least one workspace");
        workspace.path = "C:/repo".to_owned();
        workspace.additional_workspaces = vec![
            AttachedWorkspace {
                machine: None,
                path: "C:/shared".to_owned(),
            },
            AttachedWorkspace {
                machine: Some(crate::model::RunTarget::Ssh {
                    machine_id: "m1".to_owned(),
                }),
                path: "~/services".to_owned(),
            },
        ];
        document
    }

    fn member_target(member: Option<u32>) -> GitTarget {
        GitTarget::Workspace {
            workspace_id: "workspace-a".to_owned(),
            member,
        }
    }

    /// Position 1 (explicit or absent) is the project root; 2..k are the
    /// project's further workspaces in their recorded order.
    #[test]
    fn a_member_position_resolves_to_that_project_workspace() {
        let document = document_with_members();
        for primary in [None, Some(1)] {
            match resolve_git_target(&document, &member_target(primary), "测试请求").unwrap() {
                ResolvedGitTarget::Workspace { member: None, .. } => {}
                _ => panic!("{primary:?} should resolve to workspace 1"),
            }
        }
        match resolve_git_target(&document, &member_target(Some(2)), "测试请求").unwrap() {
            ResolvedGitTarget::Workspace {
                workspace,
                member: Some(member),
            } => {
                assert_eq!(workspace.id, "workspace-a");
                assert_eq!(member.position, 2);
                assert_eq!(member.workspace.path, "C:/shared");
                assert!(member.workspace.machine.is_none());
            }
            _ => panic!("member 2 should resolve to the first further workspace"),
        }
        match resolve_git_target(&document, &member_target(Some(3)), "测试请求").unwrap() {
            ResolvedGitTarget::Workspace {
                member: Some(member),
                ..
            } => {
                assert_eq!(member.position, 3);
                assert_eq!(member.workspace.path, "~/services");
                assert!(member.workspace.machine.is_some());
            }
            _ => panic!("member 3 should resolve to the second further workspace"),
        }
    }

    /// An out-of-range position must fail rather than fall back to the root: a
    /// Git write in a checkout the user did not select cannot be undone.
    #[test]
    fn an_out_of_range_member_is_refused() {
        let document = document_with_members();
        for position in [0, 4, u32::MAX] {
            let error =
                match resolve_git_target(&document, &member_target(Some(position)), "测试请求")
                {
                    Ok(_) => panic!("member {position} should not resolve"),
                    Err(error) => error,
                };
            assert!(error.contains(&format!("no workspace {position}")), "{error}");
        }
        // A project with no further workspaces has only position 1.
        let plain = document_with_conversation("workspace-a", "conversation-a");
        assert!(resolve_git_target(&plain, &member_target(Some(2)), "测试请求").is_err());
    }
}
