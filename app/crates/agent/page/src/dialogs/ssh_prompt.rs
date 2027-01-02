//! `SshPromptDialog.tsx`: what an SSH connection is waiting on the user for, asked in the app rather than on a terminal
//! nobody sees. Turning a question down tells the host not to ask again for that machine until it is probed from its
//! settings, so a connection that keeps retrying does not keep putting the dialog back.

use agent_client::prelude::*;
use agent_ui_common::sheet::sheet;

use crate::state::{shell, without_ssh_prompt, SshPrompt, SshPromptKind};

#[derive(Default, Clone)]
struct Answering {
    prompt: Option<String>,
    secret: String,
    sending: bool,
    error: Option<String>,
}

fn state() -> Local<Answering> {
    use_state("ssh-prompt-state", Answering::default)
}

fn send(app: &mut App, id: String, answer: Option<String>, local: &Local<Answering>) {
    local.update(|s| {
        s.sending = true;
        s.error = None;
    });
    let prompt = id.clone();
    let args = json!({ "id": id, "answer": answer });
    app.invoke::<Value>("answer_ssh_prompt", args, move |app, result| match result {
        Ok(_) => {
            without_ssh_prompt(&mut shell(app).ssh_prompts, &prompt);
            repaint();
        }
        Err(reason) => {
            shell(app).ssh_prompt_error = Some(if reason.is_empty() { t("无法回答这个询问", "Could not answer this question").to_owned() } else { reason });
            repaint();
        }
    });
}

fn raw(prompt: &str) -> E {
    let t_ = theme();
    text(prompt.to_owned()).ty(MONO_BODY).color(t_.text_primary).selectable()
}

fn key_row(label: &'static str, value: String, code: bool) -> E {
    sheet_item(label, text(value).ty(if code { MONO_BODY } else { BODY_SMALL }).selectable())
}

/// The oldest question, one at a time, whatever else is open.
pub fn ssh_prompt_dialog(app: &mut App) -> Option<E> {
    let prompt = shell(app).ssh_prompts.first().cloned()?;
    let local = state();
    if local.with(|s| s.prompt.as_deref() != Some(prompt.id.as_str())) {
        local.set(Answering { prompt: Some(prompt.id.clone()), ..Answering::default() });
        // This dialog exists to take the one answer.
        if prompt.kind == SshPromptKind::Secret {
            focus_request(("field", ("ssh-secret", prompt.id.as_str())));
        }
    }
    if let Some(error) = shell(app).ssh_prompt_error.take() {
        local.update(|s| {
            s.sending = false;
            s.error = Some(error);
        });
    }
    let sending = local.with(|s| s.sending);
    toast_while(("ssh-prompt-error", prompt.id.as_str()), local.with(|s| s.error.clone()).as_deref());
    let SshPrompt { id, machine, kind, prompt: asked, host_key, retry } = prompt;
    let answer = {
        let (id, local) = (id.clone(), local.clone());
        move |value: Option<&'static str>| {
            let (id, local) = (id.clone(), local.clone());
            move |app: &mut App| send(app, id.clone(), value.map(str::to_owned), &local)
        }
    };
    let button_row = |key: &'static str, element: E, on: Box<dyn Fn(&mut App)>| -> E {
        let keyed = element.key((key, id.as_str()));
        if sending { keyed.disabled(true) } else { keyed.on_click(move |app: &mut App| on(app)) }
    };
    match kind {
        SshPromptKind::HostKey => {
            // (said, unlike most: whether to trust the key is what is asked)
            let mut body = vec![sheet_words(t("第一次连接这台机器。确认这是它自己的密钥再接受，例如与它的管理员给你的指纹一致。", "The first connection to this machine. Accept the key only if you know it is the machine's own, for example because it matches the fingerprint its administrator gave you."))];
            match host_key {
                Some(key) => body.extend([key_row(t("主机", "Host"), key.host, false), key_row(t("密钥类型", "Key type"), key.key_type, false), key_row(t("指纹", "Fingerprint"), key.fingerprint, true)]),
                None => body.push(raw(&asked)),
            }
            let foot = vec![button_row("ssh-reject", button(t("拒绝", "Reject")), Box::new(answer(None))), button_row("ssh-accept", accent_button(t("接受", "Accept")), Box::new(answer(Some("yes"))))];
            Some(sheet(("ssh", id.as_str()), 480.0, tf("确认 {machine} 的主机密钥", "Confirm the host key of {machine}", &[("machine", &machine)]), answer(None)).leaves(false).child(body).foot(foot).build())
        }
        SshPromptKind::Secret => {
            let (change, submit_local, submit_id) = (local.clone(), local.clone(), id.clone());
            let secret_field = field::<App>(("ssh-secret", id.as_str()), local.with(|s| s.secret.clone()))
                .obscure(true)
                .on_change(move |_, value| change.update(|s| s.secret = value))
                .on_submit(move |app, value| send(app, submit_id.clone(), Some(value), &submit_local))
                .build()
                .aria_label(asked.as_str());
            toast_while(("ssh-prompt-retry", id.as_str()), retry.then(|| t("上次输入的没有被接受，请重新输入。", "That was not accepted; try again.")));
            let (sign_local, sign_id) = (local.clone(), id.clone());
            let sign_in: Box<dyn Fn(&mut App)> = Box::new(move |app: &mut App| {
                let secret = sign_local.with(|s| s.secret.clone());
                send(app, sign_id.clone(), Some(secret), &sign_local);
            });
            let foot = vec![button_row("ssh-cancel", button(t("取消", "Cancel")), Box::new(answer(None))), button_row("ssh-sign-in", accent_button(t("登录", "Sign in")), sign_in)];
            Some(sheet(("ssh", id.as_str()), 440.0, tf("登录 {machine}", "Sign in to {machine}", &[("machine", &machine)]), answer(None)).leaves(false).child([sheet_words(asked), secret_field]).foot(foot).build())
        }
        SshPromptKind::Confirm | SshPromptKind::Notice => {
            let confirm = kind == SshPromptKind::Confirm;
            let title = if confirm { tf("{machine} 请求确认", "{machine} asks for confirmation", &[("machine", &machine)]) } else { tf("{machine} 在等待", "{machine} is waiting", &[("machine", &machine)]) };
            let foot = if confirm {
                vec![button_row("ssh-deny", button(t("拒绝", "Deny")), Box::new(answer(None))), button_row("ssh-allow", accent_button(t("允许", "Allow")), Box::new(answer(Some("yes"))))]
            } else {
                vec![button_row("ssh-close", button(t("关闭", "Close")), Box::new(answer(None)))]
            };
            Some(sheet(("ssh", id.as_str()), 440.0, title, answer(None)).leaves(!confirm).child([raw(&asked)]).foot(foot).build())
        }
    }
}
