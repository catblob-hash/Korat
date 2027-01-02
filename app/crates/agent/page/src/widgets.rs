//! The small things `Common.tsx` draws: icon buttons, the armed delete.

use std::hash::Hash;

use agent_client::model::RunTarget;
use agent_client::prelude::*;

/// `IconButton` at a size of the caller's: a square that is only its icon until hovered.
pub fn tool_button(key: impl Hash, name: impl Into<IconRef>, label: impl Into<Arc<str>>, size: f32, icon_size: f32) -> E {
    let t_ = theme();
    row().key(key).center().size(size, size).radius(6.0).hover_bg(t_.subtle_hover).press_bg(t_.subtle_pressed).shrink0().tooltip(label).child(icon(name, icon_size).color(t_.text_secondary))
}

/// The same, drawn spent: no hover and a disabled colour. A reason is `disabled_reason`, chained on.
pub fn tool_button_disabled(key: impl Hash, name: impl Into<IconRef>, label: impl Into<Arc<str>>, size: f32, icon_size: f32) -> E {
    let t_ = theme();
    row().key(key).center().size(size, size).radius(6.0).shrink0().tooltip(label).disabled(true).child(icon(name, icon_size).color(t_.text_disabled))
}

/// `machineIcon`.
pub fn machine_icon_name(machine: Option<&RunTarget>) -> &'static str {
    match machine {
        None => "Monitor",
        Some(RunTarget::Wsl { .. }) => "SquareTerminal",
        Some(RunTarget::Ssh { .. }) => "Server",
    }
}

/// `Loader`: a turning arc.
pub fn spinner(size: f32) -> E {
    icon("LoaderCircle", size).color(theme().text_secondary).spinning()
}

/// `ConfirmDeleteButton`: the first press arms it, the second deletes, and a press anywhere else or Escape disarms it.
#[allow(clippy::too_many_arguments)]
pub fn confirm_delete_button(key: impl Hash + Clone, label: String, confirm_label: String, title: Option<String>, disabled: bool, size: f32, button: f32, on_delete: impl Fn(&mut App) + 'static) -> E {
    let t_ = theme();
    let armed = use_state(("confirm-delete", hash_key(key.clone())), || false);
    let id = hash_key(("confirm-delete-button", hash_key(key)));
    let is_armed = armed.get() && !disabled;
    let current = if is_armed { confirm_label } else { label };
    let mut b: E = row().key(id).center().h(button).radius(6.0).shrink0().tooltip(title.clone().unwrap_or(current));
    if is_armed {
        // Armed, it gives up the fixed width so the word it now carries has room.
        b = b.px(6.0).bg(t_.critical_bg).child(text(t("确认", "Confirm")).ty(FINE_STRONG).color(t_.critical).nowrap());
    } else {
        let fg = if disabled { t_.text_disabled } else { t_.text_secondary };
        b = b.w(button).child(icon("Trash2", size).color(fg));
    }
    if disabled {
        return b.disabled(true).maybe_disabled_reason(title);
    }
    b = b.hover_bg(t_.critical_bg);
    let press = armed.clone();
    b = b.on_click(move |app: &mut App| {
        if press.get() {
            press.set(false);
            on_delete(app);
        } else {
            press.set(true);
        }
    });
    if is_armed {
        // `onBlur`: there is no focus to lose here, so any press outside the button is the blur.
        let blur = armed.clone();
        b = b.child(
            custom(move |_, ui: &mut Ui<'_>, _| {
                if ui.input.pressed
                    && let Some((x, y)) = ui.input.pointer
                    && !rect_of(id).is_some_and(|r| r.contains(x, y))
                {
                    blur.set(false);
                }
            })
            .size(0.0, 0.0)
            .absolute()
            .pass_through(),
        );
        let escape = armed.clone();
        b = b.on_key_global(move |_, press| {
            if press.key == Key::Escape {
                escape.set(false);
                return true;
            }
            false
        });
    }
    b
}

