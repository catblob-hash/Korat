//! Upstream's `AttachmentFeedback.tsx`: what a drop here would do.

use crate::attach::*;
use agent_client::prelude::*;
use agent_ui_common::popover_menu::probe::say;


fn drag_rejection_label(refusal: DragRefusal, count: usize) -> String {
    match refusal {
        DragRefusal::Verdict(DragVerdict::Directory) => tf("{count} 个文件夹", "{count} folder(s)", &[("count", &count)]),
        DragRefusal::Verdict(DragVerdict::TooLarge) => tf("{count} 个过大的文件", "{count} file(s) too large", &[("count", &count)]),
        DragRefusal::Verdict(DragVerdict::Empty) => tf("{count} 个空文件", "{count} empty file(s)", &[("count", &count)]),
        DragRefusal::ImageInputUnavailable => tf("{count} 张图片（当前模型不支持图片）", "{count} image(s) (the model takes none)", &[("count", &count)]),
        DragRefusal::Verdict(_) => tf("{count} 个不支持的文件", "{count} unsupported file(s)", &[("count", &count)]),
    }
}

/// What the overlay says: its icon, its headline, a second line, and whether it refuses.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DropOverlayCopy {
    pub icon: &'static str,
    pub title: String,
    pub detail: Option<String>,
    pub unavailable: bool,
}

/// A drag of nothing this message can carry (a folder, an archive, an image for a model without eyes) reads as unavailable
/// before it is dropped, so the gesture is never completed only to be refused. `None` while nothing hovers this zone, or
/// what hovers it is still being looked at.
pub fn drop_overlay_copy(state: &DropZoneState, image_input: bool) -> Option<DropOverlayCopy> {
    if !state.over {
        return None;
    }
    let items = state.items.as_ref()?;
    let summary = summarize_drag(items, image_input);
    let takeable = summary.accepted + summary.undecided;
    let ignored = summary.rejected.iter().map(|(refusal, count)| drag_rejection_label(*refusal, *count)).collect::<Vec<_>>().join(t("、", ", "));
    if takeable == 0 {
        let only_folders = summary.rejected.len() == 1 && summary.rejected[0].0 == DragRefusal::Verdict(DragVerdict::Directory);
        return Some(DropOverlayCopy {
            icon: "Ban",
            title: if only_folders { t("不能添加文件夹", "Folders can't be attached") } else { t("无法添加这些内容", "These can't be attached") }.to_owned(),
            detail: Some(if only_folders { t("请拖入文件夹里的文件", "Drag the files inside it instead").to_owned() } else { format!("{ignored}{}", t("。可添加图片、PDF 和文本文件", ". Images, PDFs and text files can be attached")) }),
            unavailable: true,
        });
    }
    Some(DropOverlayCopy {
        icon: "FilePlus2",
        title: tf("松开以添加 {count} 个文件", "Drop to attach {count} file(s)", &[("count", &takeable)]),
        detail: (!ignored.is_empty()).then(|| tf("将忽略 {items}", "Will skip {items}", &[("items", &ignored)])),
        unavailable: false,
    })
}

/// `AttachmentDropOverlay`.
pub fn attachment_drop_overlay(state: &DropZoneState, image_input: bool) -> Option<E> {
    let t_ = theme();
    let copy = drop_overlay_copy(state, image_input)?;
    say(&copy.title);
    let tone = if copy.unavailable { t_.critical } else { t_.accent };
    let fg = if copy.unavailable { t_.critical } else { t_.text_primary };
    let mut overlay: E = col()
        .key("attachment-drop")
        .role(Role::Status)
        .absolute()
        .inset(0.0)
        .raised()
        .center()
        .gap(4.0)
        .px(16.0)
        .py(10.0)
        .radius(8.0)
        .bg(if copy.unavailable { t_.critical_bg } else { t_.flyout })
        .border(tone)
        .pass_through()
        .child(icon(copy.icon, 18.0).color(fg))
        .child(text(copy.title).ty(CAPTION_STRONG).color(fg).text_center());
    if let Some(detail) = copy.detail {
        say(&detail);
        overlay = overlay.child(text(detail).ty(FINE).color(t_.text_secondary).text_center());
    }
    Some(overlay)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state(items: Option<Vec<DragItem>>) -> DropZoneState {
        DropZoneState { dragging: true, over: true, items }
    }

    fn item(verdict: DragVerdict) -> DragItem {
        DragItem { name: "f".into(), verdict, path: None }
    }

    #[test]
    fn says_what_a_drop_would_do_before_it_is_dropped() {
        let _language = crate::tests::language(true);
        assert!(drop_overlay_copy(&DropZoneState { dragging: true, over: false, items: None }, true).is_none(), "a drag elsewhere over the window");
        assert!(drop_overlay_copy(&state(None), true).is_none(), "nothing to say until the files were looked at");
        let taking = drop_overlay_copy(&state(Some(vec![item(DragVerdict::Text), item(DragVerdict::Directory)])), true).unwrap();
        assert_eq!(taking.title, "Drop to attach 1 file(s)");
        assert_eq!(taking.detail.as_deref(), Some("Will skip 1 folder(s)"));
        assert!(!taking.unavailable);
        let folder = drop_overlay_copy(&state(Some(vec![item(DragVerdict::Directory)])), true).unwrap();
        assert!(folder.unavailable);
        assert_eq!(folder.title, "Folders can't be attached");
        let blind = drop_overlay_copy(&state(Some(vec![item(DragVerdict::Image)])), false).unwrap();
        assert!(blind.unavailable);
        assert_eq!(blind.detail.as_deref(), Some("1 image(s) (the model takes none). Images, PDFs and text files can be attached"));
    }
}
