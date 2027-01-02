//! An audio file, decoded and played by `korat_parts::audio` (upstream's `FilePreview/AudioPlayer.tsx`). What cannot be decoded
//! is handed to the system player as it is, and what the player refuses says so.

use crate::format::{data_url_bytes, format_bytes, format_duration};
use crate::previews::notice;
use crate::widgets::{tool, tool_pressed};
use agent_client::prelude::*;
pub use korat_parts::audio::{decode_audio, encode_wav, peaks, DecodedAudio, Player};

enum Stage {
    Decoding,
    Ready { audio: Option<Arc<DecodedAudio>>, player: Player },
    Failed,
}

struct AudioState {
    stage: Stage,
    playing: bool,
    position: f64,
    peak_cache: Option<(usize, Rc<Vec<f32>>)>,
    started: bool,
}

/// The reader's volume, kept so that opening another file keeps it.
#[derive(Clone, Copy)]
struct Level {
    volume: f32,
    muted: bool,
}

impl Default for Level {
    fn default() -> Self {
        Self { volume: 1.0, muted: false }
    }
}

fn level_now(state: &Local<Level>) -> f32 {
    let l = state.get();
    if l.muted { 0.0 } else { l.volume }
}

/// The card: title, waveform, controls and what is known of the file.
pub fn audio_player(app: &App, key: &str, source: &Arc<str>, name: &str, bytes: Option<u64>) -> E {
    let t_ = theme();
    let hash = fluent::text::hash_str(source);
    let state = use_state(("audio", key, hash), || AudioState { stage: Stage::Decoding, playing: false, position: 0.0, peak_cache: None, started: false });
    let level = use_state(("audio-level", key), Level::default);
    if !state.with(|s| s.started) {
        state.update(|s| s.started = true);
        let (source, extension) = (source.clone(), name.rsplit('.').next().unwrap_or("").to_lowercase());
        let target = state.clone();
        // The decode may take a moment, and a `Local` stays on this thread: the answer waits in a slot the UI thread polls.
        let slot: std::sync::Arc<std::sync::Mutex<Option<(Option<DecodedAudio>, Vec<u8>)>>> = Default::default();
        let writer = slot.clone();
        app.spawn(move |task| {
            let raw = data_url_bytes(&source).unwrap_or_default();
            let decoded = decode_audio(raw.clone(), &extension);
            *writer.lock().unwrap_or_else(|p| p.into_inner()) = Some((decoded, raw));
            task.post(|_| repaint());
        });
        DECODES.with(|d| d.borrow_mut().push((target, slot)));
    }
    DECODES.with(|d| {
        d.borrow_mut().retain(|(target, slot)| {
            let Some((decoded, raw)) = slot.lock().unwrap_or_else(|p| p.into_inner()).take() else { return true };
            let wav = decoded.as_ref().map(encode_wav);
            let player = Player::new(wav.as_deref().unwrap_or(&raw));
            target.update(|s| {
                s.stage = match (decoded, player) {
                    (decoded, Some(player)) => {
                        player.set_volume(level_now(&level));
                        Stage::Ready { audio: decoded.map(Arc::new), player }
                    }
                    _ => Stage::Failed,
                };
            });
            false
        });
    });
    if state.with(|s| matches!(s.stage, Stage::Failed)) {
        return notice(t("当前界面引擎无法解码这种音频格式。", "This window's engine cannot decode this audio format."));
    }
    let (ready, playing, position, duration, channels) = state.with(|s| match &s.stage {
        Stage::Ready { audio, player } => (true, s.playing, s.position, audio.as_ref().map_or_else(|| player.duration(), |a| a.duration()), audio.as_ref().map_or_else(|| player.channels(), |a| a.channels as usize)),
        _ => (false, false, 0.0, 0.0, 0),
    });

    let play_toggle = {
        let state = state.clone();
        Rc::new(move || state.update(|s| {
            let at = s.position;
            let Stage::Ready { player, .. } = &s.stage else { return };
            if s.playing {
                player.pause();
                s.playing = false;
            } else {
                if at >= player.duration() {
                    player.seek(0.0);
                    s.position = 0.0;
                }
                player.play();
                s.playing = true;
            }
        }))
    };
    let seek = {
        let state = state.clone();
        Rc::new(move |to: f64| state.update(|s| {
            let Stage::Ready { player, .. } = &s.stage else { return };
            let clamped = to.clamp(0.0, player.duration());
            player.seek(clamped);
            s.position = clamped;
        }))
    };

    // The waveform: every column's peak, drawn in the text colour up to the playhead and faint after it. While playing it
    // also keeps the position, and notices the end.
    let wave_state = state.clone();
    let wave = custom::<App>(move |_app, ui, r| {
        let theme_now = ui.theme;
        let (values, progress) = wave_state.update(|s| {
            if let Stage::Ready { player, .. } = &s.stage
                && s.playing
            {
                if player.is_playing() {
                    s.position = player.position();
                    // (the playhead is only painted; the time beside it is the views', and changes with the second)
                    ui.repaint_after(0.03);
                    ui.wake_after((1.0 - s.position.fract()) as f32);
                } else {
                    s.playing = false;
                    s.position = player.duration();
                    ui.wake_after(0.0);
                }
            }
            let columns = ((r.w / 3.0).floor() as usize).max(1);
            let (audio, total) = match &s.stage {
                Stage::Ready { audio, player } => (audio.clone(), player.duration()),
                _ => (None, 0.0),
            };
            let values = match (&s.peak_cache, audio) {
                (Some((c, values)), _) if *c == columns => values.clone(),
                (_, Some(audio)) => {
                    let values = Rc::new(peaks(&audio, columns));
                    s.peak_cache = Some((columns, values.clone()));
                    values
                }
                _ => Rc::new(vec![0.02; columns]),
            };
            (values, if total > 0.0 { s.position / total } else { 0.0 })
        });
        let n = values.len() as f64;
        for (column, value) in values.iter().enumerate() {
            let bar = value.clamp(0.02, 1.0) * (r.h - 2.0);
            let color = if (column as f64) / n <= progress { theme_now.text_primary } else { theme_now.text_tertiary.with_alpha(0.45) };
            ui.fill(rect(r.x + column as f32 * 3.0, r.y + (r.h - bar) * 0.5, 2.0, bar), 0.0, color);
        }
    });
    let wave_seek = seek.clone();
    let wave = div()
        .child(wave.w_full().h_full().pass_through())
        .key(("audio-wave", key))
        .h(72.0)
        .shrink0()
        .min_w(0.0)
        .focusable()
        .tooltip(t("播放位置", "Playback position"))
        .aria_value(position.round(), 0.0, duration.round())
        .when(a11y_active(), |e| e.aria_value_text(format_duration(position)))
        .on_pointer(move |_: &mut App, ev| {
            if ev.phase != Phase::Up && duration > 0.0 {
                wave_seek(((ev.x - ev.rect.x) / ev.rect.w.max(1.0)) as f64 * duration);
            }
        })
        .on_key({
            let (seek, toggle, state) = (seek.clone(), play_toggle.clone(), state.clone());
            let seek_by = move |by: f64| {
                let at = state.with(|s| s.position);
                seek(at + by);
            };
            move |_: &mut App, k| match k.key {
                Key::Left => {
                    seek_by(-5.0);
                    true
                }
                Key::Right => {
                    seek_by(5.0);
                    true
                }
                Key::Char(' ') => {
                    toggle();
                    true
                }
                _ => false,
            }
        });

    let restart = {
        let state = state.clone();
        move |_: &mut App| state.update(|s| {
            let Stage::Ready { player, .. } = &s.stage else { return };
            player.seek(0.0);
            player.play();
            s.position = 0.0;
            s.playing = true;
        })
    };
    let apply_level = {
        let (state, level) = (state.clone(), level.clone());
        move || state.with(|s| {
            if let Stage::Ready { player, .. } = &s.stage {
                player.set_volume(level_now(&level));
            }
        })
    };
    let mute = {
        let (level, apply) = (level.clone(), apply_level.clone());
        move |_: &mut App| {
            level.update(|l| l.muted = !l.muted);
            apply();
        }
    };
    let shown_level = level_now(&level);
    let slider = {
        let (level, apply) = (level.clone(), apply_level.clone());
        let (key_level, key_apply) = (level.clone(), apply_level.clone());
        let track = custom::<App>(move |_app, ui, r| {
            let theme_now = ui.theme;
            let y = r.y + r.h * 0.5;
            ui.fill(rect(r.x, y - 1.5, r.w, 3.0), 1.5, theme_now.divider);
            ui.fill(rect(r.x, y - 1.5, r.w * shown_level, 3.0), 1.5, theme_now.accent);
            ui.fill(rect(r.x + r.w * shown_level - 5.0, y - 5.0, 10.0, 10.0), 5.0, theme_now.accent);
        });
        div()
        .child(track.w_full().h_full().pass_through())
        .key(("audio-volume", key))
        .w(90.0)
        .h(20.0)
        .tooltip(t("音量", "Volume"))
        .aria_value(f64::from(shown_level), 0.0, 1.0)
        .on_pointer(move |_: &mut App, ev| {
            if ev.phase != Phase::Up {
                level.set(Level { volume: ((ev.x - ev.rect.x) / ev.rect.w.max(1.0)).clamp(0.0, 1.0), muted: false });
                apply();
            }
        })
        // A range input takes the arrow keys.
        .on_key(move |_: &mut App, k| {
            let step = match k.key {
                Key::Left | Key::Down => -0.05,
                Key::Right | Key::Up => 0.05,
                _ => return false,
            };
            key_level.set(Level { volume: (shown_level + step).clamp(0.0, 1.0), muted: false });
            key_apply();
            true
        })
    };
    let muted = level.get().muted;
    let toggle = play_toggle.clone();
    // In a narrow pane the volume slider drops to its own line rather than squeezing the time.
    let controls = row().wrap().items_center().gap(4.0).shrink0()
        .child(tool(("audio-play", key), if playing { "Pause" } else { "Play" }, if playing { t("暂停", "Pause") } else { t("播放", "Play") }, 26.0, 15.0).bg(t_.subtle_pressed).disabled(!ready).on_click(move |_: &mut App| toggle()))
        .child(tool(("audio-restart", key), "RotateCcw", t("从头播放", "Restart"), 26.0, 13.0).disabled(!ready).on_click(restart))
        .child(text(if ready { format!("{} / {}", format_duration(position), format_duration(duration)) } else { t("正在解码…", "Decoding…").to_owned() }).ty(TypeStyle { mono: true, ..FINE }).color(t_.text_primary).nowrap().px(6.0).flex_grow(1.0).shrink0())
        .child(row().items_center().gap(4.0).ml_auto().child(tool_mute(key, muted).on_click(mute)).child(slider));
    let mut card = col().gap(10.0).p(14.0).radius(10.0).bg(t_.card).border(t_.card_stroke).w_full().max_w(560.0).child(text(name.to_owned()).ty(BODY_SMALL_STRONG).color(t_.text_primary).ellipsis().tooltip(name.to_owned())).child(wave).child(controls);
    if ready {
        let mut meta = tf("{channels} 声道", "{channels} channel(s)", &[("channels", &channels)]);
        if let Some(b) = bytes {
            meta.push_str(" · ");
            meta.push_str(&format_bytes(b));
        }
        card = card.child(text(meta).ty(FINE).color(t_.text_tertiary).nowrap());
    }
    col().flex1().min_h(0.0).min_w(0.0).center().p(20.0).child(card)
}

fn tool_mute(key: &str, muted: bool) -> E {
    tool_pressed(tool(("audio-mute", key), if muted { "VolumeX" } else { "Volume2" }, if muted { t("取消静音", "Unmute") } else { t("静音", "Mute") }, 26.0, 13.0), muted)
}

type DecodeSlot = std::sync::Arc<std::sync::Mutex<Option<(Option<DecodedAudio>, Vec<u8>)>>>;

thread_local! {
    static DECODES: std::cell::RefCell<Vec<(Local<AudioState>, DecodeSlot)>> = const { std::cell::RefCell::new(Vec::new()) };
}
