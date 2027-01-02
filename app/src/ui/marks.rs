//! The marks of a Segment node, set on its own picture (or on a frame of its video): a press sets a point, a drag a box, a press on a
//! mark takes it away (a box: on its edge); the right button says what it is not. What points at one thing is one object; each has its
//! colour, the one its mask gets.

use std::path::PathBuf;

use super::el::*;
use fluent::theme::*;
use fluent::{Rect, rect};

use crate::app::App;
use crate::graph::marks::{At, COLOURS, Mark};
use crate::graph::{self, Data, Do, Opens, Px, Ty};
use crate::pics::{self, Pic};

use super::painter::{self, Press};
use super::widgets::{E, canvas_ground, segmented, slider, tool};

/// What the marks are set on while the editor is open.
pub struct Marking {
    /// Which picture `pic` is: a hash of it, or of the video and its frame.
    of: u64,
    pic: Option<(Pic, (u32, u32))>,
    /// The picture is the editor's own: let go of with it.
    ours: bool,
    pub frame: u32,
    frames: u32,
    /// The video as the backend keeps it.
    film: Option<(u64, String)>,
    /// A frame on its way.
    asked: Option<u64>,
    error: Option<String>,
    /// The object that is being marked, whether the next point says what it is or what it is not.
    pub object: u32,
    pub keep: bool,
    /// A press under way: from where to where, in pixels of the picture.
    press: Option<((f32, f32), (f32, f32))>,
}

impl Default for Marking {
    fn default() -> Self {
        Self { of: 0, pic: None, ours: false, frame: 0, frames: 0, film: None, asked: None, error: None, object: 1, keep: true, press: None }
    }
}

impl Marking {
    pub fn release(mut self: Box<Self>) {
        self.show(None, false);
    }

    fn show(&mut self, pic: Option<(Pic, (u32, u32))>, ours: bool) {
        if let Some((old, _)) = self.pic.take().filter(|_| self.ours) {
            old.release();
        }
        (self.pic, self.ours) = (pic, ours);
    }
}

/// What is wired into a node to mark something on.
enum Source {
    Nothing,
    /// The node it comes from has not made it yet.
    NotYet(u64),
    Shown(u64, Pic, (u32, u32)),
    Pixels(Px),
    Film(PathBuf, u64),
}

/// The marks a node has.
fn marks_at(n: &graph::Node) -> Vec<Mark> {
    graph::def(n.op).opens(Opens::Marks).map(|m| graph::marks::marks_of(&n.params, m.key)).unwrap_or_default()
}

fn source(app: &App, id: u64) -> Source {
    let from = app.graph.node(id).and_then(|n| graph::port(n.op, graph::def(n.op).opens(Opens::Marks)?.on)).and_then(|p| app.graph.fed_by(id, p));
    let Some((n, out)) = from.and_then(|(f, o)| Some((app.graph.node(f)?, o))) else { return Source::Nothing };
    let path = match n.outs.get(out) {
        // (a loader's file is there before it runs)
        _ if graph::does(n.op, Do::LoadImage) && out == 0 => {
            return match n.images.first().and_then(|l| Some((l.input.hash, l.input.pic?, l.input.natural))) {
                Some((h, pic, natural)) => Source::Shown(h, pic, natural),
                None => Source::NotYet(n.id),
            };
        }
        _ if graph::does(n.op, Do::LoadVideo) && !n.input_file().is_empty() => graph::input_path(app, &n.input_file()),
        Some(Some(d @ (Data::Image(_) | Data::Mask(_)))) => {
            return match d.clone().convert(Ty::Image) {
                Some(Data::Image(v)) if !v.is_empty() => Source::Pixels(v[0].clone()),
                _ => Source::NotYet(n.id),
            };
        }
        Some(Some(Data::Video(v))) if !v.is_empty() => v[0].0.clone(),
        _ => return Source::NotYet(n.id),
    };
    let meta = std::fs::metadata(&path).ok();
    let told = format!("{} {:?}", path.display(), meta.map(|m| (m.len(), m.modified().ok())));
    Source::Film(path, crate::imgops::fnv64(told.as_bytes()))
}

/// What a node's marks are set on, as a file: a loader's, or a picture made for it (none: there is nothing yet).
#[cfg(feature = "phone")]
pub fn marked(app: &App, id: u64) -> Option<PathBuf> {
    let picture = |px: &Px| {
        let to = crate::outputs::next_temp(&app.temp_dir(), "png");
        let grey = px.px.len() == px.w as usize * px.h as usize;
        if grey { px.to_gray().save(&to) } else { px.to_rgba().save(&to) }.ok().map(|()| to)
    };
    match source(app, id) {
        Source::Shown(..) => {
            let n = app.graph.node(id)?;
            let (from, _) = app.graph.fed_by(id, graph::port(n.op, graph::def(n.op).opens(Opens::Marks)?.on)?)?;
            Some(graph::input_path(app, &app.graph.node(from)?.input_file()))
        }
        Source::Pixels(px) if !px.px.is_empty() => picture(&px),
        Source::Film(path, _) => Some(path),
        _ => None,
    }
}

fn marking(app: &mut App) -> Option<(u64, &mut Marking)> {
    let e = app.graph.editor.as_mut()?;
    Some((e.node, e.marking.as_deref_mut()?))
}

/// Gets the picture to mark on, where it is not the one that is shown.
fn load(app: &mut App, seen: &Source) {
    let Some((_, m)) = marking(app) else { return };
    match seen {
        Source::Nothing | Source::NotYet(_) => m.show(None, false),
        Source::Shown(h, pic, natural) => {
            m.frames = 0;
            if m.of != *h || m.pic.is_none() {
                m.of = *h;
                m.show(Some((*pic, *natural)), false);
            }
        }
        // (in a browser: they are on the server)
        Source::Pixels(px) if px.px.is_empty() => m.show(None, false),
        Source::Pixels(px) => {
            m.frames = 0;
            if m.of != px.hash || m.pic.is_none() {
                m.of = px.hash;
                // (a mask: a byte a pixel)
                let grey = px.px.len() == px.w as usize * px.h as usize;
                let img = if grey { image::DynamicImage::ImageLuma8(px.to_gray()).to_rgba8() } else { px.to_rgba() };
                let pic = pics::of_rgba(img, pics::FULL, None);
                m.show(Some((pic, (px.w, px.h))), true);
            }
        }
        Source::Film(path, h) => {
            let want = h ^ (u64::from(m.frame) + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            if m.of == want || m.asked.is_some() {
                return;
            }
            m.asked = Some(want);
            let (frame, film) = (m.frame, m.film.clone().filter(|(of, _)| of == h).map(|(_, id)| id));
            fetch(app, path.clone(), *h, want, frame, film);
        }
    }
}

/// A video's frame from the backend, which keeps the video for the next one.
fn fetch(app: &App, path: PathBuf, h: u64, want: u64, frame: u32, film: Option<String>) {
    let (endpoint, tab, demo) = (app.conn.endpoint.clone(), app.graph.tab, app.demo);
    app.spawn(move |task| {
        let get = || -> Result<(String, Option<u32>, (Pic, (u32, u32))), String> {
            if demo {
                return Ok(("demo".into(), Some(240), pics::texture(&crate::demo::synthetic(768, 432, 0.9 + frame as f32 * 0.002), pics::FULL)?));
            }
            let at = endpoint.ok_or("服务端未连接")?;
            let (id, frames) = match film {
                Some(id) => (id, None),
                None => {
                    let v = at.post_file("/v1/vision/video", &path)?;
                    (v["id"].as_str().ok_or("服务端无法识别这段视频")?.to_owned(), v["frames"].as_u64().map(|n| n as u32))
                }
            };
            let png = at.get_raw(&format!("/v1/vision/video/{id}/{frame}"))?;
            Ok((id, frames, pics::texture(&png, pics::FULL)?))
        };
        let got = get();
        task.post(move |app| {
            app.in_tab(tab, move |app| {
                let Some((_, m)) = marking(app).filter(|(_, m)| m.asked == Some(want)) else {
                    if let Ok((_, _, (pic, _))) = got {
                        pic.release();
                    }
                    return;
                };
                (m.asked, m.of) = (None, want);
                match got {
                    Ok((id, frames, pic)) => {
                        m.film = Some((h, id));
                        m.frames = frames.unwrap_or(m.frames);
                        m.error = None;
                        m.show(Some(pic), true);
                    }
                    Err(e) => {
                        // (the backend let go of it: sent again the next time)
                        m.film = None;
                        m.error = Some(e);
                    }
                }
                repaint();
            });
        });
    });
}

pub fn painter(app: &mut App) -> E {
    let t = theme();
    let Some(id) = marking(app).map(|(id, _)| id) else { return col() };
    let seen = source(app, id);
    load(app, &seen);
    let marks = app.graph.node(id).map(|n| marks_at(n)).unwrap_or_default();
    let bar = bar(app, id, &marks);
    let Some((_, m)) = marking(app) else { return col() };
    let words = |s: String| painter::ground().column().center().gap(10.0).child(text(s).ty(CAPTION).color(t.text_tertiary));
    let mut zoom = None;
    let stage = match (&seen, m.pic, &m.error) {
        (Source::Nothing, ..) => words("没有接入图像或视频".into()),
        (Source::NotYet(from), ..) => {
            let from = *from;
            words("上游节点还没有结果".into()).child(button("运行上游节点").on_click(move |app: &mut App| super::queue::run(app, &[from], None, 1)))
        }
        (_, _, Some(e)) => words(e.clone()),
        (_, Some((pic, natural)), None) => {
            zoom = Some(painter::zoom(app));
            stage(app, id, pic, natural, &marks)
        }
        (_, None, None) => painter::ground(),
    };
    let film = matches!(seen, Source::Film(..)).then(|| frames_line(app)).flatten();
    painter::frame("korat-marks", bar, stage, painter::foot(film.into_iter().collect(), zoom))
}

/// Which frame of the video the marks are set on.
fn frames_line(app: &mut App) -> Option<E> {
    let t = theme();
    let (frame, frames) = marking(app).map(|(_, m)| (m.frame, m.frames))?;
    // (counted from 0, as the nodes count them)
    let last = frames.checked_sub(1).filter(|l| *l > 0)?;
    let line = slider("korat-marks-frame", frame.min(last) as f32, 0.0, last as f32, |app: &mut App, v| {
        if let Some((_, m)) = marking(app) {
            m.frame = v.round() as u32;
        }
    });
    let at = row().gap(6.0).shrink0().child(text("当前帧").ty(CAPTION).color(t.text_secondary)).child(raw_text(format!("{} / {last}", frame.min(last))).ty(CAPTION).color(t.text_primary).min_w(64.0).text_end());
    Some(row().w(560.0).min_w(0.0).gap(12.0).items_center().child(line).child(at).tip("从标记所在的帧向后跟踪"))
}

fn colour(object: u32) -> Color {
    Color::rgb(COLOURS[(object.max(1) as usize - 1) % COLOURS.len()])
}

/// The tools: what the next mark says, and of which object.
fn bar(app: &mut App, id: u64, marks: &[Mark]) -> E {
    let t = theme();
    let Some((_, m)) = marking(app) else { return row() };
    let (now, keep) = (m.object, m.keep);
    let mut objects: Vec<u32> = marks.iter().map(|m| m.object).chain([now]).collect();
    objects.sort_unstable();
    objects.dedup();
    let next = marks.iter().map(|m| m.object).max().unwrap_or(0) + 1;
    let kinds = segmented("korat-marks-keep", &["正向", "负向"], usize::from(!keep), |app: &mut App, k| {
        if let Some((_, m)) = marking(app) {
            m.keep = k == 0;
        }
        repaint();
    });
    let mut tools = vec![div().w(150.0).shrink0().mr(8.0).child(kinds).tip("点击加点，拖动画框，点击已有的标记删除；右键为负向")];
    for o in objects {
        let on = o == now;
        tools.push(
            row()
                .key(("korat-marks-object", o))
                .center()
                .h(28.0)
                .min_w(28.0)
                .px(8.0)
                .gap(5.0)
                .radius(6.0)
                .shrink0()
                .hover_bg(t.subtle_hover)
                .when(on, |e| e.bg(t.subtle_pressed))
                .role(Role::Button)
                .aria_pressed(on)
                .tip(format!("对象 {o}"))
                .child(div().size(9.0, 9.0).radius(4.5).bg(colour(o)))
                .child(raw_text(o.to_string()).ty(CAPTION).color(if on { t.text_primary } else { t.text_secondary }))
                .on_click(move |app: &mut App| {
                    if let Some((_, m)) = marking(app) {
                        m.object = o;
                    }
                    repaint();
                }),
        );
    }
    if next > now {
        tools.push(tool("korat-marks-add", "Plus", "添加对象", 28.0, 13.0).on_click(move |app: &mut App| {
            if let Some((_, m)) = marking(app) {
                m.object = next;
            }
            repaint();
        }));
    }
    let clear = (!marks.is_empty()).then(|| {
        painter::clear(move |app: &mut App| {
            change(app, id, |l, m| {
                l.clear();
                m.object = 1;
            });
        })
    });
    painter::bar(app, tools, None, Vec::new(), clear)
}

/// Changes the marks: a step.
fn change(app: &mut App, id: u64, f: impl FnOnce(&mut Vec<Mark>, &mut Marking)) {
    let Some(key) = app.graph.node(id).and_then(|n| graph::def(n.op).opens(Opens::Marks)).map(|m| m.key) else { return };
    let Some(before) = app.graph.node(id).map(|n| marks_at(n)) else { return };
    let mut l = before.clone();
    let Some((_, m)) = marking(app) else { return };
    f(&mut l, m);
    if l != before {
        graph::marks::set_marks(app, id, key, &l);
        graph::save(app);
    }
    repaint();
}

fn stage(app: &mut App, id: u64, pic: Pic, natural: (u32, u32), marks: &[Mark]) -> E {
    let Some((_, m)) = marking(app) else { return row() };
    let frame = m.frame;
    let mine: Vec<Mark> = marks.iter().filter(|k| k.frame == frame).copied().collect();
    let picture = move |_: &mut App, ui: &mut fluent::Ui<'_>, at: Rect| {
        ui.fill(at, 0.0, canvas_ground());
        pics::draw(ui, pic, at, 0.0, 1.0, pics::Spot::Big);
    };
    let over = move |app: &mut App, ui: &mut fluent::Ui<'_>, at: Rect| {
        for k in &mine {
            draw(ui, at, k);
        }
        // (a box being drawn)
        let k = at.w / natural.0.max(1) as f32;
        let right = painter::right_held(app);
        if let Some((_, m)) = marking(app)
            && let Some((a, b)) = m.press
        {
            let (a, b) = ((a.0 * k, a.1 * k), (b.0 * k, b.1 * k));
            if far(a, b) {
                let [x0, y0, x1, y1] = corners(a, b);
                frame_of(ui, (at.x + x0, at.y + y0, at.x + x1, at.y + y1), colour(m.object), m.keep && !right);
            }
        }
    };
    painter::stage(app, natural, [Box::new(picture), Box::new(over)], move |app, press| hears(app, id, natural, press))
}

fn far(a: (f32, f32), b: (f32, f32)) -> bool {
    (a.0 - b.0).abs() > 5.0 && (a.1 - b.1).abs() > 5.0
}

fn corners(a: (f32, f32), b: (f32, f32)) -> [f32; 4] {
    [a.0.min(b.0), a.1.min(b.1), a.0.max(b.0), a.1.max(b.1)]
}

const POINT_R: f32 = 6.0;

/// A box's outline; `whole` false: in dashes, what not to find.
fn frame_of(ui: &mut fluent::Ui<'_>, (x0, y0, x1, y1): (f32, f32, f32, f32), c: Color, whole: bool) {
    let mut side = |across: bool, at: f32, from: f32, to: f32, wide: f32, c: Color| {
        let r = if across { rect(from, at - wide * 0.5, to - from, wide) } else { rect(at - wide * 0.5, from, wide, to - from) };
        ui.fill(r, 0.0, c);
    };
    for (wide, c) in [(4.0, Color::rgb(0x000000).with_alpha(0.35)), (2.0, c)] {
        let half = wide * 0.5;
        for (across, at, from, to) in [(true, y0, x0 - half, x1 + half), (true, y1, x0 - half, x1 + half), (false, x0, y0 + half, y1 - half), (false, x1, y0 + half, y1 - half)] {
            if whole || to - from < 12.0 {
                side(across, at, from, to.max(from), wide, c);
                continue;
            }
            let n = ((to - from) / 6.0) as usize | 1;
            let one = (to - from) / n as f32;
            for i in (0..n).step_by(2) {
                side(across, at, from + one * i as f32, from + one * (i + 1) as f32, wide, c);
            }
        }
    }
}

fn draw(ui: &mut fluent::Ui<'_>, r: Rect, k: &Mark) {
    let c = colour(k.object);
    let at = |x: f32, y: f32| (r.x + x * r.w, r.y + y * r.h);
    match k.at {
        At::Box([x0, y0, x1, y1]) => {
            let ((ax, ay), (bx, by)) = (at(x0, y0), at(x1, y1));
            frame_of(ui, (ax, ay, bx, by), c, k.keep);
        }
        At::Point(x, y) => {
            let ((x, y), s) = (at(x, y), POINT_R);
            let white = Color::rgb(0xFFFFFF);
            let mut disc = |s: f32, c| ui.fill(rect(x - s, y - s, s * 2.0, s * 2.0), s, c);
            disc(s + 3.0, Color::rgb(0x000000).with_alpha(0.35));
            disc(s + 1.5, if k.keep { white } else { c });
            disc(s, if k.keep { c } else { white });
            if !k.keep {
                ui.fill(rect(x - s * 0.5, y - 1.0, s, 2.0), 0.0, Color::rgb(0x202020));
            }
        }
    }
}

/// A press on the picture: a point, or, drawn far enough, a box; on a point that is there: it goes.
fn hears(app: &mut App, id: u64, (w, h): (u32, u32), press: Press) {
    let (w, h) = (w as f32, h as f32);
    let inside = (0.0..=w).contains(&press.at.0) && (0.0..=h).contains(&press.at.1);
    let at = (press.at.0.clamp(0.0, w), press.at.1.clamp(0.0, h));
    let Some((_, m)) = marking(app) else { return };
    match press.phase {
        Phase::Down => m.press = inside.then_some((at, at)),
        Phase::Move => m.press = m.press.map(|(from, _)| (from, at)),
        Phase::Up => {
            let Some((from, _)) = m.press.take() else { return };
            // (as far apart as they are on screen)
            let (k, was) = (press.scale, m.keep);
            m.keep &= !press.right;
            place(app, id, (from.0 * k, from.1 * k), (at.0 * k, at.1 * k), (w * k, h * k));
            if let Some((_, m)) = marking(app) {
                m.keep = was;
            }
        }
    }
}

/// What a press from `from` to `to` on a picture shown at `size` does.
pub fn place(app: &mut App, id: u64, from: (f32, f32), to: (f32, f32), (w, h): (f32, f32)) {
    change(app, id, |l, m| {
        if far(from, to) {
            let [x0, y0, x1, y1] = corners(from, to);
            let at = At::Box([x0 / w, y0 / h, x1 / w, y1 / h]);
            // (an object has one box: another is another object's)
            if m.keep && l.iter().any(|k| k.object == m.object && k.frame == m.frame && k.keep && matches!(k.at, At::Box(_))) {
                m.object = l.iter().map(|k| k.object).max().unwrap_or(0) + 1;
            }
            l.push(Mark { object: m.object, frame: m.frame, keep: m.keep, at });
            return;
        }
        // (a point by itself, a box by its edge)
        let near = |k: &Mark| {
            k.frame == m.frame
                && match k.at {
                    At::Point(x, y) => (x * w - to.0).hypot(y * h - to.1) <= POINT_R + 3.0,
                    At::Box([x0, y0, x1, y1]) => {
                        let (l, r, t, b) = (x0 * w - to.0, x1 * w - to.0, y0 * h - to.1, y1 * h - to.1);
                        let within = |a: f32, b: f32| a <= 4.0 && b >= -4.0;
                        within(l, r) && (t.abs() <= 4.0 || b.abs() <= 4.0) || within(t, b) && (l.abs() <= 4.0 || r.abs() <= 4.0)
                    }
                }
        };
        match l.iter().rposition(near) {
            Some(i) => drop(l.remove(i)),
            None => l.push(Mark { object: m.object, frame: m.frame, keep: m.keep, at: At::Point(to.0 / w, to.1 / h) }),
        }
    });
}
