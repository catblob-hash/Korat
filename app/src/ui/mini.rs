//! A workflow from afar: its nodes as blocks, for the cards of the home pages. The open instance's are as they are now
//! (the node at work lit); the others' are read from their files, and again when a file changed.

use std::cell::RefCell;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::time::{Duration, Instant, SystemTime};

use super::el::*;
use fluent::{Rect, rect};

use super::widgets::E;
use crate::app::App;
use crate::brand::palette;
use crate::graph::{self, Graph, State};

pub struct Mini {
    rects: Rc<Vec<Rect>>,
    running: Option<usize>,
}

/// How long what is known of a file stands before it is looked at again.
const FRESH: Duration = Duration::from_secs(3);
/// A block is at most so large for its node.
const MOST: f32 = 0.11;

struct Known {
    looked: Instant,
    modified: Option<SystemTime>,
    rects: Rc<Vec<Rect>>,
}

thread_local! {
    static FILES: RefCell<HashMap<PathBuf, Known>> = RefCell::default();
}

fn of_file(app: &App, path: &Path) -> Mini {
    let rects = FILES.with(|f| {
        let mut f = f.borrow_mut();
        if let Some(k) = f.get(path).filter(|k| k.looked.elapsed() < FRESH) {
            return k.rects.clone();
        }
        let modified = std::fs::metadata(path).and_then(|m| m.modified()).ok();
        if let Some(k) = f.get_mut(path).filter(|k| k.modified == modified) {
            k.looked = Instant::now();
            return k.rects.clone();
        }
        let rects = Rc::new(graph::outline_of(app, std::fs::read(path).ok().as_deref()));
        if f.len() > 2000 {
            f.clear();
        }
        f.insert(path.to_owned(), Known { looked: Instant::now(), modified, rects: rects.clone() });
        rects
    });
    Mini { rects, running: None }
}

fn of_graph(g: &Graph) -> Mini {
    let outline = g.outline();
    let at_work = |id: u64| g.node(id).map_or_else(|| g.pack_state(id) == State::Running, |n| n.state == State::Running);
    let running = outline.iter().position(|(id, _)| at_work(*id));
    Mini { rects: Rc::new(outline.into_iter().map(|(_, r)| r).collect()), running }
}

/// A tab of an instance.
pub fn of_tab(app: &App, instance: u64, tab: u64) -> Mini {
    if app.open == Some(instance) {
        if app.graph.tab == tab {
            return of_graph(&app.graph);
        }
        if let Some(g) = app.parked.get(&tab) {
            return of_graph(g);
        }
    }
    of_file(app, &graph::tab_path(&app.data_dir, instance, tab))
}

/// A saved workflow, or one that came with the node library.
pub fn of_saved(app: &App, name: &str) -> Mini {
    if let Some(w) = crate::library::made(name) {
        // (it stays as it is for as long as the library is this one)
        let key = PathBuf::from(format!("{}:{name}", graph::library::active().id));
        let known = FILES.with(|f| f.borrow().get(&key).map(|k| k.rects.clone()));
        let rects = known.unwrap_or_else(|| {
            let rects = Rc::new(graph::outline_of(app, serde_json::to_vec(&w.file).ok().as_deref()));
            FILES.with(|f| f.borrow_mut().insert(key, Known { looked: Instant::now(), modified: None, rects: rects.clone() }));
            rects
        });
        return Mini { rects, running: None };
    }
    of_file(app, &crate::library::path_of(&app.data_dir, name))
}

#[cfg(feature = "phone")]
impl Mini {
    /// Its blocks as shares of its longer side, for an interface that draws them itself: `[x, y, w, h]` each, how wide and how high all is, which one is
    /// at work.
    pub fn blocks(&self) -> serde_json::Value {
        let Some(all) = self.rects.iter().copied().reduce(|a, b| {
            let (x, y) = (a.x.min(b.x), a.y.min(b.y));
            rect(x, y, a.right().max(b.right()) - x, a.bottom().max(b.bottom()) - y)
        }) else {
            return serde_json::json!({"all": [], "size": [1.0, 1.0]});
        };
        let k = 1.0 / all.w.max(all.h).max(1.0 / MOST);
        let r3 = |v: f32| (f64::from(v) * 1e4).round() / 1e4;
        let each: Vec<[f64; 4]> = self.rects.iter().map(|n| [r3((n.x - all.x) * k), r3((n.y - all.y) * k), r3(n.w * k), r3(n.h * k)]).collect();
        serde_json::json!({"all": each, "size": [r3(all.w * k), r3(all.h * k)], "at": self.running})
    }
}

/// The workflow drawn `h` high, as wide as it is given room.
pub fn view(m: Mini, h: f32) -> E {
    let p = palette();
    let (block, eye) = (p.block, p.eye);
    custom::<App>(move |_, ui, r| {
        let Some(all) = m.rects.iter().copied().reduce(|a, b| {
            let (x, y) = (a.x.min(b.x), a.y.min(b.y));
            rect(x, y, a.right().max(b.right()) - x, a.bottom().max(b.bottom()) - y)
        }) else {
            return;
        };
        let s = (r.w / all.w.max(1.0)).min(r.h / all.h.max(1.0)).min(MOST);
        let y0 = r.y + (r.h - all.h * s) * 0.5;
        for (i, n) in m.rects.iter().enumerate() {
            let b = rect(r.x + (n.x - all.x) * s, y0 + (n.y - all.y) * s, (n.w * s).max(2.0), (n.h * s).max(2.0));
            ui.fill(b, 2.0_f32.min(b.h * 0.4), if m.running == Some(i) { eye } else { block });
        }
    })
    .w_full()
    .h(h)
    .pass_through()
}
