use std::sync::Arc;

use super::*;
use crate::graph::{Op, State};

/// An instance with two workflows open, the first in view.
fn app() -> App {
    let dir = std::env::temp_dir().join(format!("korat-queue-test-{}-{:?}", std::process::id(), std::thread::current().id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut app = App::new(dir, Arc::new(|| {}));
    app.demo = true;
    crate::demo::load(&mut app, "graph-empty").unwrap();
    app
}

fn settle(app: &mut App) {
    for _ in 0..1500 {
        app.tick();
        if active(app) == 0 {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    panic!("the runs did not end");
}

#[test]
fn a_run_opens_the_panel_unless_there_is_nothing_to_run() {
    let mut app = app();
    app.graph.nodes.clear();
    run_all(&mut app);
    assert!(!app.queue_open && app.graph.note.take().is_some(), "said in the notice, and nothing is opened");
    // (a decoder with nothing wired: it fails at once)
    let id = app.graph.add(Op::VaeDecode, 0.0, 0.0);
    app.graph.batch = 2;
    run_all(&mut app);
    assert!(app.queue_open);
    settle(&mut app);
    let d = &app.graph.done;
    let State::Failed(why) = app.graph.node(id).unwrap().state.clone() else { panic!("it has nothing to decode") };
    assert_eq!((d.len(), d[0].wrong.as_ref().map(|w| (w.node, w.why.clone()))), (2, Some((id, why))));
    assert!(!d[0].ok && !d[0].stopped && d[0].ended > d[1].ended);
    assert!(app.graph.note.is_none(), "the queue says it where it is open");
    // folded: a notice does
    app.queue_open = false;
    graph::enqueue(&mut app, None, None, 1);
    settle(&mut app);
    assert!(app.graph.note.as_ref().is_some_and(|n| *n == app.graph.done[0].told()), "{:?}", app.graph.note);
}

#[test]
fn a_run_that_ended_knows_the_files_it_made() {
    let mut app = app();
    app.graph.nodes.clear();
    let load = app.graph.add(Op::LoadImage, 0.0, 0.0);
    let bytes = Arc::new(crate::demo::synthetic(64, 48, 0.3));
    let picture = graph::Loaded { input: crate::app::InImage::new("a.png".into(), bytes, (64, 48), None), file: "a.png".into(), mask: None };
    app.graph.node_mut(load).unwrap().images.push(picture);
    let show = app.graph.add(Op::Preview, 400.0, 0.0);
    app.graph.connect(load, 0, show, 0).unwrap();
    run_all(&mut app);
    settle(&mut app);
    let d = app.graph.done[0].clone();
    assert!(d.ok && d.made.len() == 1 && d.made[0].exists(), "{d:?}");
    // the same again makes nothing anew, and still knows what it shows
    run_all(&mut app);
    settle(&mut app);
    assert_eq!(app.graph.done[0].made, d.made);
}

#[test]
fn every_tab_of_the_instance_is_in_it() {
    let mut app = app();
    let tabs: Vec<u64> = app.current().unwrap().tabs.iter().map(|t| t.id).collect();
    let here = app.graph.tab;
    let there = *tabs.iter().find(|t| **t != here).expect("another tab");
    app.parked.entry(there).or_insert_with(|| Graph::new(there, 1));
    let over = |no, ended| Finished { no, label: "全部".into(), words: String::new(), ok: true, stopped: false, made: Vec::new(), wrong: None, ended };
    app.graph.done = vec![over(2, 9), over(1, 3)];
    app.in_tab(there, |app| app.graph.done = vec![over(1, 7)]);
    let had: Vec<(u64, u64, bool)> = rows(&app).iter().map(|r| (r.tab, r.no, r.title.is_some())).collect();
    assert_eq!(had, [(here, 2, true), (there, 1, true), (here, 1, true)], "the last that ended first, each with whose it is");
    // a tab of nobody's is not
    app.parked.insert(999, Graph::new(999, 1));
    app.parked.get_mut(&999).unwrap().done = vec![over(5, 99)];
    assert_eq!(rows(&app).len(), 3);
}

#[test]
fn a_clock_reads_as_one() {
    assert_eq!([0, 9, 65, 3600, 3725].map(clock), ["0:00", "0:09", "1:05", "1:00:00", "1:02:05"]);
}
