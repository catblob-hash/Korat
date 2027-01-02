//! `korat-web`: Korat in a browser (`web`, `docs/web.md`). This file is its root on both sides: compiled for wasm it is the page, for the
//! machine the program that gives the page out and runs its workflows. Both are the app (`main.rs`) without its window and its Agent.
#![cfg_attr(target_family = "wasm", no_main)]
// (what only the desktop has a use for is not taken out piece by piece)
#![allow(dead_code)]

#[path = "agent_off.rs"]
mod agent;
mod api;
mod app;
mod brand;
mod compress;
mod conn;
mod decode;
mod demo;
mod form;
mod formats;
mod graph;
mod hold;
mod i18n;
mod imgops;
mod instances;
mod jobs;
mod library;
mod light;
mod local;
mod look;
mod machine;
mod media;
mod mesh;
mod net;
mod nodes;
mod ops;
mod options;
mod origin;
mod outputs;
mod pace;
mod page;
mod paint;
mod pano;
mod pdf;
mod pick;
mod pics;
mod plugins;
mod proc;
mod releases;
mod resample;
mod services;
mod sound;
mod store;
mod tool_words;
mod ui;
mod update;
mod view;
mod web;
#[path = "workflow_tools_off.rs"]
mod workflow_tools;

#[cfg(not(target_family = "wasm"))]
fn main() {
    if let Err(e) = web::serve::run(std::env::args().skip(1).collect()) {
        eprintln!("{e}");
        std::process::exit(1);
    }
}
