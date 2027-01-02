//! Korat on a phone (`docs/ios.md`): the app without its window and its Agent, as a library a native interface is built on (`ios/`).
//! What that interface asks and is told goes through `phone`.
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
mod far;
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
mod phone;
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
#[path = "workflow_tools_off.rs"]
mod workflow_tools;
