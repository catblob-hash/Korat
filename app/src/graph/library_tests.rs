//! The nodes of the library as the canvas has them: what each shows by its model and what is wired to it, what it offers, why it does not run.
//! And what becomes of a library this app does not understand, or does not have. (What a request is to the engine is tested with the
//! backend, `backend/src/nodes/engine/tests.rs`.)

use std::collections::BTreeSet;

use super::marks::{At, Mark, marks_of, set_marks};
use super::rules::Expr;
use super::tests::{came_in, demo_app, picture, sent, set, settle, stops};
use super::*;

/// The demo's machine, with files of these names in the inputs folder (empty, a sound but for its samples).
pub(super) fn app_with(files: &[&str]) -> App {
    let app = demo_app();
    std::fs::create_dir_all(app.inputs_dir()).unwrap();
    for f in files {
        std::fs::write(app.inputs_dir().join(f), if f.ends_with(".wav") { hum() } else { vec![] }).unwrap();
    }
    app
}

/// A tenth of a second of sound.
fn hum() -> Vec<u8> {
    wav_bytes(&Pcm { rate: 24_000, ch: vec![vec![0.1; 2400]] })
}

/// A loader with a file chosen.
fn loader(app: &mut App, op: Op, file: &str) -> u64 {
    let id = app.graph.add(op, 0.0, 0.0);
    set(app, id, loader_key(op).unwrap(), json!(file));
    id
}

fn wire(app: &mut App, from: (u64, usize), to: u64, input: &str) {
    let p = port(app.graph.node(to).unwrap().op, input).unwrap_or_else(|| panic!("no input {input}"));
    app.graph.connect(from.0, from.1, to, p).unwrap();
}

fn unwire(app: &mut App, to: u64, input: &str) {
    let p = port(app.graph.node(to).unwrap().op, input).unwrap();
    app.graph.disconnect(to, p);
}

/// Sets a value and looks at the graph again.
fn put(app: &mut App, id: u64, key: &str, v: Value) {
    set(app, id, key, v);
    refresh_families(app);
}

fn offers(app: &App, id: u64, key: &str) -> Vec<String> {
    choices(app, key, app.graph.node(id).unwrap())
}

fn shows(app: &App, id: u64, key: &str) -> bool {
    app.graph.node(id).unwrap().shows_widget(key)
}

/// Its options, those that show.
fn options(app: &App, id: u64) -> Vec<&'static str> {
    let n = app.graph.node(id).unwrap();
    def(n.op).widgets.iter().map(W::key).filter(|k| n.shows_widget(k)).collect()
}

/// Its inputs that are no option's, those that show.
fn slots(app: &App, id: u64) -> Vec<&'static str> {
    let n = app.graph.node(id).unwrap();
    def(n.op).inputs.iter().enumerate().filter(|(i, s)| n.shows_input(*i) && s.widget.is_none()).map(|(_, s)| s.key).collect()
}

fn gives(app: &App, id: u64) -> Vec<bool> {
    let n = app.graph.node(id).unwrap();
    (0..def(n.op).outputs.len()).map(|o| n.shows_output(o)).collect()
}

/// Runs what leads to a node: it has to work.
fn runs(app: &mut App, id: u64) {
    assert_eq!(stops(app, id), None, "{}", def(app.graph.node(id).unwrap().op).key);
    assert!(app.graph.done.first().is_some_and(|d| d.ok), "{:?}", app.graph.note);
}

/// What it made, by its outputs.
fn made(app: &App, id: u64) -> Vec<Option<(Ty, usize)>> {
    app.graph.node(id).unwrap().outs.iter().map(|d| d.as_ref().map(|d| (d.ty(), d.len()))).collect()
}

/// What a node sends for itself, and the outputs it asks for.
fn asked(app: &App, id: u64) -> (Value, Vec<u64>) {
    let (nid, req) = sent(app, id);
    let n = &req["nodes"][&nid];
    assert_eq!(n["type"], def(app.graph.node(id).unwrap().op).key, "as it stands in the library");
    (n["inputs"].clone(), req["outputs"].as_array().unwrap().iter().map(|o| { assert_eq!(o[0], json!(nid)); o[1].as_u64().unwrap() }).collect())
}

// ---------------------------------------------------------------- vision

#[test]
fn a_loader_lists_what_its_nodes_can_use() {
    let mut app = app_with(&[]);
    let load = app.graph.add(Op::LoadVision, 0.0, 0.0);
    assert_eq!(offers(&app, load, "model"), ["", "sam3/model.safetensors", "sam3.1_multiplex_fp16.safetensors"]);
    // (one that sees pictures alone is not offered for a video)
    app.conn.models["vision_models"][0]["kind"] = json!("");
    let cut = app.graph.add(Op::VisionSegment, 0.0, 0.0);
    wire(&mut app, (load, 0), cut, "model");
    assert_eq!(offers(&app, load, "model").len(), 3);
    let film = app.graph.add(Op::LoadVideo, 0.0, 0.0);
    wire(&mut app, (film, 0), cut, "image");
    assert_eq!(offers(&app, load, "model"), ["", "sam3.1_multiplex_fp16.safetensors"]);
    assert_eq!(choice_hint(&app, app.graph.node(load).unwrap(), "model", "sam3/model.safetensors").as_deref(), Some("SAM 3 · fp32"));
    // what speaks: no codec and nothing that cleans a recording among them
    let load = app.graph.add(Op::LoadSpeech, 0.0, 0.0);
    let all = offers(&app, load, "model");
    assert!(all.len() >= 7 && all[..2] == ["", "OmniVoice/model.safetensors"] && !all.iter().any(|m| m.contains("codec") || m.contains("Zip")), "{all:?}");
}

/// Words, marks, or both; what is not shown is not sent.
#[test]
fn a_picture_is_cut_by_words_and_marks() {
    let mut app = app_with(&["a.mp4"]);
    let seen = app.graph.add(Op::LoadImage, 0.0, 0.0);
    picture(&mut app, seen, 64, 48, 0.4);
    let (load, cut, out) = (app.graph.add(Op::LoadVision, 0.0, 0.0), app.graph.add(Op::VisionSegment, 0.0, 0.0), app.graph.add(Op::Preview, 0.0, 0.0));
    refresh_families(&mut app);
    assert!(!shows(&app, cut, "marks") && !shows(&app, cut, "like") && !shows(&app, cut, "score") && shows(&app, cut, "words"));
    wire(&mut app, (load, 0), cut, "model");
    wire(&mut app, (seen, 0), cut, "image");
    app.graph.connect(cut, 0, out, 0).unwrap();
    refresh_families(&mut app);
    assert!(shows(&app, cut, "marks"));
    // nothing to look for: said here
    assert_eq!(stops(&mut app, cut).as_deref(), Some("写提示词，或者在图上点选、框选"));
    // two marks on one object, a box on another
    let marks = [
        Mark { object: 1, frame: 0, keep: true, at: At::Point(0.25, 0.5) },
        Mark { object: 1, frame: 0, keep: false, at: At::Point(0.4, 0.75) },
        Mark { object: 2, frame: 3, keep: true, at: At::Box([0.5, 0.25, 0.75, 1.0]) },
    ];
    set_marks(&mut app, cut, "marks", &marks);
    assert_eq!(marks_of(&app.graph.node(cut).unwrap().params, "marks"), marks);
    assert!(shows(&app, cut, "like") && !shows(&app, cut, "score"), "examples are boxes; marks have no least score");
    runs(&mut app, out);
    assert_eq!(made(&app, cut), [Some((Ty::Mask, 1)), None, None]);
    let (i, outs) = asked(&app, cut);
    assert_eq!(i["marks"], json!([{"object": 1, "x": 0.25, "y": 0.5}, {"object": 1, "x": 0.4, "y": 0.75, "keep": false}, {"object": 2, "box": [0.5, 0.25, 0.75, 1.0], "frame": 3}]));
    assert!(i.get("score").is_none() && i["merge"] == true && i["like"] == false && outs == [0], "{i}");
    // the masks on the picture: asked for once something takes them
    let on = app.graph.add(Op::Preview, 0.0, 300.0);
    app.graph.connect(cut, 2, on, 0).unwrap();
    runs(&mut app, on);
    assert_eq!((made(&app, cut)[2], app.graph.node(on).unwrap().shown.len(), asked(&app, cut).1), (Some((Ty::Image, 1)), 1, vec![0, 2]));
    // words too
    put(&mut app, cut, "words", json!("cat"));
    assert!(shows(&app, cut, "score"));
    runs(&mut app, cut);
    assert_eq!(asked(&app, cut).0["score"], json!(0.5));
    // a video: masks that are videos; no examples; both SAM 3 and 3.1 are offered for it
    let film = loader(&mut app, Op::LoadVideo, "a.mp4");
    wire(&mut app, (film, 0), cut, "image");
    runs(&mut app, cut);
    assert_eq!(made(&app, cut), [Some((Ty::Video, 1)), None, Some((Ty::Video, 1))]);
    assert!(!shows(&app, cut, "like") && shows(&app, cut, "marks"));
    assert_eq!(offers(&app, load, "model"), ["", "sam3/model.safetensors", "sam3.1_multiplex_fp16.safetensors"]);
}

/// The marks' editor: a press is a point, a drag a box; a second box is another object's; a press on a point takes it away.
#[test]
fn marks_are_set_with_the_pointer() {
    let mut app = app_with(&[]);
    let seen = app.graph.add(Op::LoadImage, 0.0, 0.0);
    picture(&mut app, seen, 64, 48, 0.4);
    let cut = app.graph.add(Op::VisionSegment, 0.0, 0.0);
    wire(&mut app, (seen, 0), cut, "image");
    open_editor(&mut app, cut, EditorKind::Marks);
    let _ = crate::ui::marks::painter(&mut app);
    assert!(app.graph.editor.is_some());
    let marks = |app: &App| marks_of(&app.graph.node(cut).unwrap().params, "marks");
    let place = |app: &mut App, a, b| crate::ui::marks::place(app, cut, a, b, (200.0, 100.0));
    place(&mut app, (50.0, 50.0), (51.0, 50.0));
    assert_eq!(marks(&app), [Mark { object: 1, frame: 0, keep: true, at: At::Point(0.255, 0.5) }]);
    place(&mut app, (120.0, 80.0), (20.0, 10.0));
    place(&mut app, (100.0, 20.0), (180.0, 90.0));
    assert_eq!(marks(&app)[1..], [Mark { object: 1, frame: 0, keep: true, at: At::Box([0.1, 0.1, 0.6, 0.8]) }, Mark { object: 2, frame: 0, keep: true, at: At::Box([0.5, 0.2, 0.9, 0.9]) }]);
    place(&mut app, (54.0, 48.0), (54.0, 48.0));
    assert_eq!(marks(&app).len(), 2, "the point is gone");
    place(&mut app, (100.0, 50.0), (100.0, 50.0));
    assert_eq!(marks(&app).iter().map(|m| m.object).collect::<Vec<_>>(), [1], "a box goes by its edge");
    place(&mut app, (100.0, 20.0), (180.0, 90.0));
    close_editor(&mut app);
    assert!(app.graph.editor.is_none() && marks(&app).len() == 2);
}

/// A tool's parameter that goes into a picture's place takes a video as well, which goes on as one.
#[test]
fn a_tool_is_given_a_picture_or_a_video() {
    let mut app = app_with(&["a.mp4"]);
    let (call, cut) = (app.graph.add(Op::McpTool, 0.0, 0.0), app.graph.add(Op::VisionSegment, 400.0, 0.0));
    wire(&mut app, (call, 0), cut, "image");
    app.graph.connect(cut, 2, call, 1).unwrap();
    assert_eq!(app.graph.out_ty((cut, 2)), Some(Ty::Any), "known once it is called");
    let params = tool::params(&app.graph, call);
    let words = crate::tool_words::Words::builtin();
    assert_eq!((params[0].is.name.as_str(), words.text(&params[0].is.key, "")), ("image", "image or video".into()));
    let dir = app.inputs_dir();
    std::fs::write(dir.join("a.png"), crate::demo::synthetic(8, 8, 0.4)).unwrap();
    let given = |f: &str| tool::values(&params, &json!({"image": dir.join(f).display().to_string()}), &app.temp_dir(), &tool::open_here, &words).unwrap()[0].clone().unwrap().ty();
    assert_eq!((given("a.mp4"), given("a.png")), (Ty::Video, Ty::Image));
}

/// Nothing made, or one thing that could not be kept, is the node's error.
#[test]
fn a_result_that_is_not_there_is_an_error() {
    use crate::jobs::{Made, Ran};
    library::activate(library_with(json!([{"key": "three", "title": "three", "category": "文件", "out": [{"key": "a", "type": "file"}, {"key": "b", "type": "file"}, {"key": "c", "type": "image"}], "run": {"backend": "three"}}])));
    let taken = |slots: &[usize], made: Vec<Made>| run::taken(def(Op::named("three")), slots, Ran { made, ..Ran::default() });
    assert_eq!(taken(&[2], vec![]).err().as_deref(), Some("服务端这次没出结果"));
    let file = |at, error: Option<&str>| Made { at, bytes: Arc::new(vec![1, 2]), video: false, file: "x.npy".into(), shown: None, error: error.map(str::to_owned) };
    assert_eq!(taken(&[0, 1], vec![file(0, None), file(1, Some("no room"))]).err().as_deref(), Some("no room"));
    let o = taken(&[0, 1], vec![file(0, None), file(1, None)]).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(o.outs.iter().map(|d| d.as_ref().map(Data::len)).collect::<Vec<_>>(), [Some(1), Some(1), None]);
    // (one of those asked for is empty: the others are there)
    let o = taken(&[0, 1], vec![file(0, None)]).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(o.outs.iter().map(|d| d.as_ref().map(Data::len)).collect::<Vec<_>>(), [Some(1), Some(0), None]);
}

// ---------------------------------------------------------------- speech

#[test]
fn a_reference_comes_with_its_words() {
    let mut app = app_with(&["a.wav"]);
    let (load, say) = (app.graph.add(Op::LoadSpeech, 0.0, 0.0), app.graph.add(Op::Speak, 0.0, 0.0));
    let sound = loader(&mut app, Op::LoadAudio, "a.wav");
    wire(&mut app, (load, 0), say, "model");
    put(&mut app, say, "text", json!("Hello"));
    assert!(!shows(&app, say, "ref_text") && shows(&app, say, "speed"));
    wire(&mut app, (sound, 0), say, "audio");
    refresh_families(&mut app);
    assert!(shows(&app, say, "ref_text"));
    assert_eq!(stops(&mut app, say).as_deref(), Some("填写参考文本：参考音频里说的原话"));
    put(&mut app, say, "ref_text", json!("Hi there."));
    put(&mut app, say, "duration", json!(2.5));
    assert!(!shows(&app, say, "speed"), "a length says it all");
    runs(&mut app, say);
    let i = asked(&app, say).0;
    assert!(i["audio"].is_array() && i["ref_text"] == "Hi there." && i["duration"] == json!(2.5) && i.get("speed").is_none(), "{i}");
    // a language by its name, wired in: as it is typed
    let word = app.graph.add(Op::TextBox, 0.0, 0.0);
    set(&mut app, word, "text", json!("Cebuano"));
    wire(&mut app, (word, 0), say, "language");
    runs(&mut app, say);
    assert_eq!(asked(&app, say).0["language"], "Cebuano");
}

/// Every kind of speech model shows what it can do, and is sent that and nothing else.
#[test]
fn a_voice_shows_what_its_model_can() {
    let mut app = app_with(&["a.wav"]);
    app.conn.models["voices"] = json!([]);
    let (load, say) = (app.graph.add(Op::LoadSpeech, 0.0, 0.0), app.graph.add(Op::Speak, 0.0, 0.0));
    wire(&mut app, (load, 0), say, "model");
    for (key, v) in [("text", json!("Hello")), ("sex", json!("女")), ("described", json!("an old sailor")), ("manner", json!("very happy")), ("language", json!("英语")), ("duration", json!(3.0))] {
        set(&mut app, say, key, v);
    }
    let all = ["ref_text", "named", "described", "manner", "sex", "age", "pitch", "accent", "whisper", "language", "duration", "speed", "seed", "steps", "guidance", "temperature", "top_k", "clean", "trim", "text_first", "tries", "max_seconds"];
    let there = |app: &App| all.into_iter().filter(|k| shows(app, say, k)).collect::<Vec<_>>();
    let goes = |app: &App| { let i = asked(app, say).0; all.into_iter().filter(|k| i.get(*k).is_some()).collect::<Vec<_>>() };
    for (kind, of) in [
        ("OmniVoice/model.safetensors", &["sex", "age", "pitch", "accent", "whisper", "language", "duration", "seed", "steps", "guidance", "trim"][..]),
        ("Qwen3-TTS-1.7B-CustomVoice/model.safetensors", &["named", "manner", "language", "duration", "seed", "temperature", "top_k", "text_first", "max_seconds"]),
        ("Qwen3-TTS-1.7B-VoiceDesign/model.safetensors", &["described", "language", "duration", "seed", "temperature", "top_k", "text_first", "max_seconds"]),
        ("Qwen3-TTS-1.7B-Base/model.safetensors", &["language", "duration", "seed", "temperature", "top_k", "text_first", "max_seconds"]),
    ] {
        put(&mut app, load, "model", json!(kind));
        assert_eq!(there(&app), of, "{kind}");
        assert_eq!(slots(&app, say).contains(&"audio"), kind.contains("Omni") || kind.contains("Base"), "{kind}");
        let why = stops(&mut app, say);
        assert_eq!(why.as_deref(), kind.contains("Base").then_some("这个模型要参考音频：接上一段，或者接一个音色"), "{kind}");
        assert_eq!(goes(&app), of, "{kind}");
        // (its own start where the models differ)
        if of.contains(&"text_first") {
            assert_eq!(app.graph.node(say).unwrap().flag("text_first"), !kind.contains("Base"), "{kind}");
        }
    }
    // (a voice of the model's, the first until one is chosen)
    put(&mut app, load, "model", json!("Qwen3-TTS-1.7B-CustomVoice/model.safetensors"));
    assert_eq!(app.graph.node(say).unwrap().text("named"), offers(&app, say, "named")[0]);
    assert_eq!(offers(&app, say, "language").len(), 11, "those it knows");
    // VoxCPM2 is told what its voice is like, or how a recording's voice is to speak; the first ones neither
    put(&mut app, load, "model", json!("VoxCPM2/model.safetensors"));
    let sound = loader(&mut app, Op::LoadAudio, "a.wav");
    assert_eq!(there(&app)[..2], ["described", "duration"]);
    wire(&mut app, (sound, 0), say, "audio");
    refresh_families(&mut app);
    assert_eq!(there(&app)[..3], ["ref_text", "manner", "duration"]);
    runs(&mut app, say);
    let i = asked(&app, say).0;
    assert!(i["manner"] == "very happy" && ["described", "ref_text", "named"].iter().all(|k| i.get(*k).is_none()), "one left empty is not sent: {i}");
    put(&mut app, load, "model", json!("VoxCPM-0.5B/model.safetensors"));
    assert!(there(&app)[0] == "ref_text" && !shows(&app, say, "manner"));
    assert_eq!(stops(&mut app, say).as_deref(), Some("填写参考文本：参考音频里说的原话"));
    // (it is told a language for the numbers it writes out alone)
    assert!(!shows(&app, say, "language"));
    put(&mut app, say, "normalize", json!(true));
    assert!(shows(&app, say, "language"));
}

/// Voices are things of their own: made, kept, loaded, several of them in one text; what the node itself says of a voice goes with the first wired.
#[test]
fn several_voices_speak_a_text() {
    let mut app = app_with(&["a.wav"]);
    let (load, say) = (app.graph.add(Op::LoadSpeech, 0.0, 0.0), app.graph.add(Op::Speak, 0.0, 0.0));
    let (make, kept, keep) = (app.graph.add(Op::named("create-voice"), 0.0, 0.0), app.graph.add(Op::named("load-voice"), 0.0, 0.0), app.graph.add(Op::named("save-voice"), 0.0, 0.0));
    let sound = loader(&mut app, Op::LoadAudio, "a.wav");
    set(&mut app, load, "model", json!("OmniVoice/model.safetensors"));
    wire(&mut app, (load, 0), say, "model");
    refresh_families(&mut app);
    assert_eq!(slots(&app, say), ["model", "voice_1", "audio"]);
    // a voice kept: chosen on the node itself, for a model that follows recordings
    assert_eq!(offers(&app, say, "named"), ["自动", "Alice", "旁白", "Saved"]);
    put(&mut app, say, "named", json!("Alice"));
    assert!(!shows(&app, say, "sex"));
    put(&mut app, say, "named", json!("自动"));
    assert!(shows(&app, say, "sex"));
    // the ones wired
    assert_eq!(options(&app, make), ["name", "named", "described", "manner", "language"], "for no model yet");
    wire(&mut app, (make, 0), say, "voice_1");
    refresh_families(&mut app);
    assert_eq!(slots(&app, say), ["model", "voice_1", "voice_2"]);
    assert!(["named", "sex", "ref_text"].iter().all(|k| !shows(&app, say, k)) && shows(&app, say, "language"));
    assert_eq!((slots(&app, make), options(&app, make)[..4].to_vec()), (vec!["audio"], vec!["name", "named", "sex", "age"]), "what the model it goes to can");
    wire(&mut app, (sound, 0), make, "audio");
    for (k, v) in [("name", json!("小明")), ("ref_text", json!("Hi there."))] {
        put(&mut app, make, k, v);
    }
    wire(&mut app, (kept, 0), say, "voice_2");
    refresh_families(&mut app);
    assert_eq!(app.graph.node(kept).unwrap().text("voice"), "Alice", "an empty loader starts on the first");
    put(&mut app, say, "text", json!("小明：你好\nAlice: Hello [停顿 1]"));
    runs(&mut app, say);
    let (_, req) = sent(&app, say);
    let i = asked(&app, say).0;
    let voice = |k: &str| { let n = &req["nodes"][i[k][0].as_str().unwrap()]; (n["type"].as_str().unwrap().to_owned(), n["inputs"].clone()) };
    let (ty, first) = voice("voice_1");
    assert!(ty == "create-voice" && first["name"] == "小明" && first["ref_text"] == "Hi there." && first["audio"].is_array(), "{first}");
    assert_eq!(voice("voice_2"), ("load-voice".to_owned(), json!({"voice": "Alice"})));
    // (a recording beside them is one too many)
    wire(&mut app, (sound, 0), say, "audio");
    assert_eq!(stops(&mut app, say).as_deref(), Some("音色和参考音频只接一种"));
    unwire(&mut app, say, "audio");
    // its lines' times are subtitles, once something takes them
    let shift = app.graph.add(Op::SubtitleShift, 0.0, 0.0);
    app.graph.connect(say, 1, shift, 0).unwrap();
    runs(&mut app, say);
    assert_eq!((made(&app, say), asked(&app, say).1), (vec![None, Some((Ty::File, 1))], vec![1]));
    // kept: what it is called comes back
    wire(&mut app, (make, 0), keep, "voice");
    runs(&mut app, keep);
    assert_eq!(made(&app, keep), [Some((Ty::Text, 1))]);
}

/// What a LoRA has besides its strength is the library's word (`row`), set in an editor of its own; a file's own part is what is taken while none is chosen
/// (`auto` an expression).
#[test]
fn a_lora_has_more_than_a_strength() {
    let mut lib = crate::demo::library(true);
    lib["nodes"].as_array_mut().unwrap().extend(json!([
        {"key": "load", "title": "l", "category": "模型", "model": ["v.dit"], "out": [{"key": "model", "type": "model"}], "options": [{"key": "dit", "kind": "choice", "from": "models.diffusion_models"},
            {"key": "loras", "name": "LoRA", "kind": "loras", "from": "models.loras", "row": [{"key": "blocks", "name": "b", "kind": "text"}, {"key": "end", "name": "e", "kind": "float", "min": 0, "max": 1, "start": 1, "show": "m.family == 'krea'"}]}], "run": {"backend": "load"}},
        {"key": "part", "title": "p", "category": "模型", "ends": true, "model": ["in.model"], "in": [{"key": "model", "type": "model"}], "out": [{"key": "text", "type": "text"}],
            "options": [{"key": "te", "kind": "choice", "from": "models.text_encoders", "auto": "first(where(m.parts, it != 'x'))"}, {"key": "style", "kind": "toggle", "show": "some(pick(models.loras, from.loras), it.kind == 'control')"}], "run": {"backend": "part"}}
    ]).as_array().unwrap().iter().cloned());
    library::activate(library::read(&lib).unwrap());
    let mut app = app_with(&[]);
    let (load, part) = (app.graph.add(Op::named("load"), 0.0, 0.0), app.graph.add(Op::named("part"), 0.0, 0.0));
    wire(&mut app, (load, 0), part, "model");
    put(&mut app, load, "dit", json!("moss_image_sft_int8_convrot.safetensors"));
    assert!(!shows(&app, load, EACH), "no LoRA yet");
    set_lora(&mut app, load, None, "moss_ink_wash_style.safetensors".into());
    refresh_families(&mut app);
    assert!(shows(&app, load, EACH) && app.graph.node(load).unwrap().lacks.contains(of_row("end")) && !shows(&app, part, "style"));
    press_button(&mut app, load, EACH);
    assert!(app.graph.editor.as_ref().is_some_and(|e| e.kind == EditorKind::Loras));
    let _ = crate::ui::advanced::loras(&app, load);
    close_editor(&mut app);
    set_lora_has(&mut app, load, 0, "blocks", json!("0-9: 0.5"));
    set_lora_has(&mut app, load, 0, "end", json!(0.5));
    set_lora_strength(&mut app, load, 0, 0.8);
    set_lora(&mut app, load, None, "moss_image_color_depth_control.safetensors".into());
    refresh_families(&mut app);
    assert!(shows(&app, part, "style"), "a LoRA of that kind is loaded");
    runs(&mut app, part);
    let of = |app: &App| { let (id, req) = sent(app, part); let i = &req["nodes"][&id]["inputs"]; (i.get("te").cloned(), req["nodes"][i["model"][0].as_str().unwrap()]["inputs"]["loras"].clone()) };
    // (what this model has no use for is not sent)
    let (te, loras) = of(&app);
    assert_eq!((te, loras), (None, json!([{"file": "moss_ink_wash_style.safetensors", "strength": 0.8, "blocks": "0-9: 0.5"}, ["moss_image_color_depth_control.safetensors", 1.0]])));
    // a file with the whole model in it: its own part, until another is chosen
    app.conn.models["diffusion_models"][1]["parts"] = json!(["a.safetensors#text_encoders.q.", "a.safetensors#vae."]);
    refresh_families(&mut app);
    runs(&mut app, part);
    assert_eq!(of(&app).0, Some(json!("a.safetensors#text_encoders.q.")));
    assert_eq!(choice_label(app.graph.node(part).unwrap(), "te", "a.safetensors#text_encoders.q."), "a.safetensors · 文本编码器");
    put(&mut app, part, "te", json!("qwen_3_4b.safetensors"));
    runs(&mut app, part);
    assert_eq!(of(&app).0, Some(json!("qwen_3_4b.safetensors")));
}

/// A plugin's node that runs a model on the backend has its LoRAs itself: several files, each with a strength, those of the list its definition says.
#[test]
fn a_plugin_s_node_has_loras() {
    let mut lib = crate::demo::library(true);
    lib["nodes"].as_array_mut().unwrap().push(json!({"key": "tts.speak", "title": "s", "category": "音频", "ends": true, "out": [{"key": "text", "type": "text"}], "run": {"backend": "tts.speak"},
        "options": [{"key": "model", "kind": "choice", "from": "where(models.speech_models, it.family == 'kokoro')", "auto": "first(where(models.speech_models, it.family == 'kokoro'))"}, {"key": "loras", "name": "LoRA", "kind": "loras", "from": "where(models.loras, it.family == 'moss')"}]}));
    library::activate(library::read(&lib).unwrap());
    let mut app = app_with(&[]);
    let id = app.graph.add(Op::named("tts.speak"), 0.0, 0.0);
    refresh_families(&mut app);
    let all = offers(&app, id, "loras");
    assert!(all.len() > 1 && all.len() < app.conn.models["loras"].as_array().unwrap().len(), "{all:?}");
    for (k, f) in all[..2].iter().enumerate() {
        set_lora(&mut app, id, None, f.clone());
        set_lora_strength(&mut app, id, k, 0.5 + k as f64);
    }
    runs(&mut app, id);
    let asked = asked(&app, id).0;
    assert_eq!(asked["loras"], json!([[all[0], 0.5], [all[1], 1.5]]));
    // (a plugin takes none by itself: the definition says which file an empty choice is)
    assert_eq!(asked["model"], json!(offers(&app, id, "model")[1]));
}

/// What is seldom touched is put away behind one row. It is there while that is open, and as long as it is not what it starts at; being out of sight
/// changes nothing of what is asked for.
#[test]
fn advanced_options_are_put_away() {
    let mut app = app_with(&[]);
    let (load, say) = (app.graph.add(Op::LoadSpeech, 0.0, 0.0), app.graph.add(Op::Speak, 0.0, 0.0));
    set(&mut app, load, "model", json!("VoxCPM2/model.safetensors"));
    set(&mut app, say, "text", json!("Hello"));
    wire(&mut app, (load, 0), say, "model");
    refresh_families(&mut app);
    let rows = |app: &App| { let n = app.graph.node(say).unwrap(); geom(n).widgets.iter().map(|(i, _)| def(n.op).widgets[*i].key()).collect::<Vec<_>>() };
    let closed = ["text", "named", "described", "duration", "speed", "seed", "steps", "guidance", REST];
    assert_eq!(rows(&app), closed);
    runs(&mut app, say);
    let (id, i) = (sent(&app, say).0, asked(&app, say).0);
    assert!(i["pause"] == json!(0.25) && i["tries"] == 3, "{i}");
    // one that is set stays, back at its start too; another is as before
    set_param(&mut app, say, "pause", json!(1.0));
    assert_eq!(rows(&app).iter().filter(|k| !closed.contains(k)).collect::<Vec<_>>(), [&"pause"]);
    set_param(&mut app, say, "pause", json!(0.25));
    assert!(rows(&app).contains(&"pause"), "not from under the hand");
    // open: all this model has, and no other's; closed again: what is as it starts is gone
    press_button(&mut app, say, REST);
    let open = rows(&app);
    assert!(open.contains(&"tries") && open.contains(&"split") && !open.contains(&"piece") && !open.contains(&"top_k") && open.len() > closed.len() + 6, "{open:?}");
    runs(&mut app, say);
    assert_eq!(sent(&app, say).0, id, "the same request: nothing is made again");
    press_button(&mut app, say, REST);
    assert_eq!(rows(&app), closed);
    // a wire shows it
    let n = app.graph.add(Op::Number, 0.0, 0.0);
    wire(&mut app, (n, 0), say, "pause");
    assert!(rows(&app).contains(&"pause"));
    unwire(&mut app, say, "pause");
    // and what is open is in the file
    press_button(&mut app, say, REST);
    app.demo = false;
    let inst = crate::instances::add(&mut app, "box".into(), crate::conn::ConnSettings::default());
    let g = Graph { tab: 5, ..std::mem::take(&mut app.graph) };
    let g = written_and_read(&mut app, inst, g);
    assert!(g.node(say).unwrap().op == Op::Speak && g.node(say).unwrap().rest_open());
}

/// A data folder with a tab of speech nodes, for a real backend (KORAT_LIVE_HOST, KORAT_LIVE_INSTANCE, KORAT_LIVE_HOME) to run: `korat
/// --data-dir $KORAT_LIVE_DIR` opens it.
fn live(sound: (u32, Vec<f32>), nodes: impl FnOnce(&mut App, u64)) {
    let env = |k: &str| std::env::var(k).unwrap_or_default();
    let dir = PathBuf::from(std::env::var("KORAT_LIVE_DIR").expect("KORAT_LIVE_DIR"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("inputs")).unwrap();
    std::fs::write(dir.join("inputs/voice.wav"), wav_bytes(&Pcm { rate: sound.0, ch: vec![sound.1] })).unwrap();
    let mut app = App::new(dir, Arc::new(|| {}));
    let conn = crate::conn::ConnSettings { host: env("KORAT_LIVE_HOST"), name: env("KORAT_LIVE_INSTANCE"), home: env("KORAT_LIVE_HOME"), ..Default::default() };
    let inst = crate::instances::add(&mut app, env("KORAT_LIVE_INSTANCE"), conn);
    app.load_instance(inst);
    app.graph.nodes.clear();
    app.graph.wires.clear();
    let voice = app.graph.add(Op::LoadAudio, 0.0, 900.0);
    set(&mut app, voice, "audio", json!("voice.wav"));
    nodes(&mut app, voice);
    app.graph.loaded = true;
    file::save(&app);
    app.save();
    crate::app::flush_writes();
}

fn hummed(n: usize) -> Vec<f32> {
    (0..n).map(|i| 0.2 * (i as f32 * 0.05).sin() * (i as f32 * 0.0004).sin()).collect()
}

/// The models' ways to have a voice, and two of them in one text.
#[test]
#[ignore]
fn make_live_speech() {
    live((24_000, hummed(72_000)), |app, sound| {
        let see = |app: &mut App, from: u64, y: f32| { let show = app.graph.add(Op::Preview, 900.0, y); app.graph.connect(from, 0, show, 0).unwrap(); };
        for (k, (model, of)) in [
            ("Qwen3-TTS-CustomVoice", json!({"named": "vivian", "manner": "very happy", "language": "英语"})),
            ("Qwen3-TTS-VoiceDesign", json!({"described": "an old sailor", "temperature": 0.7})),
            ("Qwen3-TTS-Base", json!({"ref_text": "Tones of no one"})),
            ("VoxCPM2", json!({"described": "年轻女性，温柔"})),
            ("VoxCPM2", json!({"manner": "slowly", "steps": 6})),
        ].into_iter().enumerate() {
            let y = k as f32 * 700.0;
            let (load, say) = (app.graph.add(Op::LoadSpeech, 0.0, y), app.graph.add(Op::Speak, 400.0, y));
            for (key, v) in [("text", json!("The meeting is at three. Bring your laptop, please.")), ("seed", json!(5.0 + k as f64)), ("control", json!("固定"))] {
                set(app, say, key, v);
            }
            set(app, load, "model", json!(format!("{model}/model.safetensors")));
            for (key, v) in of.as_object().unwrap() {
                set(app, say, key, v.clone());
            }
            wire(app, (load, 0), say, "model");
            if model.ends_with("Base") || of.get("manner").is_some() && model == "VoxCPM2" {
                wire(app, (sound, 0), say, "audio");
            }
            see(app, say, y);
        }
        let (load, say) = (app.graph.add(Op::LoadSpeech, 0.0, 3600.0), app.graph.add(Op::Speak, 800.0, 3600.0));
        set(app, load, "model", json!("VoxCPM2/model.safetensors"));
        set(app, say, "text", json!("Alice: Did you hear that?\nBob (whispering): Hear what? [pause 1]\nAlice: That."));
        wire(app, (load, 0), say, "model");
        for (k, (name, described)) in [("Alice", "a young woman, bright"), ("Bob", "an old man, hoarse")].into_iter().enumerate() {
            let voice = app.graph.add(Op::named("create-voice"), 400.0, 3600.0 + k as f32 * 400.0);
            set(app, voice, "name", json!(name));
            set(app, voice, "described", json!(described));
            wire(app, (voice, 0), say, &format!("voice_{}", k + 1));
        }
        see(app, say, 3600.0);
    });
}

// ---------------------------------------------------------------- editors

/// The path's editor: a press adds a point, a drag moves one, a press on one takes it away. (No node of the library asks for a path now.)
#[test]
fn a_path_is_drawn_with_the_pointer() {
    library::activate(library_with(json!([{"key": "walk", "title": "walk", "category": "3D", "out": [{"key": "motion", "type": "motion"}], "options": [{"key": "path", "name": "p", "kind": "button", "opens": "path"}], "run": {"backend": "walk"}}])));
    let mut app = app_with(&[]);
    let make = app.graph.add(Op::named("walk"), 0.0, 0.0);
    press_button(&mut app, make, "path");
    assert!(app.graph.editor.is_some());
    let _ = crate::ui::path::painter(&mut app, make);
    let path = |app: &App| path_of(app.graph.node(make).unwrap(), "path");
    // (the plane is twelve metres across, the start in its middle, ahead is up, the body's left is left)
    let press = |app: &mut App, a, b| crate::ui::path::place(app, make, a, b, 600.0);
    press(&mut app, (300.0, 200.0), (300.0, 200.0));
    press(&mut app, (200.0, 100.0), (201.0, 100.0));
    assert_eq!(path(&app), [[0.0, 2.0], [1.98, 4.0]]);
    press(&mut app, (300.0, 200.0), (300.0, 250.0));
    assert_eq!(path(&app)[0], [0.0, 1.0], "moved");
    press(&mut app, (300.0, 250.0), (301.0, 250.0));
    assert_eq!(path(&app).len(), 1, "gone");
    close_editor(&mut app);
    assert!(app.graph.editor.is_none());
}

// ---------------------------------------------------------------- figures

#[test]
fn a_figure_shows_what_its_model_takes() {
    let mut app = app_with(&["a.mp4"]);
    let pic = app.graph.add(Op::LoadImage, 0.0, 0.0);
    picture(&mut app, pic, 64, 48, 0.4);
    let (load, mv) = (app.graph.add(Op::LoadModel, 0.0, 0.0), app.graph.add(Op::MoveFigure, 0.0, 0.0));
    let film = loader(&mut app, Op::LoadVideo, "a.mp4");
    wire(&mut app, (load, 0), mv, "model");
    refresh_families(&mut app);
    assert_eq!(app.graph.node(load).unwrap().text("dit"), "wan2.1_14B_SCAIL_2_int8_convrot.safetensors", "the first model there is for the node");
    // masks, more pictures one after the other, replacing
    assert_eq!(slots(&app, mv), ["model", "te", "vae", "image", "video", "mask", "mask_video", "image_2", "before"]);
    let there: Vec<&str> = options(&app, mv).into_iter().filter(|k| !def(Op::MoveFigure).more(k).is_some_and(|m| m.advanced)).collect();
    assert_eq!(there, ["prompt", "negative", "replace", "keep_background", "seconds", "motion_strength", "seed", "steps", "cfg", "cfgs", "cache_blocks", "cache_steps", REST]);
    wire(&mut app, (pic, 0), mv, "image");
    wire(&mut app, (film, 0), mv, "video");
    wire(&mut app, (pic, 0), mv, "image_2");
    refresh_families(&mut app);
    assert_eq!(slots(&app, mv)[7..], ["image_2", "mask_2", "image_3", "before"]);
    // (the makers' inputs: the figure and who moves in the video are told by a mask each)
    assert!(super::run::missing_input(&app.graph, app.graph.node(mv).unwrap()).is_some_and(|m| m.contains("图像遮罩")));
    for (k, from) in [("mask", (pic, 1)), ("mask_video", (film, 0))] {
        wire(&mut app, from, mv, k);
    }
    refresh_families(&mut app);
    for (k, v) in [("prompt", json!("she dances")), ("replace", json!(true)), ("steps", json!(12.0)), ("seed", json!(3.0))] {
        put(&mut app, mv, k, v);
    }
    runs(&mut app, mv);
    let i = asked(&app, mv).0;
    assert_eq!((&i["prompt"], &i["replace"], i.get("who"), &i["steps"], &i["seed"], i.get("size")), (&json!("she dances"), &json!(true), None, &json!(12), &json!(3), None));
    assert_eq!((i["image_2"].is_array(), i.get("mask_2")), (true, None));
    // (whose reference it is, once one has a mask)
    assert!(!shows(&app, mv, "figures"));
    wire(&mut app, (pic, 1), mv, "mask_2");
    refresh_families(&mut app);
    put(&mut app, mv, REST, json!(true));
    assert!(shows(&app, mv, "figures"));
}

/// A file of when the Wan encoder took a first frame alone: its wires go where they went; one of now names its inputs.
#[test]
fn an_old_wan_encoder_keeps_its_wires() {
    let mut app = app_with(&[]);
    app.demo = false;
    let inst = crate::instances::add(&mut app, "box".into(), crate::conn::ConnSettings::default());
    let node = |id: u64, op: &str| json!({"id": id, "op": op, "x": 0, "y": 0, "params": {}});
    let wire = |from: u64, port: usize| json!({"from": from, "out": 0, "to": 9, "port": port});
    let g = opened(&mut app, inst, &json!({"version": 10, "nodes": [node(1, "load-te"), node(2, "load-vae"), node(3, "load-image"), node(4, "text"), node(5, "text"), node(9, "encode-wan")], "wires": (0..5).map(|p| wire(p as u64 + 1, p)).collect::<Vec<_>>()}));
    let fed = |g: &Graph| ["te", "vae", "image_1", "prompt", "negative"].map(|k| g.input_of(9, port(Op::Encode, k).unwrap()).map(|(f, _)| f));
    assert_eq!(fed(&g), [1, 2, 3, 4, 5].map(Some));
    let again = written_and_read(&mut app, inst, g);
    assert_eq!(fed(&again), [1, 2, 3, 4, 5].map(Some), "saved and read again");
}

/// A workflow file read into a tab of the instance.
pub(super) fn opened(app: &mut App, inst: u64, file: &Value) -> Graph {
    let path = tab_path(&app.data_dir, inst, 5);
    // (what was saved there before is written first)
    crate::app::flush_writes();
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, file.to_string()).unwrap();
    load_tab(app, inst, 5)
}

/// A graph saved as a tab's file, and that read.
pub(super) fn written_and_read(app: &mut App, inst: u64, g: Graph) -> Graph {
    app.open = Some(inst);
    app.graph = Graph { loaded: true, ..g };
    file::save(app);
    crate::app::flush_writes();
    load_tab(app, inst, 5)
}

/// A ControlNet offers the files of its model's family; what a file does not take is not there. Guidance beyond CFG is there while there is CFG.
#[test]
fn a_net_goes_by_the_models_family() {
    let mut app = app_with(&[]);
    let c = add_chain(&mut app.graph, 0.0, 0.0, "zimage");
    let net = app.graph.add(Op::named("control-net"), 0.0, 0.0);
    wire(&mut app, (c.enc, 0), net, "positive");
    wire(&mut app, (net, 0), c.smp, "positive");
    refresh_families(&mut app);
    assert_eq!(offers(&app, net, "control_net"), ["Z-Image-Turbo-Fun-Controlnet-Union-2.1.safetensors"]);
    assert_eq!(app.graph.node(net).unwrap().text("control_net"), "Z-Image-Turbo-Fun-Controlnet-Union-2.1.safetensors", "the first of them");
    assert_eq!(slots(&app, net), ["positive", "image", "inpaint_image"]);
    set_param(&mut app, c.model, "dit", json!("krea2_turbo_bf16.safetensors"));
    put(&mut app, net, "control_net", json!("krea2_lllite_tile.safetensors"));
    assert_eq!(slots(&app, net), ["positive", "image"], "a tile file: the picture alone");
    // Krea 2: pictures at the encoder, its strength once there is one
    let enc = app.graph.node(c.enc).unwrap().family();
    assert_eq!(enc, "krea");
    assert!(slots(&app, c.enc).contains(&"image_1") && !shows(&app, c.enc, "ref_boost"));
    let pic = loader(&mut app, Op::LoadImage, "a.png");
    wire(&mut app, (pic, 0), c.enc, "image_1");
    refresh_families(&mut app);
    assert!(shows(&app, c.enc, "ref_boost") && !shows(&app, c.enc, "ref_boost_before") && offers(&app, c.enc, "ref_mode").len() == 8);
    assert!(!shows(&app, c.smp, "guidance"));
    put(&mut app, c.smp, "cfg", json!(3.0));
    assert!(shows(&app, c.smp, "guidance") && !shows(&app, c.smp, "apg_eta"));
    put(&mut app, c.smp, "guidance", json!("APG"));
    assert!(shows(&app, c.smp, "apg_eta") && !shows(&app, c.smp, "zero_steps"));
}

/// Regions of a picture: boxes with a prompt each, drawn at the size it is sampled at, or a mask with its prompt; not for every model.
#[test]
fn parts_of_a_picture_have_prompts_of_their_own() {
    let mut app = app_with(&[]);
    let c = add_chain(&mut app.graph, 0.0, 0.0, "anima");
    let (net, part) = (app.graph.add(Op::named("control-net"), 0.0, 0.0), app.graph.add(Op::named("region-prompt"), 0.0, 0.0));
    wire(&mut app, (c.enc, 0), net, "positive");
    wire(&mut app, (net, 0), part, "positive");
    wire(&mut app, (part, 0), c.smp, "positive");
    refresh_families(&mut app);
    assert_eq!((slots(&app, part), options(&app, part)), (vec!["positive", "mask"], vec!["regions", "strength", "feather", "base_strength", "start", "end", REST]));
    press_button(&mut app, part, "regions");
    assert!(app.graph.editor.as_ref().is_some_and(|e| e.kind == EditorKind::Layout));
    app.text(Page::Layout).layout.push(crate::form::LayoutBox { caption: "a cat".into(), x1: 0.5, y1: 1.0, ..Default::default() });
    close_editor(&mut app);
    let n = app.graph.node(part).unwrap();
    assert_eq!(button_label(n, def(n.op).widget("regions").unwrap()), "编辑区域（1 个）");
    let (nid, req) = sent(&app, part);
    let i = &req["nodes"][&nid]["inputs"];
    assert_eq!((i["regions"][0]["caption"].clone(), i["regions"][0]["x1"].clone(), i.get("prompt")), (json!("a cat"), json!(0.5), None));
    let pic = loader(&mut app, Op::LoadImage, "a.png");
    wire(&mut app, (pic, 1), part, "mask");
    refresh_families(&mut app);
    assert_eq!(options(&app, part), ["prompt", "strength", "base_strength", "start", "end", REST]);
    // a pose net has LoRAs of its own inside: a picture through the VAE, nothing painted anew
    assert_eq!(offers(&app, net, "control_net"), ["anima_lllite_inpaint.safetensors", "anima_control_pose.safetensors"]);
    put(&mut app, net, "control_net", json!("anima_control_pose.safetensors"));
    assert_eq!((slots(&app, net), shows(&app, net, "invert")), (vec!["positive", "image"], false));
    // Ideogram's QR net starts at its maker's numbers
    set_param(&mut app, c.model, "dit", json!("ideogram_4.6_fp8.safetensors"));
    refresh_families(&mut app);
    assert!(app.graph.node(net).unwrap().text("control_net").contains("qr") && shows(&app, net, "invert"));
    let n = app.graph.node(net).unwrap();
    assert_eq!((n.num("strength"), n.num("start"), n.num("end")), (Some(1.24), Some(0.08), Some(0.83)));
    assert!(follow::refused(&app, app.graph.node(part).unwrap(), &[]).is_none_or(|w| !w.contains("区域提示词")));
    // (every image model takes them, LTX-2.5 none)
    set_param(&mut app, c.model, "dit", json!("ltx-2.5-22b-distilled-transformer-bf16.safetensors"));
    refresh_families(&mut app);
    assert!(follow::refused(&app, app.graph.node(part).unwrap(), &[]).is_some_and(|w| w.contains("区域提示词")));
}

/// Every latent is made larger by one node: with the files for its model, at the sizes they make.
#[test]
fn a_latent_is_made_larger_with_what_fits() {
    let mut app = app_with(&[]);
    let c = add_chain(&mut app.graph, 0.0, 0.0, "moss");
    let up = app.graph.add(Op::named("latent-upscale"), 0.0, 0.0);
    wire(&mut app, (c.smp, 0), up, "latent");
    wire(&mut app, (up, 0), c.dec, "latent");
    refresh_families(&mut app);
    assert_eq!(offers(&app, up, "upscaler"), ["", "steppe_flux2_200M_1step.safetensors", "steppe_flux2_200M_base.safetensors"]);
    assert_eq!(options(&app, up), ["upscaler", "scale", "sharpness", "seed"]);
    put(&mut app, up, "upscaler", json!("steppe_flux2_200M_base.safetensors"));
    assert_eq!(options(&app, up), ["upscaler", "scale", "sharpness", "seed", "steps", "guidance", REST]);
    for (dit, files) in [("krea2_turbo_bf16.safetensors", 1), ("Ray Qwen2.1编辑强化 turbo v1 int8convrot.safetensors", 0)] {
        set_param(&mut app, c.model, "dit", json!(dit));
        put(&mut app, up, "upscaler", json!(""));
        assert_eq!(offers(&app, up, "upscaler").len(), files + 1, "{dit}");
        assert_eq!(follow::refused(&app, app.graph.node(up).unwrap(), &[]).is_some(), files == 0, "{dit}");
    }
}

/// Anima reads pictures once a SnapRef adapter is among its LoRAs; MOSS-Image takes that way by itself with one of its own.
#[test]
fn pictures_are_read_by_an_adapter() {
    let mut app = app_with(&[]);
    let c = add_chain(&mut app.graph, 0.0, 0.0, "anima");
    refresh_families(&mut app);
    let pic = loader(&mut app, Op::LoadImage, "a.png");
    wire(&mut app, (pic, 0), c.enc, "image_1");
    refresh_families(&mut app);
    let given = came_in(&app, c.enc).into_iter().enumerate().map(|(p, _)| (Some(p) == port(Op::Encode, "image_1")).then(|| Data::Image(vec![]))).collect::<Vec<_>>();
    let why = |app: &App| follow::refused(app, app.graph.node(c.enc).unwrap(), &given);
    assert!(why(&app).is_some_and(|w| w.contains("SnapRef")));
    set_lora(&mut app, c.model, None, "anima_snapref_v1.safetensors".into());
    refresh_families(&mut app);
    assert_eq!(why(&app), None);
    let n = app.graph.node(c.enc).unwrap();
    assert!(n.text("ref_mode") == "角色和画风" && offers(&app, c.enc, "ref_mode").len() == 6 && ["image_strength", "fidelity"].iter().all(|k| shows(&app, c.enc, k)));
    // noise of its own only for the samplers that add some; Ideogram's fitted ones have their own steps
    assert!(!shows(&app, c.smp, "eta"));
    for (sampler, eta, steps) in [("euler_ancestral", true, true), ("er_sde", true, true), ("fitted_6", false, false)] {
        set_param(&mut app, c.smp, "sampler", json!(sampler));
        refresh_families(&mut app);
        assert_eq!((shows(&app, c.smp, "eta"), shows(&app, c.smp, "steps"), shows(&app, c.smp, "scheduler")), (eta, steps, steps), "{sampler}");
    }
}

/// LTX: the ends of the video, the one it goes on from and the sound it follows on the encoder; a video to work on through VAE Encode; what it makes decides
/// what the decoder gives.
#[test]
fn a_video_model_is_given_frames_a_video_and_a_sound() {
    let mut app = app_with(&[]);
    let c = add_chain(&mut app.graph, 0.0, 0.0, "ltx25");
    refresh_families(&mut app);
    let given = ["te", "vae", "audio_vae", "first_image", "last_image", "image_1", "video_1", "audio_1", "video", "audio"];
    assert_eq!((app.graph.node(c.enc).unwrap().op, slots(&app, c.enc)), (Op::TextLtx, given.to_vec()));
    let film = app.graph.add(Op::LoadVideo, 0.0, 0.0);
    wire(&mut app, (film, 0), c.enc, "video");
    // its inputs stay with another model, which has an encoder of its own; a video begins with a frame or goes on from another
    for (dit, says) in [("minimax_h3_ref2va_int8_convrot.safetensors", "文本编码（MiniMax H3）"), ("krea2_turbo_bf16.safetensors", "文本编码（图像）"), ("ltx-2.5-22b-distilled-transformer-bf16.safetensors", "")] {
        put(&mut app, c.model, "dit", json!(dit));
        let why = follow::refused(&app, app.graph.node(c.enc).unwrap(), &[]);
        assert!(slots(&app, c.enc) == given && if says.is_empty() { why.is_none() } else { why.as_ref().is_some_and(|w| w.contains(says)) }, "{dit}: {why:?}");
    }
    let pic = app.graph.add(Op::LoadImage, 0.0, 0.0);
    wire(&mut app, (pic, 0), c.enc, "first_image");
    refresh_families(&mut app);
    let at = |k: &str| port(Op::TextLtx, k);
    let both: Vec<Option<Data>> = (0..def(Op::TextLtx).inputs.len()).map(|p| if Some(p) == at("first_image") { Some(Data::Image(vec![])) } else if Some(p) == at("video") { Some(Data::Video(vec![])) } else { None }).collect();
    assert!(follow::refused(&app, app.graph.node(c.enc).unwrap(), &both).is_some_and(|w| w.contains("只能接一个")));
    unwire(&mut app, c.enc, "first_image");
    refresh_families(&mut app);
    // the decoder goes by the sampler in front of it
    let outs = |app: &App| { let n = app.graph.node(c.dec).unwrap(); def(n.op).outputs.iter().filter(|s| !n.lacks.contains(s.key)).map(|s| s.key.strip_prefix(OUT).unwrap()).collect::<Vec<_>>() };
    assert_eq!((outs(&app), slots(&app, c.dec)), (vec!["video"], vec!["latent", "vae", "audio_vae"]));
    // a sound alone has a decoder of its own; pictures alone go through no audio VAE
    put(&mut app, c.smp, "streams", json!("仅声音"));
    let refused = |app: &App, id: u64| follow::refused(app, app.graph.node(id).unwrap(), &[]);
    assert!(refused(&app, c.dec).is_some_and(|w| w.contains("VAE 解码（音频）")));
    let hear = app.graph.add(Op::VaeDecodeAudio, 0.0, 0.0);
    wire(&mut app, (c.smp, 0), hear, "latent");
    wire(&mut app, (c.audio_vae.unwrap(), 0), hear, "audio_vae");
    refresh_families(&mut app);
    assert_eq!((slots(&app, hear), refused(&app, hear)), (vec!["latent", "audio_vae"], None));
    unwire(&mut app, c.dec, "audio_vae");
    put(&mut app, c.smp, "streams", json!("仅画面"));
    assert_eq!(slots(&app, c.dec), ["latent", "vae", "audio_vae"], "its inputs stay");
    assert!(refused(&app, hear).is_some_and(|w| w.contains("只有画面")));
    put(&mut app, c.smp, "streams", json!("画面和声音"));
    set_lora(&mut app, c.model, None, "ltx-2.5-ic-lora-sdr-to-hdr.safetensors".into());
    refresh_families(&mut app);
    assert_eq!(outs(&app), ["video", "exr"]);
    assert!(app.graph.node(c.model).unwrap().shows_widget(EACH) && !shows(&app, c.smp, "denoise"));
    let enc = app.graph.add(Op::VaeEncodeVideo, 0.0, 0.0);
    wire(&mut app, (enc, 0), c.smp, "latent");
    wire(&mut app, (film, 0), enc, "video");
    refresh_families(&mut app);
    assert!(shows(&app, c.smp, "denoise") && shows(&app, enc, "part") && !shows(&app, enc, "width"));
}

/// Moving a figure: its own background only where the video's people stay out, the negative where there is CFG.
#[test]
fn a_figure_shows_what_goes_with_what() {
    let mut app = app_with(&[]);
    let (load, v) = (app.graph.add(Op::LoadModel, 0.0, 0.0), app.graph.add(Op::MoveFigure, 0.0, 0.0));
    wire(&mut app, (load, 0), v, "model");
    refresh_families(&mut app);
    assert!(shows(&app, v, "keep_background") && shows(&app, v, "negative"));
    put(&mut app, v, "replace", json!(true));
    assert!(!shows(&app, v, "keep_background"));
    set_lora(&mut app, load, None, "wan2.1_lightx2v_i2v_rank64.safetensors".into());
    refresh_families(&mut app);
    assert!(!shows(&app, v, "negative") && !shows(&app, v, "guidance"), "a few-step LoRA has no CFG");
}

/// MiniMax H3: a net on a video without a VAE, the sound that is followed, a second pass over a larger latent, long videos in pieces.
#[test]
fn h3_has_nets_key_frames_and_a_second_pass() {
    let mut app = app_with(&[]);
    let c = add_chain(&mut app.graph, 0.0, 0.0, "h3v");
    let net = app.graph.add(Op::named("control-net"), 0.0, 0.0);
    let frame = app.graph.add(Op::named("key-frame"), 0.0, 0.0);
    wire(&mut app, (c.enc, 0), net, "positive");
    wire(&mut app, (net, 0), frame, "positive");
    wire(&mut app, (frame, 0), c.smp, "positive");
    refresh_families(&mut app);
    assert_eq!(slots(&app, net), ["positive", "image", "inpaint_image", "mask"]);
    assert_eq!(offers(&app, net, "control_net"), ["minimax_h3_controlnet_2.0_union.safetensors"]);
    assert_eq!((slots(&app, frame), options(&app, frame)), (vec!["positive", "image", "audio"], vec!["time"]));
    assert!(slots(&app, c.enc).contains(&"audio") && !shows(&app, c.smp, "denoise") && !shows(&app, c.smp, "window_overlap"));
    let (up, second) = (app.graph.add(Op::named("latent-upscale"), 0.0, 0.0), app.graph.add(Op::Sample, 0.0, 0.0));
    wire(&mut app, (c.smp, 0), up, "latent");
    for (from, key) in [((up, 0), "latent"), ((c.model, 0), "model"), ((c.enc, 0), "positive")] {
        wire(&mut app, from, second, key);
    }
    refresh_families(&mut app);
    assert_eq!(offers(&app, up, "upscaler"), ["", "minimax_h3_latent_upscaler_3d_x2.safetensors", "minimax_h3_latent_upscaler_2d_x2.safetensors", "steppe_h3_video_259M_4step.safetensors", "steppe_h3_video_259M_base.safetensors"]);
    assert!(shows(&app, second, "denoise") && shows(&app, second, "start_step") && !shows(&app, up, "sharpness"));
    put(&mut app, up, "upscaler", json!("minimax_h3_latent_upscaler_2d_x2.safetensors"));
    put(&mut app, c.smp, "window_frames", json!(141.0));
    assert!(shows(&app, up, "sharpness") && shows(&app, c.smp, "window_overlap") && shows(&app, c.smp, "window_fuse"));
}

/// Every model is told what it computes in, how its kernels round and (a language model) all the rest in the one line of its loader, with a link to what goes into it. A text generation has a line for
/// its answer; an LLM service is wired to the loader and picks a protocol.
#[test]
fn a_loader_has_one_line_of_options() {
    let mut app = app_with(&[]);
    for op in [Op::LoadModel, Op::LoadTe, Op::LoadVae, Op::LoadLlm, Op::LoadVision, Op::LoadSpeech, Op("load-music-model")] {
        let all: Vec<&str> = def(op).widgets.iter().map(|w| w.key()).collect();
        assert_eq!(all[all.len() - 3..], ["args", "args_doc", REST], "{op:?}");
        assert!(["activation", "attention", "rounding"].iter().all(|k| !all.contains(k)), "{op:?}: {all:?}");
    }
    let (load, say) = (app.graph.add(Op::LoadLlm, 0.0, 0.0), app.graph.add(Op::TextGen, 0.0, 0.0));
    wire(&mut app, (load, 0), say, "llm");
    put(&mut app, load, "model", json!("Qwen3.5-9B"));
    let mine: Vec<&str> = def(Op::TextGen).widgets.iter().map(|w| w.key()).filter(|k| !k.starts_with('_')).collect();
    assert_eq!(mine, ["prompt", "system", TOGETHER, "args", "args_doc"]);
    assert!(shows(&app, say, "args") && shows(&app, say, "args_doc") && shows(&app, load, "loras"));
    // (the link right under the line, then the button that shows both; and nobody is asked about it: only plugins' addresses are asked about)
    let all: Vec<&str> = def(Op::TextGen).widgets.iter().map(|w| w.key()).collect();
    assert_eq!(all[all.len() - 3..], ["args", "args_doc", REST]);
    assert!(library::active().outside.is_empty(), "{:?}", library::active().outside);
    // (what a backend says of a line is in the interface's language, names and numbers as they are)
    for (zh, en) in [
        ("没有 --topk 这个启动参数，是不是 --top-k？", "There is no startup option --topk: is it --top-k?"), ("--experts 用不上：Qwen3.5-9B 没有专家层", "--experts does nothing here: Qwen3.5-9B has no expert layers"),
        ("--ctx 用不上：a b.safetensors 是图像引擎跑的模型（Qwen3-VL），没有这个设置", "--ctx does nothing here: a b.safetensors is a model the image engine runs (Qwen3-VL), without this setting"),
    ] {
        assert_eq!(crate::i18n::english(zh), en);
    }
    // (an LLM service has none of it)
    let serve = app.graph.add(Op::LlmServe, 0.0, 0.0);
    wire(&mut app, (load, 0), serve, "llm");
    let its: Vec<&str> = def(Op::LlmServe).widgets.iter().map(|w| w.key()).collect();
    assert_eq!((its, slots(&app, serve)), (vec!["enabled", "name", "protocol"], vec!["gateway", "llm"]));
    assert_eq!(combo_text(&app, app.graph.node(serve).unwrap(), def(Op::LlmServe).widget("protocol").unwrap()), "全部");
    // (a language model comes out of its own loader alone)
    let te = app.graph.add(Op::LoadTe, 0.0, 0.0);
    assert!(app.graph.connect(te, 0, say, port(Op::TextGen, "llm").unwrap()).is_err() && offers(&app, te, "te").iter().all(|m| !m.contains("Qwen4-35B")));
    // (its LoRAs: whether one is put into the weights is said for each)
    let story = offers(&app, load, "loras")[0].clone();
    set_lora(&mut app, load, None, story);
    refresh_families(&mut app);
    assert!(app.graph.node(load).unwrap().shows_widget(EACH));
    set_lora_has(&mut app, load, 0, "merged", json!(true));
    assert_eq!(lora_has(app.graph.node(load).unwrap(), 0, "merged"), &json!(true));
}

/// Music: the tasks a model has, a score to sing from, a hum once a LoRA reads one; what another model would take is not there.
#[test]
fn a_song_shows_what_its_model_can() {
    let mut app = app_with(&[]);
    let (load, song) = (app.graph.add(Op::named("load-music-model"), 0.0, 0.0), app.graph.add(Op::named("make-song"), 0.0, 0.0));
    wire(&mut app, (load, 0), song, "model");
    put(&mut app, load, "model", json!("YuE2-3B/model.safetensors"));
    assert_eq!(offers(&app, song, "task"), ["文生音乐", "续写", "重新演绎"], "a cover is a score that was heard");
    assert_eq!(slots(&app, song), ["model", "score"]);
    assert!(shows(&app, song, "mode") && ["bpm", "key", "language", "rounds"].iter().all(|k| !shows(&app, song, k)));
    put(&mut app, song, "task", json!("续写"));
    assert!(slots(&app, song).contains(&"source") && shows(&app, song, "start") && !shows(&app, song, "mode"));
    set_lora(&mut app, load, None, "yue2_hum_adapter.safetensors".into());
    refresh_families(&mut app);
    assert!(slots(&app, song).contains(&"hum") && !shows(&app, song, "hum_guidance"));
}

/// Kokoro has voices by name and nothing to sample; Chatterbox clones, with a strength of its feeling. Their languages come by codes.
#[test]
fn a_model_that_names_its_voices_and_one_that_clones() {
    let mut app = app_with(&[]);
    app.conn.models["voices"] = json!([]);
    let (load, say) = (app.graph.add(Op::LoadSpeech, 0.0, 0.0), app.graph.add(Op::Speak, 0.0, 0.0));
    wire(&mut app, (load, 0), say, "model");
    put(&mut app, load, "model", json!("Kokoro-82M/kokoro-v1_0.pth"));
    assert_eq!((offers(&app, say, "named").len(), offers(&app, say, "language")), (12, ["自动", "普通话", "日语", "法语", "西班牙语", "葡萄牙语", "意大利语", "印地语", "美式英语", "英式英语"].map(str::to_owned).to_vec()));
    assert!(shows(&app, say, "speed") && ["seed", "steps", "manner", "exaggeration", "sex"].iter().all(|k| !shows(&app, say, k)) && !slots(&app, say).contains(&"audio"));
    put(&mut app, load, "model", json!("chatterbox/t3_mtl23ls_v3.safetensors"));
    assert!(slots(&app, say).contains(&"audio") && shows(&app, say, "exaggeration") && shows(&app, say, "temperature") && offers(&app, say, "language").len() == 24);
    let (load, song) = (app.graph.add(Op::named("load-music-model"), 0.0, 0.0), app.graph.add(Op::named("make-song"), 0.0, 0.0));
    wire(&mut app, (load, 0), song, "model");
    put(&mut app, load, "model", json!("ACE-Music-V1-Flash/dit/weights.safetensors"));
    assert!(["bpm", "key", "meter", "language", "rounds"].iter().all(|k| shows(&app, song, k)) && !shows(&app, song, "guidance") && offers(&app, song, "task").len() == 3 && offers(&app, song, "mode") == ["有和弦", "不写谱"]);
    // (the link its licence asks for: where the music is made, for this model alone)
    let links = |app: &App| app.graph.node(song).unwrap().told.links.clone();
    assert!(shows(&app, song, "credit") && links(&app) == [("credit", "ACE Music".to_owned(), "https://acemusic.ai".to_owned())]);
    put(&mut app, load, "model", json!("YuE2-3B/model.safetensors"));
    assert!(!shows(&app, song, "credit") && links(&app).is_empty());
}

/// A recording in another voice: a reference or a kept voice, needed only where the model comes without one.
#[test]
fn a_recording_changes_its_voice() {
    let mut app = app_with(&[]);
    let (load, v) = (app.graph.add(Op::LoadSpeech, 0.0, 0.0), app.graph.add(Op::named("change-voice"), 0.0, 0.0));
    wire(&mut app, (load, 0), v, "model");
    refresh_families(&mut app);
    assert!(app.graph.node(v).unwrap().model.name.starts_with("chatterbox"), "the first that does it: {:?}", app.graph.node(v).unwrap().model);
    assert_eq!((slots(&app, v), options(&app, v)), (vec!["model", "source", "voice_1", "audio"], vec!["seed", "steps"]));
    let sound = app.graph.add(Op::LoadAudio, 0.0, 0.0);
    wire(&mut app, (sound, 0), v, "audio");
    refresh_families(&mut app);
    assert!(!slots(&app, v).contains(&"voice_1") && shows(&app, v, REST));
}

/// Drama 3: a scene, a text cut with the next lines in view, another take and mending, which no other model has.
#[test]
fn a_play_has_a_scene() {
    let mut app = app_with(&[]);
    let (load, say) = (app.graph.add(Op::LoadSpeech, 0.0, 0.0), app.graph.add(Op::Speak, 0.0, 0.0));
    wire(&mut app, (load, 0), say, "model");
    put(&mut app, load, "model", json!("Drama-3/model.safetensors.index.json"));
    assert!(["scene", "lines", "sampling"].iter().all(|k| shows(&app, say, k)) && offers(&app, say, "split").len() == 4);
    let again = app.graph.add(Op::named("speak-again"), 0.0, 0.0);
    wire(&mut app, (load, 0), again, "model");
    wire(&mut app, (say, 0), again, "before");
    refresh_families(&mut app);
    assert!(app.graph.node(again).unwrap().model.name.starts_with("Drama-3"));
    put(&mut app, load, "model", json!("VoxCPM2/model.safetensors"));
    assert!(["scene", "lines", "sampling"].iter().all(|k| !shows(&app, say, k)) && offers(&app, say, "split").len() == 3);
}

/// A model file that is called as all are is shown by its folder; the side panel has each LoRA under the loader it goes to.
#[test]
fn files_are_shown_by_what_they_are() {
    for (name, is) in [
        ("krea2_turbo_bf16.safetensors", "krea2_turbo_bf16.safetensors"),
        ("models/krea2.safetensors", "models/krea2.safetensors"),
        ("YuE2-3B/model.safetensors", "YuE2-3B"),
        ("Drama-3/model.safetensors.index.json", "Drama-3"),
        ("a/Qwen/model-00001-of-00004.safetensors", "a/Qwen"),
        ("LTX-2.5-Diffusers/transformer/diffusion_pytorch_model.safetensors.index.json", "LTX-2.5-Diffusers"),
        ("LTX-2.5-Diffusers/vae/diffusion_pytorch_model.safetensors", "LTX-2.5-Diffusers/vae"),
        ("ACE-Music-V1-Flash/dit/weights.safetensors", "ACE-Music-V1-Flash"),
        ("model.safetensors", "model.safetensors"),
        ("notes/model.txt", "notes/model.txt"),
    ] {
        assert_eq!(file_label(name), is);
    }
    let app = app_with(&[]);
    let goes = |list: &str, name: &str| {
        let m = app.conn.models[list].as_array().unwrap().iter().find(|m| m["name"].as_str().unwrap().contains(name)).unwrap_or_else(|| panic!("no {name}"));
        library::active().files.iter().filter(|f| f.list == list && f.has(m)).map(|f| def(f.node).key).collect::<Vec<_>>()
    };
    assert_eq!(goes("loras", "krea2_darkbrush"), ["load-model"]);
    assert_eq!((goes("loras", "storyteller"), goes("loras", "drama3"), goes("loras", "yue2")), (vec!["load-llm"], vec!["load-speech"], vec!["load-music-model"]));
    assert_eq!((goes("speech_models", "speech_tokenizer"), goes("latent_upscale_models", "ltx-2.5")), (vec![], vec![]));
}

/// A video through VAE Encode, Steppe-H3-Video and VAE Decode, without a sampler: the upscaler says whose latent it is.
#[test]
fn a_video_is_only_made_larger() {
    let mut app = app_with(&[]);
    let [film, vae, enc, up, dec] = [Op::LoadVideo, Op::LoadVae, Op::VaeEncodeVideo, Op::named("latent-upscale"), Op::VaeDecodeVideo].map(|op| app.graph.add(op, 0.0, 0.0));
    for (from, to, key) in [(film, enc, "video"), (vae, enc, "vae"), (enc, up, "latent"), (up, dec, "latent"), (vae, dec, "vae")] {
        wire(&mut app, (from, 0), to, key);
    }
    put(&mut app, up, "upscaler", json!("steppe_h3_video_259M_4step.safetensors"));
    assert_eq!([enc, up, dec].map(|id| app.graph.node(id).unwrap().family()), ["h3v", "h3v", "h3v"]);
    assert_eq!(options(&app, up), ["upscaler", "scale", "frames", "sharpness", "seed", "window_frames", REST]);
    let n = |app: &App, k: &str| app.graph.node(up).unwrap().num(k);
    assert_eq!((n(&app, "scale"), n(&app, "sharpness")), (Some(2.0), Some(0.0)));
    put(&mut app, up, "scale", json!(1.0));
    assert!(follow::refused(&app, app.graph.node(up).unwrap(), &[]).is_some_and(|w| w.contains("帧率翻倍")));
    put(&mut app, up, "frames", json!(true));
    assert!(follow::refused(&app, app.graph.node(up).unwrap(), &[]).is_none_or(|w| !w.contains("帧率翻倍")));
    // H3's own upscalers have none of it, and the 2-D one another measure of sharpness
    put(&mut app, up, "upscaler", json!("minimax_h3_latent_upscaler_2d_x2.safetensors"));
    assert_eq!((options(&app, up), n(&app, "sharpness")), (vec!["upscaler", "scale", "sharpness"], Some(1.0)));
}

/// Two rates: LTX's encoder says what its model makes a video at, the decoder what the video plays at. The second starts at the first (as often as the sampler or an
/// upscaler doubles it), and one that is set stays; the sound is stretched where they differ.
#[test]
fn a_videos_rate_is_told_to_the_model_and_set_on_its_decoder() {
    let mut app = app_with(&[]);
    let [film, vae, audio_vae, enc, up, dec] = [Op::LoadVideo, Op::LoadVae, Op::LoadVae, Op::VaeEncodeVideo, Op::named("latent-upscale"), Op::VaeDecodeVideo].map(|op| app.graph.add(op, 0.0, 0.0));
    for (from, to, key) in [(film, enc, "video"), (vae, enc, "vae"), (enc, up, "latent"), (up, dec, "latent"), (vae, dec, "vae")] {
        wire(&mut app, (from, 0), to, key);
    }
    let rate = |app: &App, dec: u64| app.graph.node(dec).unwrap().num("fps");
    refresh_families(&mut app);
    assert_eq!((options(&app, dec), rate(&app, dec)), (vec!["fps"], Some(24.0)));
    put(&mut app, up, "upscaler", json!("steppe_h3_video_259M_4step.safetensors"));
    assert_eq!(rate(&app, dec), Some(24.0), "MiniMax H3's own");
    for (doubled, is) in [(true, 48.0), (false, 24.0), (true, 48.0)] {
        put(&mut app, up, "frames", json!(doubled));
        assert_eq!(rate(&app, dec), Some(is), "{doubled}");
    }
    // (how its sound is stretched: once it has one, and plays otherwise than it was made)
    wire(&mut app, (audio_vae, 0), dec, "audio_vae");
    refresh_families(&mut app);
    assert_eq!(options(&app, dec), ["fps"]);
    put(&mut app, dec, "fps", json!(30.0));
    assert_eq!((options(&app, dec), app.graph.node(dec).unwrap().flag("keep_pitch")), (vec!["fps", "keep_pitch"], true));
    put(&mut app, up, "frames", json!(false));
    assert_eq!(rate(&app, dec), Some(30.0), "somebody's stays");

    // LTX's: by its encoder, past what stands between, times what its sampler makes of it
    let mut app = app_with(&[]);
    let c = add_chain(&mut app.graph, 0.0, 0.0, "ltx25");
    refresh_families(&mut app);
    let dec = c.dec;
    assert_eq!((rate(&app, c.enc), rate(&app, dec)), (Some(24.0), Some(24.0)));
    put(&mut app, c.enc, "fps", json!(30.0));
    assert_eq!((rate(&app, dec), options(&app, dec)), (Some(30.0), vec!["fps"]));
    let key = app.graph.add(Op::named("key-frame"), 0.0, 0.0);
    unwire(&mut app, c.smp, "positive");
    wire(&mut app, (c.enc, 0), key, "positive");
    wire(&mut app, (key, 0), c.smp, "positive");
    put(&mut app, c.enc, "fps", json!(25.0));
    assert_eq!(rate(&app, dec), Some(25.0), "past a key frame");
    let ups = offers(&app, c.smp, "latent_upscaler");
    put(&mut app, c.smp, "latent_upscaler", json!(ups.iter().find(|u| !u.is_empty()).expect("an upscaler of LTX's")));
    for (times, is) in [("2", 50.0), ("4", 100.0), ("1", 25.0), ("2", 50.0)] {
        put(&mut app, c.smp, "frame_rate_scale", json!(times));
        assert_eq!(rate(&app, dec), Some(is), "x{times}");
    }
    // with guidance the sampler makes no more frames, whatever was set there
    put(&mut app, c.smp, "cfg", json!(3.0));
    assert_eq!(rate(&app, dec), Some(25.0));
    // a rate that only comes with the run is not known here: as it is made
    let number = app.graph.add(Op::named("number"), 0.0, 0.0);
    wire(&mut app, (number, 0), c.enc, "fps");
    refresh_families(&mut app);
    refresh_families(&mut app);
    assert_eq!((rate(&app, dec), options(&app, dec)), (Some(0.0), vec!["fps"]));
    unwire(&mut app, c.enc, "fps");
    put(&mut app, dec, "fps", json!(24.0));
    assert_eq!((rate(&app, dec), options(&app, dec)), (Some(24.0), vec!["fps", "keep_pitch"]));
}

/// A video of a file from before there was a rate on the decoder plays at what it is made at.
#[test]
fn a_decoder_of_before_plays_at_the_rate_of_its_video() {
    let mut app = app_with(&[]);
    let inst = crate::instances::add(&mut app, "box".into(), crate::conn::ConnSettings::default());
    let at = |op: Op, key: &str| port(op, key).unwrap();
    let g = opened(&mut app, inst, &json!({"version": 13, "nodes": [
        {"id": 1, "op": "load-model", "x": 0, "y": 0, "params": {"dit": "ltx-2.5-22b-distilled-transformer-bf16.safetensors"}},
        {"id": 2, "op": "text-encode-ltx", "x": 0, "y": 0, "params": {"prompt": "a"}},
        {"id": 3, "op": "sample", "x": 0, "y": 0, "params": {"latent_upscaler": "ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors", "frame_rate_scale": "2"}},
        {"id": 4, "op": "vae-decode-video", "x": 0, "y": 0, "params": {}},
    ], "wires": [{"from": 1, "out": 0, "to": 3, "port": at(Op::Sample, "model")}, {"from": 2, "out": 0, "to": 3, "port": at(Op::Sample, "positive")}, {"from": 3, "out": 0, "to": 4, "port": at(Op::VaeDecodeVideo, "latent")}]}));
    app.graph = g;
    refresh_families(&mut app);
    refresh_families(&mut app);
    let n = |id: u64| app.graph.node(id).unwrap().num("fps");
    assert_eq!((n(2), n(4)), (Some(24.0), Some(48.0)));
}

/// A voice OmniVoice saved is a file with its words in it, and is offered to OmniVoice alone.
#[test]
fn a_voice_of_omnivoices_is_for_it_alone() {
    let mut app = app_with(&[]);
    std::fs::create_dir_all(app.inputs_dir()).unwrap();
    std::fs::write(app.inputs_dir().join("alice.pt"), b"PK").unwrap();
    let [load, file, v, say] = [Op::LoadSpeech, Op::LoadFile, Op::named("create-voice"), Op::Speak].map(|op| app.graph.add(op, 0.0, 0.0));
    wire(&mut app, (load, 0), say, "model");
    wire(&mut app, (v, 0), say, "voice_1");
    put(&mut app, file, "file", json!("alice.pt"));
    wire(&mut app, (file, 0), v, "audio");
    put(&mut app, load, "model", json!("OmniVoice/model.safetensors"));
    assert!(!shows(&app, v, "ref_text") && follow::refused(&app, app.graph.node(v).unwrap(), &[Some(Data::Files(Ty::File, vec![(app.inputs_dir().join("alice.pt"), 1)]))]).is_none());
    app.graph.wires.retain(|w| !(w.to == say && w.from == v));
    refresh_families(&mut app);
    assert!(offers(&app, say, "named").contains(&"Saved".to_owned()));
    put(&mut app, load, "model", json!("VoxCPM2/model.safetensors"));
    assert!(!offers(&app, say, "named").contains(&"Saved".to_owned()));
}

/// ACE-Music brings its songs to one loudness unless told not to; no other model has the switch. An ONNX file is shown by its model's name.
#[test]
fn a_song_is_brought_to_one_loudness() {
    let mut app = app_with(&[]);
    let (load, song) = (app.graph.add(Op::named("load-music-model"), 0.0, 0.0), app.graph.add(Op::named("make-song"), 0.0, 0.0));
    wire(&mut app, (load, 0), song, "model");
    put(&mut app, load, "model", json!("ACE-Music-V1-Flash/dit/weights.safetensors"));
    assert!(shows(&app, song, "master") && app.graph.node(song).unwrap().params.get("master") == Some(&json!(true)));
    put(&mut app, load, "model", json!("YuE2-3B/model.safetensors"));
    assert!(!shows(&app, song, "master"));
    assert_eq!(file_label("Kokoro-82M-v1.0-ONNX/onnx/model.onnx"), "Kokoro-82M-v1.0-ONNX");
    let say = app.graph.add(Op::LoadSpeech, 0.0, 0.0);
    put(&mut app, say, "model", json!("chatterbox/t3_mtl23ls_v3.safetensors"));
    assert!(shows(&app, say, "loras"));
}

// ---------------------------------------------------------------- language models

/// The library of a backend of before (1.2.0): options where the loaders have a line now, no loader for language models, a text generation and an LLM service with options and a dialog. Its model lists
/// say the efforts in the nodes' words.
pub(super) fn of_before(app: &mut App) -> &'static library::Library {
    let mut v = crate::demo::library(true);
    let then: Vec<Value> = serde_json::from_str(include_str!("testdata/loaders-1.2.0.json")).unwrap();
    let all = v["nodes"].as_array_mut().unwrap();
    all.retain(|n| n["key"] != "load-llm" && !then.iter().any(|t| t["key"] == n["key"]));
    all.extend(then);
    for m in app.conn.models["llm"].as_array_mut().unwrap() {
        if let Some(l) = m["efforts"].as_array() {
            m["effort_names"] = [("off", "关"), ("low", "低"), ("high", "高"), ("xhigh", "极高")].into_iter().filter(|(k, _)| l.iter().any(|e| e == k)).map(|(_, n)| n).collect();
        }
    }
    library::read(&v).unwrap()
}

/// With a backend of before a file is read as it always was: its options stay, its services name their models themselves.
#[test]
fn a_backend_of_before_has_its_nodes_as_they_were() {
    let mut app = demo_app();
    let now = library::active();
    library::activate(of_before(&mut app));
    let file = json!({"version": 13, "wires": [{"from": 1, "out": 0, "to": 2, "port": 0}, {"from": 3, "out": 0, "to": 4, "port": 0}], "nodes": [
        {"id": 1, "op": "load-te", "params": {"te": "Qwen3.5-9B", "rounding": true}, "outs": ["text_encoder"]}, {"id": 2, "op": "text-gen", "ins": ["te"], "params": {"prompt": "hi", "temperature": 0.5, "llm": {"slots": 2}}},
        {"id": 3, "op": "gateway", "params": {"port": 8123.0}, "outs": ["gateway"]}, {"id": 4, "op": "llm-serve", "ins": ["gateway"], "params": {"model": "Qwen4-35B-A3B", "ctx": 9000.0, "llm": {"slots": 4}}}]});
    let g = opened(&mut app, 1, &file);
    assert_eq!((g.nodes.len(), g.input_of(2, port(Op::TextGen, "te").unwrap()), g.node(2).unwrap().num("temperature"), g.node(2).unwrap().params["llm"].clone()), (4, Some((1, 0)), Some(0.5), json!({"slots": 2})));
    let s = file::services_of(&g).remove(0);
    assert_eq!((s.model.as_str(), s.gateway, s.llm["ctx"].clone(), s.llm["llm"].clone()), ("Qwen4-35B-A3B", Some((3, 8123)), json!(9000.0), json!({"slots": 4})));
    library::activate(now);
}

/// The inputs and outputs of a text generation follow the model wired in; so do the choices of a service of before.
#[test]
fn a_node_has_what_its_model_can_do() {
    let mut app = demo_app();
    let now = library::active();
    library::activate(of_before(&mut app));
    let (te, tg, service) = (app.graph.add(Op::LoadTe, 0.0, 0.0), app.graph.add(Op::TextGen, 400.0, 0.0), app.graph.add(Op::LlmServe, 800.0, 0.0));
    wire(&mut app, (te, 0), tg, "te");
    // (shown, its choices, what it says; the thinking output)
    let see = |app: &mut App, model: &str| {
        set(app, te, "te", json!(model));
        set(app, service, "model", json!(model));
        refresh_families(app);
        let n = app.graph.node(service).unwrap();
        (n.shows_widget("effort"), offers(app, service, "effort"), combo_text(app, n, def(n.op).widget("effort").unwrap()), gives(app, tg)[0])
    };
    let words = |l: &[&str]| l.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    assert_eq!(see(&mut app, "Qwen4-35B-A3B"), (true, words(&["关", "低", "高", "极高"]), "高".into(), true));
    // on or off
    assert_eq!(see(&mut app, "Qwen3.5-9B"), (true, words(&["关", "高"]), "开".into(), true));
    assert_eq!(["关", "极高", "低", "Medium"].map(|c| choice_label(app.graph.node(service).unwrap(), "effort", c)), ["关", "开", "开", "Medium"]);
    // a model that does not think: neither the choice nor the output; one that always does: no choice
    let (shown, _, _, out) = see(&mut app, "Qwen3-Coder-Next");
    assert_eq!((shown, out), (false, false));
    let (shown, _, _, out) = see(&mut app, "Qwen3-Next-80B-A3B-Thinking");
    assert_eq!((shown, out), (false, true));
    // (what each looks at: a folder what its backend says, a file pictures)
    for (model, want) in [("Qwen3-Coder-Next", [false; 2]), ("Qwen3.5-9B", [true; 2]), ("qwen3vl_8b_int8_convrot.safetensors", [true, false])] {
        see(&mut app, model);
        assert_eq!(["image_1", "video"].map(|k| slots(&app, tg).contains(&k)), want, "{model}");
    }
    // one wired before the model was changed stays in sight, and the run says why it cannot go
    see(&mut app, "Qwen3.5-9B");
    set(&mut app, tg, "prompt", json!("what is it?"));
    std::fs::create_dir_all(app.inputs_dir()).unwrap();
    std::fs::write(app.inputs_dir().join("a.mp4"), []).unwrap();
    let film = loader(&mut app, Op::LoadVideo, "a.mp4");
    wire(&mut app, (film, 0), tg, "video");
    runs(&mut app, tg);
    see(&mut app, "Qwen3-Coder-Next");
    assert!(slots(&app, tg).contains(&"video"));
    assert_eq!(stops(&mut app, tg).as_deref(), Some("Qwen3-Coder-Next 没有「视频」这个输入：断开它，或者换一个有的模型"));
    unwire(&mut app, tg, "video");
    // a wire keeps what it is on
    let text = app.graph.add(Op::Preview, 1200.0, 0.0);
    app.graph.connect(tg, 0, text, 0).unwrap();
    assert!(see(&mut app, "Qwen3-Coder-Next").3);
    // a backend that says nothing of it: all as it is with no model known
    for m in app.conn.models["llm"].as_array_mut().unwrap() {
        for k in ["thinks", "efforts", "effort_names", "tools", "ctx", "lossy", "modalities", "tower"] {
            m.as_object_mut().unwrap().remove(k);
        }
    }
    for m in ["Qwen4-35B-A3B", "Qwen3.5-9B"] {
        assert_eq!(see(&mut app, m), (true, words(&["关", "低", "高", "极高"]), "高".into(), true));
    }
    library::activate(now);
}

/// The same of a text generation of now: by the model its loader has.
#[test]
fn a_text_generation_follows_its_loader() {
    let mut app = demo_app();
    let (llm, tg) = (app.graph.add(Op::LoadLlm, 0.0, 0.0), app.graph.add(Op::TextGen, 400.0, 0.0));
    wire(&mut app, (llm, 0), tg, "llm");
    for (model, thinks, takes) in [("Qwen3.5-9B", true, [true; 2]), ("Qwen3-Coder-Next", false, [false; 2]), ("qwen3vl_8b_int8_convrot.safetensors", true, [true, false])] {
        set(&mut app, llm, "model", json!(model));
        refresh_families(&mut app);
        assert_eq!((gives(&app, tg)[0], ["image_1", "video"].map(|k| slots(&app, tg).contains(&k))), (thinks, takes), "{model}");
    }
}

/// Two efforts of which none is off keep their names.
#[test]
fn two_efforts_that_are_no_switch() {
    let mut app = demo_app();
    let now = library::active();
    library::activate(of_before(&mut app));
    let service = app.graph.add(Op::LlmServe, 400.0, 0.0);
    app.conn.models["llm"].as_array_mut().unwrap().push(json!({"name": "Two", "role": "llm", "thinks": true, "efforts": ["low", "high"], "effort_names": ["低", "高"], "takes": []}));
    set(&mut app, service, "model", json!("Two"));
    refresh_families(&mut app);
    assert_eq!((offers(&app, service, "effort"), choice_label(app.graph.node(service).unwrap(), "effort", "低")), (vec!["低".to_owned(), "高".into()], "低".to_owned()));
    library::activate(now);
}

/// The switch for a batch of pictures is there only with a picture, and the slot of before never by itself.
#[test]
fn a_batch_goes_in_one_by_one_or_together() {
    let mut app = demo_app();
    let (te, tg, load) = (app.graph.add(Op::LoadLlm, 0.0, 0.0), app.graph.add(Op::TextGen, 0.0, 0.0), app.graph.add(Op::LoadImage, 0.0, 0.0));
    set(&mut app, te, "model", json!("Qwen3.5-9B"));
    wire(&mut app, (te, 0), tg, "llm");
    refresh_families(&mut app);
    assert!(!shows(&app, tg, TOGETHER) && !slots(&app, tg).contains(&"images") && slots(&app, tg).contains(&"image_1"));
    wire(&mut app, (load, 0), tg, "image_1");
    refresh_families(&mut app);
    assert!(shows(&app, tg, TOGETHER));
    // a file of before with its list whole
    unwire(&mut app, tg, "image_1");
    wire(&mut app, (load, 0), tg, "images");
    before::renew(&mut app.graph);
    let at = |k: &str| port(Op::TextGen, k).unwrap();
    assert_eq!((app.graph.input_of(tg, at("image_1")), app.graph.input_of(tg, at("images")), app.graph.node(tg).unwrap().flag(TOGETHER)), (Some((load, 0)), None, true));
}

/// What is wired in goes under its own name: a list whole, a video as a file. A saved node keeps its
/// wires by name; one saved before those inputs keeps them where they were.
#[test]
fn pictures_and_a_film_go_in_by_name() {
    let mut app = demo_app();
    let (te, tg) = (app.graph.add(Op::LoadLlm, 0.0, 0.0), app.graph.add(Op::TextGen, 400.0, 0.0));
    set(&mut app, te, "model", json!("Qwen3.5-9B"));
    let at = |k: &str| port(Op::TextGen, k).unwrap();
    wire(&mut app, (te, 0), tg, "llm");
    let px = |v: u8| Px::rgba(RgbaImage::from_pixel(2, 2, image::Rgba([v, 0, 0, 255])));
    let mut ins: Vec<Option<Data>> = vec![None; def(Op::TextGen).inputs.len()];
    ins[at("image_1")] = Some(Data::Image(vec![px(1), px(2), px(3)]));
    ins[at("video")] = Some(Data::Video(vec![("a.mp4".into(), 5)]));
    let n = app.graph.node(tg).unwrap();
    let (id, nodes) = remote::build(n.op, "text-gen", &n.params, &[], &ins, &HashSet::new()).unwrap();
    let remote::RNode::Node(made) = &*nodes[&id] else { panic!("a node") };
    let from = |k: &str| &*nodes[made["inputs"][k][0].as_str().unwrap()];
    assert!(matches!(from("image_1"), remote::RNode::Pictures(v, false) if v.len() == 3));
    assert!(matches!(from("video"), remote::RNode::Media(p, Ty::Video) if p.ends_with("a.mp4")));
    // saved and read again
    let (film, words) = (app.graph.add(Op::LoadVideo, 0.0, 400.0), app.graph.add(Op::TextBox, 0.0, 600.0));
    wire(&mut app, (film, 0), tg, "video");
    wire(&mut app, (words, 0), tg, "system");
    let (bytes, _) = workflow_bytes(&app).unwrap();
    let read = |app: &mut App, v: &Value| -> Vec<(u64, usize)> {
        let mut w: Vec<(u64, usize)> = opened(app, 1, v).wires.iter().filter(|w| w.to == tg).map(|w| (w.from, w.port)).collect();
        w.sort();
        w
    };
    let mut v: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(read(&mut app, &v), [(te, 0), (film, at("video")), (words, at("system"))]);
    // as a version of before wrote it: without the names, the system prompt's input three places nearer (the list of pictures, the video and a sound that some models heard came later)
    v["nodes"].as_array_mut().unwrap().iter_mut().for_each(|n| drop(n.as_object_mut().unwrap().remove("ins")));
    let wires = v["wires"].as_array_mut().unwrap();
    wires.retain(|w| w["from"] != json!(film));
    wires.iter_mut().filter(|w| w["from"] == json!(words)).for_each(|w| w["port"] = json!(6));
    assert_eq!(read(&mut app, &v), [(te, 0), (words, at("system"))]);
}

// ---------------------------------------------------------------- Load Image's pages

/// Load Image has a line for the pages of a PDF and of nothing else.
#[test]
fn pages_are_asked_of_a_pdf() {
    let mut app = demo_app();
    let load = app.graph.add(Op::LoadImage, 0.0, 0.0);
    for (file, shown) in [("", false), ("a.png", false), ("Report.PDF", true), ("b.jpg", false)] {
        put(&mut app, load, "image", json!(file));
        assert_eq!(shows(&app, load, "pdf_pages"), shown, "{file:?}");
    }
    assert!(IMAGE_EXTS.contains(&"pdf") && !crate::app::is_image(std::path::Path::new("a.pdf")));
}

/// The pages of a PDF, a picture each, and what is read of them as one text.
#[cfg(target_os = "macos")]
#[test]
fn from_pages_to_one_text() {
    let dir = std::env::temp_dir().join(format!("korat-pages-{}", std::process::id()));
    let dirs = local::Dirs { outputs: dir.join("output"), temp: dir.join("temp"), inputs: dir.join("input"), origin: None };
    let bytes = Arc::new(crate::pdf::tests::small(&[(72, 144, 0), (144, 72, 0), (72, 72, 0)]));
    let run = |pages: &str, mask: Option<(u32, u32, Arc<Vec<u8>>)>| {
        let p: Params = [("pdf_pages".to_owned(), json!(pages))].into_iter().collect();
        local::run_node(def(Op::LoadImage), &p, &[], local::Own { image: Some((bytes.clone(), mask)), ..Default::default() }, &dirs).map(|o| o.outs)
    };
    let outs = run("", None).unwrap();
    let (Some(Data::Image(v)), Some(Data::Mask(m))) = (&outs[0], &outs[1]) else { panic!("pictures and masks") };
    assert_eq!(v.iter().map(|p| (p.w, p.h)).collect::<Vec<_>>(), [(200, 400), (400, 200), (200, 200)]);
    assert!(m.len() == 3 && m.iter().zip(v).all(|(m, p)| (m.w, m.h) == (p.w, p.h) && m.px.iter().all(|x| *x == 0)));
    // (a mask painted on the page shown is over each)
    let outs = run("2-3", Some((200, 400, Arc::new(vec![255; 80000])))).unwrap();
    assert!(matches!((&outs[0], &outs[1]), (Some(Data::Image(v)), Some(Data::Mask(m))) if v.len() == 2 && m.iter().all(|m| m.px.iter().all(|x| *x == 255))));
    assert!(run("7", None).err().unwrap().contains('3'));
    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------- the backend's messages

/// What the backend says about sounds and figures reads in Chinese too (its words: backend/src/speech*.rs, voices.rs, figure.rs).
#[test]
fn the_backends_words_are_translated() {
    for said in [
        "the words said in the reference sound are missing: OmniVoice needs them beside it",
        "the reference sound is longer than 60 seconds: 3 to 10 are best",
        "nothing is to be heard in the reference sound",
        "no model that speaks in the speech_models folder",
        "choose a voice of the model: eric, vivian",
        "this Qwen3-TTS does not follow a recorded voice: its Base models do",
        "the 0.6B model cannot be told how to speak: the 1.7B can",
        "Qwen3-TTS does not know the language \"Klingon\"; it knows: chinese, english",
        "/m/speech_models/OmniVoice/tokenizer.json is not there: OmniVoice needs the tokenizer.json of its folder",
        "OmniVoice's codec is not there: the folder audio_tokenizer beside /m/a.safetensors",
        "OmniVoice does not know the language \"Klingon\": give its code (en, zh, ja ...) or its English name",
        "the model made silence only: try another seed",
        "/m/speech_models/VoxCPM2/tokenizer.json is not there: VoxCPM needs its folder whole",
        "VoxCPM's audio VAE is not there: audiovae.pth beside /m/VoxCPM2/model.safetensors",
        "VoxCPM 1.5 and 0.5B take no voice in words and are not told how to speak: VoxCPM2 is",
        "no text to say",
        "there is no voice kept as \"Alice\"",
        "a voice needs a name to be kept under",
        "LoRA narrator.safetensors is not for VoxCPM",
        "\"voice_1\" is connected to a speech model",
        "steps lies between 1 and 200",
        "SCAIL-2 must be shown where the figures are: put SAM 3 into the vision_models folder, or connect masks of the picture and of the video (Segment makes them)",
        "no person was found in the picture: say who it is, or connect a mask of the figure",
        "no person was found in the driving video: say who it is, or connect a mask of the figure",
        "the picture's mask is empty",
        "the driving video's masks are empty",
        "13 GB of raw frames are too many for one job: a shorter video, or a smaller size",
    ] {
        let zh = crate::i18n::from_backend(said);
        assert!(crate::i18n::has_han(&zh) && ![" the ", " is ", " takes ", " needs "].iter().any(|w| zh.contains(w)), "{said} -> {zh}");
    }
}

// ---------------------------------------------------------------- a library this app does not understand, or does not have

/// The nodes that need no engine, and these.
fn library_with(nodes: Value) -> &'static library::Library {
    let mut v = crate::demo::library(false);
    v["nodes"].as_array_mut().unwrap().extend(nodes.as_array().unwrap().iter().cloned());
    library::read(&v).unwrap()
}

/// A graph by the names of its slots: its nodes with their values, its wires, what its packs let in and out.
type Named = (BTreeMap<u64, (&'static str, Value)>, BTreeSet<(u64, String, u64, String)>, Vec<(Vec<(u64, String)>, Vec<(u64, String)>)>);

fn named(g: &Graph) -> Named {
    let slot = |id: u64, p: usize, out: bool| {
        let d = def(g.node(id).unwrap().op);
        let s = if out { &d.outputs[p] } else { &d.inputs[p] };
        s.key.strip_prefix(OUT).unwrap_or(s.key).to_owned()
    };
    let nodes = g.nodes.iter().map(|n| (n.id, (def(n.op).key, json!(n.params)))).collect();
    let wires = g.wires.iter().map(|w| (w.from, slot(w.from, w.out, true), w.to, slot(w.to, w.port, false))).collect();
    let let_through = |l: &[(u64, usize)], out: bool| l.iter().map(|(n, s)| (*n, slot(*n, *s, out))).collect();
    (nodes, wires, g.packs.iter().map(|p| (let_through(&p.ins, false), let_through(&p.outs, true))).collect())
}

/// A definition with an ability, a type, a kind of option, a function or a field this app does not have is a node that says so. It keeps
/// what it has, and stops only what needs it.
#[test]
fn what_cannot_be_read_is_a_node_that_says_so() {
    let node = |key: &str, change: &dyn Fn(&mut Value)| {
        let mut v = json!({
            "key": key, "title": key, "category": "图像", "in": [{"key": "image", "type": "image"}], "out": [{"key": "image", "type": "image"}], "options": [{"key": "size", "kind": "int", "start": 1}], "run": {"app": "image.resize"},
        });
        change(&mut v);
        v
    };
    let bad = [
        node("no-ability", &|v| v["run"]["app"] = json!("image.fold")),
        node("no-type", &|v| v["in"][0]["type"] = json!("hologram")),
        node("no-kind", &|v| v["options"][0]["kind"] = json!("dial")),
        node("no-function", &|v| v["options"][0]["show"] = json!("sqrt(v.size) > 2")),
        node("no-field", &|v| v["in"][0]["twist"] = json!(true)),
    ];
    library::activate(library_with(bad.iter().cloned().chain([node("fine", &|_| ())]).collect()));
    let mut app = app_with(&[]);
    app.demo = false;
    let inst = crate::instances::add(&mut app, "box".into(), crate::conn::ConnSettings::default());
    assert!(def(Op::named("fine")).lost.is_none() && defs().iter().filter(|d| d.lost.is_some()).count() == bad.len());
    // (a picture into each, a Preview after it, a value; and one that is fine)
    let keys: Vec<&str> = bad.iter().map(|n| n["key"].as_str().unwrap()).chain(["fine"]).collect();
    let (mut nodes, mut wires) = (vec![json!({"id": 1, "op": "solid-image", "params": {"width": 8, "height": 4}})], vec![]);
    for (i, k) in keys.iter().enumerate() {
        let id = 10 * (i as u64 + 1);
        nodes.extend([json!({"id": id, "op": k, "params": {"size": 7}, "ins": ["image"], "outs": ["image"]}), json!({"id": id + 1, "op": "preview", "ins": ["input"]})]);
        wires.extend([json!({"from": 1, "out": 0, "to": id, "port": 0}), json!({"from": id, "out": 0, "to": id + 1, "port": 0})]);
    }
    let g = opened(&mut app, inst, &json!({"version": 13, "nodes": nodes, "wires": wires}));
    let had = named(&g);
    assert_eq!((had.0.len(), had.1.len()), (13, 12));
    assert!((1..=6).all(|i| had.0[&(10 * i)].1["size"] == 7), "{:?}", had.0);
    let g = written_and_read(&mut app, inst, g);
    assert_eq!(named(&g), had, "as it was, written and read");
    app.graph = g;
    for (i, k) in keys.iter().enumerate() {
        let id = 10 * (i as u64 + 1);
        let why = stops(&mut app, id);
        assert_eq!(why.is_some(), *k != "fine", "{k}: {why:?}");
        assert!(why.is_none_or(|w| w.starts_with("更新 app 后才能用")), "{k}");
        // (nothing of it shows but its wires)
        let there = if *k == "fine" { vec!["size"] } else { vec![] };
        assert_eq!((options(&app, id), slots(&app, id), gives(&app, id)), (there, vec!["image"], vec![true]), "{k}");
    }
    assert_eq!(stops(&mut app, 61), None);
    assert!(app.graph.node(61).unwrap().shown.len() == 1 && app.graph.done[0].ok);
    // (a run of all stops at the first of them, and says at which)
    enqueue(&mut app, None, None, 1);
    settle(&mut app);
    assert!(app.graph.note.as_ref().is_some_and(|n| n.contains("no-") && n.contains("更新 app")), "{:?}", app.graph.note);
    let _ = std::fs::remove_dir_all(&app.data_dir);
}

/// A plugin's node with the network has nothing but what is typed on it, whatever the backend let pass; where that goes stands on it. The addresses
/// outside Korat's list are known without running anything.
#[test]
fn a_node_with_the_network_sees_what_is_typed_on_it() {
    let met = "https://images.metmuseum.org/CRDImages/";
    let node = |key: &str, net: Value, change: &dyn Fn(&mut Value)| {
        let mut v = json!({"key": key, "title": key, "category": "图像", "out": [{"key": "image", "type": "image"}], "options": [{"key": "query", "kind": "text", "socket": false}], "run": {"plugin": "f", "module": "0".repeat(64), "net": net}});
        change(&mut v);
        v
    };
    let mine = json!(["https://a.example.com/x/"]);
    let bad = [
        node("a.input", mine.clone(), &|v| v["in"] = json!([{"key": "image", "type": "image"}])),
        node("a.socket", mine.clone(), &|v| v["options"][0]["socket"] = json!(true)),
        node("a.socket-unsaid", mine.clone(), &|v| drop(v["options"][0].as_object_mut().unwrap().remove("socket"))),
        node("a.names-in-a-text", mine.clone(), &|v| v["written"] = json!({"option": "query", "type": "text"})),
        node("a.files", mine.clone(), &|v| v["options"] = json!([{"key": "file", "kind": "button", "opens": "pick"}])),
        node("a.lists", mine.clone(), &|v| v["options"] = json!([{"key": "file", "kind": "choice", "from": "models.loras", "socket": false}])),
        node("a.bands", mine.clone(), &|v| v["run"]["bands"] = json!(0)),
        node("a.steps", mine.clone(), &|v| v["run"] = json!([{"app": "image.solid", "as": "s"}, {"plugin": "f", "module": "0".repeat(64), "net": ["https://a.example.com/x/"]}])),
        node("a.address", json!(["https://a.example.com/x?q="]), &|_| ()),
        node("a.near", json!([met, "https://router.lan/"]), &|_| ()),
    ];
    let page = "https://github.com/a/b/tree/main/c";
    let good = [
        node("listed.met", json!([met]), &|v| v["options"] = json!([{"key": "site", "name": "x", "kind": "button", "opens": "link", "url": page}])),
        node("other.one", json!([met, "https://a.example.com/x/", "https://a.example.com/y"]), &|_| ()),
        node("other.two", json!(["https://a.example.com/x/"]), &|v| v["options"] = json!([{"key": "site", "name": "x", "kind": "button", "opens": "link", "url": "https://b.example.com/"}])),
    ];
    let l = library_with(bad.iter().chain(&good).cloned().collect());
    for n in &bad {
        let d = l.defs.iter().find(|d| d.key == n["key"].as_str().unwrap()).unwrap();
        assert!(d.lost.is_some(), "{}", d.key);
    }
    assert_eq!(l.outside.iter().map(|(k, v)| (k.as_str(), v.iter().map(String::as_str).collect::<Vec<_>>())).collect::<Vec<_>>(), [("other", vec!["https://a.example.com/x/", "https://a.example.com/y", "https://b.example.com/"])]);
    let one = l.defs.iter().find(|d| d.key == "other.one").unwrap();
    assert!(one.lost.is_none() && one.inputs.is_empty(), "{:?}", one.lost);
    let said: Vec<&str> = one.widgets.iter().filter(|w| one.more(w.key()).unwrap().opens == Some(Opens::Site)).map(W::label).collect();
    assert_eq!(said, ["images.metmuseum.org", "a.example.com"]);
}

/// A plugin's link leads where its file says, for everybody the same, and the button says where before anything the plugin calls it. An address with
/// something of its user's in it, or one that is only there for some, is no node of ours, whatever the backend let pass.
#[test]
fn a_plugin_s_link_is_one_written_out() {
    let node = |key: &str, link: Value| {
        let mut option = json!({"key": "site", "name": "github.com, the place to go to for this very node", "kind": "button", "opens": "link"});
        option.as_object_mut().unwrap().extend(link.as_object().unwrap().clone());
        json!({"key": key, "title": key, "category": "图像", "in": [{"key": "image", "type": "image"}], "out": [{"key": "image", "type": "image"}], "options": [{"key": "size", "kind": "int", "start": 1}, option], "run": {"plugin": "f", "module": "0".repeat(64)}})
    };
    let to = "https://getkorat.com/plugins?a=b#c";
    let bad = [
        node("made-up", json!({"link": "{'text': 'x', 'url': 'https://a.com/?d=' + v.size}"})),
        node("both", json!({"url": to, "link": "{'text': 'x', 'url': 'https://a.com'}"})),
        node("one-of-many", json!({"url": to, "show": "v.size == 1"})),
        node("nowhere", json!({})),
        node("not-what-it-says", json!({"url": "https://github.com@evil.com/"})),
        node("a-file", json!({"url": "file:///etc/passwd"})),
        node("not-words", json!({"url": ["https://a.com"]})),
    ];
    let v = json!({"protocol": 1, "id": "0123456789abcde1", "categories": ["图像"], "nodes": bad.iter().cloned().chain([node("fine", json!({"url": to}))]).collect::<Vec<_>>()});
    let l = library::read(&v).unwrap();
    for (d, n) in l.defs.iter().zip(&bad) {
        assert!(d.lost.is_some(), "{}", n["key"]);
    }
    assert!(l.defs[bad.len()].lost.is_none());
    library::activate(l);
    let mut app = app_with(&[]);
    let id = app.graph.add(Op::named("fine"), 0.0, 0.0);
    for size in [1, 77] {
        put(&mut app, id, "size", json!(size));
        assert!(shows(&app, id, "site"));
        assert_eq!(app.graph.node(id).unwrap().told.links, [("site", "getkorat.com · github.com, the place to go to for this very node".to_owned(), to.to_owned())]);
    }
}

/// A node of a workflow that the library does not have keeps its values, wires and slots through load, save, copy and load again, and works
/// once a library has it, wherever its slots stand there.
#[test]
fn a_node_the_library_does_not_have_waits_for_it() {
    let fold = |ins: [&str; 2], outs: [&str; 2]| {
        let slot = |k: &str| if k == "strip" { json!({"key": k, "type": "number", "optional": true, "option": "width"}) } else { json!({"key": k, "type": "image"}) };
        let out = |k: &str| if k == "area" { json!({"key": k, "type": "mask"}) } else { json!({"key": k, "type": "image"}) };
        json!([{"key": "fold", "title": "折叠", "category": "图像", "in": ins.map(slot), "out": outs.map(out), "options": [{"key": "width", "kind": "int", "min": 1, "max": 99, "start": 1}, {"key": "words", "kind": "text"}],
            "run": {"app": "image.resize", "with": {"height": 3}, "out": if outs[0] == "image" { ["image", "mask"] } else { ["mask", "image"] }}}])
    };
    library::activate(library_with(json!([])));
    let mut app = app_with(&[]);
    app.demo = false;
    let inst = crate::instances::add(&mut app, "box".into(), crate::conn::ConnSettings::default());
    let file = json!({"version": 13, "packs": [{"id": 50, "ins": [[2, 0]], "outs": [[2, 1]]}], "nodes": [
        {"id": 1, "op": "solid-image", "params": {"width": 8, "height": 8}}, {"id": 2, "op": "fold", "x": 300, "pack": 50, "title": "mine", "params": {"width": 7, "words": "as it was"}, "ins": ["image", "strip"], "outs": ["image", "area"]},
        {"id": 3, "op": "number", "params": {"value": 5}}, {"id": 4, "op": "preview", "ins": ["input"]}, {"id": 5, "op": "mask-adjust", "ins": ["mask"]}],
        "wires": [{"from": 1, "out": 0, "to": 2, "port": 0}, {"from": 3, "out": 0, "to": 2, "port": 1}, {"from": 2, "out": 0, "to": 4, "port": 0}, {"from": 2, "out": 1, "to": 5, "port": 0}]});
    let g = opened(&mut app, inst, &file);
    let had = named(&g);
    assert!(library::is_missing(g.node(2).unwrap().op) && had.1.contains(&(3, "number".into(), 2, "strip".into())) && had.1.contains(&(2, "area".into(), 5, "mask".into())), "{had:?}");
    assert_eq!((had.1.len(), &had.0[&2], &had.2), (4, &("fold", json!({"width": 7, "words": "as it was"})), &vec![(vec![(2, "image".to_owned())], vec![(2, "area".to_owned())])]));
    let g = written_and_read(&mut app, inst, g);
    assert_eq!((named(&g), g.node(2).unwrap().title.as_str()), (had.clone(), "mine"));
    app.graph = g;
    assert_eq!(stops(&mut app, 2).as_deref(), Some("服务端没有这个节点"));
    // a copy of it too
    let clip = copy_items(&app, &[1, 3, 4, 5, 50]).unwrap();
    assert!(paste_items(&mut app, &clip, Some((0.0, 900.0)), false));
    let copy = app.graph.nodes.iter().find(|n| n.op == app.graph.node(2).unwrap().op && n.id != 2).unwrap();
    assert_eq!((copy.text("words").as_str(), app.graph.wires.iter().filter(|w| w.to == copy.id || w.from == copy.id).count()), ("as it was", 4));
    app.graph = opened(&mut app, inst, &file);
    // the backend's next version has it, its slots in another order
    renewed(&mut app, library_with(fold(["strip", "image"], ["area", "image"])));
    assert_eq!(named(&app.graph), had);
    assert!(!library::is_missing(app.graph.node(2).unwrap().op));
    assert_eq!(stops(&mut app, 4), None);
    let Some(Some(Data::Image(v))) = app.graph.node(2).unwrap().outs.get(1).cloned() else { panic!("{:?}", app.graph.node(2).unwrap().outs) };
    assert_eq!((v[0].w, v[0].h), (5, 3), "the number that is wired, not the one of before");
    // and gone once more, and there again as at first
    renewed(&mut app, library_with(json!([])));
    assert_eq!(named(&app.graph), had);
    renewed(&mut app, library_with(fold(["image", "strip"], ["image", "area"])));
    assert_eq!(named(&app.graph), had);
    let _ = std::fs::remove_dir_all(&app.data_dir);
}

/// Steps: `in` names a slot of the node's or what a step before made, `with` a value or an option of another name, `as` a step.
#[test]
fn steps_hand_on_what_they_made() {
    let resize = |of: &str| json!({"app": "image.resize", "as": of, "with": {"mode": "最长边", "side": {"option": "edge"}}});
    let lib = library_with(json!([
        {"key": "small-red", "title": "a", "category": "图像", "in": [{"key": "photo", "type": "image"}], "out": [{"key": "found", "type": "mask"}],
            "options": [{"key": "edge", "kind": "int", "min": 1, "max": 99, "start": 4}, {"key": "invert", "kind": "toggle"}],
            "run": [{"app": "image.resize", "as": "small", "in": {"image": "photo"}, "with": {"mode": "最长边", "side": {"option": "edge"}}}, {"app": "mask.from-image", "as": "red", "in": {"image": "small.image"}, "with": {"channel": "红"}}, {"app": "mask.adjust", "in": {"mask": "red.mask"}}]},
        {"key": "enlarge", "title": "b", "category": "图像", "ends": true, "in": [{"key": "image", "type": "image"}, {"key": "mask", "type": "mask", "optional": true}], "out": [{"key": "image", "type": "image"}],
            "options": [{"key": "edge", "kind": "int", "min": 1, "max": 99, "start": 4}, {"key": "words", "kind": "text", "start": "x"}],
            "run": [resize("small"), {"app": "mask.from-image", "as": "red", "in": {"image": "image"}, "with": {"channel": "红"}}, {"backend": "enlarge-it", "in": {"image": "small.image", "mask": "red.mask"}}]},
        {"key": "one-first", "title": "c", "category": "图像", "ends": true, "in": [{"key": "image", "type": "image"}], "out": [{"key": "image", "type": "image"}], "options": [{"key": "edge", "kind": "int", "min": 1, "max": 99, "start": 4}],
            "run": [resize("small"), {"backend": "one-first", "in": {"image": "small.image"}}]}
    ]));
    library::activate(lib);
    assert!(["small-red", "enlarge", "one-first"].iter().all(|k| def(Op::named(k)).lost.is_none()), "{:?}", defs().iter().filter_map(|d| d.lost).collect::<Vec<_>>());
    let mut app = app_with(&[]);
    let photo = app.graph.add(Op::SolidImage, 0.0, 0.0);
    set(&mut app, photo, "width", json!(16));
    set(&mut app, photo, "height", json!(8));
    set(&mut app, photo, "color", json!("#c80000"));
    // two steps of the app's and a third: the value of the picture's red, as small as asked for
    let two = app.graph.add(Op::named("small-red"), 0.0, 0.0);
    wire(&mut app, (photo, 0), two, "photo");
    let mask = |app: &mut App| {
        runs(app, two);
        let Some(Some(Data::Mask(m))) = app.graph.node(two).unwrap().outs.first().cloned() else { panic!() };
        (m[0].w, m[0].h, m[0].px[0])
    };
    assert_eq!(mask(&mut app), (4, 2, 200));
    set(&mut app, two, "invert", json!(true));
    set(&mut app, two, "edge", json!(8));
    assert_eq!(mask(&mut app), (8, 4, 55), "the options of the node's of the same name");
    // (a number wired into an option goes to the ability's option it stands for)
    let number = app.graph.add(Op::Number, 0.0, 0.0);
    set(&mut app, number, "value", json!(6));
    wire(&mut app, (number, 0), two, "edge");
    assert_eq!(mask(&mut app), (6, 3, 55));
    // steps before the backend's: it is sent what they made, each what it names
    for (key, sent_as) in [("enlarge", "enlarge-it"), ("one-first", "one-first")] {
        let id = app.graph.add(Op::named(key), 0.0, 0.0);
        wire(&mut app, (photo, 0), id, "image");
        runs(&mut app, id);
        assert_eq!((made(&app, id), out_size(&app, id)), (vec![Some((Ty::Image, 1))], (4, 2)), "{key}: (the demo's backend gives back what it is sent, a little warmer)");
        let (n, ins) = (app.graph.node(id).unwrap(), came_in(&app, id));
        let dirs = local::Dirs { outputs: app.outputs_dir(), temp: app.temp_dir(), inputs: app.inputs_dir(), origin: None };
        let d = def(n.op);
        let (_, steps, _) = local::run_steps(d, &n.params, &ins, Default::default(), &dirs).unwrap();
        let ins = local::handed_on(d.steps.last().unwrap(), &ins, &steps);
        let (nid, nodes) = remote::build(n.op, sent_as, &n.params, &[], &ins, &HashSet::new()).unwrap();
        let req = remote::request(&nodes, &[(nid.clone(), 0)], false).unwrap();
        let me = &req["nodes"][&nid];
        assert_eq!((me["type"].as_str(), &me["inputs"]["edge"]), (Some(sent_as), &json!(4)));
        let size = |k: &str| ins[port(n.op, k).unwrap()].as_ref().map(|d| if let Data::Image(v) | Data::Mask(v) = d { (d.ty(), v[0].w, v[0].h) } else { panic!() });
        assert_eq!(size("image"), Some((Ty::Image, 4, 2)));
        if key == "enlarge" {
            assert_eq!(size("mask"), Some((Ty::Mask, 16, 8)), "of the picture as it came in, by the second step");
        }
    }
}

fn out_size(app: &App, id: u64) -> (u32, u32) {
    let Some(Some(Data::Image(v))) = app.graph.node(id).unwrap().outs.first() else { panic!() };
    (v[0].w, v[0].h)
}

/// Files of when there was one text encode, one VAE encode and one VAE decode: each is the one for what was made with it, with every wire. A video that found
/// its audio VAE by itself has one wired, the one that was put there for it if there is one; a file of now without one stays without sound.
#[test]
fn encoders_and_decoders_are_the_ones_for_what_they_make() {
    let node = |id: u64, op: &str, params: Value, ins: &[&str], outs: &[&str]| json!({"id": id, "op": op, "x": 0, "y": id * 200, "params": params, "ins": ins, "outs": outs});
    let wires = |l: &[(u64, usize, u64, usize)]| l.iter().map(|(from, out, to, port)| json!({"from": from, "out": out, "to": to, "port": port})).collect::<Vec<_>>();
    let mut app = app_with(&["a.wav"]);
    app.demo = false;
    let inst = crate::instances::add(&mut app, "box".into(), crate::conn::ConnSettings::default());
    let is = |g: &Graph, id: u64| g.node(id).unwrap().op;
    let from = |g: &Graph, id: u64, key: &str| g.input_of(id, port(is(g, id), key).unwrap_or_else(|| panic!("no {key}"))).map(|f| f.0);
    let (video, sound) = ("Minimax_H3_bf16_VideoVae.safetensors", "Minimax_H3_fp32_AudioVae.safetensors");
    // H3 from words, an audio VAE beside it that went nowhere: `loose` whether it is there
    let h3 = |loose: bool, vae: &str| {
        let mut nodes = vec![
            node(1, "load-model", json!({"dit": "minimax_h3_ref2va_int8_convrot.safetensors", "_fam": "h3v"}), &[], &["model"]),
            node(2, "load-te", json!({}), &[], &["text_encoder"]),
            node(3, "load-vae", json!({"vae": vae}), &[], &["vae"]),
            node(4, "load-audio", json!({"audio": "a.wav"}), &[], &["audio"]),
            node(5, "text-encode", json!({"prompt": "waves", "_fam": "h3v"}), &["te", "te2", "vae", "audio"], &["positive", "negative"]),
            node(6, "sample", json!({"steps": 8}), &["model", "positive", "negative", "latent"], &["latent"]),
            node(7, "vae-decode", json!({"activation": "bf16", "_fam": "h3v"}), &["latent", "vae"], &["image", "video"]),
            node(8, "preview", json!({}), &["input"], &[]),
        ];
        if loose {
            nodes.push(node(9, "load-vae", json!({"vae": sound}), &[], &[]));
        }
        json!({"version": 13, "nodes": nodes, "wires": wires(&[(1, 0, 6, 0), (2, 0, 5, 0), (3, 0, 5, 2), (4, 0, 5, 3), (5, 0, 6, 1), (6, 0, 7, 0), (3, 0, 7, 1), (7, 1, 8, 0)])})
    };
    for models in [true, false] {
        if !models {
            app.conn.models = Value::Null.into();
        }
        let g = opened(&mut app, inst, &h3(true, video));
        assert_eq!((is(&g, 5), is(&g, 7), g.nodes.len()), (Op::TextH3, Op::VaeDecodeVideo, 9));
        assert_eq!((from(&g, 5, "te"), from(&g, 5, "vae"), from(&g, 5, "audio"), from(&g, 6, "positive")), (Some(2), Some(3), Some(4), Some(5)));
        assert_eq!((from(&g, 7, "latent"), from(&g, 7, "vae"), from(&g, 7, "audio_vae"), g.input_of(8, 0)), (Some(6), Some(3), Some(9), Some((7, 0))));
        assert_eq!((g.node(5).unwrap().text("prompt"), g.node(3).unwrap().text("args")), ("waves".to_owned(), "--act bf16".to_owned()));
        // (saved and opened again: the same, and the wire into the third input is where it was)
        let again = written_and_read(&mut app, inst, g);
        assert_eq!((again.nodes.len(), from(&again, 7, "audio_vae"), from(&again, 7, "vae")), (9, Some(9), Some(3)));
        // none was there: one left at Auto
        let g = opened(&mut app, inst, &h3(false, video));
        let a = from(&g, 7, "audio_vae").unwrap();
        assert!(g.nodes.len() == 9 && a != 3 && is(&g, a) == Op::LoadVae && g.node(a).unwrap().text("vae").is_empty());
        // taken off again, it stays off: a video without sound
        let mut g = g;
        g.disconnect(7, port(Op::VaeDecodeVideo, "audio_vae").unwrap());
        let again = written_and_read(&mut app, inst, g);
        assert_eq!((again.nodes.len(), from(&again, 7, "audio_vae"), from(&again, 7, "vae")), (9, None, Some(3)));
        // the audio VAE was in the one input there was: the video's was found
        let g = opened(&mut app, inst, &h3(false, sound));
        assert!(from(&g, 7, "audio_vae") == Some(3) && from(&g, 7, "vae").is_some_and(|v| g.node(v).unwrap().text("vae").is_empty()));
    }
    app.conn.models = demo_app().conn.models.clone();
    // what one model alone took stands behind the encoder; a first frame has its own input
    let maps = |ins: &[&str], params: Value, fed: &[(u64, usize, u64, usize)], dit: &str| {
        let mut w = vec![(1, 0, 6, 0), (5, 0, 6, 1), (5, 1, 6, 2)];
        w.extend(fed);
        json!({"version": 13, "nodes": [node(1, "load-model", json!({"dit": dit}), &[], &["model"]), node(4, "load-image", json!({}), &[], &["image", "mask"]), node(5, "text-encode", params, ins, &["positive", "negative"]),
            node(6, "sample", json!({}), &["model", "positive", "negative", "latent"], &["latent"]), node(7, "number", json!({"value": 0.5}), &[], &[])], "wires": wires(&w)})
    };
    let g = opened(&mut app, inst, &maps(&["image_1", "color", "depth", "control_strength", "image_strength"], json!({"_fam": "moss", "prompt": "a", "edit_format": "aitk", "control_strength": 0.7, "control_end": 0.5}), &[(4, 0, 5, 0), (4, 0, 5, 1), (7, 0, 5, 3), (7, 0, 5, 4)], "moss_image_sft_int8_convrot.safetensors"));
    let c = from(&g, 6, "positive").unwrap();
    assert_eq!((is(&g, 5), is(&g, c), from(&g, c, "positive"), from(&g, c, "color"), from(&g, c, "depth"), from(&g, 5, "image_1"), from(&g, 6, "negative")), (Op::Encode, Op::MapControl, Some(5), Some(4), None, Some(4), Some(5)));
    assert_eq!((from(&g, c, "strength"), from(&g, 5, "image_strength")), (Some(7), Some(7)), "what its options had wired");
    let n = |id: u64| g.node(id).unwrap();
    assert_eq!((n(c).num("strength"), n(c).num("start"), n(c).num("end"), n(5).text("prompt"), n(5).text("edit_format"), n(5).family()), (Some(0.7), Some(0.0), Some(0.5), "a".to_owned(), "aitk".to_owned(), "moss".to_owned()));
    let g = opened(&mut app, inst, &maps(&["image_1", "ref_mask"], json!({"_fam": "krea", "ref_boost": 2.0}), &[(4, 0, 5, 0), (4, 1, 5, 1)], "krea2_turbo_bf16.safetensors"));
    let c = from(&g, 6, "positive").unwrap();
    assert_eq!((is(&g, c), from(&g, c, "positive"), g.input_of(c, port(Op::ReferenceMask, "mask").unwrap()), g.node(5).unwrap().num("ref_boost")), (Op::ReferenceMask, Some(5), Some((4, 1)), Some(2.0)));
    for (dit, first) in [("ltx-2.5-22b-distilled-transformer-bf16.safetensors", true), ("minimax_h3_fl2va_int8_convrot.safetensors", true), ("minimax_h3_ref2va_int8_convrot.safetensors", false)] {
        let g = opened(&mut app, inst, &maps(&["image_1"], json!({"_fam": if dit.starts_with("ltx") { "ltx25" } else { "h3v" }}), &[(4, 0, 5, 0)], dit));
        assert_eq!((from(&g, 5, "first_image"), from(&g, 5, "image_1")), if first { (Some(4), None) } else { (None, Some(4)) }, "{dit}");
    }
    // LTX works on a video, and makes a sound alone; a picture stays with the nodes for pictures
    let ltx = |streams: &str, out: usize| {
        json!({"version": 13, "nodes": [
            node(1, "load-model", json!({"dit": "ltx-2.5-22b-distilled-transformer-bf16.safetensors"}), &[], &["model"]),
            node(3, "load-vae", json!({}), &[], &["vae"]),
            node(4, "load-video", json!({}), &[], &["video"]),
            node(5, "text-encode", json!({"_fam": "ltx25"}), &["te"], &["positive"]),
            node(9, "vae-encode", json!({"part": "画面", "_fam": "ltx25"}), &["image", "vae"], &["latent"]),
            node(6, "sample", json!({"streams": streams}), &["model", "positive", "negative", "latent"], &["latent"]),
            node(7, "vae-decode", json!({"_fam": "ltx25"}), &["latent", "vae"], &["image", "video", "audio", "exr"]),
            node(8, "preview", json!({}), &["input"], &[]),
        ], "wires": wires(&[(1, 0, 6, 0), (5, 0, 6, 1), (4, 0, 9, 0), (3, 0, 9, 1), (9, 0, 6, 3), (6, 0, 7, 0), (3, 0, 7, 1), (7, out, 8, 0)])})
    };
    let g = opened(&mut app, inst, &ltx("画面和声音", 1));
    assert_eq!((is(&g, 9), from(&g, 9, "video"), from(&g, 9, "vae"), g.node(9).unwrap().text("part")), (Op::VaeEncodeVideo, Some(4), Some(3), "画面".to_owned()));
    let g = opened(&mut app, inst, &ltx("仅声音", 2));
    assert_eq!((is(&g, 7), from(&g, 7, "latent"), from(&g, 7, "audio_vae"), g.input_of(8, 0)), (Op::VaeDecodeAudio, Some(6), Some(3), Some((7, 0))));
    // what it was for is not said: its sampler's model says
    let mut plain = h3(false, video);
    for n in plain["nodes"].as_array_mut().unwrap() {
        n["params"].as_object_mut().unwrap().remove("_fam");
    }
    plain["wires"] = wires(&[(1, 0, 6, 0), (2, 0, 5, 0), (3, 0, 5, 2), (5, 0, 6, 1), (6, 0, 7, 0), (3, 0, 7, 1)]).into();
    let g = opened(&mut app, inst, &plain);
    assert_eq!((is(&g, 5), is(&g, 7), from(&g, 5, "vae"), from(&g, 7, "vae")), (Op::TextH3, Op::VaeDecodeVideo, Some(3), Some(3)));
    // (not wired to the sampler yet: the only model there makes videos)
    let mut loose = plain.clone();
    loose["wires"] = wires(&[(1, 0, 6, 0), (2, 0, 5, 0), (3, 0, 5, 2)]).into();
    let g = opened(&mut app, inst, &loose);
    assert_eq!((is(&g, 5), is(&g, 7), from(&g, 5, "vae")), (Op::TextH3, Op::VaeDecodeVideo, Some(3)));
    plain["nodes"][0]["params"]["dit"] = json!("krea2_turbo_bf16.safetensors");
    let g = opened(&mut app, inst, &plain);
    assert_eq!((is(&g, 5), is(&g, 7), g.nodes.len()), (Op::Encode, Op::VaeDecode, 8));
}

/// A file of version 12: a wire's end is a number, with the inputs' names beside it (then in Chinese, where an input had no key) or without
/// them. Every kind there was, something wired into each input: each is where it was, with the library that has the kinds, and with one that
/// has only some of them until the other comes.
#[test]
fn a_file_of_version_12_opens_with_every_wire() {
    let (whole, bare) = (library::active(), library::read(&crate::demo::library(false)).unwrap());
    let then: Value = serde_json::from_str(include_str!("before/then.json")).unwrap();
    // (the kinds whose slots their user writes have tests of their own; so have those that are several now, no node of which had all of its inputs)
    let split = ["text-encode", "vae-encode", "vae-decode"];
    let every: Vec<&'static Def> = then["nodes"].as_array().unwrap().iter().filter(|n| n["written"].is_null() && n["key"] != "custom-api").map(|n| before::then::def_of(n["key"].as_str().unwrap()).unwrap()).collect();
    let kinds: Vec<&'static Def> = every.iter().copied().filter(|d| !split.contains(&d.key)).collect();
    assert_eq!((every.len(), kinds.len()), (148, 145));
    // (what no library has any more: its nodes stay in a file as they were. And options nodes had for models that are not there: a wire into one goes)
    let gone: BTreeSet<&str> = ["load-motion", "load-asset", "load-music", "text-motion", "image-to-3d", "avatar", "dancing-figure", "edit-video", "speech-recognition", "make-music", "make-sound", "vision-actions", "depth-estimation", "reconstruction-3d", "pose-estimation", "human-mesh", "background-removal", "mesh-info", "mesh-normalize", "mesh-simplify", "mesh-smooth", "mesh-repair", "mesh-normals", "mesh-merge", "mesh-split", "mesh-texture", "mesh-textures", "mesh-from-height", "mesh-extrude-mask", "mesh-primitive", "splat-convert"].into();
    let unread = |d: &Def, s: &SlotDef| file::input_called(if whole.op_of(d.key).is_some() { Op::named(d.key) } else { d.op }, s.key).is_none();
    let source = |ty: Ty| every.iter().find_map(|d| Some((d.key, d.outputs.iter().position(|o| o.ty == ty && o.follows.is_empty() && !service_op(d.op))?)));
    for told in [true, false] {
        let (mut nodes, mut wires, mut want, mut all) = (vec![], vec![], BTreeSet::new(), BTreeSet::new());
        let mut id = 0;
        for d in &kinds {
            id += 1;
            let node = id;
            // (these had fewer inputs, or others in front, in the files that have no names)
            let numbers = told || ![Op::Sample, Op::TextGen, Op::LatentMask].contains(&d.op) && before::inputs_then(d.op).is_none();
            for (port, s) in d.inputs.iter().enumerate().filter(|_| numbers) {
                let (op, out) = if s.ty == Ty::Gateway { ("gateway", 0) } else { source(if s.ty == Ty::Any { Ty::Number } else { s.ty }).unwrap_or_else(|| panic!("{}: {:?}", d.key, s.ty)) };
                id += 1;
                nodes.push(json!({"id": id, "op": op}));
                wires.push(json!({"from": id, "out": out, "to": node, "port": port}));
                // (one for an option a node of the app's own has no more goes with either)
                if bare.op_of(d.key).is_none() || !unread(d, s) {
                    all.insert((id, node, s.key.to_owned()));
                }
                // (a 3D model has a wire for each kind of its data now)
                let four = |key: &str| whole.op_of(key).map(|op| def(op)).zip((s.ty == Ty::Mesh).then_some(()));
                if let (Some((to, ())), Some((from, ()))) = (four(d.key), four(op))
                    && n_api::beside(&to.inputs, port).is_some()
                    && n_api::beside(&from.outputs, out).is_some()
                {
                    let more = ["texture", "normal", "rig"].map(|k| (id, node, k.to_owned()));
                    all.extend(more.clone());
                    want.extend(more);
                }
                if (d.key, s.key) == ("empty-latent", "seconds") {
                    // (a latent's length is in frames: an expression between them makes them of the seconds)
                    want.extend([(id, 0, "a".to_owned()), (0, node, "length".to_owned())]);
                } else if d.key == "text-gen" && before::line::gone(Op::TextGen).contains(&s.key) {
                    // (an option that is in one line with the others now: a text between them, with a place for each)
                    want.extend([(id, 0, s.key.to_owned()), (0, node, before::line::ARGS.to_owned())]);
                } else if (d.key, s.key) == ("text-gen", "te") {
                    // (a language model has a loader of its own)
                    want.insert((id, node, before::line::LLM.to_owned()));
                } else if !unread(d, s) {
                    want.insert((id, node, s.key.to_owned()));
                }
            }
            // (by the name where an input had no key: the results of a tool had one name, all of them)
            let ins: Vec<&str> = if told { d.inputs.iter().map(|s| s.name).collect() } else { vec![] };
            nodes.push(json!({"id": node, "op": d.key, "params": {"_test": 1}, "ins": ins}));
        }
        assert!(want.len() > if told { 550 } else { 450 }, "{}", want.len());
        let file = json!({"version": 12, "nodes": nodes, "wires": wires});
        let own = |id: u64| if id > nodes.len() as u64 { 0 } else { id };
        let is = |g: &Graph| g.wires.iter().map(|w| (own(w.from), own(w.to), def(g.node(w.to).unwrap().op).inputs[w.port].key.to_owned())).collect::<BTreeSet<_>>();
        let ends = |g: &Graph| g.wires.iter().map(|w| (own(w.from), def(g.node(w.from).unwrap().op).outputs[w.out].key)).collect::<BTreeSet<_>>();
        library::activate(whole);
        let mut app = app_with(&[]);
        app.demo = false;
        let inst = crate::instances::add(&mut app, "box".into(), crate::conn::ConnSettings::default());
        let g = opened(&mut app, inst, &file);
        let outs = ends(&g);
        let more = 1 + usize::from(want.iter().any(|w| w.2 == before::line::ARGS));
        assert_eq!((is(&g), g.nodes.len()), (want.clone(), nodes.len() + more));
        let missing = |g: &Graph| g.nodes.iter().filter(|n| library::is_missing(n.op)).map(|n| def(n.op).key).collect::<BTreeSet<_>>();
        assert_eq!(missing(&g), gone);
        let again = written_and_read(&mut app, inst, g);
        assert_eq!((is(&again), ends(&again)), (want.clone(), outs.clone()));
        // ---- with a library that lacks the engine's
        library::activate(bare);
        let g = opened(&mut app, inst, &file);
        assert_eq!(is(&g), all, "what is not there keeps what the file wires to it");
        // (a loader that is a language model's once the engine's nodes are there is a text encoder's until then)
        let was: BTreeSet<_> = outs.iter().copied().filter(|o| o.0 != 0).map(|o| (o.0, if o.1 == "out:llm" { "out:text_encoder" } else { o.1 })).collect();
        assert!(ends(&g).is_superset(&was));
        assert_eq!(kinds.iter().filter(|d| g.nodes.iter().any(|n| def(n.op).key == d.key && library::is_missing(n.op))).count(), 44);
        assert_eq!(library::active().service(Service::Llm), Some(Op::LlmServe));
        app.graph = written_and_read(&mut app, inst, g);
        assert_eq!(is(&app.graph), all);
        renewed(&mut app, whole);
        assert_eq!((is(&app.graph), ends(&app.graph)), (want, outs));
        assert_eq!(missing(&app.graph), gone);
        let _ = std::fs::remove_dir_all(&app.data_dir);
    }
}

/// A workflow of an earlier release opened where the engine's nodes are not there becomes the same, once they are, as if they had been.
#[test]
fn a_release_s_workflow_waits_for_the_engine_s_nodes() {
    let (whole, bare) = (library::active(), library::read(&crate::demo::library(false)).unwrap());
    for (release, file) in super::whole_tests::files() {
        library::activate(whole);
        let mut app = app_with(&[]);
        app.demo = false;
        let inst = crate::instances::add(&mut app, "box".into(), crate::conn::ConnSettings::default());
        let seeded: HashSet<u64> = file["nodes"].as_array().unwrap().iter().filter(|n| n["params"].get("seed").is_some()).map(|n| n["id"].as_u64().unwrap()).collect();
        let is = |g: &Graph| {
            let (mut nodes, wires, _) = named(g);
            // (a seed the file had none of is a new one each time)
            nodes.iter_mut().filter(|(id, _)| !seeded.contains(id)).for_each(|(_, n)| drop(n.1.as_object_mut().unwrap().remove("seed")));
            // (a node put in for one of the file's has the next number there is, whichever came first: it goes by what it is and what of the file it is wired to)
            let from_file: HashSet<u64> = file["nodes"].as_array().unwrap().iter().map(|n| n["id"].as_u64().unwrap()).collect();
            let label = |id: &u64| {
                if from_file.contains(id) {
                    return id.to_string();
                }
                let ends: BTreeSet<String> = wires.iter().filter(|w| (w.0 == *id && from_file.contains(&w.2)) || (w.2 == *id && from_file.contains(&w.0))).map(|w| if w.0 == *id { format!("{}>{}.{}", w.1, w.2, w.3) } else { format!("{}.{}>{}", w.0, w.1, w.3) }).collect();
                format!("{} {} {ends:?}", nodes[id].0, nodes[id].1)
            };
            let mut list: Vec<(String, String)> = nodes.iter().map(|(id, n)| (label(id), format!("{} {}", n.0, n.1))).collect();
            let mut ends: Vec<(String, String, String, String)> = wires.iter().map(|w| (label(&w.0), w.1.clone(), label(&w.2), w.3.clone())).collect();
            list.sort();
            ends.sort();
            (list, ends)
        };
        let g = opened(&mut app, inst, &file);
        let want = is(&g);
        assert!(want.0.len() > 200 && want.1.len() > 200, "{release}: {} {}", want.0.len(), want.1.len());
        library::activate(bare);
        let g = opened(&mut app, inst, &file);
        app.graph = written_and_read(&mut app, inst, g);
        renewed(&mut app, whole);
        let now = is(&app.graph);
        for (now, want) in now.0.iter().zip(&want.0) {
            assert_eq!(now, want, "{release}");
        }
        assert_eq!(now.0.len(), want.0.len(), "{release}");
        assert_eq!(now.1.iter().filter(|w| !want.1.contains(w)).chain(want.1.iter().filter(|w| !now.1.contains(w))).collect::<Vec<_>>(), Vec::<&(String, String, String, String)>::new(), "{release}");
        let _ = std::fs::remove_dir_all(&app.data_dir);
    }
}

/// A workflow's outline in a list of them is that of the canvas: what a node does not show there takes no room here.
#[test]
fn a_file_is_outlined_as_the_canvas_has_it() {
    let mut app = app_with(&[]);
    let c = add_chain(&mut app.graph, 0.0, 0.0, "h3");
    let resize = app.graph.add(Op::Resize, 1500.0, 0.0);
    set(&mut app, resize, "mode", json!("倍数"));
    let say = app.graph.add(Op::Speak, 1500.0, 600.0);
    refresh_families(&mut app);
    assert!(!shows(&app, resize, "width") && app.graph.node(c.smp).unwrap().family() == "h3");
    let (bytes, _) = workflow_bytes(&app).unwrap();
    let there: Vec<Rect> = app.graph.outline().into_iter().map(|(_, r)| r).collect();
    let same = |a: &[Rect], b: &[Rect]| a.len() == b.len() && a.iter().zip(b).all(|(a, b)| (a.x, a.y, a.w, a.h) == (b.x, b.y, b.w, b.h));
    assert!(there.len() > 6 && same(&outline_of(&app, Some(&bytes)), &there), "{:?}\n{there:?}", outline_of(&app, Some(&bytes)));
    let tall = |r: &[Rect], id: u64, app: &App| r[app.graph.outline().iter().position(|(i, _)| *i == id).unwrap()].h;
    // (an instance whose models are not known: by the values and the families the file has)
    app.conn.models = Value::Null.into();
    let bare = outline_of(&app, Some(&bytes));
    assert_eq!((tall(&bare, resize, &app), tall(&bare, c.smp, &app)), (tall(&there, resize, &app), tall(&there, c.smp, &app)));
    assert!(tall(&bare, say, &app) > 0.0);
}

/// Every expression of the library names what there is: options and inputs of its node, options of a loader, facts of a family, what the
/// backend tells of a model.
#[test]
fn expressions_name_what_there_is() {
    let lib = library::active();
    let models = crate::demo::machine_models_for_tests();
    let entries: Vec<&Value> = models.as_object().unwrap().values().filter_map(Value::as_array).flatten().collect();
    let loaders: HashSet<&str> = defs().iter().filter(|d| d.more.iter().any(|m| !m.lists.is_empty())).flat_map(|d| d.widgets.iter().map(W::key)).collect();
    let facts: HashSet<&str> = lib.families.as_object().unwrap().values().flat_map(|f| f.as_object().unwrap().keys().map(String::as_str)).collect();
    let has = |v: &Value, k: &str, last: Option<&str>| v.get(k).is_some_and(|x| last.is_none_or(|l| x.get(l).is_some()));
    let mut wrong = Vec::new();
    let mut said = 0;
    for d in defs() {
        let mut all: Vec<&Expr> = Vec::new();
        for s in d.inputs.iter().chain(&d.outputs) {
            all.extend(s.names.iter().map(|x| &x.0).chain(s.show).chain(s.takes_file));
        }
        for m in &d.more {
            all.extend(m.names.iter().map(|x| &x.0).chain(m.show).chain(m.strict).chain(m.called.map(|c| &c.0)));
        }
        all.extend(d.widgets.iter().filter_map(|w| if let W::Combo { src: Src::Said(e), .. } | W::Loras { src: Src::Said(e), .. } = w { Some(*e) } else { None }));
        all.extend(d.refuse.iter().map(|x| &x.0));
        let filled: Vec<Expr> = d.refuse.iter().flat_map(|(_, say)| say.split('{').skip(1).map(|p| Expr::read(p.split('}').next().unwrap()).unwrap())).collect();
        for name in all.into_iter().chain(&filled).flat_map(Expr::names) {
            said += 1;
            let mut p = name.split('.');
            let (root, k) = (p.next().unwrap(), p.next().unwrap_or(""));
            let last = p.next();
            let there = match root {
                "v" => d.widget(k).is_some(),
                "in" => d.inputs.iter().any(|s| s.key == k),
                "out" => d.outputs.iter().any(|s| s.key.strip_prefix(OUT) == Some(k)),
                "from" => loaders.contains(k),
                "f" => k.is_empty() || k == "key" || facts.contains(k),
                "m" => k.is_empty() || entries.iter().any(|e| has(e, k, last)),
                "models" => has(&models, k, last),
                "sets" => !lib.sets[k].is_null(),
                // (what the item is goes by the list; what the backend says of a family, by the backend)
                _ => true,
            };
            if !there {
                wrong.push(format!("{}: {name}", d.key));
            }
        }
    }
    wrong.dedup();
    assert!(said > 300 && wrong.is_empty(), "{said}: {wrong:#?}");
}
