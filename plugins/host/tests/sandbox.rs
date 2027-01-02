//! Plugins at work, and plugins that try to do harm.
#![cfg(feature = "run")]

use std::sync::Arc;
use std::time::{Duration, Instant};

use korat_plugin_host::{Answer, Ask, Audio, Call, Finds, Given, Net, Pixels, Place, Plugin, Task, Value, Works, id_of, read};
use serde_json::json;

fn ask(wasm: &[u8], t: &Task) -> Result<Vec<Given>, String> {
    Plugin::load(wasm, &id_of(wasm))?.run(t, &|| false)
}

/// A module by hand: `body` is what its one function does; what it returns is the answer (place << 32 | length).
fn made(memory: &str, data: &str, body: &str) -> Vec<u8> {
    wat::parse_str(format!(
        r#"(module (memory (export "memory") {memory}) (data (i32.const 64) "{}") (global $at (mut i32) (i32.const 32768))
        (func (export "korat_abi") (result i32) (i32.const 1))
        (func (export "korat_alloc") (param i32 i32) (result i32) (local i32) (local.set 2 (global.get $at)) (global.set $at (i32.add (global.get $at) (i32.add (local.get 0) (i32.const 64)))) (local.get 2))
        (func (export "korat_call") (param i32 i32) (result i64) {body}))"#,
        data.replace('\\', "\\\\").replace('"', "\\22")
    ))
    .unwrap()
}

fn answers(text: &str) -> Vec<u8> {
    made("4", text, &format!("(i64.const {})", (64u64 << 32 | text.len() as u64) as i64))
}

fn once() -> Task {
    Task { node: "x".into(), calls: vec![Call::default()], ..Task::default() }
}

fn picture(w: u32, h: u32) -> Pixels {
    Pixels { w, h, px: Arc::new((0..w as usize * h as usize * 4).map(|i| (i.wrapping_mul(2_654_435_761) >> 11) as u8).collect()) }
}

fn grain(bands: Option<u32>, pictures: Vec<Pixels>) -> Task {
    let options = json!({"strength": 0.4, "size": 2, "grey": false, "seed": 7}).as_object().unwrap().clone();
    Task { node: "grain".into(), bands, calls: pictures.into_iter().map(|p| Call { options: options.clone(), inputs: [("image".to_owned(), vec![Value::Image(p)])].into(), ..Call::default() }).collect(), ..Task::default() }
}

/// The example as it lies built beside its source; `KORAT_EXAMPLE` names another build.
fn example() -> Vec<u8> {
    let at = std::env::var("KORAT_EXAMPLE").unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/../examples/film-grain/film_grain.wasm").into());
    std::fs::read(&at).unwrap_or_else(|e| panic!("{at}: {e}"))
}

#[test]
fn the_example_does_its_work_the_same_in_any_number_of_bands() {
    let wasm = example();
    assert_eq!(read(&wasm).unwrap().says["name"], "film-grain");
    let pictures = || vec![picture(640, 1000), picture(33, 65), picture(1, 1), picture(2000, 40)];
    let whole = ask(&wasm, &grain(None, pictures())).unwrap();
    assert_eq!(whole, ask(&wasm, &grain(Some(0), pictures())).unwrap());
    assert_eq!(whole[..1], ask(&wasm, &grain(Some(5), vec![picture(640, 1000)])).unwrap()[..]);
    let Value::Image(first) = &whole[0]["image"][0] else { panic!() };
    assert!(first.w == 640 && first.h == 1000 && *first.px != *picture(640, 1000).px);
    // texts and numbers, given by a list; a node it has not
    let t = Task { node: "sentences".into(), calls: vec![Call { inputs: [("text".to_owned(), vec![Value::Text("喵。喵！".into())])].into(), ..Call::default() }], ..Task::default() };
    assert_eq!(ask(&wasm, &t).unwrap()[0], [("sentences".to_owned(), vec![Value::Text("喵。".into()), Value::Text("喵！".into())]), ("count".to_owned(), vec![Value::Number(2.0)])].into());
    assert!(ask(&wasm, &once()).unwrap_err().contains("no function for x"));
    // an option left out: its words, and the next run is served all the same
    let mut bad = grain(None, vec![picture(4, 4)]);
    bad.calls[0].options.remove("strength");
    assert_eq!(ask(&wasm, &bad).unwrap_err(), "strength: no number");
    assert!(ask(&wasm, &grain(None, vec![picture(4, 4)])).is_ok());
}

/// A plugin gets what comes into its node: whatever else it asks for keeps it from starting.
#[test]
fn nothing_can_be_asked_of_the_system() {
    for (import, name) in [
        (r#"(import "wasi_snapshot_preview1" "fd_write" (func (param i32 i32 i32 i32) (result i32)))"#, "fd_write"),
        (r#"(import "env" "system" (func (param i32) (result i32)))"#, "system"),
        (r#"(import "korat" "create" (func (param i32 i32) (result i32)))"#, "create"),
        // (another machine, by any name: there is no such thing here)
        (r#"(import "wasi_snapshot_preview1" "sock_send" (func (param i32 i32 i32 i32 i32) (result i32)))"#, "sock_send"),
        (r#"(import "korat" "connect" (func (param i32 i32) (result i32)))"#, "connect"),
        (r#"(import "korat" "send" (func (param i32 i32) (result i32)))"#, "send"),
        // (words, which would leave by a log)
        (r#"(import "korat" "log" (func (param i32 i32)))"#, "log"),
        (r#"(import "korat" "read" (memory 1))"#, "read"),
        (r#"(import "korat" "size" (global i32))"#, "size"),
    ] {
        let wasm = wat::parse_str(format!(r#"(module {import} (func (export "korat_abi") (result i32) (i32.const 1)))"#)).unwrap();
        let e = ask(&wasm, &once()).unwrap_err();
        assert!(e.contains(name) && e.contains("does not have"), "{e}");
    }
    // a file that is not the one the library names
    let wasm = answers("{}");
    let e = Plugin::load(&wasm, &id_of(b"another")).err().unwrap();
    assert!(e.contains("not what it was"), "{e}");
    let old = wat::parse_str(r#"(module (memory (export "memory") 1) (func (export "korat_abi") (result i32) (i32.const 9)))"#).unwrap();
    assert!(ask(&old, &once()).unwrap_err().contains("version 9"));
}

/// What a plugin answers is taken for what it is: nothing outside its memory is read, nothing false is believed.
#[test]
fn lies_are_not_believed() {
    let out = |v: &str| answers(&format!(r#"{{"out":{{"a":[{v}]}}}}"#));
    assert_eq!(ask(&out(r#""fine""#), &once()).unwrap()[0]["a"], [Value::Text("fine".into())]);
    for lie in [
        // places and lengths outside its memory, and sums that wrap
        r#"{"image":[2,2],"ptr":4294967290,"len":16}"#, r#"{"image":[2,2],"ptr":18446744073709551615,"len":16}"#, r#"{"image":[256,256],"ptr":262143,"len":262144}"#,
        // sizes that are none, or not those of the bytes
        r#"{"image":[2,2],"ptr":0,"len":15}"#, r#"{"image":[0,0],"ptr":0,"len":0}"#, r#"{"image":[4294967296,4294967296],"ptr":0,"len":0}"#, r#"{"image":[-1,2],"ptr":0,"len":8}"#,
        r#"{"mask":[65537,1],"ptr":0,"len":65537}"#, r#"{"audio":[48000,0],"ptr":0,"len":0}"#, r#"{"audio":[48000,3],"ptr":0,"len":16}"#,
        // names of files that lead elsewhere
        r#"{"file":"../../x","ptr":0,"len":1}"#, r#"{"file":"","ptr":0,"len":1}"#, r#"{"file":"app/x","ptr":0,"len":1}"#, r#"{"file":"PNG","ptr":0,"len":1}"#,
        r#"{"ptr":0,"len":1}"#, r#"{"image":[2,2],"len":16}"#, "null", "[1]", "1e999",
    ] {
        let r = ask(&out(lie), &once());
        assert!(r.is_err(), "{lie}: {r:?}");
    }
    // an answer that is none, or lies outside its memory
    for answer in ["(i64.const -1)", "(i64.const 0)", "(i64.const 0x7fffffff7fffffff)"] {
        assert!(ask(&made("1", "", answer), &once()).is_err(), "{answer}");
    }
    // (a place its answer names in the file of answers is not its own to say)
    let r = ask(&out(r#"{"image":[2,2],"ptr":0,"len":16,"at":99999}"#), &once()).unwrap();
    assert!(matches!(&r[0]["a"][0], Value::Image(p) if p.px.len() == 16));
    let long = ask(&answers(&format!(r#"{{"error":"{}"}}"#, "x".repeat(5000))), &once()).unwrap_err();
    assert_eq!(long.len(), 500);
}

/// A plugin that gives up says why; Korat asks for that when the call is over, and takes no more of it than fits a notice.
#[test]
fn why_it_gave_up_is_asked_afterwards() {
    let said = |place: i64| {
        ask(&wat::parse_str(format!(r#"(module (memory (export "memory") 1) (data (i32.const 64) "it broke") (func (export "korat_abi") (result i32) (i32.const 1)) (func (export "korat_alloc") (param i32 i32) (result i32) (i32.const 4096))
            (func (export "korat_why") (result i64) (i64.const {place})) (func (export "korat_call") (param i32 i32) (result i64) (unreachable)))"#)).unwrap(), &once()).unwrap_err()
    };
    assert_eq!(said(64 << 32 | 8), "it broke");
    // (of a place outside its memory, or none at all: what the sandbox knows)
    for place in [0, -1, 0xffff_0000 << 32 | 8] {
        assert!(said(place).contains("unreachable"), "{place}");
    }
}

/// What it takes too much of is kept from it, and it can be stopped wherever it is.
#[test]
fn too_much_is_too_much() {
    let grows = made("1", "", "(loop $l (br_if $l (i32.ne (memory.grow (i32.const 1024)) (i32.const -1)))) (unreachable)");
    assert!(ask(&grows, &once()).is_err());
    assert!(ask(&made("1", "", "(call 2 (i32.const 0) (i32.const 0))"), &once()).unwrap_err().contains("stack"));
    assert!(ask(&made("1", "", "(i64.store (i32.const -8) (i64.const 1)) (i64.const 0)"), &once()).unwrap_err().contains("memory"));
    // for ever: until it is stopped, on every core at once; and what runs beside it goes on
    let (t, ends) = (Instant::now(), Task { calls: vec![Call::default(); 40], ..once() });
    let beside = std::thread::spawn(|| ask(&example(), &grain(Some(0), vec![picture(2000, 3000)])).is_ok());
    let wasm = made("1", "", "(loop $l (br $l)) (unreachable)");
    let e = Plugin::load(&wasm, &id_of(&wasm)).unwrap().run(&ends, &|| t.elapsed() > Duration::from_millis(300)).unwrap_err();
    assert!(e == "stopped" && t.elapsed() < Duration::from_secs(3), "{e}");
    assert!(beside.join().unwrap());
}

/// The folders there are, a file in them, and nothing else: whatever a plugin asks for, what it gets was found by its place's name.
#[test]
fn a_plugin_reads_in_its_folders_alone() {
    let dir = std::env::temp_dir().join(format!("korat-plugin-folders-{}", std::process::id()));
    std::fs::create_dir_all(dir.join("own/deep")).unwrap();
    std::fs::write(dir.join("own/deep/weights"), (0..100_000u32).flat_map(u32::to_le_bytes).collect::<Vec<u8>>()).unwrap();
    std::fs::write(dir.join("secret"), "x").unwrap();
    let own = dir.join("own");
    let picked = dir.join("secret");
    let finds = Finds { whose: String::new(), file: Some(Arc::new(move |p| match p {
        Place::Own(name) => Some(own.join(name)),
        Place::Picked("one") => Some(picked.clone()),
        _ => None,
    })), list: None };
    // opens `path`, reads(place, to, length), and tells whether that gave `right` ("open": what opening gave)
    let does = |path: &str, call: &str, right: i64| {
        let body = format!(r#"(local $f i32) (local.set $f (call $open (i32.const 200) (i32.const {}))) (i32.store8 (i32.const 77) (i32.add (i32.const 48) (i64.eq {call} (i64.const {right})))) (i64.const {})"#, path.len(), 64u64 << 32 | 17);
        let text = format!(
            r#"(module (import "korat" "open" (func $open (param i32 i32) (result i32))) (import "korat" "read" (func $read (param i32 i64 i32 i32) (result i64))) (memory (export "memory") 4) (data (i32.const 64) "{{\22out\22:{{\22a\22:[0]}}}}") (data (i32.const 200) "{}")
            (func (export "korat_abi") (result i32) (i32.const 1)) (func (export "korat_alloc") (param i32 i32) (result i32) (i32.const 4096)) (func (export "korat_call") (param i32 i32) (result i64) {body}))"#,
            path.replace('\\', "\\\\")
        );
        ask(&wat::parse_str(text).unwrap(), &Task { finds: finds.clone(), ..once() }).unwrap()[0]["a"] == [Value::Number(1.0)]
    };
    let open = "(i64.extend_i32_s (local.get $f))";
    let read = |at: i64, to: i64, len: i64| format!("(call $read (local.get $f) (i64.const {at}) (i32.const {to}) (i32.const {len}))");
    let there = "own/deep/weights";
    assert!(does(there, open, 0) && does("picked/one", open, 0));
    assert!(does(there, &read(0, 8192, 1000), 1000) && does(there, &read(399_990, 8192, 1000), 10) && does(there, &read(400_000, 8192, 1000), 0));
    // into memory it does not have; a file it did not open
    assert!(does(there, &read(0, 262_140, 10), -1) && does(there, &read(0, -8, 4), -1) && does(there, &read(0, 0, -1), -1));
    assert!(does(there, "(call $read (i32.const 1) (i64.const 0) (i32.const 8192) (i32.const 1))", -1));
    // out of its folders, by any way there is; a folder; a place there is not
    let whole = dir.join("secret").display().to_string();
    for bad in ["own/../secret", "own/deep/../../secret", "own/./deep/weights", "own//deep/weights", "own/deep", "own/", "own", "../secret", &whole, "/etc/passwd", "own/deep/weights/", "own\\deep\\weights", "picked/two", "picked/one/x", "inputs/secret", "models/loras/x", "file:///etc/passwd", "~/.ssh/id_rsa", ""] {
        assert!(does(bad, open, -1), "{bad}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// What leaves is data of its kind: no file, whatever it calls itself, and no signs in a text that something else might obey.
#[test]
fn only_plain_data_leaves() {
    let out = |v: &str| ask(&answers(&format!(r#"{{"out":{{"a":[{v}]}}}}"#)), &once());
    for ending in ["png", "mp4", "sh", "app", "exe", "html"] {
        let e = out(&format!(r#"{{"file":"{ending}","ptr":0,"len":1}}"#)).unwrap_err();
        assert!(e.contains("files are Korat's to write"), "{e}");
    }
    // (signs that are none, as JSON writes them)
    assert_eq!(out(r#""a\u001b]8;;x\u0007b\u202ec\nd""#).unwrap()[0]["a"], [Value::Text("a]8;;xbc\nd".into())]);
}

/// One call knows nothing of another: not what another node, picture or run had in memory.
#[test]
fn nothing_is_left_from_one_call_to_the_next() {
    // counts in its memory how often it was called, and answers "0" or "1"
    let body = r#"(i32.store8 (i32.const 72) (i32.add (i32.const 48) (i32.ne (i32.load (i32.const 1024)) (i32.const 0)))) (i32.store (i32.const 1024) (i32.const 1)) (i64.const 274877906957)"#;
    let wasm = made("4", r#"{"out":{"a":[0]}}"#, &body.replace("72", "77").replace("274877906957", &(64u64 << 32 | 17).to_string()));
    let t = Task { calls: vec![Call::default(); 40], ..once() };
    for _ in 0..3 {
        assert!(ask(&wasm, &t).unwrap().iter().all(|g| g["a"] == [Value::Number(0.0)]));
    }
}

/// A module that asks the network for `url` (with a body of `kind`, 0 for none) as often as `times`, and gives the answer to its last, or why there was none.
fn asking(url: &str, kind: u32, times: u32) -> Vec<u8> {
    let imports = r#"(import "korat" "net_ask" (func $ask (param i32 i32 i32 i32 i32) (result i64))) (import "korat" "take" (func $take (param i32 i32) (result i32))) (import "korat" "error" (func $why (param i32 i32) (result i32))) (import "korat" "gpu_open" (func $gpu (result i32)))"#;
    let body = format!(r#"(local $r i64) (local $n i32) (local $i i32)
        (loop $again
            (local.set $r (call $ask (i32.const 1024) (i32.const {}) (i32.const {kind}) (i32.const 64) (i32.const 2)))
            (br_if $again (i32.lt_u (local.tee $i (i32.add (local.get $i) (i32.const 1))) (i32.const {times}))))
        (local.set $n (if (result i32) (i64.lt_s (local.get $r) (i64.const 0)) (then (call $why (i32.const 8202) (i32.const 4000))) (else (call $take (i32.const 8202) (i32.const 4000)))))
        (memory.copy (i32.const 8192) (i32.const 64) (i32.const 10))
        (memory.copy (i32.add (i32.const 8202) (local.get $n)) (i32.const 80) (i32.const 3))
        (i64.or (i64.shl (i64.const 8192) (i64.const 32)) (i64.extend_i32_u (i32.add (local.get $n) (i32.const 13))))"#, url.len());
    let text = String::from_utf8(wat_of(imports, &format!(r#"(data (i32.const 1024) "{url}")"#), &body)).unwrap();
    wat::parse_str(text).unwrap()
}

/// `made`, as text, with more in front of it: the answer `{"out":{"t":["…"]}}` is too much to put together by hand, so the module gives an error, which is any text.
fn wat_of(imports: &str, more: &str, body: &str) -> Vec<u8> {
    format!(
        r#"(module {imports} (memory (export "memory") 4) (data (i32.const 64) "{{\22error\22:\22") (data (i32.const 80) "\22}} ") {more} (global $at (mut i32) (i32.const 32768))
        (func (export "korat_abi") (result i32) (i32.const 1))
        (func (export "korat_alloc") (param i32 i32) (result i32) (local i32) (local.set 2 (global.get $at)) (global.set $at (i32.add (global.get $at) (i32.add (local.get 0) (i32.const 64)))) (local.get 2))
        (func (export "korat_call") (param i32 i32) (result i64) {body}))"#
    )
    .into_bytes()
}

/// A function has the network or data. One that has the network asks the addresses its definition names, with nothing of its user's at hand; every other
/// asks in vain.
#[test]
fn a_function_has_data_or_the_network() {
    let asked = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
    let net = |to: &[&str]| {
        let seen = asked.clone();
        let ask = move |a: Ask| {
            seen.lock().unwrap().push(format!("{}{}", a.url, a.body.map_or(String::new(), |b| format!(" {} {}", b.0, b.1.len()))));
            Ok(Answer { status: 200, body: b"it came".to_vec() })
        };
        Net { to: to.iter().map(|s| (*s).to_owned()).collect(), ask: Some(Arc::new(ask)) }
    };
    let says = |wasm: &[u8], net: Net| ask(wasm, &Task { net, ..once() }).unwrap_err();
    let (mine, met) = ("https://a.example.com/x/", "https://images.metmuseum.org/CRDImages/");
    // what is named
    assert_eq!(says(&asking("https://a.example.com/x/1?q=2", 0, 1), net(&[met, mine])), "it came");
    assert_eq!(says(&asking("https://a.example.com/x/1", 2, 1), net(&[mine])), "it came");
    assert_eq!(says(&asking("https://images.metmuseum.org/CRDImages/a.jpg", 0, 1), net(&[met])), "it came");
    assert_eq!(std::mem::take(&mut *asked.lock().unwrap()), ["https://a.example.com/x/1?q=2", "https://a.example.com/x/1 application/x-www-form-urlencoded 2", "https://images.metmuseum.org/CRDImages/a.jpg"]);
    // what is not; a body for the list; no kind; too often
    for url in ["https://b.example.com/x/1", "https://a.example.com/x/../y", "https://a.example.com/x/%2e%2e/y", "http://a.example.com/x/1", "https://a.example.com/y", "file:///etc/passwd", ""] {
        assert!(says(&asking(url, 0, 1), net(&[mine])).contains("none of those"), "{url}");
    }
    assert!(says(&asking("https://images.metmuseum.org/CRDImages/a.jpg", 1, 1), net(&[met])).contains("asked with GET"));
    assert!(says(&asking("https://a.example.com/x/1", 9, 1), net(&[mine])).contains("no kind"));
    assert!(asked.lock().unwrap().is_empty());
    assert!(says(&asking("https://a.example.com/x/1", 0, 300), net(&[mine])).contains("more than 256"));
    assert_eq!(asked.lock().unwrap().len(), 256);
    // without the network: nobody there to ask, whatever is named
    let none = || Net { to: vec![mine.into()], ask: None };
    assert!(says(&asking("https://a.example.com/x/1", 0, 1), none()).contains("has no network"));
    // both: not run at all
    let with = |t: Task| ask(&asking("https://a.example.com/x/1", 0, 1), &t).unwrap_err();
    asked.lock().unwrap().clear();
    let input = Call { inputs: [("text".to_owned(), vec![Value::Text("mine".into())])].into(), ..Call::default() };
    for t in [Task { net: net(&[mine]), calls: vec![Call::default(), input], ..once() }, Task { net: net(&[mine]), finds: Finds { whose: String::new(), file: Some(Arc::new(|_| None)), list: None }, ..once() }, Task { net: net(&[mine]), finds: Finds { whose: String::new(), file: None, list: Some(Arc::new(|_| None)) }, ..once() }, Task { net: net(&[mine]), bands: Some(0), ..once() }] {
        assert!(with(t).contains("no inputs and no files"));
    }
    let gpu = r#"(import "korat" "gpu_open" (func $gpu (result i32)))"#;
    let opens = wat::parse_str(String::from_utf8(wat_of(gpu, "", "(memory.copy (i32.const 74) (i32.const 80) (i32.const 3)) (i32.store8 (i32.const 74) (i32.add (i32.const 48) (call $gpu))) (i32.store8 (i32.const 75) (i32.const 34)) (i32.store8 (i32.const 76) (i32.const 125)) (i64.const 274877906957)")).unwrap()).unwrap();
    assert_eq!(says(&opens, net(&[mine])), "0", "the card opens for a function with the network");
    assert!(asked.lock().unwrap().is_empty());
}

/// What a plugin has to make first lies ready from its second call on, in memory that has grown for it; never before a function with the network, and each owner of folders has its own.
#[test]
fn what_a_call_begins_with_making_is_ready_for_the_next() {
    let wasm = wat::parse_str(
        r#"(module (import "korat" "warm" (func $warm (param i32 i32))) (memory (export "memory") 4) (data (i32.const 64) "{\22out\22:{\22t\22:[\220\22]}}") (data (i32.const 100) "it")
        (func (export "korat_abi") (result i32) (i32.const 1))
        (func (export "korat_alloc") (param i32 i32) (result i32) (i32.const 4096))
        (func (export "korat_warm") (param i32 i32) (result i32) (drop (memory.grow (i32.const 1))) (i32.store8 (i32.const 300000) (i32.const 55)) (i32.const 1))
        (func (export "korat_call") (param i32 i32) (result i64)
          (if (i32.gt_u (memory.size) (i32.const 4)) (then (i32.store8 (i32.const 78) (i32.load8_u (i32.const 300000)))) (else (call $warm (i32.const 100) (i32.const 2))))
          (i64.or (i64.shl (i64.const 64) (i64.const 32)) (i64.const 19))))"#,
    )
    .unwrap();
    let of = |whose: &str, net: Net| Task { finds: Finds { whose: whose.into(), ..Finds::default() }, net, ..once() };
    let says = |t: &Task| ask(&wasm, t).unwrap()[0]["t"][0].clone();
    let (cold, ready) = (Value::Text("0".into()), Value::Text("7".into()));
    let web = || Net { to: vec!["https://a.example.com/x/".into()], ask: Some(Arc::new(|_: Ask| Err("nobody is asked".into()))) };
    assert_eq!(says(&of("mine", web())), cold);
    std::thread::sleep(Duration::from_millis(100));
    assert_eq!(Plugin::known(&id_of(&wasm)).unwrap().warm_bytes(), 0, "a function with the network has something made ready");
    assert_eq!(says(&of("mine", Net::default())), cold);
    let since = Instant::now();
    while says(&of("mine", Net::default())) == cold {
        assert!(since.elapsed() < Duration::from_secs(10), "it is never ready");
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(says(&of("mine", Net::default())), ready);
    // (two pages: the one with what it made, and the one its name was handed over in)
    assert_eq!(Plugin::known(&id_of(&wasm)).unwrap().warm_bytes(), 2 * 4096);
    assert_eq!(says(&of("mine", web())), cold, "what was made ready lies before a function with the network");
    assert_eq!(says(&of("another's", Net::default())), cold);
}

/// The example's glow, on the card: around what is bright, and as deep into the picture as it is told; the calls of a list take turns.
#[test]
fn a_plugin_works_on_the_graphics_card() {
    let (w, h) = (200u32, 120u32);
    let px: Vec<u8> = (0..w * h).flat_map(|i| if (90..110).contains(&(i % w)) && (50..70).contains(&(i / w)) { [255, 255, 255, 255] } else { [10, 10, 10, 200] }).collect();
    let options = json!({"strength": 1.0, "radius": 20, "threshold": 0.5}).as_object().unwrap().clone();
    let call = Call { options, inputs: [("image".to_owned(), vec![Value::Image(Pixels { w, h, px: Arc::new(px.clone()) })])].into() };
    let made = match ask(&example(), &Task { node: "halation".into(), calls: vec![call; 5], ..Task::default() }) {
        Err(e) if e.contains("no graphics card") => return eprintln!("not tested: {e}"),
        made => made.unwrap(),
    };
    assert!(made.windows(2).all(|m| m[0] == m[1]));
    let Value::Image(p) = &made[0]["image"][0] else { panic!() };
    let at = |x: u32, y: u32| &p.px[((y * w + x) * 4) as usize..][..4];
    assert!(at(85, 60)[0] > 60 && at(85, 60)[0] > at(85, 60)[1] && at(85, 60)[1] > at(85, 60)[2] && at(85, 60)[3] == 200, "{:?}", at(85, 60));
    assert!(at(5, 5) == [10, 10, 10, 200] && at(100, 60) == [255; 4], "{:?} {:?}", at(5, 5), at(100, 60));
}

/// What it costs, against the same work done here (`--ignored --nocapture`).
#[test]
#[ignore]
fn how_long_it_takes() {
    let (wasm, p) = (example(), picture(3840, 2160));
    let t = Instant::now();
    ask(&wasm, &grain(Some(0), vec![picture(1, 1)])).unwrap();
    println!("compile, and the first call: {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
    let best = |t: &Task| (0..8).map(|_| { let s = Instant::now(); ask(&wasm, t).unwrap(); s.elapsed().as_secs_f64() * 1e3 }).fold(f64::MAX, f64::min);
    println!("a picture of one pixel: {:.2} ms", best(&grain(Some(0), vec![picture(1, 1)])));
    let glow = |radius: u32| Task { node: "halation".into(), calls: vec![Call { options: json!({"strength": 0.6, "radius": radius, "threshold": 0.7}).as_object().unwrap().clone(), inputs: [("image".to_owned(), vec![Value::Image(p.clone())])].into() }], ..Task::default() };
    if ask(&wasm, &glow(1)).is_ok() {
        println!("4K on the graphics card: a glow of radius 1 (there and back) {:.1} ms, 60 {:.1} ms, 400 {:.1} ms", best(&glow(1)), best(&glow(60)), best(&glow(400)));
    }
    println!("4K, one band: {:.1} ms; over all cores: {:.1} ms; 12 of them: {:.1} ms", best(&grain(None, vec![p.clone()])), best(&grain(Some(0), vec![p.clone()])), best(&grain(Some(0), vec![p; 12])));
}

/// A 3D model is lists of numbers, each looked for in the memory there is: one that says it has more than that, or lies elsewhere, is none. What is no
/// number is 0, and a name is a line of letters.
#[test]
fn a_model_is_what_lies_in_its_memory() {
    let given = |v: &str| ask(&answers(&format!(r#"{{"out":{{"a":[{v}]}}}}"#)), &once()).map(|mut g| g[0].remove("a").unwrap().remove(0));
    let mesh = |lists: &str| given(&format!(r#"{{"mesh":{{"materials":[],"parts":[{{"name":"a\nb","material":0,{lists}}}]}}}}"#));
    let Value::Mesh(m) = mesh(r#""positions":[64,3],"faces":[64,1]"#).unwrap() else { panic!() };
    assert_eq!((m.parts[0].positions.len(), m.parts[0].faces.len(), m.parts[0].normals.len(), m.parts[0].name.as_str()), (3, 1, 0, "ab"));
    assert!(m.parts[0].positions.iter().flatten().all(|x| x.is_finite()));
    for bad in [r#""positions":[262140,1]"#, r#""positions":[64,99999999]"#, r#""positions":[64,18446744073709551615]"#, r#""positions":[18446744073709551615,1]"#, r#""positions":[64,1537228672809129302]"#, r#""positions":[-1,1]"#, r#""positions":"x""#, r#""faces":[262143,1]"#] {
        assert!(mesh(bad).is_err(), "{bad}");
    }
    let picture = |p: &str| given(&format!(r#"{{"mesh":{{"materials":[{{"name":"","texture":{p}}}],"parts":[]}}}}"#));
    assert!(picture(r#"{"image":[2,2],"ptr":64,"len":16}"#).is_ok());
    for bad in [r#"{"image":[2,2],"ptr":64,"len":17}"#, r#"{"image":[65536,65536],"ptr":64,"len":17179869184}"#, r#"{"image":[0,2],"ptr":64,"len":0}"#, r#"{"image":[2,2],"ptr":262143,"len":16}"#] {
        assert!(picture(bad).is_err(), "{bad}");
    }
    let rig = |v: &str| given(&format!(r#"{{"rig":{{{v}}}}}"#));
    assert!(rig(r#""bones":[{"name":"x","parent":null}],"skins":[{"bones":[0],"inverse_bind":[64,1]}],"parts":[null]"#).is_ok());
    for bad in [r#""skins":[{"bones":[4294967296],"inverse_bind":null}]"#, r#""parts":[{"skin":0,"starts":[262144,1]}]"#, r#""animations":[{"name":"","tracks":[{"bone":0,"what":"colour","way":"linear"}]}]"#, r#""bones":[{"parent":-1}]"#] {
        assert!(rig(bad).is_err(), "{bad}");
    }
}

/// A sound can be heard while it is made, by whoever listens to the job; where nobody does the plugin is told so, and what makes no sense is heard by nobody.
#[test]
fn a_sound_is_heard_before_it_is_whole() {
    let (heard, alone) = (r#"{"out":{"n":[1]}}"#, r#"{"out":{"n":[0]}}"#);
    // (name, from, rate, channels, where, values)
    let say = |more: &str| format!("(call $so_far (i32.const 64) (i32.const 5) {more})");
    let body = [
        "(i64.const 0) (i32.const 24000) (i32.const 1) (i32.const 256) (i32.const 2)",
        "(i64.const 2) (i32.const 24000) (i32.const 2) (i32.const 256) (i32.const 2)",
        // half a value of two channels, no rate, no memory of its own, more than there is
        "(i64.const 4) (i32.const 24000) (i32.const 2) (i32.const 256) (i32.const 1)",
        "(i64.const 4) (i32.const 0) (i32.const 1) (i32.const 256) (i32.const 2)",
        "(i64.const 4) (i32.const 24000) (i32.const 1) (i32.const 262140) (i32.const 2)",
        "(i64.const 4) (i32.const 24000) (i32.const 1) (i32.const 256) (i32.const 0x7fffffff)",
    ].map(|l| format!("(drop {})", say(l))).concat();
    let quoted = |s: &str| s.replace('"', "\\22");
    let wasm = wat::parse_str(format!(
        r#"(module (import "korat" "so_far" (func $so_far (param i32 i32 i64 i32 i32 i32 i32) (result i32)))
        (memory (export "memory") 4) (data (i32.const 64) "audio") (data (i32.const 128) "{}") (data (i32.const 192) "{}") (data (i32.const 256) "\00\00\00\3f\00\00\80\bf")
        (func (export "korat_abi") (result i32) (i32.const 1))
        (func (export "korat_alloc") (param i32 i32) (result i32) (i32.const 32768))
        (func (export "korat_call") (param i32 i32) (result i64) {body}
          (if (result i64) {} (then (i64.const {})) (else (i64.const {})))))"#,
        quoted(heard), quoted(alone), say("(i64.const 0) (i32.const 0) (i32.const 1) (i32.const 0) (i32.const 0)"), 128u64 << 32 | heard.len() as u64, 192u64 << 32 | alone.len() as u64
    )).unwrap();
    let all = Arc::new(std::sync::Mutex::new(Vec::new()));
    let to = all.clone();
    let works = Works { hears: Some(Arc::new(move |call, name: &str, from, a: Audio| to.lock().unwrap().push((call, name.to_owned(), from, a)))), ..Works::default() };
    let n = |g: Vec<Given>| g[0]["n"][0].clone();
    assert_eq!(n(ask(&wasm, &Task { works, ..once() }).unwrap()), Value::Number(1.0));
    let part = |from, channels| (0, "audio".to_owned(), from, Audio { rate: 24000, channels, samples: vec![0.5, -1.0] });
    assert_eq!(*all.lock().unwrap(), [part(0, 1), part(2, 2)]);
    assert_eq!(n(ask(&wasm, &once()).unwrap()), Value::Number(0.0));
}
