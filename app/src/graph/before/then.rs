//! The kinds of node as they were while this app had them itself, up to 12-24 (`then.json`): each one's slots, in the order a wire's number
//! means in a file of then, by the names files had for them, and its options. A file that tells no names is read by them, whatever a
//! library's nodes are by now; and a kind the library in use does not have (one of the engine's, where there is none) is known by them well
//! enough for its wires and values, and for an older file to become one of now.

use super::*;

pub fn def_of(key: &str) -> Option<&'static Def> {
    static ALL: OnceLock<HashMap<&'static str, Def>> = OnceLock::new();
    let all = || library::of_before(&serde_json::from_str(include_str!("then.json")).expect("then.json")).into_iter().map(|d| (d.key, d)).collect();
    ALL.get_or_init(all).get(key)
}
