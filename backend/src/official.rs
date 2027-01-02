//! The publishers' own model files, as the lists of what this engine reads name them (vision.rs, speech.rs).

pub struct Official {
    pub name: &'static str,
    pub url: &'static str,
    pub bytes: u64,
    /// as its page states it
    pub licence: &'static str,
    pub tasks: &'static [&'static str],
}

pub const fn of(name: &'static str, url: &'static str, bytes: u64, licence: &'static str, tasks: &'static [&'static str]) -> Official {
    Official { name, url, bytes, licence, tasks }
}
