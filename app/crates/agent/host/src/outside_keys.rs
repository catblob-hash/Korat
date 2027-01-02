//! Keys of providers that the app embedding the host keeps itself. Korat puts the providers of its API settings in the
//! document and keeps their keys in its own credential store. A request asks here before the host's own store. An
//! answer of `None` means "not one of the app's providers", and the host's own store is read as before.

use std::sync::{Arc, RwLock};

/// A provider's id → its key (`Ok(None)`: it has none), or `None` when the provider is not one of the app's.
pub type Keys = Arc<dyn Fn(&str) -> Option<Result<Option<String>, String>> + Send + Sync>;

static KEYS: RwLock<Option<Keys>> = RwLock::new(None);

/// Says where the app's keys are, in place of what was said before.
pub fn set(keys: Keys) {
    *KEYS.write().unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(keys);
}

/// The key of one of the app's providers, or `None` when it is not one.
pub(crate) fn key_of(provider_id: &str) -> Option<Result<Option<String>, String>> {
    let keys = KEYS.read().unwrap_or_else(|poisoned| poisoned.into_inner()).clone()?;
    keys(provider_id)
}
