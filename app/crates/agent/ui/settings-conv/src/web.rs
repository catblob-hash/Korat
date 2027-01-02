//! The web-search rules the settings pages need: upstream's `lib/webSearch.ts` and `lib/searchProviders.ts`.
//!
//! TODO(agent_client): the client has no web-search module to publish these from yet.

use agent_client::model::{
    ConversationWebSearchSettings, FetchProviderSelection, NativeWeb, SearchCapabilitySpec, SearchProviderCatalogEntry, SearchProviderKind, SearchProviderSelection, WebSearchAssets, SEARCH_PROVIDER_CATALOG,
};

pub use agent_client::model::SearchCapability;
pub use agent_client::tool_lock::{WebBackendChoice, WebBackendLeg as WebLeg};

/// The ceiling the compression field clamps to. Mirrors `model.rs`.
pub const SEARCH_COMPRESSION_CUTOFF_CEILING: u32 = 200_000;
pub const DEFAULT_SEARCH_MAX_RESULTS: u32 = 5;
pub const DEFAULT_SEARCH_COMPRESSION_CUTOFF: u32 = 2000;

pub fn search_providers() -> &'static [SearchProviderCatalogEntry] {
    SEARCH_PROVIDER_CATALOG
}

pub fn search_provider_capability(kind: SearchProviderKind, capability: SearchCapability) -> Option<&'static SearchCapabilitySpec> {
    let entry = SEARCH_PROVIDER_CATALOG.iter().find(|e| e.kind == kind)?;
    match capability {
        SearchCapability::SearchKeywords => entry.search.as_ref(),
        SearchCapability::FetchUrls => entry.fetch.as_ref(),
    }
}

/// What native comes to on the model at hand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NativeRun {
    /// The model has a tool of its own for it.
    Own,
    /// It reads pages inside its own search.
    InSearch,
    /// It has none, and this provider does it.
    StandIn(&'static str),
    /// It has none, and no provider that could is switched on: calls fail and say so.
    Nobody,
}

/// What a native leg comes to on a model that does `native` by itself, as the host settles it (`WebSearchSettings::effective`).
pub fn native_run(leg: WebLeg, native: NativeWeb, settings: &ConversationWebSearchSettings, assets: &WebSearchAssets) -> NativeRun {
    let stand_in = |capability| assets.stand_in(capability).map_or(NativeRun::Nobody, |kind| NativeRun::StandIn(kind.label()));
    match leg {
        WebLeg::Search if native.search => NativeRun::Own,
        WebLeg::Search => stand_in(SearchCapability::SearchKeywords),
        WebLeg::Fetch if native.fetch => NativeRun::Own,
        WebLeg::Fetch if native.withholds_fetch(&ConversationWebSearchSettings { fetch_provider: FetchProviderSelection::Native, ..settings.clone() }) => NativeRun::InSearch,
        WebLeg::Fetch => stand_in(SearchCapability::FetchUrls),
    }
}

/// Whether a web leg's switch is on. It is what the settings say, whichever model they are used with.
pub fn web_leg_on(leg: WebLeg, web_access: Option<bool>, settings: &ConversationWebSearchSettings) -> bool {
    web_access != Some(false)
        && match leg {
            WebLeg::Search => !matches!(settings.provider, SearchProviderSelection::Disabled),
            WebLeg::Fetch => !matches!(settings.fetch_provider, FetchProviderSelection::Disabled),
        }
}

/// The backends a leg switched off was carrying, for switching it back on.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RememberedWebLegs {
    pub search: Option<SearchProviderSelection>,
    pub fetch: Option<FetchProviderSelection>,
}

/// The backend the search leg has, or comes back on when switched on. Its own selection first: while that names a backend, it
/// is the one the leg was left on, and anything remembered is older.
pub fn resumed_search_backend(settings: &ConversationWebSearchSettings, remembered: &RememberedWebLegs) -> SearchProviderSelection {
    [Some(settings.provider.clone()), remembered.search.clone()].into_iter().flatten().find(|s| !matches!(s, SearchProviderSelection::Disabled)).unwrap_or(SearchProviderSelection::Native)
}

/// The same for the fetch leg.
pub fn resumed_fetch_backend(settings: &ConversationWebSearchSettings, remembered: &RememberedWebLegs) -> FetchProviderSelection {
    [Some(settings.fetch_provider.clone()), remembered.fetch.clone()].into_iter().flatten().find(|s| !matches!(s, FetchProviderSelection::Disabled)).unwrap_or(FetchProviderSelection::Native)
}

/// What flipping one leg's switch writes. `provider` and `fetch_provider` are `None` where the flip leaves them alone.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct WebLegPatch {
    pub provider: Option<SearchProviderSelection>,
    pub fetch_provider: Option<FetchProviderSelection>,
}

impl WebLegPatch {
    pub fn apply(&self, web: &mut ConversationWebSearchSettings) {
        if let Some(p) = &self.provider {
            web.provider = p.clone();
        }
        if let Some(p) = &self.fetch_provider {
            web.fetch_provider = p.clone();
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct WebLegSwitch {
    /// The web access switch after the flip; `None` where the surface has none.
    pub web_access: Option<bool>,
    pub patch: WebLegPatch,
    pub remembered: RememberedWebLegs,
}

/// Flips one web leg's switch.
///
/// Off is the leg's backend reading `disabled`, so the backend it had is kept in `remembered` and comes back when the
/// switch does. Web access is the union of the two legs: it goes off with the last leg that names a backend, leaving that
/// backend in place, and on with the first one switched on, which also stops the other leg's backend from quietly coming
/// back with it.
pub fn switch_web_leg(leg: WebLeg, on: bool, web_access: Option<bool>, settings: &ConversationWebSearchSettings, remembered: &RememberedWebLegs) -> WebLegSwitch {
    let mut remembered = remembered.clone();
    let mut patch = WebLegPatch::default();
    let other_named = match leg {
        WebLeg::Search => !matches!(settings.fetch_provider, FetchProviderSelection::Disabled),
        WebLeg::Fetch => !matches!(settings.provider, SearchProviderSelection::Disabled),
    };
    let set_aside = |which: WebLeg, remembered: &mut RememberedWebLegs, patch: &mut WebLegPatch| match which {
        WebLeg::Search => {
            remembered.search = Some(settings.provider.clone());
            patch.provider = Some(SearchProviderSelection::Disabled);
        }
        WebLeg::Fetch => {
            remembered.fetch = Some(settings.fetch_provider.clone());
            patch.fetch_provider = Some(FetchProviderSelection::Disabled);
        }
    };
    if !on {
        if web_access.is_some() && !other_named {
            return WebLegSwitch { web_access: Some(false), patch, remembered };
        }
        set_aside(leg, &mut remembered, &mut patch);
        return WebLegSwitch { web_access, patch, remembered };
    }
    match leg {
        WebLeg::Search => {
            patch.provider = Some(resumed_search_backend(settings, &remembered));
            remembered.search = None;
        }
        WebLeg::Fetch => {
            patch.fetch_provider = Some(resumed_fetch_backend(settings, &remembered));
            remembered.fetch = None;
        }
    }
    if web_access == Some(false) && other_named {
        set_aside(if leg == WebLeg::Search { WebLeg::Fetch } else { WebLeg::Search }, &mut remembered, &mut patch);
    }
    WebLegSwitch { web_access: web_access.map(|_| true), patch, remembered }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProviderProblem {
    Unavailable,
    Disabled,
}

/// Why a selected catalog provider cannot serve `capability` at all. A missing API key is deliberately not one of these:
/// the provider stays a plain choice, and the call itself fails naming the setting to change.
pub fn selected_provider_problem(choice: WebBackendChoice, assets: &WebSearchAssets, capability: SearchCapability) -> Option<ProviderProblem> {
    match choice {
        WebBackendChoice::Unavailable => Some(ProviderProblem::Unavailable),
        WebBackendChoice::Explicit(kind) => {
            if search_provider_capability(kind, capability).is_none() {
                return Some(ProviderProblem::Unavailable);
            }
            if !assets.providers.iter().any(|p| p.kind == kind && p.enabled) {
                return Some(ProviderProblem::Disabled);
            }
            None
        }
        _ => None,
    }
}
