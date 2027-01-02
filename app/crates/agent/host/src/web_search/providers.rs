//! Wire protocols for ten search providers.
//!
//! Each function turns a keyword or URL into [`SearchResultItem`] values. Shared
//! normalization and domain filtering belong to [`super::pipeline`].
//!
//! Result count and per-result length belong here instead, because they are each
//! backend's own request parameters: a driver sends the ones its backend has
//! (`SearchCapabilitySpec::max_results` / `min_content_tokens` say which, and how
//! far) and leaves the rest alone. The two legs korat runs itself — SearXNG's
//! page reads and the local `fetch` provider — truncate locally, because the page
//! text is korat's own to cut. A backend with no content-length parameter
//! returns what it returns; nothing downstream trims it.
//!
//! Provider-specific compatibility behavior is documented next to each implementation.

use std::time::Duration;

use base64::Engine as _;
use reqwest::blocking::{Client, RequestBuilder};
use reqwest::header::{ACCEPT, AUTHORIZATION, CONTENT_TYPE};
use serde_json::{json, Value};
use url::Url;

use crate::http_util::{api_error_message, read_body, sanitize_error};
use crate::model::{
    ResolvedSearchProvider, SearchCapability, SearchDomainFilterMode, SearchExecutionConfig,
    SearchProviderKind, EXA_CHARS_PER_TOKEN, MAX_SEARCH_CUTOFF_LIMIT,
};

use super::readable::{self, ReadablePage};
use super::{SearchError, SearchResultItem};

/// Maximum readable upstream response size.
const MAX_RESPONSE_BODY: usize = 8 * 1024 * 1024;
/// Timeout for long-running Exa MCP deep searches.
const EXA_MCP_TIMEOUT: Duration = Duration::from_secs(25);
/// Built-in Jina hosts, which serve as each other's fallback.
const JINA_SEARCH_HOSTS: [&str; 2] = ["https://s.jina.ai", "https://s.jinaai.cn"];
const JINA_READER_HOSTS: [&str; 2] = ["https://r.jina.ai", "https://r.jinaai.cn"];

/// All inputs needed for one provider call. It must own its data because a worker
/// thread may outlive the calling turn.
#[derive(Clone)]
pub(crate) struct ProviderCall {
    pub client: Client,
    pub provider: ResolvedSearchProvider,
    pub execution: SearchExecutionConfig,
    /// Required-key providers must supply this value; optional-key providers use it
    /// when present and make anonymous requests otherwise.
    pub api_key: Option<String>,
    /// Used only by `searxng`.
    pub basic_auth_password: Option<String>,
    /// Whether a directly named fetch target may resolve to a local address.
    /// Set from the conversation's security level; never applies to URLs the
    /// user did not name, such as search results or redirect hops.
    pub allow_local_targets: bool,
}

impl ProviderCall {
    /// How many results to ASK this provider for, or `None` when the
    /// conversation set no cap or this backend has no count to set.
    ///
    /// `None` omits the field from the request so the upstream's own default
    /// stands. Sending a large number instead would be inventing a limit on the
    /// user's behalf and calling it "unlimited" — the same reason the native
    /// leg omits `max_uses` rather than writing a made-up ceiling into it. A
    /// number that is sent is the conversation's, held to this backend's own
    /// ceiling (`SearchCapabilitySpec::max_results`), since the storage ceiling
    /// is the largest of all of them and an upstream may refuse a count past its
    /// own. For SearXNG the same number is how many result pages korat reads,
    /// and `None` there means every one.
    fn requested_results(&self) -> Option<usize> {
        if self.execution.max_results == 0 {
            return None;
        }
        let ceiling = self
            .provider
            .kind
            .capability(SearchCapability::SearchKeywords)?
            .max_results?;
        Some(self.execution.max_results.min(ceiling) as usize)
    }

    /// The ceiling applied to what actually came back. A provider that ignores
    /// the request field is still held to the conversation's number, as clamped
    /// for this backend, and no cap keeps everything.
    fn result_ceiling(&self) -> usize {
        self.requested_results().unwrap_or(usize::MAX)
    }

    /// The most tokens of ONE result's (or one page's) body this call may keep,
    /// or `None` when there is no cap to apply.
    ///
    /// Each leg has its own number — the search cap for keyword search, the
    /// fetch cap for a page fetch — and each is per result, not a budget shared
    /// out across them. `None` for a zero (the user's "no cap") and for a
    /// capability whose backend has no content cap to offer; otherwise the
    /// number is raised to the backend's smallest accepted value and held to
    /// the storage ceiling, so what a driver sends or applies is always one the
    /// backend takes.
    fn content_token_cap(&self, capability: SearchCapability) -> Option<u32> {
        let floor = self
            .provider
            .kind
            .capability(capability)?
            .min_content_tokens?;
        let requested = match capability {
            SearchCapability::SearchKeywords => self.execution.compression_cutoff,
            SearchCapability::FetchUrls => self.execution.fetch_compression_cutoff,
        };
        (requested > 0).then(|| requested.max(floor).min(MAX_SEARCH_CUTOFF_LIMIT))
    }

    /// The domain rules this provider can enforce upstream on the host's behalf.
    ///
    /// Only a blocklist has an upstream equivalent, and only while it is the
    /// list in effect: sending it under any other mode would filter on rules the
    /// conversation switched off. The host's own pass runs regardless and stays
    /// authoritative, so a provider that ignores this loses nothing.
    fn upstream_exclusions(&self) -> &[String] {
        match self.execution.domain_filter {
            SearchDomainFilterMode::Exclude => &self.execution.exclude_domains,
            SearchDomainFilterMode::Off | SearchDomainFilterMode::Include => &[],
        }
    }

    fn key(&self) -> Result<&str, SearchError> {
        self.api_key
            .as_deref()
            .map(str::trim)
            .filter(|key| !key.is_empty())
            .ok_or_else(|| {
                SearchError::Config(format!(
                    "Search provider {} does not have an API key configured",
                    self.provider.kind.label()
                ))
            })
    }

    /// Validated configured HTTP(S) host.
    fn host(&self) -> Result<Url, SearchError> {
        parse_api_host(self.provider.kind, &self.provider.api_host)
    }

    /// Appends a path while retaining the host's configured path prefix.
    fn endpoint(&self, path: &str) -> Result<Url, SearchError> {
        join_path(&self.host()?, path)
    }

    fn send(&self, request: RequestBuilder) -> Result<Value, SearchError> {
        let text = self.send_text(request)?;
        serde_json::from_str(&text).map_err(|error| {
            SearchError::Transient(format!(
                "{} returned invalid JSON: {error}",
                self.provider.kind.label()
            ))
        })
    }

    fn send_text(&self, request: RequestBuilder) -> Result<String, SearchError> {
        let label = self.provider.kind.label();
        let key = self.api_key.as_deref();
        let response = request.send().map_err(|error| {
            SearchError::Transient(sanitize_error(
                &format!("{label} request failed: {error}"),
                key,
            ))
        })?;
        let status = response.status();
        let (body, _truncated) = read_body(response, MAX_RESPONSE_BODY)
            .map_err(|error| SearchError::Transient(sanitize_error(&error, key)))?;
        if !status.is_success() {
            let message = api_error_message(status, &body);
            return Err(SearchError::Transient(sanitize_error(
                &format!("{label} request failed: {message}"),
                key,
            )));
        }
        Ok(String::from_utf8_lossy(&body).into_owned())
    }

    fn basic_auth_header(&self) -> Option<String> {
        let username = self.provider.basic_auth_username.trim();
        if username.is_empty() {
            return None;
        }
        let password = self.basic_auth_password.as_deref().unwrap_or_default();
        Some(format!(
            "Basic {}",
            base64::engine::general_purpose::STANDARD.encode(format!("{username}:{password}"))
        ))
    }
}

/// Adds a provider's own result-count field to a request body, under whatever
/// name that provider spells it, and leaves the body alone when the
/// conversation asked for no cap.
///
/// Omission is the point: every provider has a default of its own, and letting
/// it stand is what "no limit" means here. The alternative — writing some large
/// number into the field — would be this application choosing a limit and
/// labelling it unlimited.
fn with_count(mut body: Value, field: &str, call: &ProviderCall) -> Value {
    if let Some(count) = call.requested_results() {
        body[field] = json!(count);
    }
    body
}

/// Truncates a page's text to a per-page token cap, for the two legs korat
/// reads itself, marking a cut with an ellipsis so it is visible to the model.
/// No cap, or text that already fits, comes back untouched.
fn truncate_to_cap(content: String, cap: Option<u32>) -> String {
    let Some(cap) = cap else {
        return content;
    };
    let sliced = super::pipeline::slice_by_tokens(&content, cap as usize);
    if sliced.len() < content.len() {
        format!("{sliced}...")
    } else {
        content
    }
}

/// Validates a configured API host: only credential-free HTTP(S) URLs are accepted,
/// and HTTP is restricted to local-network addresses for self-hosted engines.
pub(crate) fn parse_api_host(kind: SearchProviderKind, host: &str) -> Result<Url, SearchError> {
    let trimmed = host.trim();
    if trimmed.is_empty() {
        return Err(SearchError::Config(format!(
            "Search provider {} does not have an endpoint configured",
            kind.label()
        )));
    }
    let url = Url::parse(trimmed).map_err(|error| {
        SearchError::Config(format!(
            "{} endpoint is not a valid URL: {error}",
            kind.label()
        ))
    })?;
    if !url.username().is_empty() || url.password().is_some() {
        return Err(SearchError::Config(format!(
            "{} endpoint must not include a username or password",
            kind.label()
        )));
    }
    match url.scheme() {
        "https" => Ok(url),
        "http" if crate::http_util::is_local_network_url(&url) => Ok(url),
        "http" => Err(SearchError::Config(format!(
            "{} endpoint may use HTTP only for a local or private-network address",
            kind.label()
        ))),
        scheme => Err(SearchError::Config(format!(
            "{} endpoint uses an unsupported scheme: {scheme}",
            kind.label()
        ))),
    }
}

fn join_path(host: &Url, path: &str) -> Result<Url, SearchError> {
    let mut base = host.clone();
    if !base.path().ends_with('/') {
        base.set_path(&format!("{}/", base.path()));
    }
    base.join(path.trim_start_matches('/')).map_err(|error| {
        SearchError::Config(format!("Could not derive an endpoint from {host}: {error}"))
    })
}

fn text_of(value: &Value, key: &str) -> String {
    value
        .get(key)
        .and_then(Value::as_str)
        .unwrap_or_default()
        .trim()
        .to_owned()
}

/// First non-empty value from the given fields.
fn first_text(value: &Value, keys: &[&str]) -> String {
    keys.iter()
        .map(|key| text_of(value, key))
        .find(|text| !text.is_empty())
        .unwrap_or_default()
}

fn array_of<'a>(value: &'a Value, path: &[&str]) -> &'a [Value] {
    let mut cursor = value;
    for key in path {
        match cursor.get(key) {
            Some(next) => cursor = next,
            None => return &[],
        }
    }
    cursor.as_array().map(Vec::as_slice).unwrap_or_default()
}

// ------------------------------------------------------------------ Dispatch

pub(crate) fn search_keywords(
    call: &ProviderCall,
    query: &str,
) -> Result<Vec<SearchResultItem>, SearchError> {
    if !call
        .provider
        .kind
        .supports(SearchCapability::SearchKeywords)
    {
        return Err(SearchError::Config(format!(
            "Search provider {} does not support keyword search",
            call.provider.kind.label()
        )));
    }
    match call.provider.kind {
        SearchProviderKind::Zhipu => zhipu_search(call, query),
        SearchProviderKind::Tavily => tavily_search(call, query),
        SearchProviderKind::Searxng => searxng_search(call, query),
        SearchProviderKind::Exa => exa_search(call, query),
        SearchProviderKind::ExaMcp => exa_mcp_search(call, query),
        SearchProviderKind::Bocha => bocha_search(call, query),
        SearchProviderKind::Querit => querit_search(call, query),
        SearchProviderKind::Jina => jina_search(call, query),
        SearchProviderKind::Firecrawl => firecrawl_search(call, query),
        SearchProviderKind::Fetch => Err(SearchError::Config(
            "fetch only retrieves specified web pages; it does not perform keyword searches"
                .to_owned(),
        )),
    }
}

pub(crate) fn fetch_url(
    call: &ProviderCall,
    target: &str,
) -> Result<Vec<SearchResultItem>, SearchError> {
    if !call.provider.kind.supports(SearchCapability::FetchUrls) {
        return Err(SearchError::Config(format!(
            "Search provider {} does not support web fetching",
            call.provider.kind.label()
        )));
    }
    match call.provider.kind {
        SearchProviderKind::Fetch => fetch_local(call, target),
        SearchProviderKind::Jina => jina_reader(call, target),
        SearchProviderKind::Querit => querit_contents(call, target),
        SearchProviderKind::Firecrawl => firecrawl_scrape(call, target),
        other => Err(SearchError::Config(format!(
            "Search provider {} does not support web fetching",
            other.label()
        ))),
    }
}

// ------------------------------------------------------------------ Keyword search

fn tavily_search(call: &ProviderCall, query: &str) -> Result<Vec<SearchResultItem>, SearchError> {
    let url = call.endpoint("/search")?;
    let payload = call.send(
        call.client
            .post(url)
            .header(AUTHORIZATION, format!("Bearer {}", call.key()?))
            .header(CONTENT_TYPE, "application/json")
            .json(&with_count(json!({ "query": query }), "max_results", call)),
    )?;
    Ok(array_of(&payload, &["results"])
        .iter()
        .take(call.result_ceiling())
        .map(|item| SearchResultItem {
            title: text_of(item, "title"),
            content: text_of(item, "content"),
            url: text_of(item, "url"),
            source_input: query.to_owned(),
        })
        .collect())
}

/// Exa takes its length cap in characters (`contents.text.maxCharacters`), not
/// tokens, so the conversation's per-result token cap is converted at
/// [`EXA_CHARS_PER_TOKEN`]. With no cap the field is left out and `text: true`
/// asks for each page's full text, which is Exa's own default for a length.
fn exa_search(call: &ProviderCall, query: &str) -> Result<Vec<SearchResultItem>, SearchError> {
    let url = call.endpoint("/search")?;
    let text = match call.content_token_cap(SearchCapability::SearchKeywords) {
        Some(cap) => json!({ "maxCharacters": cap * EXA_CHARS_PER_TOKEN }),
        None => json!(true),
    };
    let payload = call.send(
        call.client
            .post(url)
            .header("x-api-key", call.key()?)
            .header(CONTENT_TYPE, "application/json")
            .json(&with_count(
                json!({ "query": query, "contents": { "text": text } }),
                "numResults",
                call,
            )),
    )?;
    Ok(array_of(&payload, &["results"])
        .iter()
        .take(call.result_ceiling())
        .map(|item| SearchResultItem {
            title: text_of(item, "title"),
            content: text_of(item, "text"),
            url: text_of(item, "url"),
            source_input: query.to_owned(),
        })
        .collect())
}

/// Bocha accepts excluded domains upstream as a comma-separated request parameter.
/// Apply the host blacklist as well because it remains authoritative.
fn bocha_search(call: &ProviderCall, query: &str) -> Result<Vec<SearchResultItem>, SearchError> {
    let url = call.endpoint("/v1/web-search")?;
    let payload = call.send(
        call.client
            .post(url)
            .header(AUTHORIZATION, format!("Bearer {}", call.key()?))
            .header(CONTENT_TYPE, "application/json")
            .json(&with_count(
                json!({
                    "query": query,
                    "exclude": call.upstream_exclusions().join(","),
                    "summary": true
                }),
                "count",
                call,
            )),
    )?;
    if payload.get("code").and_then(Value::as_i64) != Some(200) {
        return Err(SearchError::Transient(format!(
            "Bocha search failed: {}",
            text_of(&payload, "msg")
        )));
    }
    Ok(array_of(&payload, &["data", "webPages", "value"])
        .iter()
        .map(|item| SearchResultItem {
            title: text_of(item, "name"),
            content: first_text(item, &["summary", "snippet"]),
            url: text_of(item, "url"),
            source_input: query.to_owned(),
        })
        .collect())
}

/// The Zhipu endpoint is a complete path, so use the configured host unchanged.
/// Zhipu has a dedicated credential slot because user-created model providers lack a
/// stable identity to share.
fn zhipu_search(call: &ProviderCall, query: &str) -> Result<Vec<SearchResultItem>, SearchError> {
    let url = call.host()?;
    let payload = call.send(
        call.client
            .post(url)
            .header(AUTHORIZATION, format!("Bearer {}", call.key()?))
            .header(CONTENT_TYPE, "application/json")
            .json(&with_count(
                json!({
                    "search_query": query,
                    "search_engine": "search_std",
                    "search_intent": false
                }),
                "count",
                call,
            )),
    )?;
    Ok(array_of(&payload, &["search_result"])
        .iter()
        .take(call.result_ceiling())
        .map(|item| SearchResultItem {
            title: text_of(item, "title"),
            content: text_of(item, "content"),
            url: text_of(item, "link"),
            source_input: query.to_owned(),
        })
        .collect())
}

fn querit_search(call: &ProviderCall, query: &str) -> Result<Vec<SearchResultItem>, SearchError> {
    let url = call.endpoint("/v1/search")?;
    let mut body = with_count(json!({ "query": query }), "count", call);
    let exclusions = call.upstream_exclusions();
    if !exclusions.is_empty() {
        body["filters"] = json!({ "sites": { "exclude": exclusions } });
    }
    let payload = call.send(
        call.client
            .post(url)
            .header(AUTHORIZATION, format!("Bearer {}", call.key()?))
            .header(CONTENT_TYPE, "application/json")
            .json(&body),
    )?;
    if payload.get("error_code").and_then(Value::as_i64) != Some(200) {
        return Err(SearchError::Transient(format!(
            "Querit search failed: {}",
            text_of(&payload, "error_msg")
        )));
    }
    Ok(array_of(&payload, &["results", "result"])
        .iter()
        .map(|item| SearchResultItem {
            title: text_of(item, "title"),
            content: text_of(item, "snippet"),
            url: text_of(item, "url"),
            source_input: query.to_owned(),
        })
        .collect())
}

fn firecrawl_search(
    call: &ProviderCall,
    query: &str,
) -> Result<Vec<SearchResultItem>, SearchError> {
    let url = call.endpoint("/v2/search")?;
    let payload = call.send(firecrawl_auth(
        call,
        call.client.post(url).json(&with_count(
            json!({ "query": query, "scrapeOptions": { "formats": ["markdown"] } }),
            "limit",
            call,
        )),
    ))?;
    if payload.get("success").and_then(Value::as_bool) == Some(false) {
        return Err(SearchError::Transient(format!(
            "Firecrawl search failed: {}",
            first_text(&payload, &["error"])
        )));
    }
    Ok(array_of(&payload, &["data", "web"])
        .iter()
        .take(call.result_ceiling())
        .map(|item| SearchResultItem {
            title: text_of(item, "title"),
            content: first_text(item, &["markdown", "description"]),
            url: text_of(item, "url"),
            source_input: query.to_owned(),
        })
        .collect())
}

/// Firecrawl permits anonymous requests. Do not send an empty `Authorization` header,
/// which is authentication failure rather than anonymous access.
fn firecrawl_auth(call: &ProviderCall, request: RequestBuilder) -> RequestBuilder {
    let request = request.header(CONTENT_TYPE, "application/json");
    match call
        .api_key
        .as_deref()
        .map(str::trim)
        .filter(|key| !key.is_empty())
    {
        Some(key) => request.header(AUTHORIZATION, format!("Bearer {key}")),
        None => request,
    }
}

/// Jina encodes the query in its search path. Built-in hosts retry against each other
/// instead of relying on a regional routing service.
///
/// Both of Jina's parameters are sent on the request itself: the result count as
/// a `count` query pair and the per-result token cap as the `X-Max-Tokens`
/// header, each only when the conversation asked for one.
fn jina_search(call: &ProviderCall, query: &str) -> Result<Vec<SearchResultItem>, SearchError> {
    let key = call.key()?.to_owned();
    let count = call.requested_results();
    let cap = call.content_token_cap(SearchCapability::SearchKeywords);
    let run = |host: &Url| -> Result<Value, SearchError> {
        let mut url = join_path(host, &urlencode(query))?;
        if let Some(count) = count {
            url.query_pairs_mut()
                .append_pair("count", &count.to_string());
        }
        let mut request = call
            .client
            .get(url)
            .header(ACCEPT, "application/json")
            .header(AUTHORIZATION, format!("Bearer {key}"));
        if let Some(cap) = cap {
            request = request.header("X-Max-Tokens", cap.to_string());
        }
        call.send(request)
    };
    let payload = with_builtin_host_fallback(call, &JINA_SEARCH_HOSTS, run)?;
    let items = {
        let data = array_of(&payload, &["data"]);
        if data.is_empty() {
            array_of(&payload, &["results"])
        } else {
            data
        }
    };
    Ok(items
        .iter()
        .take(call.result_ceiling())
        .map(|item| SearchResultItem {
            title: text_of(item, "title"),
            content: first_text(item, &["content", "description"]),
            url: text_of(item, "url"),
            source_input: query.to_owned(),
        })
        .collect())
}

/// SearXNG returns titles and links only, so its search path fetches page content.
///
/// Both shaping numbers are korat's own here: the result count is how many of
/// those links korat reads, and the per-result token cap truncates each page it
/// read, since SearXNG has no length parameter to pass either to.
fn searxng_search(call: &ProviderCall, query: &str) -> Result<Vec<SearchResultItem>, SearchError> {
    let engines = resolve_searxng_engines(call)?;
    let mut url = call.endpoint("/search")?;
    url.query_pairs_mut()
        .append_pair("q", query)
        .append_pair("language", "auto")
        .append_pair("format", "json")
        .append_pair("engines", &engines.join(","));
    let payload = call.send(searxng_auth(call, call.client.get(url)))?;
    let targets: Vec<String> = array_of(&payload, &["results"])
        .iter()
        .map(|item| text_of(item, "url"))
        .filter(|url| is_http_url(url))
        .take(call.result_ceiling())
        .collect();
    if targets.is_empty() {
        return Ok(Vec::new());
    }
    let cap = call.content_token_cap(SearchCapability::SearchKeywords);
    let pages = super::pipeline::map_in_parallel(targets, |target| {
        // A search engine chose these URLs, not the user, so a result that
        // resolves inward is refused however the conversation is configured.
        readable::fetch_readable(&target, readable::LocalTargetPolicy::Deny)
            .map(|page| (target, page))
    });
    let mut results = Vec::new();
    let mut first_error = None;
    for outcome in pages {
        match outcome {
            Ok((target, page)) => {
                if page.content.trim().is_empty() {
                    continue;
                }
                results.push(SearchResultItem {
                    title: page.title,
                    content: truncate_to_cap(page.content, cap),
                    url: page.url.clone().max(target),
                    source_input: query.to_owned(),
                });
            }
            Err(error) => {
                if first_error.is_none() {
                    first_error = Some(error);
                }
            }
        }
    }
    // Report the first fetch error when no page can be retrieved; an empty result
    // would otherwise look like a successful search with no matches.
    if results.is_empty() {
        if let Some(error) = first_error {
            return Err(error);
        }
    }
    Ok(results)
}

fn resolve_searxng_engines(call: &ProviderCall) -> Result<Vec<String>, SearchError> {
    if !call.provider.engines.is_empty() {
        return Ok(call.provider.engines.clone());
    }
    let url = call.endpoint("/config")?;
    let payload = call.send(searxng_auth(call, call.client.get(url)))?;
    let engines: Vec<String> = array_of(&payload, &["engines"])
        .iter()
        .filter(|engine| {
            let enabled = engine
                .get("enabled")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let categories = array_of(engine, &["categories"]);
            let has = |name: &str| categories.iter().any(|value| value.as_str() == Some(name));
            enabled && has("general") && has("web")
        })
        .map(|engine| text_of(engine, "name"))
        .filter(|name| !name.is_empty())
        .collect();
    if engines.is_empty() {
        return Err(SearchError::Config(
            "This SearXNG instance has no enabled general web-search engines; configure an engine list in provider settings".to_owned(),
        ));
    }
    Ok(engines)
}

fn searxng_auth(call: &ProviderCall, request: RequestBuilder) -> RequestBuilder {
    match call.basic_auth_header() {
        Some(header) => request.header(AUTHORIZATION, header),
        None => request,
    }
}

/// Exa's MCP endpoint uses a single JSON-RPC `tools/call` POST without an MCP session.
/// It accepts either SSE or a complete JSON response.
fn exa_mcp_search(call: &ProviderCall, query: &str) -> Result<Vec<SearchResultItem>, SearchError> {
    let url = call.host()?;
    let mut request = call
        .client
        .post(url)
        .timeout(EXA_MCP_TIMEOUT)
        .header(ACCEPT, "application/json, text/event-stream")
        .header(CONTENT_TYPE, "application/json")
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "web_search_exa",
                "arguments": with_count(
                    json!({ "query": query, "type": "auto", "livecrawl": "fallback" }),
                    "numResults",
                    call,
                )
            }
        }));
    if let Some(key) = call
        .api_key
        .as_deref()
        .map(str::trim)
        .filter(|key| !key.is_empty())
    {
        request = request.header("x-api-key", key);
    }
    let body = call.send_text(request)?;
    Ok(parse_exa_mcp_payload(&body)
        .into_iter()
        .take(call.result_ceiling())
        .map(|(title, url, text)| SearchResultItem {
            title,
            content: text,
            url,
            source_input: query.to_owned(),
        })
        .collect())
}

/// Parses SSE or JSON payloads into `result.content[].text` blocks.
fn parse_exa_mcp_payload(body: &str) -> Vec<(String, String, String)> {
    let mut chunks: Vec<String> = Vec::new();
    for line in body.lines() {
        let Some(payload) = line.strip_prefix("data: ") else {
            continue;
        };
        let payload = payload.trim();
        if payload.is_empty() || payload == "[DONE]" {
            continue;
        }
        if let Some(text) = mcp_content_text(payload) {
            chunks.push(text);
        }
    }
    if chunks.is_empty() {
        if let Some(text) = mcp_content_text(body) {
            chunks.push(text);
        }
    }
    if chunks.is_empty() && body.contains("Title:") {
        chunks.push(body.to_owned());
    }
    parse_exa_text_chunks(&chunks.join("\n\n"))
}

fn mcp_content_text(payload: &str) -> Option<String> {
    let value: Value = serde_json::from_str(payload).ok()?;
    let text = array_of(&value, &["result", "content"])
        .iter()
        .map(|item| text_of(item, "text"))
        .filter(|text| !text.is_empty())
        .collect::<Vec<_>>()
        .join("\n\n");
    (!text.is_empty()).then_some(text)
}

fn parse_exa_text_chunks(raw: &str) -> Vec<(String, String, String)> {
    let mut items = Vec::new();
    for chunk in raw.split("\n\n") {
        let lines: Vec<&str> = chunk.split('\n').collect();
        let mut title = String::new();
        let mut url = String::new();
        let mut text = String::new();
        let mut text_start = None;
        for (index, line) in lines.iter().enumerate() {
            if let Some(rest) = line.strip_prefix("Title:") {
                title = rest.trim().to_owned();
            } else if let Some(rest) = line.strip_prefix("URL:") {
                url = rest.trim().to_owned();
            } else if let Some(rest) = line.strip_prefix("Text:") {
                if text_start.is_none() {
                    text_start = Some(index);
                    text = rest.trim().to_owned();
                }
            }
        }
        if let Some(start) = text_start {
            let rest = lines[start + 1..].join("\n");
            if !rest.trim().is_empty() {
                text = if text.is_empty() {
                    rest
                } else {
                    format!("{text}\n{rest}")
                };
            }
        }
        if !title.is_empty() || !url.is_empty() || !text.is_empty() {
            items.push((title, url, text));
        }
    }
    items
}

// ------------------------------------------------------------------ Fetch

fn fetch_local(call: &ProviderCall, target: &str) -> Result<Vec<SearchResultItem>, SearchError> {
    let policy = if call.allow_local_targets {
        readable::LocalTargetPolicy::AllowDirect
    } else {
        readable::LocalTargetPolicy::Deny
    };
    let ReadablePage {
        title,
        content,
        url,
    } = readable::fetch_readable(target, policy)?;
    Ok(vec![SearchResultItem {
        title,
        // The page is korat's own to cut: nothing upstream has a length
        // parameter to carry the fetch leg's cap.
        content: truncate_to_cap(content, call.content_token_cap(SearchCapability::FetchUrls)),
        url,
        source_input: target.to_owned(),
    }])
}

fn jina_reader(call: &ProviderCall, target: &str) -> Result<Vec<SearchResultItem>, SearchError> {
    // Reader expects the raw URL appended to the host; encoding changes its path semantics.
    let key = call
        .api_key
        .as_deref()
        .map(str::trim)
        .filter(|key| !key.is_empty())
        .map(str::to_owned);
    let cap = call.content_token_cap(SearchCapability::FetchUrls);
    let run = |host: &Url| -> Result<Value, SearchError> {
        let url = Url::parse(&format!("{}/{target}", host.as_str().trim_end_matches('/')))
            .map_err(|error| {
                SearchError::Config(format!("Could not construct Jina Reader URL: {error}"))
            })?;
        let mut request = call
            .client
            .get(url)
            .header(ACCEPT, "application/json")
            .header("X-Retain-Images", "none");
        if let Some(key) = key.as_deref() {
            request = request.header(AUTHORIZATION, format!("Bearer {key}"));
        }
        // The fetch leg's per-page token cap; Reader truncates the page to it.
        if let Some(cap) = cap {
            request = request.header("X-Max-Tokens", cap.to_string());
        }
        call.send(request)
    };
    let payload = with_builtin_host_fallback(call, &JINA_READER_HOSTS, run)?;
    let data = payload.get("data").unwrap_or(&payload);
    let content = first_text(data, &["content", "text"]);
    if content.is_empty() {
        return Err(SearchError::Transient(format!(
            "Jina Reader returned no content for {target}"
        )));
    }
    let title = text_of(data, "title");
    let url = text_of(data, "url");
    Ok(vec![SearchResultItem {
        title: if title.is_empty() {
            target.to_owned()
        } else {
            title
        },
        content,
        url: if url.is_empty() {
            target.to_owned()
        } else {
            url
        },
        source_input: target.to_owned(),
    }])
}

fn querit_contents(
    call: &ProviderCall,
    target: &str,
) -> Result<Vec<SearchResultItem>, SearchError> {
    let url = call.endpoint("/v1/contents")?;
    let payload = call.send(
        call.client
            .post(url)
            .header(AUTHORIZATION, format!("Bearer {}", call.key()?))
            .header(CONTENT_TYPE, "application/json")
            // Querit returns a title only when metadata is explicitly requested.
            .json(&json!({ "urls": [target], "format": "markdown", "extrasMeta": true })),
    )?;
    if payload.get("error_code").and_then(Value::as_i64) != Some(200) {
        return Err(SearchError::Transient(format!(
            "Querit fetch failed: {}",
            text_of(&payload, "error_msg")
        )));
    }
    let page = array_of(&payload, &["results"])
        .first()
        .cloned()
        .unwrap_or(Value::Null);
    let content = text_of(&page, "content");
    if content.is_empty() {
        return Err(SearchError::Transient(format!(
            "Querit returned no content for {target}"
        )));
    }
    let title = page
        .get("extrasMeta")
        .map(|meta| text_of(meta, "title"))
        .unwrap_or_default();
    let url = text_of(&page, "url");
    Ok(vec![SearchResultItem {
        title: if title.is_empty() {
            target.to_owned()
        } else {
            title
        },
        content,
        url: if url.is_empty() {
            target.to_owned()
        } else {
            url
        },
        source_input: target.to_owned(),
    }])
}

fn firecrawl_scrape(
    call: &ProviderCall,
    target: &str,
) -> Result<Vec<SearchResultItem>, SearchError> {
    let url = call.endpoint("/v2/scrape")?;
    let payload = call.send(firecrawl_auth(
        call,
        call.client
            .post(url)
            .json(&json!({ "url": target, "formats": ["markdown"] })),
    ))?;
    if payload.get("success").and_then(Value::as_bool) == Some(false) {
        return Err(SearchError::Transient(format!(
            "Firecrawl fetch failed: {}",
            first_text(&payload, &["error"])
        )));
    }
    let data = payload.get("data").cloned().unwrap_or(Value::Null);
    let content = text_of(&data, "markdown");
    if content.is_empty() {
        return Err(SearchError::Transient(format!(
            "Firecrawl returned no content for {target}"
        )));
    }
    let metadata = data.get("metadata").cloned().unwrap_or(Value::Null);
    // Firecrawl declares title as `string | string[]`; accept both forms.
    let title = match metadata.get("title") {
        Some(Value::String(title)) => title.trim().to_owned(),
        Some(Value::Array(titles)) => titles
            .first()
            .and_then(Value::as_str)
            .unwrap_or_default()
            .trim()
            .to_owned(),
        _ => String::new(),
    };
    let url = text_of(&metadata, "sourceURL");
    Ok(vec![SearchResultItem {
        title: if title.is_empty() {
            target.to_owned()
        } else {
            title
        },
        content,
        url: if url.is_empty() {
            target.to_owned()
        } else {
            url
        },
        source_input: target.to_owned(),
    }])
}

// ------------------------------------------------------------------ Utilities

/// Retry a failed request against the paired built-in host only. User-configured hosts
/// must not be silently redirected.
fn with_builtin_host_fallback(
    call: &ProviderCall,
    builtin: &[&str],
    run: impl Fn(&Url) -> Result<Value, SearchError>,
) -> Result<Value, SearchError> {
    let host = call.host()?;
    let configured = host.as_str().trim_end_matches('/').to_owned();
    let first = run(&host);
    let Err(error) = first else {
        return first;
    };
    // Retrying cannot fix configuration errors, and cancellation must propagate unchanged.
    if !matches!(error, SearchError::Transient(_)) {
        return Err(error);
    }
    let Some(alternate) = builtin
        .iter()
        .find(|candidate| !candidate.eq_ignore_ascii_case(&configured))
        .filter(|_| {
            builtin
                .iter()
                .any(|candidate| candidate.eq_ignore_ascii_case(&configured))
        })
    else {
        return Err(error);
    };
    let alternate = parse_api_host(call.provider.kind, alternate)?;
    run(&alternate)
}

fn urlencode(value: &str) -> String {
    let mut encoded = String::with_capacity(value.len());
    for byte in value.as_bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                encoded.push(*byte as char)
            }
            other => encoded.push_str(&format!("%{other:02X}")),
        }
    }
    encoded
}

pub(crate) fn is_http_url(value: &str) -> bool {
    Url::parse(value.trim()).is_ok_and(|url| matches!(url.scheme(), "http" | "https"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_api_host_keeps_its_own_path_prefix_when_an_endpoint_is_appended() {
        let host = Url::parse("https://gateway.example/tavily").expect("test url");
        assert_eq!(
            join_path(&host, "/search").expect("join").as_str(),
            "https://gateway.example/tavily/search"
        );
        let bare = Url::parse("https://api.tavily.com").expect("test url");
        assert_eq!(
            join_path(&bare, "/search").expect("join").as_str(),
            "https://api.tavily.com/search"
        );
    }

    #[test]
    fn http_is_only_allowed_on_loopback() {
        assert!(parse_api_host(SearchProviderKind::Searxng, "http://localhost:8080").is_ok());
        assert!(parse_api_host(SearchProviderKind::Searxng, "http://127.0.0.1:8080").is_ok());
        assert!(parse_api_host(SearchProviderKind::Searxng, "http://searx.example").is_err());
        assert!(
            parse_api_host(SearchProviderKind::Tavily, "https://user:pw@api.tavily.com").is_err()
        );
        assert!(parse_api_host(SearchProviderKind::Tavily, "").is_err());
    }

    #[test]
    fn the_exa_mcp_payload_parses_from_sse_lines_and_from_a_plain_body() {
        let sse = "event: message\ndata: {\"result\":{\"content\":[{\"type\":\"text\",\"text\":\"Title: A\\nURL: https://a.example\\nText: alpha\"}]}}\ndata: [DONE]\n";
        let parsed = parse_exa_mcp_payload(sse);
        assert_eq!(
            parsed,
            vec![(
                "A".to_owned(),
                "https://a.example".to_owned(),
                "alpha".to_owned()
            )]
        );

        let plain = "{\"result\":{\"content\":[{\"type\":\"text\",\"text\":\"Title: B\\nURL: https://b.example\\nText: beta\\nmore\"}]}}";
        let parsed = parse_exa_mcp_payload(plain);
        assert_eq!(parsed[0].0, "B");
        assert_eq!(parsed[0].2, "beta\nmore");
    }

    #[test]
    fn a_query_is_percent_encoded_for_the_jina_search_path() {
        assert_eq!(urlencode("a b/c?d"), "a%20b%2Fc%3Fd");
        assert_eq!(urlencode("中文"), "%E4%B8%AD%E6%96%87");
    }

    #[test]
    fn first_text_walks_the_fallback_chain() {
        let value = json!({ "summary": "  ", "snippet": " s " });
        assert_eq!(first_text(&value, &["summary", "snippet"]), "s");
        assert_eq!(first_text(&value, &["nope"]), "");
    }

    // ------------------------------------------------------- Wire protocol fixtures
    //
    // These tests use real HTTP against a local `TcpListener`, including raw request
    // lines, authentication headers, request bodies, and response parsing. Credentials
    // are held directly in `ProviderCall`, so user configuration is untouched.

    use std::io::{Read, Write};
    use std::net::TcpListener;

    /// Serves one fixed JSON response and returns the raw received request.
    fn serve_once(
        body: impl Into<String>,
    ) -> (std::net::SocketAddr, std::thread::JoinHandle<String>) {
        let body: String = body.into();
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind fixture");
        let address = listener.local_addr().expect("fixture address");
        let handle = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("accept fixture");
            stream
                .set_read_timeout(Some(Duration::from_secs(10)))
                .expect("read timeout");
            let mut received = Vec::new();
            let mut buffer = [0_u8; 4096];
            loop {
                let read = stream.read(&mut buffer).expect("read request");
                if read == 0 {
                    break;
                }
                received.extend_from_slice(&buffer[..read]);
                let text = String::from_utf8_lossy(&received).into_owned();
                let Some((headers, rest)) = text.split_once("\r\n\r\n") else {
                    continue;
                };
                let length = headers
                    .lines()
                    .find_map(|line| {
                        line.strip_prefix("content-length: ")
                            .or_else(|| line.strip_prefix("Content-Length: "))
                    })
                    .and_then(|value| value.trim().parse::<usize>().ok())
                    .unwrap_or(0);
                if rest.len() >= length {
                    break;
                }
            }
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            stream
                .write_all(response.as_bytes())
                .expect("write response");
            stream.flush().ok();
            String::from_utf8_lossy(&received).into_owned()
        });
        (address, handle)
    }

    fn call_against(
        address: std::net::SocketAddr,
        kind: SearchProviderKind,
        api_key: Option<&str>,
    ) -> ProviderCall {
        ProviderCall {
            client: crate::http_util::client().expect("client"),
            provider: ResolvedSearchProvider {
                kind,
                api_host: format!("http://{address}"),
                engines: Vec::new(),
                basic_auth_username: String::new(),
            },
            execution: SearchExecutionConfig {
                max_results: 2,
                ..Default::default()
            },
            api_key: api_key.map(str::to_owned),
            basic_auth_password: None,
            // These fixtures serve from loopback, so the direct-fetch paths under
            // test must be allowed to reach it.
            allow_local_targets: true,
        }
    }

    #[test]
    fn tavily_sends_a_bearer_key_and_maps_its_result_rows() {
        let (address, server) = serve_once(
            r#"{"query":"q","request_id":"r","response_time":1,"results":[
                {"title":" A ","content":" alpha ","url":"https://a.example"},
                {"title":"B","content":"beta","url":"https://b.example"},
                {"title":"C","content":"gamma","url":"https://c.example"}
            ]}"#,
        );
        let call = call_against(address, SearchProviderKind::Tavily, Some("sk-tavily"));
        let results = tavily_search(&call, "q").expect("tavily search");
        let request = server.join().expect("fixture thread");

        assert!(request.starts_with("POST /search "), "{request}");
        assert!(
            request.contains("Authorization: Bearer sk-tavily")
                || request.contains("authorization: Bearer sk-tavily"),
            "the authorization header must be sent on the wire: {request}"
        );
        assert!(request.contains("\"max_results\":2"), "{request}");
        // Enforce `max_results` locally even if the upstream exceeds the requested limit.
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].title, "A");
        assert_eq!(results[0].content, "alpha");
        assert_eq!(results[0].url, "https://a.example");
        assert_eq!(results[0].source_input, "q");
    }

    #[test]
    fn a_missing_required_key_fails_before_any_request_is_sent() {
        // No listener exists, proving validation must prevent any connection attempt.
        let call = call_against(
            "127.0.0.1:1".parse().unwrap(),
            SearchProviderKind::Tavily,
            None,
        );
        let error =
            tavily_search(&call, "q").expect_err("a missing API key must prevent the request");
        assert!(matches!(error, SearchError::Config(_)), "{error:?}");
    }

    #[test]
    fn firecrawl_stays_anonymous_without_a_key_and_reads_its_web_rows() {
        let (address, server) = serve_once(
            r#"{"success":true,"data":{"web":[
                {"title":"A","markdown":"alpha","url":"https://a.example"},
                {"title":"B","description":"beta","url":"https://b.example"}
            ]}}"#,
        );
        let call = call_against(address, SearchProviderKind::Firecrawl, None);
        let results = firecrawl_search(&call, "q").expect("firecrawl search");
        let request = server.join().expect("fixture thread");

        assert!(request.starts_with("POST /v2/search "), "{request}");
        // Anonymous access must omit `Authorization`; an empty header is an auth failure.
        assert!(
            !request.to_ascii_lowercase().contains("authorization:"),
            "anonymous requests must not include an authorization header: {request}"
        );
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].content, "alpha");
        // Fall back to `description` when markdown is absent.
        assert_eq!(results[1].content, "beta");
    }

    #[test]
    fn an_upstream_status_code_becomes_a_transient_failure_not_a_panic() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind fixture");
        let address = listener.local_addr().expect("fixture address");
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("accept fixture");
            let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
            let mut buffer = [0_u8; 4096];
            let _ = stream.read(&mut buffer);
            let body = "{\"error\":\"rate limited\"}";
            let response = format!(
                "HTTP/1.1 429 Too Many Requests\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(response.as_bytes());
        });
        let call = call_against(address, SearchProviderKind::Firecrawl, None);
        let error = firecrawl_search(&call, "q").expect_err("429 is not success");
        let _ = server.join();
        assert!(matches!(error, SearchError::Transient(_)), "{error:?}");
    }

    #[test]
    fn bocha_reports_its_in_band_error_code_instead_of_returning_nothing() {
        let (address, server) = serve_once(
            r#"{"code":403,"msg":"quota exhausted","data":{"queryContext":{"originalQuery":"q"},"webPages":{"value":[]}}}"#,
        );
        let call = call_against(address, SearchProviderKind::Bocha, Some("sk-bocha"));
        let error =
            bocha_search(&call, "q").expect_err("an in-band error code must become a failure");
        let _ = server.join();
        // Bocha uses HTTP 200 with `code != 200` for failures; treating it as an
        // empty result would hide exhausted quota.
        assert!(error.message().contains("quota exhausted"), "{error:?}");
    }

    // ------------------------------------------------- Per-backend result shaping
    //
    // The conversation's numbers reach a backend only as that backend's own
    // parameters: a result count under the backend's own field and ceiling, a
    // per-result token cap where the backend has a length parameter or korat
    // truncates the page itself. These fixtures read the raw request to prove
    // what was (and was not) sent.

    /// The numbers under test, with no domain rules.
    fn shaping(
        max_results: u32,
        compression_cutoff: u32,
        fetch_compression_cutoff: u32,
    ) -> SearchExecutionConfig {
        SearchExecutionConfig {
            max_results,
            compression_cutoff,
            fetch_compression_cutoff,
            ..Default::default()
        }
    }

    fn call_shaped(
        address: std::net::SocketAddr,
        kind: SearchProviderKind,
        api_key: Option<&str>,
        execution: SearchExecutionConfig,
    ) -> ProviderCall {
        ProviderCall {
            execution,
            ..call_against(address, kind, api_key)
        }
    }

    /// A call that never connects, for the arithmetic that decides what is sent.
    fn offline_call(kind: SearchProviderKind, execution: SearchExecutionConfig) -> ProviderCall {
        call_shaped("127.0.0.1:1".parse().unwrap(), kind, Some("k"), execution)
    }

    /// The JSON body of a captured raw request.
    fn request_body(request: &str) -> Value {
        let (_, body) = request
            .split_once("\r\n\r\n")
            .expect("a request has a header block");
        serde_json::from_str(body).unwrap_or_else(|error| panic!("{error}: {body}"))
    }

    #[test]
    fn a_result_count_is_held_to_the_backends_own_ceiling_and_zero_sends_none() {
        use SearchProviderKind::*;
        let requested =
            |kind, max_results| offline_call(kind, shaping(max_results, 0, 0)).requested_results();
        // Tavily takes at most 20, so 30 is sent as 20; a count under the
        // ceiling is sent as it is.
        assert_eq!(requested(Tavily, 30), Some(20));
        assert_eq!(requested(Tavily, 7), Some(7));
        assert_eq!(requested(Jina, 100), Some(20));
        assert_eq!(requested(Exa, 100), Some(100));
        assert_eq!(requested(ExaMcp, 100), Some(100));
        assert_eq!(requested(Firecrawl, 100), Some(100));
        assert_eq!(requested(Zhipu, 80), Some(50));
        assert_eq!(requested(Bocha, 80), Some(50));
        // SearXNG's ceiling bounds how many pages korat reads.
        assert_eq!(requested(Searxng, 80), Some(50));
        // 0 omits the field everywhere, SearXNG included (it reads every page).
        for kind in [
            Zhipu, Tavily, Searxng, Exa, ExaMcp, Bocha, Querit, Jina, Firecrawl,
        ] {
            assert_eq!(requested(kind, 0), None, "{kind:?}");
        }
        // The local fetch provider has no search capability, so no count at all.
        assert_eq!(requested(Fetch, 5), None);
        // `result_ceiling` follows it: no count keeps everything.
        assert_eq!(
            offline_call(Tavily, shaping(0, 0, 0)).result_ceiling(),
            usize::MAX
        );
        assert_eq!(offline_call(Tavily, shaping(30, 0, 0)).result_ceiling(), 20);
    }

    #[test]
    fn a_content_cap_exists_only_where_the_backend_has_one_and_never_dips_below_its_floor() {
        use SearchCapability::{FetchUrls, SearchKeywords};
        use SearchProviderKind::*;
        let cap = |kind, capability, search_cap, fetch_cap| {
            offline_call(kind, shaping(5, search_cap, fetch_cap)).content_token_cap(capability)
        };
        // Each leg reads its own number and never the other's.
        assert_eq!(cap(Exa, SearchKeywords, 300, 0), Some(300));
        assert_eq!(cap(Exa, SearchKeywords, 0, 300), None);
        assert_eq!(cap(Fetch, FetchUrls, 0, 300), Some(300));
        assert_eq!(cap(Fetch, FetchUrls, 300, 0), None);
        // Zero is "no cap" and is never raised to a floor.
        assert_eq!(cap(Jina, SearchKeywords, 0, 0), None);
        assert_eq!(cap(Jina, FetchUrls, 0, 0), None);
        // Jina's smallest accepted value is 500 on both of its legs.
        assert_eq!(cap(Jina, SearchKeywords, 100, 0), Some(500));
        assert_eq!(cap(Jina, FetchUrls, 0, 100), Some(500));
        assert_eq!(cap(Jina, SearchKeywords, 3_000, 0), Some(3_000));
        // SearXNG and local fetch truncate locally, so any positive value works.
        assert_eq!(cap(Searxng, SearchKeywords, 1, 0), Some(1));
        assert_eq!(cap(Fetch, FetchUrls, 0, 1), Some(1));
        // Held to the storage ceiling whatever was stored.
        assert_eq!(
            cap(
                Exa,
                SearchKeywords,
                crate::model::MAX_SEARCH_CUTOFF_LIMIT * 2,
                0
            ),
            Some(crate::model::MAX_SEARCH_CUTOFF_LIMIT)
        );
        // A backend with no content parameter is offered no cap, set or not.
        for kind in [Zhipu, Tavily, ExaMcp, Bocha, Querit, Firecrawl] {
            assert_eq!(cap(kind, SearchKeywords, 500, 500), None, "{kind:?} search");
        }
        for kind in [Querit, Firecrawl] {
            assert_eq!(cap(kind, FetchUrls, 500, 500), None, "{kind:?} fetch");
        }
        // And a capability the backend lacks has nothing to cap.
        assert_eq!(cap(Fetch, SearchKeywords, 500, 500), None);
    }

    #[test]
    fn tavily_clamps_an_oversized_count_to_its_ceiling_both_on_the_wire_and_locally() {
        let rows: Vec<String> = (0..25)
            .map(|index| {
                format!(r#"{{"title":"T{index}","content":"c{index}","url":"https://e.example/{index}"}}"#)
            })
            .collect();
        let (address, server) = serve_once(format!(r#"{{"results":[{}]}}"#, rows.join(",")));
        let call = call_shaped(
            address,
            SearchProviderKind::Tavily,
            Some("sk"),
            shaping(30, 0, 0),
        );
        let results = tavily_search(&call, "q").expect("tavily search");
        let request = server.join().expect("fixture thread");

        assert_eq!(request_body(&request)["max_results"], 20, "{request}");
        assert_eq!(results.len(), 20, "the local take uses the clamped number");
    }

    #[test]
    fn exa_sends_the_token_cap_as_characters_and_the_count_as_num_results() {
        let (address, server) =
            serve_once(r#"{"results":[{"title":"A","text":"alpha","url":"https://a.example"}]}"#);
        let call = call_shaped(
            address,
            SearchProviderKind::Exa,
            Some("sk-exa"),
            shaping(7, 300, 0),
        );
        let results = exa_search(&call, "q").expect("exa search");
        let request = server.join().expect("fixture thread");

        assert!(request.starts_with("POST /search "), "{request}");
        let body = request_body(&request);
        // 300 tokens at 4 characters each.
        assert_eq!(body["contents"]["text"]["maxCharacters"], 1_200, "{body}");
        assert_eq!(body["numResults"], 7, "{body}");
        assert_eq!(results[0].content, "alpha");

        // The count is held to Exa's ceiling of 100.
        let (address, server) = serve_once(r#"{"results":[]}"#);
        let call = call_shaped(
            address,
            SearchProviderKind::Exa,
            Some("sk-exa"),
            shaping(100, 1, 0),
        );
        exa_search(&call, "q").expect("exa search");
        let body = request_body(&server.join().expect("fixture thread"));
        assert_eq!(body["numResults"], 100);
        assert_eq!(body["contents"]["text"]["maxCharacters"], 4);
    }

    #[test]
    fn exa_with_no_cap_asks_for_full_text_and_with_no_count_sends_none() {
        let (address, server) = serve_once(r#"{"results":[]}"#);
        let call = call_shaped(
            address,
            SearchProviderKind::Exa,
            Some("sk-exa"),
            shaping(0, 0, 0),
        );
        exa_search(&call, "q").expect("exa search");
        let body = request_body(&server.join().expect("fixture thread"));
        assert_eq!(body["contents"], json!({ "text": true }), "{body}");
        assert!(body.get("numResults").is_none(), "{body}");
    }

    #[test]
    fn zhipu_sends_the_result_count() {
        let (address, server) = serve_once(
            r#"{"search_result":[{"title":"A","content":"alpha","link":"https://a.example"}]}"#,
        );
        let call = call_shaped(
            address,
            SearchProviderKind::Zhipu,
            Some("sk-zhipu"),
            shaping(2, 0, 0),
        );
        let results = zhipu_search(&call, "q").expect("zhipu search");
        let request = server.join().expect("fixture thread");

        let body = request_body(&request);
        assert_eq!(body["count"], 2, "{body}");
        assert_eq!(body["search_query"], "q");
        assert_eq!(results.len(), 1);

        // No count means no field: Zhipu's own default stands.
        let (address, server) = serve_once(r#"{"search_result":[]}"#);
        let call = call_shaped(
            address,
            SearchProviderKind::Zhipu,
            Some("sk-zhipu"),
            shaping(0, 0, 0),
        );
        zhipu_search(&call, "q").expect("zhipu search");
        let body = request_body(&server.join().expect("fixture thread"));
        assert!(body.get("count").is_none(), "{body}");
    }

    #[test]
    fn jina_search_sends_the_count_as_a_query_pair_and_the_cap_as_a_header() {
        let reply = r#"{"data":[{"title":"A","content":"alpha","url":"https://a.example"}]}"#;

        // 100 tokens is under Jina's floor, so 500 is what goes out. The count is
        // held to Jina's ceiling of 20.
        let (address, server) = serve_once(reply);
        let call = call_shaped(
            address,
            SearchProviderKind::Jina,
            Some("sk-jina"),
            shaping(30, 100, 0),
        );
        let results = jina_search(&call, "q").expect("jina search");
        let request = server.join().expect("fixture thread");
        assert!(request.starts_with("GET /q?count=20 "), "{request}");
        assert!(
            request
                .to_ascii_lowercase()
                .contains("\r\nx-max-tokens: 500\r\n"),
            "{request}"
        );
        assert_eq!(results[0].content, "alpha");

        // A cap above the floor goes out as it is.
        let (address, server) = serve_once(reply);
        let call = call_shaped(
            address,
            SearchProviderKind::Jina,
            Some("sk-jina"),
            shaping(3, 3_000, 0),
        );
        jina_search(&call, "q").expect("jina search");
        let request = server.join().expect("fixture thread");
        assert!(request.starts_with("GET /q?count=3 "), "{request}");
        assert!(
            request
                .to_ascii_lowercase()
                .contains("\r\nx-max-tokens: 3000\r\n"),
            "{request}"
        );

        // Zero for both sends neither, so Jina's defaults stand.
        let (address, server) = serve_once(reply);
        let call = call_shaped(
            address,
            SearchProviderKind::Jina,
            Some("sk-jina"),
            shaping(0, 0, 0),
        );
        jina_search(&call, "q").expect("jina search");
        let request = server.join().expect("fixture thread");
        assert!(request.starts_with("GET /q "), "{request}");
        assert!(
            !request.to_ascii_lowercase().contains("x-max-tokens"),
            "{request}"
        );
    }

    #[test]
    fn jina_reader_sends_the_fetch_cap_as_a_header_and_not_the_search_cap() {
        let reply =
            r#"{"data":{"title":"T","content":"page text","url":"https://example.com/page"}}"#;
        let target = "https://example.com/page";

        // The search cap is a different leg's number: only the fetch cap is read.
        let (address, server) = serve_once(reply);
        let call = call_shaped(
            address,
            SearchProviderKind::Jina,
            None,
            shaping(5, 9_000, 100),
        );
        let results = jina_reader(&call, target).expect("jina reader");
        let request = server.join().expect("fixture thread");
        assert!(
            request
                .to_ascii_lowercase()
                .contains("\r\nx-max-tokens: 500\r\n"),
            "{request}"
        );
        assert_eq!(results[0].content, "page text");

        let (address, server) = serve_once(reply);
        let call = call_shaped(
            address,
            SearchProviderKind::Jina,
            None,
            shaping(5, 9_000, 0),
        );
        jina_reader(&call, target).expect("jina reader");
        let request = server.join().expect("fixture thread");
        assert!(
            !request.to_ascii_lowercase().contains("x-max-tokens"),
            "{request}"
        );
    }

    /// Firecrawl, Tavily and the rest have no content-length parameter, so
    /// neither the request nor the result is shaped by a token cap: what the
    /// upstream returns is what the model gets.
    #[test]
    fn a_backend_without_a_content_parameter_returns_its_content_untruncated() {
        let long = "x".repeat(4_000);
        let rows = format!(
            r#"{{"success":true,"data":{{"web":[{{"title":"A","markdown":"{long}","url":"https://a.example"}}]}}}}"#
        );
        let (address, server) = serve_once(rows);
        let call = call_shaped(
            address,
            SearchProviderKind::Firecrawl,
            None,
            shaping(5, 10, 10),
        );
        let results = firecrawl_search(&call, "q").expect("firecrawl search");
        let request = server.join().expect("fixture thread");
        assert_eq!(results[0].content, long);
        assert!(!request.contains("maxCharacters"), "{request}");

        let scrape = format!(
            r#"{{"success":true,"data":{{"markdown":"{long}","metadata":{{"title":"T","sourceURL":"https://a.example"}}}}}}"#
        );
        let (address, server) = serve_once(scrape);
        let call = call_shaped(
            address,
            SearchProviderKind::Firecrawl,
            None,
            shaping(5, 10, 10),
        );
        let results = firecrawl_scrape(&call, "https://a.example").expect("firecrawl scrape");
        server.join().expect("fixture thread");
        assert_eq!(results[0].content, long);

        let tavily = format!(
            r#"{{"results":[{{"title":"A","content":"{long}","url":"https://a.example"}}]}}"#
        );
        let (address, server) = serve_once(tavily);
        let call = call_shaped(
            address,
            SearchProviderKind::Tavily,
            Some("sk"),
            shaping(5, 10, 10),
        );
        let results = tavily_search(&call, "q").expect("tavily search");
        server.join().expect("fixture thread");
        assert_eq!(results[0].content, long);
    }

    #[test]
    fn local_truncation_cuts_to_the_cap_marks_the_cut_and_leaves_short_text_alone() {
        let long = "x".repeat(4_000);
        // 100 tokens of ASCII is 400 characters.
        let cut = truncate_to_cap(long.clone(), Some(100));
        assert_eq!(cut, format!("{}...", "x".repeat(400)));
        // No cap, or text under the cap, comes back as it was.
        assert_eq!(truncate_to_cap(long.clone(), None), long);
        assert_eq!(truncate_to_cap("tiny".to_owned(), Some(100)), "tiny");
        // A cut never splits a multibyte character.
        let cjk = "中文".repeat(100);
        let cut = truncate_to_cap(cjk.clone(), Some(10));
        assert!(cut.ends_with("..."), "{cut}");
        assert!(cjk.starts_with(cut.trim_end_matches("...")));
    }

    #[test]
    fn the_local_fetch_provider_truncates_each_page_to_the_fetch_cap() {
        let page = format!(
            "<html><head><title>T</title></head><body><p>{}</p></body></html>",
            "word ".repeat(1_000)
        );

        // 100 tokens is about 400 characters of a 5 000 character page.
        let (address, server) = serve_once(page.clone());
        let call = call_shaped(address, SearchProviderKind::Fetch, None, shaping(5, 0, 100));
        let target = format!("http://{address}/page");
        let results = fetch_local(&call, &target).expect("local fetch");
        server.join().expect("fixture thread");
        let content = &results[0].content;
        assert!(content.ends_with("..."), "{content}");
        assert!(
            content.chars().count() <= 403,
            "{}",
            content.chars().count()
        );

        // No cap keeps the whole page, even with a tight SEARCH cap beside it:
        // the legs do not share a number.
        let (address, server) = serve_once(page);
        let call = call_shaped(address, SearchProviderKind::Fetch, None, shaping(5, 1, 0));
        let target = format!("http://{address}/page");
        let results = fetch_local(&call, &target).expect("local fetch");
        server.join().expect("fixture thread");
        assert!(!results[0].content.ends_with("..."));
        assert!(results[0].content.chars().count() > 4_000);
    }
}
