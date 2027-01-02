//! Local author session. It never enters the instance protocol or saved settings.
use super::accounts::{self, Account, Listing};
use crate::app::App;
use fluent::el::repaint;
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Default)]
pub struct Session {
    pub accounts: Vec<Account>,
    pub listings: Vec<Listing>,
    pub platform: &'static str,
    pub token: String,
    pub repo: String,
    pub pending: Option<(&'static str, String)>,
    pub error: Option<String>,
    pub receipt: Option<String>,
    request: Option<u64>,
}

impl Session {
    pub fn busy(&self) -> bool {
        self.request.is_some()
    }
    pub fn provider(&self) -> &'static str {
        if self.platform.is_empty() {
            "github"
        } else {
            self.platform
        }
    }
    pub fn cancel(&mut self) {
        self.token.clear();
        self.pending = None;
    }
    pub fn has(&self, platform: &str, id: u64) -> bool {
        self.accounts
            .iter()
            .any(|a| a.platform == platform && a.id == id)
    }
    pub fn github(&self) -> bool {
        self.accounts.iter().any(|a| a.platform == "github")
    }
    pub fn covers(&self, item: &Listing) -> bool {
        self.github()
            && !item.owners.is_empty()
            && item.owners.iter().all(|(p, id, _)| self.has(p, *id))
    }
    pub fn mine(&self) -> impl Iterator<Item = &Listing> {
        self.listings
            .iter()
            .filter(|item| item.owners.iter().any(|(p, id, _)| self.has(p, *id)))
    }
    pub fn sign_out(&mut self, platform: &str, id: u64) {
        if self.busy() {
            return;
        }
        self.accounts
            .retain(|a| !(a.platform == platform && a.id == id));
        self.cancel();
        self.error = None;
        self.receipt = None;
        if self.accounts.is_empty() {
            self.listings.clear();
        }
    }
}

enum Work {
    Login(&'static str, String),
    Refresh,
    Submit(Vec<Account>, &'static str, String),
}

enum Done {
    Catalog(Option<Account>, Result<Vec<Listing>, String>),
    Sent(String),
}

fn begin(app: &mut App, work: Work) {
    static TICKET: AtomicU64 = AtomicU64::new(1);
    let Some(s) = &mut app.store.shelf else {
        return;
    };
    if s.author.busy() || app.demo {
        return;
    }
    let ticket = TICKET.fetch_add(1, Ordering::Relaxed);
    s.author.request = Some(ticket);
    s.author.error = None;
    s.author.receipt = None;
    s.author.cancel();
    repaint();
    app.spawn(move |task| {
        let result = match work {
            Work::Login(host, token) => {
                accounts::login(host, token).map(|a| Done::Catalog(Some(a), accounts::listings()))
            }
            Work::Refresh => Ok(Done::Catalog(None, accounts::listings())),
            Work::Submit(users, action, target) => {
                accounts::submit(&users, action, &target).map(Done::Sent)
            }
        };
        task.post(move |app| {
            // Ignore a completion from a previous dialog, even on the same instance.
            let Some(s) = &mut app.store.shelf else {
                return;
            };
            let a = &mut s.author;
            if a.request != Some(ticket) {
                return;
            }
            a.request = None;
            match result {
                Err(error) => a.error = Some(error),
                Ok(Done::Sent(url)) => {
                    a.receipt = Some(url);
                    a.repo.clear();
                }
                Ok(Done::Catalog(account, result)) => {
                    if let Some(user) = account {
                        a.accounts
                            .retain(|v| v.id != user.id || v.platform != user.platform);
                        a.accounts.push(user);
                    }
                    match result {
                        Ok(items) => a.listings = items,
                        Err(error) => a.error = Some(error),
                    }
                }
            }
            repaint();
        });
    });
}

pub fn login(app: &mut App) {
    let Some(s) = &mut app.store.shelf else {
        return;
    };
    if s.author.busy() || s.author.token.trim().is_empty() {
        return;
    }
    let host = s.author.provider();
    let token = std::mem::take(&mut s.author.token);
    begin(app, Work::Login(host, token));
}

pub fn refresh(app: &mut App) {
    if app
        .store
        .shelf
        .as_ref()
        .is_some_and(|s| !s.author.accounts.is_empty())
    {
        begin(app, Work::Refresh);
    }
}

pub fn confirm(app: &mut App) {
    let Some(s) = &mut app.store.shelf else {
        return;
    };
    let a = &mut s.author;
    let Some((action, target)) = a.pending.take() else {
        return;
    };
    if a.busy() || !a.github() || target.is_empty() {
        return;
    }
    let users = a.accounts.clone();
    begin(app, Work::Submit(users, action, target));
}
