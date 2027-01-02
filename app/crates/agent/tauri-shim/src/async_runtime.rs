//! Tauri's shared Tokio runtime.

use std::future::Future;
use std::sync::OnceLock;

pub use tokio::task::JoinHandle;
use tokio::runtime::Runtime;

/// How many threads the runtime runs its tasks on; 0, one a core.
static WORKERS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// How many threads the runtime runs its tasks on, said before it starts: a program the host lives in may want a few
/// rather than one a core. Blocking work has threads of its own either way.
pub fn set_worker_threads(threads: usize) {
    WORKERS.store(threads, std::sync::atomic::Ordering::Relaxed);
}

fn runtime() -> &'static Runtime {
    static RUNTIME: OnceLock<Runtime> = OnceLock::new();
    RUNTIME.get_or_init(|| {
        let mut builder = tokio::runtime::Builder::new_multi_thread();
        match WORKERS.load(std::sync::atomic::Ordering::Relaxed) {
            0 => &mut builder,
            threads => builder.worker_threads(threads),
        }
        .enable_all()
        .thread_name("agent-host")
        .build()
        .expect("the host's async runtime could not start")
    })
}

pub fn handle() -> tokio::runtime::Handle {
    runtime().handle().clone()
}

pub fn spawn<F>(future: F) -> JoinHandle<F::Output>
where
    F: Future + Send + 'static,
    F::Output: Send + 'static,
{
    runtime().spawn(future)
}

pub fn spawn_blocking<F, R>(f: F) -> JoinHandle<R>
where
    F: FnOnce() -> R + Send + 'static,
    R: Send + 'static,
{
    runtime().spawn_blocking(f)
}

pub fn block_on<F: Future>(future: F) -> F::Output {
    runtime().block_on(future)
}
