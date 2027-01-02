//! Instructions retired, for `--bench`: what a frame costs, apart from how fast the cores ran and what else was running.

/// Instructions the calling thread has run since it began, or 0 where the system does not say.
pub fn thread() -> u64 {
    #[cfg(target_os = "macos")]
    {
        use std::ffi::{c_int, c_void};
        type SelfCounts = unsafe extern "C" fn(u32, *mut c_void, usize) -> c_int;
        static CALL: std::sync::OnceLock<Option<SelfCounts>> = std::sync::OnceLock::new();
        // (not in the SDK's headers, so looked for by name: a system without it counts nothing)
        // SAFETY: the symbol, when there, is `int thread_selfcounts(kind, void *, size_t)` of libsystem_kernel.
        let call = *CALL.get_or_init(|| unsafe {
            let f = libc::dlsym(libc::RTLD_DEFAULT, c"thread_selfcounts".as_ptr());
            (!f.is_null()).then(|| std::mem::transmute::<*mut c_void, SelfCounts>(f))
        });
        let mut counts = [0u64; 2];
        // SAFETY: kind 1 fills two u64s, instructions then cycles.
        if let Some(call) = call
            && unsafe { call(1, counts.as_mut_ptr().cast(), size_of_val(&counts)) } == 0
        {
            return counts[0];
        }
    }
    0
}

/// Instructions every thread of the process has run, those that ended too.
pub fn process() -> u64 {
    #[cfg(target_os = "macos")]
    {
        // SAFETY: a plain struct of integers the call fills in.
        let mut info: libc::rusage_info_v4 = unsafe { std::mem::zeroed() };
        // SAFETY: the buffer is what flavour 4 writes.
        if unsafe { libc::proc_pid_rusage(libc::getpid(), libc::RUSAGE_INFO_V4, (&raw mut info).cast()) } == 0 {
            return info.ri_instructions;
        }
    }
    0
}
