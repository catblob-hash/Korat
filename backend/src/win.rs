//! The Win32 calls the Windows build makes, in one place: processes (alive, stop, the programs running), the job
//! object the engine runs in, the admin pipe's security descriptor, the display adapters. Everything else is in the
//! modules that use them, behind cfg(windows).

use std::ffi::{c_void, OsStr, OsString};
use std::io;
use std::os::windows::ffi::OsStringExt;
use std::path::PathBuf;
use std::ptr;
use std::sync::OnceLock;
use tokio::net::windows::named_pipe::{NamedPipeServer, PipeMode, ServerOptions};
use windows_sys::Win32::Devices::DeviceAndDriverInstallation::{
    SetupDiDestroyDeviceInfoList, SetupDiEnumDeviceInfo, SetupDiGetClassDevsW, SetupDiGetDeviceRegistryPropertyW, DIGCF_PRESENT,
    GUID_DEVCLASS_DISPLAY, HDEVINFO, SPDRP_DEVICEDESC, SPDRP_HARDWAREID, SP_DEVINFO_DATA,
};
use windows_sys::Win32::Foundation::{CloseHandle, LocalFree, SetHandleInformation, HANDLE, HANDLE_FLAG_INHERIT, HLOCAL, INVALID_HANDLE_VALUE, STILL_ACTIVE};
use windows_sys::Win32::Security::Authorization::{
    ConvertSidToStringSidW, ConvertStringSecurityDescriptorToSecurityDescriptorW, SDDL_REVISION_1,
};
use windows_sys::Win32::Security::{GetTokenInformation, TokenUser, PSECURITY_DESCRIPTOR, SECURITY_ATTRIBUTES, TOKEN_QUERY, TOKEN_USER};
use windows_sys::Win32::System::Console::{GetStdHandle, STD_ERROR_HANDLE, STD_INPUT_HANDLE, STD_OUTPUT_HANDLE};
use windows_sys::Win32::System::Diagnostics::ToolHelp::{CreateToolhelp32Snapshot, Process32FirstW, Process32NextW, PROCESSENTRY32W, TH32CS_SNAPPROCESS};
use windows_sys::Win32::System::JobObjects::{
    AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation, SetInformationJobObject,
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcess, GetExitCodeProcess, OpenProcess, OpenProcessToken, QueryFullProcessImageNameW, TerminateProcess,
    PROCESS_NAME_WIN32, PROCESS_QUERY_LIMITED_INFORMATION, PROCESS_TERMINATE,
};

pub use windows_sys::Win32::Foundation::{ERROR_ACCESS_DENIED, ERROR_PIPE_BUSY};
pub use windows_sys::Win32::System::Threading::{CREATE_BREAKAWAY_FROM_JOB, CREATE_NEW_PROCESS_GROUP, CREATE_NO_WINDOW, DETACHED_PROCESS};

/// A handle closed when dropped.
struct Handle(HANDLE);

impl Drop for Handle {
    fn drop(&mut self) {
        // SAFETY: a handle this module opened and nothing else closes.
        unsafe { CloseHandle(self.0) };
    }
}

fn open_process(pid: u32, access: u32) -> Option<Handle> {
    if pid == 0 {
        return None;
    }
    // SAFETY: plain call; a null handle is the failure.
    let h = unsafe { OpenProcess(access, 0, pid) };
    (!h.is_null()).then(|| Handle(h))
}

/// The process exists and has not exited (the same answer as kill(pid, 0) on Unix: a process this user cannot open
/// counts as not running).
pub fn alive(pid: u32) -> bool {
    let Some(h) = open_process(pid, PROCESS_QUERY_LIMITED_INFORMATION) else { return false };
    let mut code = 0u32;
    // SAFETY: an open process handle and a u32 to write to.
    let ok = unsafe { GetExitCodeProcess(h.0, &mut code) };
    ok != 0 && code == STILL_ACTIVE as u32
}

/// Ends a process at once (SIGKILL).
pub fn terminate(pid: u32) -> bool {
    let Some(h) = open_process(pid, PROCESS_TERMINATE) else { return false };
    // SAFETY: an open process handle with PROCESS_TERMINATE.
    unsafe { TerminateProcess(h.0, 1) != 0 }
}

/// The program file a process runs (None: gone, or not this user's to look at).
pub fn image_path(pid: u32) -> Option<PathBuf> {
    let h = open_process(pid, PROCESS_QUERY_LIMITED_INFORMATION)?;
    let mut buf = vec![0u16; 32768];
    let mut len = buf.len() as u32;
    // SAFETY: the buffer holds `len` u16s; on success `len` is the length written (no NUL).
    let ok = unsafe { QueryFullProcessImageNameW(h.0, PROCESS_NAME_WIN32, buf.as_mut_ptr(), &mut len) };
    (ok != 0).then(|| PathBuf::from(OsString::from_wide(&buf[..(len as usize).min(buf.len())])))
}

/// Every process with the program it runs (those this user can look at).
pub fn processes() -> Vec<(u32, PathBuf)> {
    let mut out = Vec::new();
    // SAFETY: a snapshot handle checked before use and closed after; the entry carries its size.
    unsafe {
        let snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
        if snap == INVALID_HANDLE_VALUE || snap.is_null() {
            return out;
        }
        let snap = Handle(snap);
        let mut e = PROCESSENTRY32W { dwSize: std::mem::size_of::<PROCESSENTRY32W>() as u32, ..Default::default() };
        let mut more = Process32FirstW(snap.0, &mut e);
        while more != 0 {
            if let Some(p) = image_path(e.th32ProcessID) {
                out.push((e.th32ProcessID, p));
            }
            more = Process32NextW(snap.0, &mut e);
        }
    }
    out
}

/// Makes this process's standard handles not inheritable. Windows hands every inheritable handle to a program started
/// (std's Command inherits handles), so a backend `start` launches would otherwise hold the pipes of the ssh session (or
/// of the front end) that ran `start`, and the command would not end before the backend does; the backend gets its own
/// standard handles (the log file) all the same.
pub fn std_handles_not_inherited() {
    for which in [STD_INPUT_HANDLE, STD_OUTPUT_HANDLE, STD_ERROR_HANDLE] {
        // SAFETY: plain calls on this process's own standard handles; a missing one is skipped, a failure ignored.
        unsafe {
            let h = GetStdHandle(which);
            if !h.is_null() && h != INVALID_HANDLE_VALUE {
                SetHandleInformation(h, HANDLE_FLAG_INHERIT, 0);
            }
        }
    }
}

/// A job object that kills every process in it when it closes, which it does when this process ends however it ends
/// (its handle is never closed before): the engine can never outlive the backend that started it.
fn kill_job() -> Option<HANDLE> {
    static JOB: OnceLock<usize> = OnceLock::new();
    let job = *JOB.get_or_init(|| {
        // SAFETY: plain calls; the job handle is checked, and closed when it cannot be set up.
        unsafe {
            let job = CreateJobObjectW(ptr::null(), ptr::null());
            if job.is_null() {
                return 0;
            }
            let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = Default::default();
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            let ok = SetInformationJobObject(
                job,
                JobObjectExtendedLimitInformation,
                &info as *const JOBOBJECT_EXTENDED_LIMIT_INFORMATION as *const c_void,
                std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            );
            if ok == 0 {
                CloseHandle(job);
                return 0;
            }
            job as usize
        }
    });
    (job != 0).then_some(job as HANDLE)
}

/// Puts a child process (its handle) into the job that ends with this process.
pub fn end_with_this_process(child: HANDLE) -> io::Result<()> {
    let job = kill_job().ok_or_else(|| io::Error::other("cannot create a job object"))?;
    // SAFETY: the job handle lives as long as this process; the child's handle is open (tokio's Child keeps it).
    if unsafe { AssignProcessToJobObject(job, child) } == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

// ------------------------------------------------------------------ the admin pipe

/// UTF-16 with a NUL at the end.
fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

/// A NUL-terminated UTF-16 string the system allocated.
unsafe fn from_wide_ptr(p: *const u16) -> String {
    let mut n = 0;
    while *p.add(n) != 0 {
        n += 1;
    }
    String::from_utf16_lossy(std::slice::from_raw_parts(p, n))
}

/// The SID of the user this process runs as ("S-1-5-21-..."): the same in an elevated and a normal token of the user.
fn user_sid() -> Option<String> {
    // SAFETY: the token handle is checked and closed; the TOKEN_USER is read from a buffer of the size the system asked
    // for (u64s: aligned for it); the SID string is freed with LocalFree as ConvertSidToStringSidW requires.
    unsafe {
        let mut tok: HANDLE = ptr::null_mut();
        if OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut tok) == 0 {
            return None;
        }
        let tok = Handle(tok);
        let mut len = 0u32;
        GetTokenInformation(tok.0, TokenUser, ptr::null_mut(), 0, &mut len);
        if len == 0 {
            return None;
        }
        let mut buf = vec![0u64; (len as usize).div_ceil(8)];
        if GetTokenInformation(tok.0, TokenUser, buf.as_mut_ptr().cast(), len, &mut len) == 0 {
            return None;
        }
        let user = &*(buf.as_ptr() as *const TOKEN_USER);
        let mut s: *mut u16 = ptr::null_mut();
        if ConvertSidToStringSidW(user.User.Sid, &mut s) == 0 || s.is_null() {
            return None;
        }
        let sid = from_wide_ptr(s);
        LocalFree(s as HLOCAL);
        Some(sid)
    }
}

/// The admin pipe's security descriptor: full access for this user and SYSTEM, no one else (a protected DACL, nothing
/// inherited). By the user's SID, so an elevated backend and a front end that is not (or the other way round) still
/// reach each other; the owner (OW) when the SID cannot be read.
fn pipe_sddl() -> &'static str {
    static SDDL: OnceLock<String> = OnceLock::new();
    SDDL.get_or_init(|| match user_sid() {
        Some(sid) => format!("D:P(A;;GA;;;{sid})(A;;GA;;;SY)"),
        None => "D:P(A;;GA;;;OW)(A;;GA;;;SY)".to_owned(),
    })
}

/// One instance of the admin pipe (`first`: fails when the name is taken already, e.g. by a backend of the same
/// instance that still runs), byte mode, local clients only, this user's only.
pub fn pipe_server(name: &OsStr, first: bool) -> io::Result<NamedPipeServer> {
    let sddl = wide(pipe_sddl());
    let mut sd: PSECURITY_DESCRIPTOR = ptr::null_mut();
    // SAFETY: a NUL-terminated SDDL string; the descriptor the call allocates is freed below with LocalFree, after
    // CreateNamedPipeW (inside create_with_security_attributes_raw) has copied it into the pipe.
    unsafe {
        if ConvertStringSecurityDescriptorToSecurityDescriptorW(sddl.as_ptr(), SDDL_REVISION_1, &mut sd, ptr::null_mut()) == 0 {
            return Err(io::Error::last_os_error());
        }
        let mut sa = SECURITY_ATTRIBUTES { nLength: std::mem::size_of::<SECURITY_ATTRIBUTES>() as u32, lpSecurityDescriptor: sd, bInheritHandle: 0 };
        let pipe = ServerOptions::new()
            .first_pipe_instance(first)
            .reject_remote_clients(true)
            .pipe_mode(PipeMode::Byte)
            .create_with_security_attributes_raw(name, (&mut sa as *mut SECURITY_ATTRIBUTES).cast::<c_void>());
        LocalFree(sd as HLOCAL);
        pipe
    }
}

// ------------------------------------------------------------------ display adapters

/// A display adapter present now: its first hardware id ("PCI\VEN_1002&DEV_7550&SUBSYS_...") and description (the
/// driver's name for it, e.g. "AMD Radeon RX 9070 XT").
pub struct Adapter {
    pub hardware_id: String,
    pub desc: String,
}

/// A string property of a device (REG_SZ, or the first string of a REG_MULTI_SZ); empty when it has none.
unsafe fn device_prop(set: HDEVINFO, dev: &SP_DEVINFO_DATA, prop: u32) -> String {
    let mut need = 0u32;
    SetupDiGetDeviceRegistryPropertyW(set, dev, prop, ptr::null_mut(), ptr::null_mut(), 0, &mut need);
    if need == 0 {
        return String::new();
    }
    let mut buf = vec![0u16; (need as usize).div_ceil(2) + 1];
    if SetupDiGetDeviceRegistryPropertyW(set, dev, prop, ptr::null_mut(), buf.as_mut_ptr().cast(), (buf.len() * 2) as u32, ptr::null_mut()) == 0 {
        return String::new();
    }
    let end = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
    String::from_utf16_lossy(&buf[..end])
}

/// The display adapters present (SetupAPI, the display class), in the order the system lists them.
pub fn display_adapters() -> Vec<Adapter> {
    let mut out = Vec::new();
    // SAFETY: the device information set is checked and destroyed after; SP_DEVINFO_DATA carries its size.
    unsafe {
        let set = SetupDiGetClassDevsW(&GUID_DEVCLASS_DISPLAY, ptr::null(), ptr::null_mut(), DIGCF_PRESENT);
        if set == INVALID_HANDLE_VALUE as HDEVINFO || set == 0 {
            return out;
        }
        let mut i = 0;
        loop {
            let mut dev = SP_DEVINFO_DATA { cbSize: std::mem::size_of::<SP_DEVINFO_DATA>() as u32, ..Default::default() };
            if SetupDiEnumDeviceInfo(set, i, &mut dev) == 0 {
                break;
            }
            i += 1;
            out.push(Adapter { hardware_id: device_prop(set, &dev, SPDRP_HARDWAREID), desc: device_prop(set, &dev, SPDRP_DEVICEDESC) });
        }
        SetupDiDestroyDeviceInfoList(set);
    }
    out
}
