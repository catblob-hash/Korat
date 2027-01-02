//! The Win32 calls the Windows build makes, in one place: what this computer is (its system, CPU, memory, display
//! adapters, display language), whether a process runs, the local time, the Recycle Bin, the console a command
//! line started it from, and the Credential Manager.

use std::path::Path;
use std::ptr;

use windows_sys::Win32::Devices::DeviceAndDriverInstallation::{
    DICS_FLAG_GLOBAL, DIGCF_PRESENT, DIREG_DRV, GUID_DEVCLASS_DISPLAY, HDEVINFO, SP_DEVINFO_DATA, SPDRP_DEVICEDESC, SPDRP_HARDWAREID, SetupDiDestroyDeviceInfoList, SetupDiEnumDeviceInfo, SetupDiGetClassDevsW, SetupDiGetDeviceRegistryPropertyW,
    SetupDiOpenDevRegKey,
};
use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE, STILL_ACTIVE};
use windows_sys::Win32::Security::Credentials::{CRED_PERSIST_LOCAL_MACHINE, CRED_TYPE_GENERIC, CREDENTIALW, CredDeleteW, CredFree, CredReadW, CredWriteW};
use windows_sys::Win32::Globalization::{CP_ACP, MultiByteToWideChar};
use windows_sys::Win32::Storage::FileSystem::{FILE_TYPE_DISK, FILE_TYPE_PIPE, GetFileType};
use windows_sys::Win32::System::Console::{ATTACH_PARENT_PROCESS, AttachConsole, GetStdHandle, STD_ERROR_HANDLE, STD_INPUT_HANDLE, STD_OUTPUT_HANDLE, SetStdHandle};
use windows_sys::Win32::System::Registry::{HKEY, HKEY_LOCAL_MACHINE, KEY_READ, RRF_RT_REG_SZ, RegCloseKey, RegGetValueW, RegQueryValueExW};
use windows_sys::Win32::System::SystemInformation::{GetLocalTime, GlobalMemoryStatusEx, MEMORYSTATUSEX};
use windows_sys::Win32::System::Threading::{GetExitCodeProcess, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION};
use windows_sys::Win32::UI::WindowsAndMessaging::{SPI_GETCLIENTAREAANIMATION, SystemParametersInfoW};
use windows_sys::Win32::UI::Shell::{FO_DELETE, FOF_ALLOWUNDO, FOF_NOCONFIRMATION, FOF_NOERRORUI, FOF_SILENT, SHFILEOPSTRUCTW, SHFileOperationW};

/// UTF-16 with a NUL at the end.
fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

/// A command line's console, when this program (a GUI program: no console of its own) was started from one, so that
/// what `--headless` prints shows there. Output already redirected (a pipe, a file) is left as it is: attaching puts the
/// console in its place when the shell passed it on without saying so (cmd's `korat ... > file`).
pub fn attach_console() {
    // SAFETY: plain calls; failing (no parent console) changes nothing.
    unsafe {
        let had = [STD_INPUT_HANDLE, STD_OUTPUT_HANDLE, STD_ERROR_HANDLE].map(|which| (which, GetStdHandle(which)));
        AttachConsole(ATTACH_PARENT_PROCESS);
        for (which, h) in had {
            if !h.is_null() && h != INVALID_HANDLE_VALUE && matches!(GetFileType(h), FILE_TYPE_DISK | FILE_TYPE_PIPE) {
                SetStdHandle(which, h);
            }
        }
    }
}

/// What ssh.exe said, as text: it writes the system's own words (in the language of Windows, in its ANSI code page) with every
/// byte that is not ASCII as `\262`.
pub fn said_by_ssh(b: &[u8]) -> String {
    let b = bytes_said(b);
    String::from_utf8(b).unwrap_or_else(|e| {
        let b = e.into_bytes();
        // SAFETY: the buffers and their lengths are ours; the first call only counts.
        unsafe {
            let n = MultiByteToWideChar(CP_ACP, 0, b.as_ptr(), b.len() as i32, ptr::null_mut(), 0);
            let mut w = vec![0u16; n.max(0) as usize];
            MultiByteToWideChar(CP_ACP, 0, b.as_ptr(), b.len() as i32, w.as_mut_ptr(), n);
            String::from_utf16_lossy(&w)
        }
    })
}

/// `\262\273` as the bytes they stand for (three octal digits of a byte above ASCII; anything else, a path too, is left).
fn bytes_said(b: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        match b.get(i..i + 4) {
            Some([b'\\', a @ b'2'..=b'3', c @ b'0'..=b'7', d @ b'0'..=b'7']) => {
                out.push((a - b'0') << 6 | (c - b'0') << 3 | (d - b'0'));
                i += 4;
            }
            _ => {
                out.push(b[i]);
                i += 1;
            }
        }
    }
    out
}

/// The process exists and has not exited.
pub fn alive(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    // SAFETY: plain calls; the handle is checked and closed.
    unsafe {
        let h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
        if h.is_null() {
            return false;
        }
        let mut code = 0u32;
        let ok = GetExitCodeProcess(h, &mut code);
        CloseHandle(h);
        ok != 0 && code == STILL_ACTIVE as u32
    }
}

/// Now in local time: (year, month, day, hour, minute, second).
pub fn local_now() -> (u16, u16, u16, u16, u16, u16) {
    // SAFETY: GetLocalTime fills the struct.
    let t = unsafe {
        let mut t = std::mem::zeroed();
        GetLocalTime(&mut t);
        t
    };
    (t.wYear, t.wMonth, t.wDay, t.wHour, t.wMinute, t.wSecond)
}

/// Moves a file or folder to the Recycle Bin.
pub fn recycle(path: &Path) -> Result<(), String> {
    // (a list of paths, each NUL-terminated, the list too)
    let mut from: Vec<u16> = path.as_os_str().to_string_lossy().encode_utf16().collect();
    from.extend([0, 0]);
    let mut op = SHFILEOPSTRUCTW {
        hwnd: ptr::null_mut(),
        wFunc: FO_DELETE,
        pFrom: from.as_ptr(),
        pTo: ptr::null(),
        fFlags: (FOF_ALLOWUNDO | FOF_NOCONFIRMATION | FOF_SILENT | FOF_NOERRORUI) as u16,
        fAnyOperationsAborted: 0,
        hNameMappings: ptr::null_mut(),
        lpszProgressTitle: ptr::null(),
    };
    // SAFETY: the struct points at a double-NUL-terminated list that outlives the call.
    let r = unsafe { SHFileOperationW(&mut op) };
    if r != 0 || op.fAnyOperationsAborted != 0 { Err(format!("没能移到回收站（{r:#x}）")) } else { Ok(()) }
}

/// A string value under HKEY_LOCAL_MACHINE ("" when there is none).
fn hklm_string(key: &str, value: &str) -> String {
    reg_string(HKEY_LOCAL_MACHINE, key, value)
}

/// The system's animations are turned off (Settings, Accessibility, Visual effects).
pub fn reduces_motion() -> bool {
    let mut animates = 1i32;
    // SAFETY: this one writes a BOOL where it is told to.
    let known = unsafe { SystemParametersInfoW(SPI_GETCLIENTAREAANIMATION, 0, (&raw mut animates).cast(), 0) } != 0;
    known && animates == 0
}

fn reg_string(root: HKEY, key: &str, value: &str) -> String {
    let (k, v) = (wide(key), wide(value));
    let mut buf = vec![0u16; 512];
    let mut size = (buf.len() * 2) as u32;
    // SAFETY: the buffer and its size in bytes; RegGetValueW NUL-terminates what it writes.
    let r = unsafe { RegGetValueW(root, k.as_ptr(), v.as_ptr(), RRF_RT_REG_SZ, ptr::null_mut(), buf.as_mut_ptr().cast(), &mut size) };
    if r != 0 {
        return String::new();
    }
    let end = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
    String::from_utf16_lossy(&buf[..end]).trim().to_owned()
}

/// The system's name: "Windows 11 Pro 24H2" (ProductName still says Windows 10 on Windows 11: the build tells).
pub fn os_name() -> String {
    let key = r"SOFTWARE\Microsoft\Windows NT\CurrentVersion";
    let mut name = hklm_string(key, "ProductName");
    if hklm_string(key, "CurrentBuildNumber").parse::<u32>().is_ok_and(|b| b >= 22000) {
        name = name.replace("Windows 10", "Windows 11");
    }
    let display = hklm_string(key, "DisplayVersion");
    if name.is_empty() {
        "Windows".into()
    } else if display.is_empty() {
        name
    } else {
        format!("{name} {display}")
    }
}

/// The CPU's model ("AMD Ryzen 7 7700 8-Core Processor").
pub fn cpu_name() -> String {
    hklm_string(r"HARDWARE\DESCRIPTION\System\CentralProcessor\0", "ProcessorNameString")
}

/// Physical memory, bytes.
pub fn ram() -> u64 {
    // SAFETY: the struct carries its size.
    unsafe {
        let mut m: MEMORYSTATUSEX = std::mem::zeroed();
        m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
        if GlobalMemoryStatusEx(&mut m) == 0 { 0 } else { m.ullTotalPhys }
    }
}

/// A display adapter present now: its first hardware id ("PCI\VEN_1002&DEV_7550&SUBSYS_..."), the driver's name for it
/// ("AMD Radeon RX 9070 XT") and its memory in bytes (0: the driver does not say).
pub struct Adapter {
    pub hardware_id: String,
    pub desc: String,
    pub memory: u64,
}

/// A string property of a device (REG_SZ, or the first string of a REG_MULTI_SZ); empty when it has none.
unsafe fn device_prop(set: HDEVINFO, dev: &SP_DEVINFO_DATA, prop: u32) -> String {
    let mut need = 0u32;
    // SAFETY (whole function): the caller's set and device; buffers of the size the system asked for.
    unsafe {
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
}

/// The memory the display driver reports for a device (its driver key's HardwareInformation.qwMemorySize, else
/// HardwareInformation.MemorySize), bytes.
unsafe fn device_memory(set: HDEVINFO, dev: &SP_DEVINFO_DATA) -> u64 {
    // SAFETY (whole function): the caller's set and device; the key is closed; values read into buffers of their size.
    unsafe {
        let key: HKEY = SetupDiOpenDevRegKey(set, dev, DICS_FLAG_GLOBAL, 0, DIREG_DRV, KEY_READ);
        if key.is_null() || key == INVALID_HANDLE_VALUE as HKEY {
            return 0;
        }
        let mut out = 0u64;
        for name in ["HardwareInformation.qwMemorySize", "HardwareInformation.MemorySize"] {
            let n = wide(name);
            let mut buf = [0u8; 8];
            let mut size = buf.len() as u32;
            if RegQueryValueExW(key, n.as_ptr(), ptr::null(), ptr::null_mut(), buf.as_mut_ptr(), &mut size) == 0 {
                out = match size {
                    8 => u64::from_le_bytes(buf),
                    4 => u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as u64,
                    _ => 0,
                };
                if out > 0 {
                    break;
                }
            }
        }
        RegCloseKey(key);
        out
    }
}

/// The display adapters present (SetupAPI, the display class), in the order the system lists them.
pub fn display_adapters() -> Vec<Adapter> {
    let mut out = Vec::new();
    // SAFETY: the device information set is checked and destroyed after; SP_DEVINFO_DATA carries its size.
    unsafe {
        let set = SetupDiGetClassDevsW(&GUID_DEVCLASS_DISPLAY, ptr::null(), ptr::null_mut(), DIGCF_PRESENT);
        if set == INVALID_HANDLE_VALUE as HDEVINFO || set == 0 as HDEVINFO {
            return out;
        }
        let mut i = 0;
        loop {
            let mut dev = SP_DEVINFO_DATA { cbSize: std::mem::size_of::<SP_DEVINFO_DATA>() as u32, ..std::mem::zeroed() };
            if SetupDiEnumDeviceInfo(set, i, &mut dev) == 0 {
                break;
            }
            i += 1;
            out.push(Adapter { hardware_id: device_prop(set, &dev, SPDRP_HARDWAREID), desc: device_prop(set, &dev, SPDRP_DEVICEDESC), memory: device_memory(set, &dev) });
        }
        SetupDiDestroyDeviceInfoList(set);
    }
    out
}

/// ERROR_NOT_FOUND, as `last_os_error` has it
const NOT_FOUND: i32 = 1168;

/// The secret a generic credential of the Credential Manager holds (None: there is none of that name).
pub fn credential(name: &str) -> Result<Option<Vec<u8>>, std::io::Error> {
    let name = wide(name);
    let mut found: *mut CREDENTIALW = ptr::null_mut();
    // SAFETY: `name` ends in a NUL; the credential CredReadW hands over is read while it is ours and freed once.
    unsafe {
        if CredReadW(name.as_ptr(), CRED_TYPE_GENERIC, 0, &mut found) == 0 {
            let e = std::io::Error::last_os_error();
            return if e.raw_os_error() == Some(NOT_FOUND) { Ok(None) } else { Err(e) };
        }
        let c = &*found;
        let secret = if c.CredentialBlob.is_null() { Vec::new() } else { std::slice::from_raw_parts(c.CredentialBlob, c.CredentialBlobSize as usize).to_vec() };
        CredFree(found.cast());
        Ok(Some(secret))
    }
}

/// Stores a secret as a generic credential of this user on this computer (empty: removes it).
pub fn set_credential(name: &str, secret: &[u8]) -> Result<(), std::io::Error> {
    let mut name = wide(name);
    let mut secret = secret.to_vec();
    // SAFETY: the strings end in a NUL and, like the secret, live through the call; the struct's other fields are zero.
    let ok = unsafe {
        if secret.is_empty() {
            CredDeleteW(name.as_ptr(), CRED_TYPE_GENERIC, 0)
        } else {
            let c = CREDENTIALW { Type: CRED_TYPE_GENERIC, TargetName: name.as_mut_ptr(), CredentialBlobSize: secret.len() as u32, CredentialBlob: secret.as_mut_ptr(), Persist: CRED_PERSIST_LOCAL_MACHINE, ..std::mem::zeroed() };
            CredWriteW(&c, 0)
        }
    };
    if ok != 0 {
        return Ok(());
    }
    let e = std::io::Error::last_os_error();
    if secret.is_empty() && e.raw_os_error() == Some(NOT_FOUND) { Ok(()) } else { Err(e) }
}
