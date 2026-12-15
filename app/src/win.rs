//! The Win32 calls the Windows build makes, in one place: what this computer is (its system, CPU, memory, display
//! adapters, display language), whether a process runs, the local time, the Recycle Bin, and the console a command
//! line started it from.

use std::path::Path;
use std::ptr;

use windows_sys::Win32::Devices::DeviceAndDriverInstallation::{
    DICS_FLAG_GLOBAL, DIGCF_PRESENT, DIREG_DRV, GUID_DEVCLASS_DISPLAY, HDEVINFO, SP_DEVINFO_DATA, SPDRP_DEVICEDESC, SPDRP_HARDWAREID, SetupDiDestroyDeviceInfoList, SetupDiEnumDeviceInfo, SetupDiGetClassDevsW, SetupDiGetDeviceRegistryPropertyW,
    SetupDiOpenDevRegKey,
};
use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE, STILL_ACTIVE};
use windows_sys::Win32::Globalization::{GetUserPreferredUILanguages, MUI_LANGUAGE_NAME};
use windows_sys::Win32::System::Console::{ATTACH_PARENT_PROCESS, AttachConsole};
use windows_sys::Win32::System::Registry::{HKEY, HKEY_LOCAL_MACHINE, KEY_READ, RRF_RT_REG_SZ, RegCloseKey, RegGetValueW, RegQueryValueExW};
use windows_sys::Win32::System::SystemInformation::{GetLocalTime, GlobalMemoryStatusEx, MEMORYSTATUSEX};
use windows_sys::Win32::System::Threading::{GetExitCodeProcess, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION};
use windows_sys::Win32::UI::Shell::{FO_DELETE, FOF_ALLOWUNDO, FOF_NOCONFIRMATION, FOF_NOERRORUI, FOF_SILENT, SHFILEOPSTRUCTW, SHFileOperationW};

/// UTF-16 with a NUL at the end.
fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

/// A command line's console, when this program (a GUI program: no console of its own) was started from one, so that
/// what `--headless` prints shows there. Output already redirected (a pipe, a file) is left as it is.
pub fn attach_console() {
    // SAFETY: plain call; failing (no parent console) changes nothing.
    unsafe { AttachConsole(ATTACH_PARENT_PROCESS) };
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

/// The user's display language: the first of their preferred UI languages ("zh-CN", "en-US"; "" when not known).
/// (not the regional format, Control Panel\International\LocaleName: that is how dates and numbers are written)
pub fn ui_language() -> String {
    let (mut n, mut len) = (0u32, 0u32);
    // SAFETY: a null buffer asks for the size, in UTF-16 units.
    if unsafe { GetUserPreferredUILanguages(MUI_LANGUAGE_NAME, &mut n, ptr::null_mut(), &mut len) } == 0 || len == 0 {
        return String::new();
    }
    let mut buf = vec![0u16; len as usize];
    // SAFETY: the buffer holds the `len` units asked for; the names come NUL-separated, two NULs at the end.
    if unsafe { GetUserPreferredUILanguages(MUI_LANGUAGE_NAME, &mut n, buf.as_mut_ptr(), &mut len) } == 0 {
        return String::new();
    }
    let end = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
    String::from_utf16_lossy(&buf[..end])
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
