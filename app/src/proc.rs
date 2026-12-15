//! Starting other programs (ssh, the backend, ffmpeg, the file manager): on Windows without a console window flashing
//! up for each, as this app has none of its own for them to share.

use std::ffi::OsStr;
use std::process::Command;

/// `Command::new`, with no console window on Windows.
pub fn command(program: impl AsRef<OsStr>) -> Command {
    #[allow(unused_mut)]
    let mut c = Command::new(program);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        // CREATE_NO_WINDOW
        c.creation_flags(0x0800_0000);
    }
    c
}

/// Opens a file, a folder or a web address the way the system opens it.
pub fn open(target: impl AsRef<OsStr>) {
    #[cfg(target_os = "macos")]
    let _ = command("open").arg(target).spawn();
    #[cfg(windows)]
    let _ = command("explorer").arg(target).spawn();
    #[cfg(not(any(target_os = "macos", windows)))]
    let _ = command("xdg-open").arg(target).spawn();
}
