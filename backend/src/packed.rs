//! Compressed model files, FILE.korat: read as the originals (plugins/host/src/pak.rs, which the sandbox reads them by too).

pub use korat_plugin_host::pak::*;

#[cfg(test)]
pub mod tests {
    use super::*;
    use std::io::{ErrorKind, Read, Seek, SeekFrom};
    use std::path::{Path, PathBuf};
    use std::time::SystemTime;

    /// FILE.korat of a file that is there, as the engine writes it, but for the coded parts: [from, to) of the original stand as coded and are left out.
    pub fn fake(p: &Path, coded: (usize, usize)) -> PathBuf {
        let of = std::fs::read(p).unwrap();
        let mut out = vec![0u8; 4096];
        let mut dir = Vec::new();
        for (a, b) in [(0, coded.0), (coded.1, of.len())] {
            for v in [a as u64, (b - a) as u64, out.len() as u64] {
                dir.extend(v.to_le_bytes());
            }
            out.extend(&of[a..b]);
            out.resize(out.len().next_multiple_of(16), 0);
        }
        let at = out.len() as u64;
        out.extend(&dir);
        let mut h = Vec::new();
        h.extend(b"KORATPAK");
        h.extend(1u32.to_le_bytes());
        h.extend(1u32.to_le_bytes());
        for v in [of.len() as u64, 7, 9, ns(std::fs::metadata(p).unwrap().modified().unwrap()) as u64, out.len() as u64, at, dir.len() as u64, 0, 0, 0] {
            h.extend(v.to_le_bytes());
        }
        h.extend(2u32.to_le_bytes());
        h.extend(1u32.to_le_bytes());
        h.extend([0; 8]);
        assert_eq!(h.len(), HEAD);
        out[..HEAD].copy_from_slice(&h);
        let q = beside(p);
        std::fs::write(&q, out).unwrap();
        q
    }

    pub fn folder(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("korat-packed-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// The compressed file is the model, with its original there or gone; one of another original is not.
    #[test]
    fn stands_for_its_original() {
        let d = folder("stands");
        let p = d.join("a.safetensors");
        let of: Vec<u8> = (0..60000u32).map(|i| (i * 7) as u8).collect();
        std::fs::write(&p, &of).unwrap();
        assert!(super::of(&p).is_none() && is_file(&p));
        let q = fake(&p, (20000, 50000));
        assert_eq!(super::of(&p).unwrap().1.hash, "00000000000000070000000000000009");
        assert_eq!((list(&d), len(&p)), (vec![p.clone()], 60000));
        // written over since: the file that lies there is the model
        let new = std::fs::OpenOptions::new().write(true).open(&p).unwrap();
        new.set_modified(SystemTime::now() - std::time::Duration::from_secs(500)).unwrap();
        assert!(super::of(&p).is_none() && on_disk(&p) == 60000);
        // gone: only the compressed one is there, under the same name
        std::fs::remove_file(&p).unwrap();
        assert!(!p.exists() && is_file(&p) && super::of(&p).is_some());
        assert_eq!((list(&d), len(&p), on_disk(&p)), (vec![p.clone()], 60000, std::fs::metadata(&q).unwrap().len()));
        // what lies in it as it is can be read, from anywhere to anywhere; coded weights cannot
        let mut r = open(&p).unwrap();
        let mut b = vec![0u8; 1000];
        for at in [0usize, 19000, 50000, 59000] {
            r.seek(SeekFrom::Start(at as u64)).unwrap();
            r.read_exact(&mut b).unwrap();
            assert_eq!(b, of[at..at + 1000], "{at}");
        }
        assert_eq!((r.seek(SeekFrom::End(-1)).unwrap(), r.read(&mut b).unwrap(), r.read(&mut b).unwrap()), (59999, 1, 0));
        r.seek(SeekFrom::Start(19999)).unwrap();
        assert_eq!((r.read(&mut b).unwrap(), r.read(&mut b).unwrap_err().kind()), (1, ErrorKind::Unsupported));
        // (as the sandbox reads: by the place, whatever else reads it)
        assert_eq!((r.read_at(&mut b, 19500).unwrap(), &b[..500] == &of[19500..20000], r.read_at(&mut b, 60000).unwrap()), (500, true, 0));
        assert!(r.read_at(&mut b, 20000).is_err() && r.read_at(&mut b, u64::MAX).is_ok_and(|n| n == 0) && r.plain().is_none());
        // cut short: no model
        std::fs::write(&q, &std::fs::read(&q).unwrap()[..9000]).unwrap();
        assert!(!is_file(&p) && list(&d).is_empty());
        std::fs::remove_dir_all(&d).unwrap();
    }
}
