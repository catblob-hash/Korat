//! The names of an ONNX file's constant tensors, read past their numbers (the engine reads those itself: engine/src/core/onnx.h: fp32, fp16, and what ONNX Runtime's quantisers write in 8 and 4 bits).
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

pub struct Constants {
    pub names: Vec<String>,
    /// of its matrices: fp32, fp16, int8, int4, or "quantised" where a node says it is a form that is not read
    pub format: &'static str,
}

struct Message<'a, R> {
    r: &'a mut R,
    at: u64,
    end: u64,
}

enum Field {
    Number(u64),
    /// from, to in the file
    Bytes(u64, u64),
}

impl<R: Read + Seek> Message<'_, R> {
    fn var(&mut self) -> Option<u64> {
        let mut v = 0u64;
        for s in (0..64).step_by(7) {
            let mut b = [0u8];
            self.r.read_exact(&mut b).ok()?;
            self.at += 1;
            v |= u64::from(b[0] & 127) << s;
            if b[0] < 128 {
                return Some(v);
            }
        }
        None
    }

    /// The next field and its number; what it holds is stepped over.
    fn next(&mut self) -> Option<(u64, Field)> {
        if self.at >= self.end {
            return None;
        }
        let t = self.var()?;
        let n = match t & 7 {
            0 => return Some((t >> 3, Field::Number(self.var()?))),
            1 => 8,
            2 => self.var()?,
            5 => 4,
            _ => return None,
        };
        let from = self.at;
        self.at = from.checked_add(n).filter(|e| *e <= self.end)?;
        self.r.seek(SeekFrom::Start(self.at)).ok()?;
        Some((t >> 3, Field::Bytes(from, self.at)))
    }
}

pub fn is_onnx(path: &Path) -> bool {
    path.extension().is_some_and(|x| x.eq_ignore_ascii_case("onnx"))
}

pub fn constants(path: &Path) -> Option<Constants> {
    let f = crate::packed::open(path).ok()?;
    let len = f.len();
    let mut r = BufReader::with_capacity(4096, f);
    let mut graph = None;
    let mut top = Message { r: &mut r, at: 0, end: len };
    while top.at < len {
        if let (7, Field::Bytes(a, b)) = top.next()? {
            graph = Some((a, b));
        }
    }
    let (from, to) = graph?;
    let mut out = Constants { names: vec![], format: "" };
    let mut at = from;
    while at < to {
        r.seek(SeekFrom::Start(at)).ok()?;
        let mut g = Message { r: &mut r, at, end: to };
        let (k, field) = g.next()?;
        at = g.at;
        let Field::Bytes(a, b) = field else { continue };
        if k != 5 && k != 1 {
            continue;
        }
        r.seek(SeekFrom::Start(a)).ok()?;
        let mut m = Message { r: &mut r, at: a, end: b };
        let (mut name, mut op, mut ty) = (None, None, 0);
        while m.at < b {
            match m.next()? {
                (8, Field::Bytes(x, y)) if k == 5 => name = Some((x, y)),
                (4, Field::Bytes(x, y)) if k == 1 => op = Some((x, y)),
                (2, Field::Number(t)) if k == 5 => ty = t,
                _ => {}
            }
        }
        let mut text = |(x, y): (u64, u64)| -> Option<String> {
            let mut v = vec![0; usize::try_from(y - x).ok().filter(|n| *n < 4096)?];
            r.seek(SeekFrom::Start(x)).ok()?;
            r.read_exact(&mut v).ok()?;
            String::from_utf8(v).ok()
        };
        if let Some(n) = name.and_then(&mut text) {
            if out.format.is_empty() && n.ends_with(".weight") && matches!(ty, 1 | 10) {
                out.format = if ty == 10 { "fp16" } else { "fp32" };
            }
            // (ONNX Runtime's quantisers name what they made of X so, its scale and its zero point beside it)
            out.names.push(n.strip_suffix("_quantized").map_or(n.clone(), str::to_owned));
        }
        match op.and_then(&mut text).as_deref() {
            Some("MatMulInteger" | "ConvInteger" | "DynamicQuantizeLSTM") if out.format != "quantised" => out.format = "int8",
            Some("MatMulNBits") if !matches!(out.format, "quantised" | "int8") => out.format = "int4",
            // (forms the engine does not read: engine/src/core/onnx.cpp)
            Some("QLinearConv" | "QLinearMatMul" | "GatherBlockQuantized" | "MatMulBnb4" | "MatMulFpQ4") => out.format = "quantised",
            _ => {}
        }
    }
    Some(out)
}

#[cfg(test)]
pub mod tests {
    use super::*;

    /// A file with these tensors, of one number each.
    pub fn small(names: &[&str]) -> Vec<u8> {
        let graph: Vec<u8> = names.iter().flat_map(|n| field(5, &[vec![1 << 3, 1, 2 << 3, 1], field(8, n.as_bytes()), field(9, &[0; 4])].concat())).collect();
        [vec![8, 8], field(7, &graph)].concat()
    }

    fn field(k: u8, b: &[u8]) -> Vec<u8> {
        let mut v = vec![k << 3 | 2, (b.len() & 127) as u8 | 128, (b.len() >> 7) as u8];
        v.extend(b);
        v
    }

    #[test]
    fn names_are_read_past_the_numbers() {
        let tensor = |n: &str, ty: u8| [vec![1 << 3, 40, 2 << 3, ty], field(8, n.as_bytes()), field(9, &[7; 160])].concat();
        let node = |op: &str| [field(1, b"x"), field(4, op.as_bytes())].concat();
        let d = std::env::temp_dir().join(format!("korat-onnx-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        for (last, format) in [("Conv", "fp16"), ("MatMulNBits", "int4"), ("ConvInteger", "int8"), ("QLinearConv", "quantised")] {
            let graph = [field(1, &node("Gemm")), field(5, &tensor("a.fc.weight", 10)), field(5, &tensor("onnx::MatMul_1_quantized", 3)), field(1, &node(last))].concat();
            let p = d.join("m.onnx");
            std::fs::write(&p, [vec![8, 8], field(7, &graph)].concat()).unwrap();
            let c = constants(&p).unwrap();
            assert_eq!((c.names, c.format), (vec!["a.fc.weight".to_owned(), "onnx::MatMul_1".to_owned()], format));
        }
        std::fs::write(d.join("m.onnx"), [8u8, 8, 58, 200]).unwrap();
        assert!(constants(&d.join("m.onnx")).is_none());
        let _ = std::fs::remove_dir_all(d);
    }
}
