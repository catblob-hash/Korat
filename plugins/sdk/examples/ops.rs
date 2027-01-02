//! Ops of the kernel library on numbers that nothing rounds, so that every kernel library has to give the same: `cargo run --features line --example ops -- ENGINE` prints a line an op, its name and
//! a sum over its bits. Two engines (or one with `KORAT_HIP=1`) are compared line by line.
use korat_plugin::line::Line;
use korat_plugin::model::{At, Conv, Engine, Ops, Plan};

/// Eighths from -2 to 2, of any size of sums a small op makes exact in fp32.
fn grid(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(2654435761) | 1;
    (0..n).map(|_| { s ^= s << 13; s ^= s >> 17; s ^= s << 5; (s % 33) as f32 / 8.0 - 2.0 }).collect()
}
fn sum(v: &[f32]) -> u64 { v.iter().fold(0xcbf29ce484222325, |h, x| (h ^ u64::from(x.to_bits())).wrapping_mul(0x100000001b3)) }

fn main() {
    let line = Line::new(&std::env::args().nth(1).expect("an engine")).unwrap();
    let engine = Engine::new(Box::new(&line));
    let (cin, cout, t) = (24usize, 40usize, 97usize);
    let m = engine.model("ops", |m| {
        m.conv1d("three", &grid(cout * cin * 3, 1), [cout, cin, 3], 1);
        m.conv1d("half", &grid(cout * cin * 4, 2), [cout, cin, 4], 2);
        m.linear("one", &grid(cout * cin, 3), [cout, cin]);
        m.conv_transpose1d("up", &grid(cin * cout * 8, 4), [cin, cout, 8], 4);
        m.padded("b", &grid(cout, 5));
        m.padded("s", &grid(cin, 6));
        m.data("w", &grid(300 * 24, 7));
        m.data("wb", &grid(300, 8));
        m.data("table", &grid(3 * 16 * cin, 9));
        m.data("deep", &grid(7 * cin, 10));
        Ok(())
    }).unwrap_or_else(|e| panic!("{e:?}"));
    let x = grid(cin * t, 20);
    let codes: Vec<i32> = (0..t * 3).map(|i| (i * 7 % 16) as i32).collect();
    let at: Vec<i32> = (0..50).map(|i| (i * 13 % t) as i32).collect();
    type Case = (&'static str, usize, Box<dyn Fn(&mut Plan, &At, &At)>);
    let b = || Some(At::from("b"));
    let cases: Vec<Case> = vec![
        ("conv1d", cout * t, Box::new(move |p, x, y| p.conv1d(x, "three", b(), y, Conv::same(t, 3, 1)))),
        ("conv1d, stride 2", cout * 49, Box::new(move |p, x, y| p.conv1d(x, "half", b(), y, Conv { l: t, before: 3, after: 1, ..Conv::default() }))),
        ("conv1d, rows", cout * t, Box::new(move |p, x, y| p.conv1d(x, "one", None, y, Conv { l: t, rows: true, ..Conv::default() }))),
        ("conv1d + add + leaky_relu", cout * t, Box::new(move |p, x, y| { let r = p.input(&grid(cout * t, 21)); p.fuse(|g| { let (v, w) = (g.value(), g.value()); g.conv1d(x, "three", b(), &v, Conv::same(t, 3, 1)); g.add(&r, &v, &w, cout * t); g.leaky_relu(&w, y, cout * t, 0.5); }); })),
        ("conv_transpose1d", cout * (96 * 4 + 4), Box::new(move |p, x, y| p.conv_transpose1d(x, "up", b(), y, t, 2))),
        ("depthwise1d", cin * t, Box::new(move |p, x, y| p.depthwise1d(x, "deep", None, y, [cin, t], 7, 1, 3))),
        ("scale_add1d", cin * t, Box::new(move |p, x, y| { let r = p.input(&grid(cin * t, 22)); p.scale_add1d(x, "s", &r, y, [cin, t]); })),
        ("gather1d", cin * 50, Box::new({ let at = at.clone(); move |p, x, y| { let a = p.input(&at); p.gather1d(x, &a, y, [cin, t], 50); } })),
        ("pad1d, mirrored", cin * (t + 9), Box::new(move |p, x, y| p.pad1d(x, y, [cin, t], 4, 5, true))),
        ("pad1d", cin * (t + 9), Box::new(move |p, x, y| p.pad1d(x, y, [cin, t], 4, 5, false))),
        ("code_sum1d", cin * t, Box::new({ let c = codes.clone(); move |p, _, y| { let c = p.input(&c); p.code_sum1d(&c, "table", None, y, t, [3, 16, cin]); } })),
        ("dots1d", 300, Box::new(move |p, x, y| p.dots1d("w", x, "wb", Some("wb".into()), y, [300, 24]))),
    ];
    for (name, n, f) in cases {
        let mut p = Plan::new();
        let (i, y) = (p.input(&x), p.buffer(n));
        f(&mut p, &i, &y);
        p.read(&y, n);
        match engine.run(&m, p) {
            Ok(v) => println!("{name}: {:016x}", sum(&v[0])),
            Err(e) => println!("{name}: {e:?}"),
        }
    }
}
