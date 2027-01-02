//! End-to-end checks of declarative plans. cargo run --features line --example graph -- ENGINE
use korat_plugin::line::Line;
use korat_plugin::model::{Conv, Engine, Ops, Plan};

fn main() {
    let path = std::env::args().nth(1).expect("an engine");
    // The backend checks the version required by a plugin independently of the native device table.
    let desc = std::process::Command::new(&path).arg("kernels").output().unwrap();
    assert!(desc.status.success());
    let kernels: serde_json::Value = serde_json::from_slice(&desc.stdout).unwrap();
    assert_eq!(kernels["abi"], 1);
    assert!(matches!(kernels["module_abi"].as_u64(), Some(1 | 2)));
    let line = Line::new(&path).unwrap();
    let engine = Engine::new(Box::new(&line));
    let c = 32;
    let m = engine.model("graph", |m| {
        let w: Vec<f32> = (0..c * c).map(|i| if i % (c + 1) == 0 { 1. } else { 0. }).collect();
        m.linear("identity", &w, [c, c]);
        m.padded("ones", &vec![1.; c]);
        m.padded("zeros", &vec![0.; c]);
        Ok(())
    }).unwrap();
    let check = |p, launches, expected: &[&[f32]]| {
        let (out, took) = engine.timed(engine.start(&m, p).unwrap()).unwrap();
        assert_eq!(took.launches, launches);
        assert_eq!(out.len(), expected.len());
        for (y, want) in out.iter().zip(expected) {
            assert!(y.iter().map(|v| v.to_bits()).eq(want.iter().map(|v| v.to_bits())));
        }
    };
    for t in [17, 131, 513] {
        let n = c * t;
        let x: Vec<f32> = (0..n).map(|i| (i % 11) as f32 - 6.).collect();
        let leaky = |v: f32| if v < 0. { v * 0.5 } else { v };
        let acted: Vec<_> = x.iter().copied().map(leaky).collect();
        // The longest prefix is conv + add. Leaving the convolution alone allows the three remaining ops to run together.
        let mut p = Plan::new();
        let (i, z) = (p.input(&x), p.input(&vec![1f32; n]));
        let (a, b, d, y) = (p.buffer(n), p.buffer(n), p.buffer(n), p.buffer(n));
        p.conv1d(&i, "identity", None, &a, Conv::of(t));
        p.add(&a, &z, &b, n);
        p.add(&b, &z, &d, n);
        p.leaky_relu(&d, &y, n, 0.5);
        p.read(&y, n);
        check(p, 2, &[&x.iter().map(|v| leaky(v + 2.)).collect::<Vec<_>>()]);

        // The convolution can return both values, even when the intermediate has an additional reader.
        let mut p = Plan::new();
        let (i, a, b, y) = (p.input(&x), p.buffer(n), p.buffer(n), p.buffer(n));
        p.conv1d(&i, "identity", None, &a, Conv::of(t));
        p.leaky_relu(&a, &b, n, 0.5);
        p.add(&a, &b, &y, n);
        p.read(&a, n);
        p.read(&y, n);
        check(p, 2, &[&x, &x.iter().zip(&acted).map(|(a,b)| a+b).collect::<Vec<_>>()]);

        // Two independent producer-consumer chains, declared breadth first.
        let mut p = Plan::new();
        let (i, z) = (p.input(&x), p.input(&acted));
        let (a, b, u, v) = (p.buffer(n), p.buffer(n), p.buffer(n), p.buffer(n));
        p.conv1d(&i, "identity", None, &a, Conv::of(t));
        p.conv1d(&z, "identity", None, &b, Conv::of(t));
        p.leaky_relu(&a, &u, n, 0.5);
        p.leaky_relu(&b, &v, n, 0.5);
        p.read(&u, n);
        p.read(&v, n);
        // ABI 1 has no pattern metadata. It keeps the original order across branches.
        let dispatches = if kernels["module_abi"] == 1 { 4 } else { 2 };
        check(p, dispatches, &[&acted, &acted.iter().copied().map(leaky).collect::<Vec<_>>()]);

        // The add also needs the copy, so it may not move next to its convolution.
        let mut p = Plan::new();
        let (i, z) = (p.input(&x), p.input(&acted));
        let (a, b, y) = (p.buffer(n), p.buffer(n), p.buffer(n));
        p.conv1d(&i, "identity", None, &a, Conv::of(t));
        p.copy(&z, &b, n);
        p.add(&a, &b, &y, n);
        p.read(&y, n);
        check(p, 3, &[&x.iter().zip(&acted).map(|(a,b)| a+b).collect::<Vec<_>>()]);

        // This norm cannot write both outputs. Keeping the first one forces a cut.
        let mut p = Plan::new();
        let (i, a, b) = (p.input(&x), p.buffer(n), p.buffer(n));
        p.instance_norm1d(&i, "ones", "zeros", &a, [c, t], 1e-5);
        p.leaky_relu(&a, &b, n, 0.5);
        p.read(&a, n);
        p.read(&b, n);
        let (out, took) = engine.timed(engine.start(&m, p).unwrap()).unwrap();
        assert_eq!(took.launches, 2);
        assert!(out[0].iter().zip(&out[1]).all(|(&a, &b)| leaky(a).to_bits() == b.to_bits()));

        // Reads of a partly written edge retain the buffer's zero-fill semantics.
        let mut p = Plan::new();
        let (i, a, y) = (p.input(&x), p.buffer(n + 1), p.buffer(n + 1));
        p.copy(&i, &a, n);
        p.leaky_relu(&a, &y, n + 1, 0.5);
        p.read(&y, n + 1);
        check(p, 2, &[&[&acted[..], &[0.]].concat()]);

        // An automatic intermediate must still respect its declared size.
        let mut p = Plan::new();
        let (i, a, y) = (p.input(&x), p.buffer(n - 1), p.buffer(n));
        p.conv1d(&i, "identity", None, &a, Conv::of(t));
        p.leaky_relu(&a, &y, n, 0.5);
        p.read(&y, n);
        assert!(engine.run(&m, p).is_err());
        println!("{c} x {t} passed");
    }
}
