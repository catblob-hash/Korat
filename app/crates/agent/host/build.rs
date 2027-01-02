//! The one fact the host reads from its build: the target triple.

fn main() {
    let target = std::env::var("TARGET").expect("TARGET is set by Cargo for build scripts");
    println!("cargo:rustc-env=KORAT_TARGET_TRIPLE={target}");
}
