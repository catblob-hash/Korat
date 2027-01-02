//! encode FOLDER | FILE.gguf TEXTS.json: the tokens of each text as JSON, by the tokenizer of a folder or the one a GGUF file carries
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let t = std::time::Instant::now();
    let k = if std::path::Path::new(&a[1]).is_file() { korat_tokens::Tokenizer::of_gguf(std::fs::File::open(&a[1]).unwrap()) } else { korat_tokens::Tokenizer::of_files(|n| std::fs::read(format!("{}/{n}", a[1])).ok()) };
    let k = k.unwrap_or_else(|e| { eprintln!("{e:#}"); std::process::exit(1) });
    eprintln!("read in {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
    let texts: Vec<String> = serde_json::from_slice(&std::fs::read(&a[2]).unwrap()).unwrap();
    println!("{}", serde_json::to_string(&texts.iter().map(|x| k.encode(x)).collect::<Vec<_>>()).unwrap());
}
