//! A language that is a file and nothing else: it is offered, found, and put to use, and English stands in for what it does
//! not have. In a process of its own, as the languages are read once.

use korat_lang::{Lang, current, set, t, tf};

const FILE: &str = r#"{
  "@name": "Polski",
  "@locale": "pl-PL",
  "@date": "{day}.{month}.{year}",
  "保存": "Zapisz",
  "删除": "Usuń",
  "删除@@Remove": "Wyrzuć",
  "关闭": "=Close",
  "{count} 个文件": "{count} {count|plik|pliki|plików}",
  "读取 {path} 失败：{error}": "Nie można odczytać {path}: {error}",
  "{} 个中的 {}": "{} z {}",
  "没有权限": "brak uprawnień"
}"#;

#[test]
fn a_file_more_is_a_language_more() {
    let path = std::env::temp_dir().join(format!("korat-lang-{}", std::process::id())).join("pl.json");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, FILE).unwrap();
    // SAFETY: the one test of its process, before anything reads the environment.
    unsafe { std::env::set_var("KORAT_LANG_FILE", &path) };

    let pl = Lang::of("pl_PL.UTF-8").expect("found by the system's locale");
    assert!(Lang::all().any(|l| l == pl));
    assert_eq!((pl.code(), pl.name(), pl.locale()), ("pl", "Polski", "pl-PL"));
    assert_eq!(serde_json::from_str::<Lang>("\"pl\"").unwrap(), pl);

    set(pl);
    assert_eq!(current(), pl);
    assert_eq!((t("保存", "Save"), t("删除", "Delete"), t("删除", "Remove")), ("Zapisz", "Usuń", "Wyrzuć"));
    // (still English in the file, and not in it at all)
    assert_eq!((t("关闭", "Close"), t("打开", "Open")), ("Close", "Open"));
    let files = |n: u32| tf("{count} 个文件", "{count} {count|file|files}", &[("count", &n)]);
    assert_eq!([files(1), files(3), files(5)], ["1 plik", "3 pliki", "5 plików"]);
    // (the English of a text it does not have counts as English does)
    let hours = |n: u32| tf("{count} 小时前", "{count} {count|hour|hours} ago", &[("count", &n)]);
    assert_eq!([hours(1), hours(3)], ["1 hour ago", "3 hours ago"]);
    // (what `format!` made, with what stood in it: words of the app are put in the language, anything else stays)
    let failed = pl.made("读取 {path} 失败：{error}", "Could not read {path}: {error}", "读取 /图/a b.png 失败：没有权限");
    assert_eq!(failed.as_deref(), Some("Nie można odczytać /图/a b.png: brak uprawnień"));
    assert_eq!(pl.made("{} 个中的 {}", "{} of {}", "7 个中的 2").as_deref(), Some("7 z 2"));
    assert_eq!(pl.made("没有的 {x}", "Not there {x}", "没有的 1"), None);
    // (its own date, and English's where it has no form)
    assert_eq!((pl.date(2026, 8, 3).as_str(), pl.day(8, 3).as_str()), ("3.8.2026", "Aug 3"));
    std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
}
