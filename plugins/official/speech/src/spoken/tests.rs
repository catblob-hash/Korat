use super::*;

/// The package's own test texts: tn/{chinese,english}/test/data/*.txt (KORAT_TN_REF: the folder tn; not there: nothing to compare with). What is told apart on purpose stands in `ours`.
#[test]
fn as_the_package_has_it() {
    let Some(d) = std::env::var_os("KORAT_TN_REF").map(std::path::PathBuf::from) else { return };
    // (儿 and 呃 are left out there, signs made narrow, a lone 100 in front of a unit ... : where this one differs by intent)
    let not = ["儿", "呃", "啊", "Ｉ", "：“", "雪の花", "안녕", "寶", "撥", "好！", "爆冷", "拉齐奥", "中国1-2", "选1,2,3", "smile", "CNY"];
    let mut wrong = Vec::new();
    let mut n = 0;
    for (lang, files) in [("zh", &["cardinal", "date", "fraction", "math", "measure", "money", "normalizer", "number", "time"][..]), ("en", &["cardinal", "fraction", "measure", "money", "ordinal", "range", "time", "normalizer", "telephone", "date", "decimal"][..])] {
        for f in files {
            let p = d.join(if lang == "zh" { "chinese" } else { "english" }).join(format!("test/data/{f}.txt"));
            for l in std::fs::read_to_string(&p).unwrap().lines() {
                let Some((from, to)) = l.split_once(" => ") else { continue };
                if not.iter().any(|x| from.contains(x)) {
                    continue;
                }
                n += 1;
                let got = written_out(from, lang);
                if got != to {
                    wrong.push(format!("{lang} {f}: {from:?}\n    {got:?}\n    {to:?}"));
                }
            }
        }
    }
    eprintln!("{} of {n} differ\n{}", wrong.len(), wrong.join("\n"));
    assert!(n > 200 && wrong.len() * 10 < n);
}

#[test]
fn numbers_in_sentences() {
    for (lang, from, to) in [
        ("", "I have 2345 apples and 1,000,000 plans.", "I have two thousand three hundred and forty five apples and one million plans."),
        ("", "In 1999, on May 3rd at 7:30 pm, it cost $19.99 (20% off).", "In nineteen ninety nine, on the third of may at seven thirty PM, it cost nineteen dollars ninety nine cents (twenty percent off)."),
        ("en", "Call 555-1234, or +1 212-555-0100.", "Call five five five, one two three four, or plus one, two one two, five five five, zero one zero zero."),
        ("en", "The B2 bomber flew at 900 km/h in the 1990s.", "The B two bomber flew at nine hundred kilometers per hour in the nineteen nineties."),
        ("en", "[laughter] The [B EY1 S] guitar, {HH AH0 L OW1} 3 times.", "[laughter] The [B EY1 S] guitar, {HH AH0 L OW1} three times."),
        ("", "2024年10月1日上午9:05，气温-3℃，涨了2.5%。", "二零二四年十月一日上午九点零五分，气温负三摄氏度，涨了百分之二点五。"),
        ("", "这批货物打ZHE2出售后，2个人要3-5天。", "这批货物打ZHE2出售后，两个人要三到五天。"),
        ("", "价格￥3.2万，电话13800138000，房间205。", "价格三点二万元，电话幺三八零零幺三八零零零，房间两百零五。"),
        ("", "第2次来，2月2日见，iPhone 15卖了1/3。", "第二次来，二月二日见，iPhone 十五卖了三分之一。"),
        ("", "# 标题\n- 一共**12**个 [链接](http://a.b/1) 😀", "标题\n一共十二个 链接 "),
        ("de", "Es sind 1234 Leute, 3,5 Meter, 21 Tage.", "Es sind eintausendzweihundertvierunddreißig Leute, 3,5 Meter, einundzwanzig Tage."),
        ("French", "Il y a 71 personnes et 280 chaises, 1999.", "Il y a soixante et onze personnes et deux cent quatre-vingts chaises, mille neuf cent quatre-vingt-dix-neuf."),
        ("es", "Son 21000 y 135.", "Son veintiún mil y ciento treinta y cinco."),
        ("it", "Sono 23 e 1800.", "Sono ventitré e milleottocento."),
        ("pt", "São 1200 e 345.", "São mil e duzentos e trezentos e quarenta e cinco."),
        ("", "Их 21002 и 5.", "Их двадцать одна тысяча два и пять."),
        ("", "これは2300円です。10000", "これは二千三百円です。一万"),
        ("", "사과 12개와 15000원", "사과 십이개와 만 오천원"),
        ("th", "มี 5 คน", "มี 5 คน"),
    ] {
        assert_eq!(written_out(from, lang), to, "{from}");
    }
}
