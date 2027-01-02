//! Chinese, after tn/chinese/rules of WeTextProcessing.

use super::{behind_point, blanks, chinese_letter, digits, longest, starts};

const DIGIT: [char; 10] = ['零', '一', '二', '三', '四', '五', '六', '七', '八', '九'];

const UNITS: &[(&str, &str)] = &[
    ("amu", "原子质量"), ("bar", "巴"), ("cm2", "平方厘米"), ("cm²", "平方厘米"), ("cm3", "立方厘米"), ("cm³", "立方厘米"), ("cm", "厘米"), ("°c", "摄氏度"), ("°C", "摄氏度"), ("℃", "摄氏度"),
    ("db", "分贝"), ("dB", "分贝"), ("dm3", "立方分米"), ("dm³", "立方分米"), ("dm", "分米"), ("ft", "英尺"), ("°f", "华氏度"), ("°F", "华氏度"), ("℉", "华氏度"), ("gb", "吉字节"), ("GB", "吉字节"),
    ("MB", "兆字节"), ("KB", "千字节"), ("TB", "太字节"), ("tb", "太字节"), ("ghz", "吉赫兹"), ("GHz", "吉赫兹"), ("gpa", "吉帕斯卡"), ("GPa", "吉帕斯卡"), ("gwh", "吉瓦时"), ("GWh", "吉瓦时"), ("gw", "吉瓦"),
    ("GW", "吉瓦"), ("g", "克"), ("h", "小时"), ("ha", "公顷"), ("hz", "赫兹"), ("Hz", "赫兹"), ("kbps", "千比特每秒"), ("Kbps", "千比特每秒"), ("kcal", "千卡"), ("kg", "千克"), ("KG", "千克"), ("khz", "千赫兹"),
    ("kHz", "千赫兹"), ("km2", "平方千米"), ("km²", "平方千米"), ("km", "公里"), ("KM", "公里"), ("kpa", "千帕"), ("kPa", "千帕"), ("kwh", "千瓦时"), ("kWh", "千瓦时"), ("kw", "千瓦"), ("kW", "千瓦"), ("lbs", "磅"),
    ("lb", "磅"), ("L", "升"), ("m2", "平方米"), ("m²", "平方米"), ("m3", "立方米"), ("m³", "立方米"), ("mbps", "兆比特每秒"), ("Mbps", "兆比特每秒"), ("mg", "毫克"), ("mhz", "兆赫兹"), ("MHz", "兆赫兹"),
    ("min", "分钟"), ("mi", "英里"), ("ml", "毫升"), ("mL", "毫升"), ("mm2", "平方毫米"), ("mm²", "平方毫米"), ("mm", "毫米"), ("mol", "摩尔"), ("mpa", "兆帕"), ("MPa", "兆帕"), ("mph", "英里每小时"), ("ms", "毫秒"),
    ("mv", "毫伏"), ("mV", "毫伏"), ("mw", "毫瓦"), ("m", "米"), ("ng", "纳克"), ("nm", "纳米"), ("ns", "纳秒"), ("oz", "盎司"), ("º", "度"), ("°", "度"), ("pa", "帕斯卡"), ("Pa", "帕斯卡"), ("rpm", "转每分"),
    ("s", "秒"), ("v", "伏特"), ("V", "伏特"), ("W", "瓦"), ("yd", "码"), ("μg", "微克"), ("μm", "微米"), ("μs", "微秒"), ("Ω", "欧姆"), ("ω", "欧米茄"),
];
/// What is counted and called what it is written: in front of these a lone 2 is 两. (Those of `TWO` aside.)
const COUNTED: &[&str] = &[
    "年", "平方", "立方", "公里", "票", "多", "余", "集", "档", "具", "趟", "人", "篇", "帧", "把", "封", "艘", "套", "段", "匹", "张", "座", "回", "次", "倍", "成", "场", "尾", "条", "个", "首", "阙", "阵", "网", "顶", "棵", "只", "支", "辆", "担",
    "颗", "曲", "墙", "群", "座", "客", "扎", "捆", "手", "队", "单", "双", "对", "口", "头", "脚", "板", "枝", "件", "贴", "针", "线", "管", "名", "位", "身", "堂", "课", "本", "页", "家", "户", "层", "分", "钱", "斤", "寸", "尺", "丈", "里", "米", "勺",
    "升", "斗", "盘", "碗", "碟", "叠", "桶", "笼", "盆", "盒", "杯", "钟", "锅", "篮", "罐", "瓶", "壶", "盏", "箩", "箱", "煲", "袋", "季", "刻", "时", "小时", "周", "天", "秒", "旬", "岁", "世", "更", "夜", "代", "辈", "丸", "泡", "粒", "幢", "堆", "根", "道",
    "面", "片", "块", "架", "千米", "分米", "厘米", "毫米", "千万", "百万", "万", "千", "百", "亿", "元", "吨", "度", "摄氏度", "字", "兆", "种", "台", "点", "间", "门", "项", "款", "股", "句", "步", "圈", "轮", "节", "幅",
];
const TWO: &[&str] = &["两", "月", "号", "日", "次方", "维", "楼", "级", "等", "班"];
const MONEY: &[(&str, &str)] = &[
    ("CNY", "人民币"), ("RMB", "人民币"), ("AUD", "澳元"), ("A$", "澳元"), ("CAD$", "加元"), ("CAD", "加元"), ("CHF", "瑞士法郎"), ("EUR", "欧元"), ("GBP", "英镑"), ("HK＄", "港元"), ("HK$", "港元"), ("HKD", "港元"), ("INR", "印度卢比"),
    ("JPY￥", "日元"), ("JPY", "日元"), ("KRW", "韩元"), ("RUB", "俄罗斯卢布"), ("SGD", "新加坡元"), ("THB", "泰铢"), ("USD", "美元"), ("US$", "美元"), ("$", "美元"), ("£", "英镑"), ("￡", "英镑"), ("¥", "元"), ("￥", "元"), ("฿", "泰铢"), ("€", "欧元"),
    ("₹", "印度卢比"), ("₽", "卢布"),
];
const OPERATORS: &[(&str, &str)] = &[("×", "乘"), ("-", "减"), ("+", "加"), ("=", "等于"), ("÷", "除"), ("≥", "大于等于"), ("≤", "小于等于"), (">=", "大于等于"), ("<=", "小于等于"), (">", "大于"), ("<", "小于"), ("≈", "约等于"), ("≠", "不等于"), ("*", "乘"), (":", "比"), ("：", "比"), ("~", "到")];
const PHONES: &[&str] = &["10086", "10010", "12306", "12315", "12345", "12110", "12320", "12366", "12333", "12328", "95110", "95120", "95188", "95500", "95511", "95533", "95555", "95566", "95588", "95598", "95599"];
const HELP: &[&str] = &["110", "111", "112", "114", "119", "120", "122"];
const CALLED: &[&str] = &["拨打", "撥打", "拨", "撥", "打", "打给", "打給", "致电", "致電", "呼叫", "给"];
const CALLS: &[&str] = &["电话", "電話", "打电话", "打電話", "打个电话", "打個電話", "报警", "報警", "火警", "急救", "救护车", "救護車", "热线", "熱線", "查号", "查號", "交警", "指挥中心", "指揮中心"];
const NOON: &[(&str, &str)] = &[("a.m.", "上午"), ("am", "上午"), ("AM", "上午"), ("A.M.", "上午"), ("p.m.", "下午"), ("pm", "下午"), ("PM", "下午"), ("P.M.", "下午")];

fn each(d: &str) -> String {
    d.bytes().map(|b| DIGIT[(b - b'0') as usize]).collect()
}
/// ... of a telephone, where 1 is 幺.
fn dialled(d: &str) -> String {
    each(d).replace('一', "幺")
}

/// 1 to 9999. `inner`: behind a larger part, where 12 is 一十二 and what is missing in front a 零.
fn thousands(n: u32, inner: bool) -> String {
    let mut s = String::new();
    let mut gap = false;
    for (unit, name) in [(1000, "千"), (100, "百"), (10, "十"), (1, "")] {
        let d = n / unit % 10;
        if d == 0 {
            gap |= !s.is_empty() || inner;
            continue;
        }
        if std::mem::take(&mut gap) {
            s.push('零');
        }
        if !(unit == 10 && d == 1 && s.is_empty() && !inner) {
            s.push(DIGIT[d as usize]);
        }
        s += name;
    }
    s
}

/// A whole number; more than twelve digits, or a 0 in front, are said one by one.
pub(super) fn cardinal(d: &str) -> String {
    if d.len() > 12 || (d.len() > 1 && d.starts_with('0')) {
        return each(d);
    }
    let n: u64 = d.parse().unwrap_or(0);
    if n == 0 {
        return "零".into();
    }
    let parts = [((n / 100_000_000) as u32, "亿"), ((n / 10_000 % 10_000) as u32, "万"), ((n % 10_000) as u32, "")];
    let mut s = String::new();
    let mut gap = false;
    for (v, name) in parts {
        if v == 0 {
            gap = !s.is_empty();
            continue;
        }
        let part = thousands(v, !s.is_empty());
        if std::mem::take(&mut gap) && !part.starts_with('零') {
            s.push('零');
        }
        s += &part;
        s += name;
    }
    for (a, b) in [("二百", "两百"), ("二千", "两千"), ("二万", "两万"), ("二亿", "两亿")] {
        if let Some(rest) = s.strip_prefix(a) {
            return format!("{b}{rest}");
        }
    }
    s
}

/// A number at the beginning: its length, its words, its digits where it is a whole one without a sign.
fn number(c: &[char], signed: bool) -> Option<(usize, String, Option<String>)> {
    let (sign, word) = match c.first()? {
        '-' if signed => (1, "负"),
        '+' if signed => (1, "正"),
        '±' if signed => (1, "正负"),
        _ => (0, ""),
    };
    let (n, d) = digits(&c[sign..], true);
    if n == 0 {
        return None;
    }
    let (p, f) = behind_point(&c[sign + n..]);
    // (1.2.3 is no number)
    if p > 0 && c.get(sign + n + p) == Some(&'.') && c.get(sign + n + p + 1).is_some_and(char::is_ascii_digit) {
        return None;
    }
    let mut end = sign + n + p;
    let mut s = cardinal(&d);
    if p > 0 {
        s += "点";
        s += &each(&f);
    }
    if c.get(end) == Some(&'%') || c.get(end) == Some(&'％') {
        end += 1;
        return Some((end, format!("{word}百分之{s}"), None));
    }
    if c.get(end) == Some(&'‰') {
        return Some((end + 1, format!("{word}千分之{s}"), None));
    }
    Some((end, format!("{word}{s}"), (sign == 0 && p == 0).then_some(d)))
}

/// A unit: its length, its name, whether 2 of it are 二. `k` and `w` in front of what is counted are 千 and 万.
fn unit(c: &[char]) -> Option<(usize, String, bool)> {
    let b = blanks(c).min(1);
    let c = &c[b..];
    if let Some(u) = TWO.iter().filter(|u| starts(c, u)).max_by_key(|u| u.chars().count()) {
        return Some((b + u.chars().count(), (*u).to_owned(), true));
    }
    let ends = |n: usize| !c.get(n).is_some_and(|x| x.is_ascii_alphanumeric());
    if let Some((n, name)) = UNITS.iter().filter(|(s, _)| starts(c, s) && ends(s.chars().count())).map(|(s, t)| (s.chars().count(), *t)).max_by_key(|m| m.0) {
        return Some((b + n, name.to_owned(), false));
    }
    if matches!(c.first(), Some('w' | 'W')) && ends(1) {
        return Some((b + 1, "万".to_owned(), false));
    }
    if c.first() == Some(&'k') && c.get(1).is_some_and(|x| chinese_letter(*x)) {
        return Some((b + 1, "千".to_owned(), false));
    }
    COUNTED.iter().filter(|u| starts(c, u)).max_by_key(|u| u.chars().count()).map(|u| (b + u.chars().count(), (*u).to_owned(), false))
}

fn two(words: String, whole: &Option<String>, second: bool) -> String {
    if whole.as_deref() == Some("2") && !second { "两".into() } else { words }
}

/// 2008-08-08, 2008/8/8, 08-08-2008, 2008-08, 08-08: the length and the words.
fn date(c: &[char]) -> Option<(usize, String)> {
    let (a, x) = digits(c, false);
    let sep = *c.get(a).filter(|s| "-/.".contains(**s))?;
    let (b, y) = digits(&c[a + 1..], false);
    if b == 0 {
        return None;
    }
    let second = a + 1 + b;
    let third = (c.get(second) == Some(&sep)).then(|| digits(&c[second + 1..], false)).filter(|t| t.0 > 0);
    let year = |d: &str| (d.len() == 4 && !d.starts_with('0')).then(|| format!("{}年", each(d)));
    let month = |d: &str| (d.len() <= 2).then(|| d.parse().unwrap_or(0)).filter(|m: &u32| (1..=12).contains(m)).map(|m| format!("{}月", cardinal(&m.to_string())));
    let day = |d: &str| (d.len() <= 2).then(|| d.parse().unwrap_or(0)).filter(|m: &u32| (1..=31).contains(m)).map(|m| format!("{}日", cardinal(&m.to_string())));
    let ends = |n: usize| !c.get(n).is_some_and(|x| x.is_ascii_digit() || (*x == sep && c.get(n + 1).is_some_and(char::is_ascii_digit)));
    if let Some((n, z)) = third {
        let end = second + 1 + n;
        let s = match (year(&x), year(&z)) {
            (Some(j), _) => format!("{j}{}{}", month(&y)?, day(&z)?),
            (None, Some(j)) => format!("{j}{}{}", month(&y)?, day(&x)?),
            _ => return None,
        };
        return ends(end).then_some((end, s));
    }
    if !ends(second) {
        return None;
    }
    let pair = |d: &str| d.len() == 2;
    let s = match (year(&x), year(&y)) {
        (Some(j), None) if pair(&y) => format!("{j}{}", month(&y)?),
        (None, Some(j)) if pair(&x) => format!("{j}{}", month(&x)?),
        // (two pairs of digits, the month with a 0 in front: else a score or a range)
        (None, None) if pair(&x) && pair(&y) && x.starts_with('0') => format!("{}{}", month(&x)?, day(&y)?),
        _ => return None,
    };
    Some((second, s))
}

/// 8:05, 13:10:36, 8:00 a.m.
fn time(c: &[char]) -> Option<(usize, String)> {
    let colon = |x: Option<&char>| matches!(x, Some(':' | '：'));
    let (a, h) = digits(c, false);
    if !(1..=2).contains(&a) || !colon(c.get(a)) || h.parse::<u32>().ok()? > 24 {
        return None;
    }
    let sixty = |c: &[char]| {
        let (n, d) = digits(c, false);
        (n == 2 && !c.get(2).is_some_and(char::is_ascii_digit)).then(|| d.parse::<u32>().unwrap_or(99)).filter(|v| *v < 60)
    };
    let under = |v: u32, name: &str| if v == 0 { String::new() } else { format!("{}{}{name}", if v < 10 { "零" } else { "" }, cardinal(&v.to_string())) };
    let m = sixty(&c[a + 1..])?;
    let mut end = a + 3;
    let hour: u32 = h.parse().ok()?;
    let mut s = format!("{}点{}", if hour == 2 { "两".into() } else { cardinal(&hour.to_string()) }, under(m, "分"));
    if colon(c.get(end)) {
        if let Some(x) = sixty(&c[end + 1..]) {
            if m == 0 && x > 0 {
                s += "零分";
            }
            s += &under(x, "秒");
            end += 3;
        }
    }
    let b = blanks(&c[end..]).min(1);
    if let Some((n, noon)) = longest(&c[end + b..], NOON).filter(|(n, _)| !c.get(end + b + n).is_some_and(char::is_ascii_alphabetic)) {
        return Some((end + b + n, format!("{noon}{s}")));
    }
    Some((end, s))
}

/// What is dialled, numbers of machines and years: read digit by digit.
fn spelled(c: &[char], out: &str) -> Option<(usize, String)> {
    let (n, d) = digits(c, false);
    let next = c.get(n);
    if starts(&c[n..], "年") && n == 4 || starts(&c[n..], "赛季") && n == 4 {
        return Some((n, each(&d)));
    }
    if n == 2 && d.ends_with('0') && next == Some(&'后') && !starts(&c[n..], "后面") {
        return Some((n, each(&d)));
    }
    if next == Some(&'.') || next == Some(&'-') {
        // 127.0.0.1; xxxx-xxx-xxx; 010-64035547
        let sep = *next?;
        let (mut end, mut parts) = (n, vec![d.clone()]);
        while c.get(end) == Some(&sep) {
            let (k, p) = digits(&c[end + 1..], false);
            if k == 0 {
                break;
            }
            end += 1 + k;
            parts.push(p);
        }
        if sep == '.' && parts.len() == 4 {
            return Some((end, parts.iter().map(|p| each(p)).collect::<Vec<_>>().join("点")));
        }
        if sep == '-' && (parts.len() >= 3 && parts.iter().any(|p| p.len() > 2) || parts.len() == 2 && (3..=4).contains(&n) && d.starts_with('0') && (7..=8).contains(&parts[1].len())) {
            return Some((end, parts.iter().map(|p| each(p)).collect()));
        }
        return None;
    }
    if n == 11 && d.starts_with('1') || PHONES.contains(&d.as_str()) {
        return Some((n, dialled(&d)));
    }
    let tail = out.trim_end();
    if n == 4 && ["尾号", "尾号是", "尾号为"].iter().any(|e| tail.ends_with(e)) {
        return Some((n, dialled(&d)));
    }
    let b = blanks(&c[n..]);
    if HELP.contains(&d.as_str()) && (CALLS.iter().any(|w| starts(&c[n + b..], w)) || CALLED.iter().any(|w| tail.ends_with(w)) && unit(&c[n..]).is_none()) {
        return Some((n, dialled(&d)));
    }
    None
}

/// $13.5, ￥3.2万, HKD 5
fn money(c: &[char]) -> Option<(usize, String)> {
    let (n, name) = longest(c, MONEY)?;
    let b = blanks(&c[n..]).min(1);
    let (k, words, _) = number(&c[n + b..], false)?;
    let mut end = n + b + k;
    let mut large = String::new();
    while let Some(x) = c.get(end).filter(|x| "万亿千百".contains(**x)) {
        large.push(*x);
        end += 1;
    }
    Some((end, format!("{words}{large}{name}")))
}

pub(super) fn said(c: &[char], before: Option<char>) -> String {
    let mut out = String::new();
    let mut at = 0;
    while at < c.len() {
        let s = &c[at..];
        let last = if at > 0 { Some(c[at - 1]) } else { before };
        // (a sign belongs to a number where nothing it could be taken from stands in front)
        let own = !last.is_some_and(|l| l.is_ascii_alphanumeric() || ")）]%".contains(l));
        let inside = last.is_some_and(|l| l.is_ascii_alphabetic() || l == '_');
        let first = s[0];
        if first.is_ascii_digit() && !inside {
            let found = date(s).or_else(|| time(s)).or_else(|| spelled(s, &out));
            if let Some((n, w)) = found {
                out = out.trim_end_matches(' ').to_owned();
                out += &w;
                at += n;
                continue;
            }
        }
        if (first.is_ascii_digit() && !inside) || ("-+±".contains(first) && own && s.get(1).is_some_and(char::is_ascii_digit)) {
            if let Some((n, w)) = counted(s, &out) {
                // (a blank between Chinese and a number is no pause)
                if out.trim_end_matches(' ').chars().next_back().is_some_and(chinese_letter) {
                    out = out.trim_end_matches(' ').to_owned();
                }
                out += &w;
                at += n;
                continue;
            }
        }
        if let Some((n, w)) = (!inside).then(|| money(s)).flatten() {
            out += &w;
            at += n;
            continue;
        }
        if let Some((n, w)) = longest(s, &[("≥", "大于等于"), ("≤", "小于等于"), ("×", "乘"), ("÷", "除"), ("≈", "约等于"), ("≠", "不等于"), ("√", "根号"), ("²", "平方"), ("³", "立方"), ("O2O", "O to O"), ("B2B", "B to B"), ("P2P", "P to P")]) {
            out += w;
            at += n;
            continue;
        }
        out.push(first);
        at += 1;
    }
    out
}

/// A number with what stands behind it: a unit, a range, a fraction, a score, a sum.
fn counted(c: &[char], out: &str) -> Option<(usize, String)> {
    let (n, words, whole) = number(c, true)?;
    let b = blanks(&c[n..]);
    // 1/2, 3 / 16
    if c.get(n + b) == Some(&'/') {
        let b2 = blanks(&c[n + b + 1..]);
        if let Some((k, below, _)) = number(&c[n + b + 1 + b2..], false) {
            return Some((n + b + 1 + b2 + k, format!("{below}分之{words}")));
        }
    }
    let ordinal = out.trim_end().ends_with('第');
    // 1-11个, 3~5天, 2到3次
    let range = |c: &[char]| -> Option<(usize, String)> {
        let sep = c.first().filter(|x| "-~～到至—–".contains(**x))?;
        let (k, w, d) = number(&c[1..], false)?;
        let (u, name, keeps) = unit(&c[1 + k..])?;
        Some((1 + k + u, format!("{}{}{name}", if *sep == '至' { '至' } else { '到' }, two(w, &d, keeps))))
    };
    if let Some((u, name, keeps)) = unit(&c[n..]) {
        let w = two(words.clone(), &whole, keeps || ordinal);
        // 10km/h
        if c.get(n + u) == Some(&'/') {
            if let Some((v, per, _)) = unit(&c[n + u + 1..]) {
                return Some((n + u + 1 + v, format!("每{per}{w}{name}")));
            }
        }
        if let Some((k, more)) = range(&c[n + u..]) {
            return Some((n + u + k, format!("{w}{name}{more}")));
        }
        return Some((n + u, format!("{w}{name}")));
    }
    if let Some((k, more)) = range(&c[n..]) {
        return Some((n + k, format!("{words}{more}")));
    }
    // 1+2=3, 78:96
    let (mut end, mut s) = (n, words);
    loop {
        let b = blanks(&c[end..]).min(1);
        let Some((o, op)) = longest(&c[end + b..], OPERATORS) else { break };
        let b2 = blanks(&c[end + b + o..]).min(1);
        let Some((k, w, _)) = number(&c[end + b + o + b2..], false) else { break };
        s += op;
        s += &w;
        end += b + o + b2 + k;
    }
    Some((end, s))
}
