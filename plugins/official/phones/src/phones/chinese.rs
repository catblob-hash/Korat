//! Chinese text as phonemes, for Kokoro 1.0 and for 1.1-zh (hexgrad/misaki, Apache-2.0: misaki/zh.py, zh_frontend.py, tone_sandhi.py,
//! the last two from PaddleSpeech, Apache-2.0; numbers by Ailln/cn2an 0.5.24, MIT): words by jieba, their syllables by pypinyin,
//! and for 1.1 what happens to the tones and to 儿 where words meet. Of the phrases misaki reads for 1.1, CC-CEDICT's are not here (their
//! licence is CC BY-SA 4.0); data/zh_own.txt has the common words that need one, so rare words may be read otherwise than by misaki.

use super::chars::{digit, space, strip};
use super::jieba::TABLES;

// ------------------------------------------------------------------ numbers in Chinese

const LOW: [char; 10] = ['零', '一', '二', '三', '四', '五', '六', '七', '八', '九'];
const PLACES: [&str; 16] = ["", "十", "百", "千", "万", "十", "百", "千", "亿", "十", "百", "千", "万", "十", "百", "千"];
/// What is counted: "3-5个" is a range in front of these.
const MEASURES: &str = "斤 克 千克 公斤 吨 米 厘米 毫米 公里 升 毫升 元 角 分 个 只 条 张 块 瓶 杯 份 本 辆 台 匹 头 位 亩 小时 分钟 秒 天 半";

/// Digits, a point and a minus as they are said; None: too many digits (they stay as they are), no number.
fn number(s: &str) -> Option<String> {
    let s: String = s.chars().map(|c| digit(c).and_then(|d| char::from_digit(d, 10)).unwrap_or(c)).collect();
    let (sign, s) = s.strip_prefix('-').map_or(("", s.as_str()), |r| ("负", r));
    let (whole, part) = s.split_once('.').map_or((s, None), |(a, b)| (a, Some(b)));
    let whole = whole.trim_start_matches('0');
    let n = whole.len();
    if n > PLACES.len() {
        return None;
    }
    let mut out = String::new();
    for (i, b) in whole.bytes().enumerate() {
        let d = LOW[(b - b'0') as usize];
        let place = n - i - 1;
        if b != b'0' || place % 4 == 0 {
            out.push(d);
            out += PLACES[place];
        }
        if b == b'0' && i > 0 && !out.ends_with('零') {
            out.push(d);
        }
    }
    let out = out.replace("零零", "零").replace("零万", "万").replace("零亿", "亿").replace("亿万", "亿");
    let out = out.trim_matches('零');
    // (no zero between 万 and thousands: 十万三千)
    let c: Vec<char> = out.chars().collect();
    let mut out = String::from(sign);
    for (i, &x) in c.iter().enumerate() {
        let idle = x == '零' && i > 0 && "万亿".contains(c[i - 1]) && c.get(i + 1).is_some_and(|d| LOW[1..].contains(d)) && c.get(i + 2) == Some(&'千');
        if !idle && !(i == 0 && x == '一' && c.get(1) == Some(&'十')) {
            out.push(x);
        }
    }
    if c.is_empty() {
        out.push('零');
    }
    if let Some(p) = part {
        if !p.is_empty() {
            out.push('点');
        }
        out.extend(p.bytes().take(16).map(|b| LOW[(b - b'0') as usize]));
    }
    Some(out)
}

/// Each digit by itself: years.
fn spelled(s: &[char]) -> String {
    s.iter().filter_map(|&c| digit(c)).map(|d| LOW[d as usize]).collect()
}

fn digits(s: &[char]) -> usize {
    s.iter().take_while(|c| digit(**c).is_some()).count()
}

/// The length of a number with a decimal part at the beginning.
fn decimal(s: &[char]) -> usize {
    let n = digits(s);
    if n > 0 && s.get(n) == Some(&'.') {
        let m = digits(&s[n + 1..]);
        if m > 0 {
            return n + 1 + m;
        }
    }
    n
}

/// Every place where `at` finds something (its length, what to put there; none: it stays).
fn replaced(s: &[char], at: impl Fn(&[char]) -> Option<(usize, Option<String>)>) -> Vec<char> {
    let mut out = Vec::with_capacity(s.len());
    let mut i = 0;
    while i < s.len() {
        match at(&s[i..]).filter(|x| x.0 > 0) {
            Some((n, Some(new))) => {
                out.extend(new.chars());
                i += n;
            }
            Some((n, None)) => {
                out.extend_from_slice(&s[i..i + n]);
                i += n;
            }
            None => {
                out.push(s[i]);
                i += 1;
            }
        }
    }
    out
}

/// Arabic numbers in a Chinese text as they are said: ranges, dates, fractions, percents, degrees, the rest.
pub fn numbers(text: &str) -> String {
    let say = |s: &[char]| number(&s.iter().collect::<String>());
    let c: Vec<char> = text.chars().collect();
    let c = replaced(&c, |s| {
        let a = decimal(s);
        let b = if a > 0 && s.get(a) == Some(&'-') { decimal(&s[a + 1..]) } else { 0 };
        let rest: String = s[(a + 1 + b).min(s.len())..].iter().take(3).collect();
        (b > 0 && MEASURES.split(' ').any(|m| rest.starts_with(m))).then(|| (a + 1 + b, say(&s[..a]).zip(say(&s[a + 1..a + 1 + b])).map(|(x, y)| format!("{x}到{y}"))))
    });
    let c = replaced(&c, |s| {
        // 2001年3月4日, or a part of it
        let (mut n, mut out) = (0, Some(String::new()));
        for (unit, least, most) in [('年', 2, 4), ('月', 1, 2), ('日', 1, 2)] {
            let d = digits(&s[n..]);
            if (least..=most).contains(&d) && s.get(n + d) == Some(&unit) {
                let words = if unit == '年' { Some(spelled(&s[n..n + d])) } else { say(&s[n..n + d]) };
                out = out.zip(words).map(|(o, w)| format!("{o}{w}{unit}"));
                n += d + 1;
            }
        }
        Some((n, out))
    });
    let c = replaced(&c, |s| {
        let a = digits(s);
        let b = if a > 0 && s.get(a) == Some(&'/') { digits(&s[a + 1..]) } else { 0 };
        // (one of them too long to be said: it stays as it is, but on the other side)
        let part = |s: &[char]| say(s).unwrap_or_else(|| s.iter().collect());
        (b > 0).then(|| (a + 1 + b, say(&s[..a]).and(say(&s[a + 1..a + 1 + b])).map(|_| format!("{}分之{}", part(&s[a + 1..a + 1 + b]), part(&s[..a])))))
    });
    let signed = |s: &[char]| {
        let m = (s.first() == Some(&'-')) as usize;
        let n = decimal(&s[m..]);
        if n > 0 { m + n } else { 0 }
    };
    let c = replaced(&c, |s| {
        let n = signed(s);
        // (a point may belong to a number in front that has no percent sign: 1.2.3%)
        (n > 0 && s.get(n) == Some(&'%')).then(|| (n + 1, say(&s[..n]).map(|w| format!("百分之{w}"))))
    });
    let c = replaced(&c, |s| {
        let n = digits(s);
        (n > 0 && s.get(n) == Some(&'℃')).then(|| (n + 1, say(&s[..n]).map(|w| format!("{w}摄氏度"))))
    });
    replaced(&c, |s| { let n = signed(s); (n > 0).then(|| (n, say(&s[..n]))) }).into_iter().collect()
}

fn punctuation(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '、' | '，' => out += ", ",
            '。' | '．' => out += ". ",
            '！' => out += "! ",
            '：' => out += ": ",
            '；' => out += "; ",
            '？' => out += "? ",
            '«' | '《' | '「' | '【' => out += " “",
            '»' | '》' | '」' | '】' => out += "” ",
            '（' => out += " (",
            '）' => out += ") ",
            c => out.push(c),
        }
    }
    strip(&out).to_owned()
}

/// A character of a Chinese word, for misaki.
fn zh(c: char) -> bool {
    ('\u{4e00}'..='\u{9fff}').contains(&c)
}

/// A character that has a pinyin, for pypinyin.
fn has_pinyin(c: char) -> bool {
    matches!(c, '〇' | '\u{e815}'..='\u{e864}' | '\u{3400}'..='\u{4dbf}' | '\u{4e00}'..='\u{9fff}' | '\u{f900}'..='\u{faff}' | '\u{20000}'..='\u{2a6df}' | '\u{2a703}'..='\u{2b73f}'
        | '\u{2b740}'..='\u{2b81d}' | '\u{2b825}'..='\u{2bfd7}' | '\u{2c025}' | '\u{2c029}'..='\u{2ce9f}' | '\u{2d016}' | '\u{2d11b}'..='\u{2ebd9}' | '\u{2ebf4}'..='\u{2ee5d}'
        | '\u{2f80a}'..='\u{2fa1f}' | '\u{30000}'..='\u{3134a}' | '\u{31350}'..='\u{32389}')
}

pub fn words(text: &str) -> Vec<String> {
    TABLES.cut(text)
}

/// Kokoro 1.0: the words' syllables in IPA with arrows for the tones; what is not Chinese as it stands.
pub fn old(text: &str) -> String {
    let c: Vec<char> = punctuation(&numbers(text)).chars().collect();
    let mut out = String::new();
    for run in c.chunk_by(|a, b| zh(*a) == zh(*b)) {
        if !zh(run[0]) {
            out.extend(run);
            continue;
        }
        let words = TABLES.cut(&run.iter().collect::<String>());
        for (i, w) in words.iter().enumerate() {
            if i > 0 {
                out.push(' ');
            }
            let w: Vec<char> = w.chars().collect();
            TABLES.syllables(&w, false).into_iter().flatten().for_each(|s| out += &s.ipa);
        }
    }
    out
}

/// Kokoro 1.1-zh: words as symbols of its own, a slash between them. `english`: says what stands in Latin letters.
pub fn new(text: &str, mut english: impl FnMut(&str) -> String) -> String {
    let text = punctuation(&numbers(text));
    let latin = |c: char| c.is_ascii_alphabetic();
    // (spaces, apostrophes and hyphens beside Latin letters are theirs)
    let c: Vec<char> = text.chars().collect();
    let mut out: Vec<String> = Vec::new();
    let mut i = 0;
    while i < c.len() {
        let near = c[i..].iter().take_while(|&&x| latin(x) || " '-".contains(x)).count();
        let is_latin = c[i..i + near].iter().any(|&x| latin(x));
        let n = if is_latin { near } else { c[i..].iter().take_while(|&&x| !latin(x)).count() };
        let part: String = c[i..i + n].iter().collect();
        let part = strip(&part);
        if !part.is_empty() {
            out.push(if is_latin { english(part) } else { frontend(part) });
        }
        i += n;
    }
    out.join(" ")
}

// ------------------------------------------------------------------ 1.1: zh_frontend.py

const SIGNS: &str = ";:,.!?—…\"()“”";

/// A part of a syllable as 1.1's symbol. (Some are characters that stand for a sound, not for themselves.)
fn symbol(part: &str) -> Option<&'static str> {
    const MAP: &[(&str, &str)] = &[
        ("b", "ㄅ"), ("p", "ㄆ"), ("m", "ㄇ"), ("f", "ㄈ"), ("d", "ㄉ"), ("t", "ㄊ"), ("n", "ㄋ"), ("l", "ㄌ"), ("g", "ㄍ"), ("k", "ㄎ"), ("h", "ㄏ"), ("j", "ㄐ"), ("q", "ㄑ"), ("x", "ㄒ"),
        ("zh", "ㄓ"), ("ch", "ㄔ"), ("sh", "ㄕ"), ("r", "ㄖ"), ("z", "ㄗ"), ("c", "ㄘ"), ("s", "ㄙ"), ("a", "ㄚ"), ("o", "ㄛ"), ("e", "ㄜ"), ("ie", "ㄝ"), ("ai", "ㄞ"), ("ei", "ㄟ"),
        ("ao", "ㄠ"), ("ou", "ㄡ"), ("an", "ㄢ"), ("en", "ㄣ"), ("ang", "ㄤ"), ("eng", "ㄥ"), ("er", "ㄦ"), ("i", "ㄧ"), ("u", "ㄨ"), ("v", "ㄩ"), ("ii", "ㄭ"), ("iii", "十"), ("ve", "月"),
        ("ia", "压"), ("ian", "言"), ("iang", "阳"), ("iao", "要"), ("in", "阴"), ("ing", "应"), ("iong", "用"), ("iou", "又"), ("ong", "中"), ("ua", "穵"), ("uai", "外"), ("uan", "万"),
        ("uang", "王"), ("uei", "为"), ("uen", "文"), ("ueng", "瓮"), ("uo", "我"), ("van", "元"), ("vn", "云"), ("1", "1"), ("2", "2"), ("3", "3"), ("4", "4"), ("5", "5"), ("R", "R"),
        (";", ";"), (":", ":"), (",", ","), (".", "."), ("!", "!"), ("?", "?"), ("/", "/"), ("—", "—"), ("…", "…"), ("\"", "\""), ("(", "("), (")", ")"), ("“", "“"), ("”", "”"), (" ", " "),
    ];
    MAP.iter().find(|m| m.0 == part).map(|m| m.1)
}

/// Words that keep their 儿 as a colour of the vowel, and those in which it is a syllable.
const ER_COLOUR: &str = "小院儿 胡同儿 范儿 老汉儿 撒欢儿 寻老礼儿 妥妥儿 媳妇儿";
const ER_SYLLABLE: &str = "虐儿 为儿 护儿 瞒儿 救儿 替儿 有儿 一儿 我儿 俺儿 妻儿 拐儿 聋儿 乞儿 患儿 幼儿 孤儿 婴儿 婴幼儿 连体儿 脑瘫儿 流浪儿 体弱儿 混血儿 蜜雪儿 舫儿 祖儿 美儿 应采儿 可儿 侄儿 孙儿 侄孙儿 女儿 男儿 红孩儿 花儿 虫儿 马儿 鸟儿 猪儿 猫儿 狗儿 少儿";

fn listed(list: &str, word: &[char]) -> bool {
    list.split(' ').any(|w| w.chars().eq(word.iter().copied()))
}

/// What jieba calls signs, and Latin letters: no Chinese word.
fn foreign(tag: &str) -> bool {
    tag == "x" || tag == "eng"
}

type Seg = (Vec<char>, String);

/// The beginnings and the ends of a word's syllables, the tone behind the end. What is no Chinese is one of them.
fn sounds(word: &[char]) -> (Vec<String>, Vec<String>) {
    let (mut initials, mut ends) = (Vec::new(), Vec::new());
    for run in word.chunk_by(|a, b| has_pinyin(*a) == has_pinyin(*b)) {
        if has_pinyin(run[0]) {
            for s in TABLES.syllables(run, true) {
                initials.push(s.map_or(String::new(), |s| s.initial.clone()));
                ends.push(s.map_or(String::new(), |s| s.end.clone()));
            }
        } else {
            let s: String = run.iter().collect();
            initials.push(s.clone());
            ends.push(s);
        }
    }
    for (e, _) in ends.iter_mut().zip(word).filter(|(_, c)| **c == '嗯') {
        *e = "n2".to_owned();
    }
    (initials, ends)
}

fn tone(end: &str) -> char {
    end.chars().next_back().unwrap_or('0')
}

fn set(end: &mut String, tone: char) {
    end.pop();
    end.push(tone);
}

fn frontend(text: &str) -> String {
    // (phonemes, tag, what stands behind)
    let mut out: Vec<(String, String, String)> = Vec::new();
    for (word, mut tag) in joined(TABLES.tagged(text).into_iter().map(|(w, t)| (w.chars().collect(), t)).collect()) {
        let sign = word.len() == 1 && SIGNS.contains(word[0]);
        if tag == "x" && word.iter().all(|&c| zh(c)) {
            tag = "X".to_owned();
        } else if sign {
            tag = "x".to_owned();
        }
        if foreign(&tag) {
            if !word.iter().all(|&c| space(c)) {
                out.push((if sign && tag == "x" { word.iter().collect() } else { String::new() }, tag, String::new()));
            } else if let Some(l) = out.last_mut() {
                l.2.extend(word.iter());
            }
            continue;
        }
        if let Some(l) = out.last_mut().filter(|l| !foreign(&l.1) && l.2.is_empty()) {
            l.2.push('/');
        }
        let (mut initials, mut ends) = sounds(&word);
        for (i, e) in initials.iter().zip(ends.iter_mut()).filter(|(_, e)| e.len() == 2 && e.starts_with('i') && e.ends_with(|c: char| c.is_ascii_digit())) {
            // (the vowels of zi and zhi)
            match i.as_str() {
                "z" | "c" | "s" => *e = e.replace('i', "ii"),
                "zh" | "ch" | "sh" | "r" => *e = e.replace('i', "iii"),
                _ => {}
            }
        }
        tones(&word, &tag, &mut ends);
        coloured(&mut initials, &mut ends, &word, &tag);
        let mut parts: Vec<&str> = Vec::new();
        for (i, e) in initials.iter().zip(&ends) {
            parts.extend([i.as_str(), e.as_str()].iter().filter(|p| !p.is_empty()));
            if i == e && i.chars().count() == 1 && SIGNS.contains(i.as_str()) {
                parts.pop();
            }
        }
        // (a tone and the colour of 儿 are symbols of their own)
        let mut all = String::new();
        for c in parts.join("_").replace("_eR", "_er").replace('R', "_R").chars() {
            if c.is_ascii_digit() {
                all.push('_');
            }
            all.push(c);
        }
        let ps: String = all.split('_').filter_map(symbol).collect();
        out.push((ps, tag, String::new()));
    }
    out.into_iter().flat_map(|(p, _, s)| [p, s]).collect()
}

/// 儿 at a word's end: a colour of the vowel in front of it.
fn coloured(initials: &mut Vec<String>, ends: &mut Vec<String>, word: &[char], tag: &str) {
    let last = ends.len().wrapping_sub(1);
    if word.get(last) == Some(&'儿') && ends[last] == "er1" {
        ends[last] = "er2".to_owned();
    }
    if !listed(ER_COLOUR, word) && (listed(ER_SYLLABLE, word) || matches!(tag, "a" | "j" | "nr")) || ends.len() != word.len() || ends.len() < 2 {
        return;
    }
    if word[last] == '儿' && matches!(ends[last].as_str(), "er2" | "er5") && !listed(ER_SYLLABLE, &word[last - 1..]) {
        initials.pop();
        ends.pop();
        let e = &mut ends[last - 1];
        let t = e.pop().unwrap_or('5');
        e.push('R');
        e.push(t);
    }
}

// ------------------------------------------------------------------ tones where syllables meet: tone_sandhi.py

const NEUTRAL: &str = "麻烦 麻利 鸳鸯 高粱 骨头 骆驼 马虎 首饰 馒头 馄饨 风筝 难为 队伍 阔气 闺女 门道 锄头 铺盖 铃铛 铁匠 钥匙 里脊 里头 部分 那么 道士 造化 迷糊 连累 这么 这个 运气 过去 软和 转悠 踏实 跳蚤 跟头 趔趄 财主 豆腐 讲究 记性 记号 认识 规矩 见识 裁缝 补丁 衣裳 衣服 衙门 街坊 行李 行当 蛤蟆 蘑菇 薄荷 葫芦 葡萄 萝卜 荸荠 苗条 苗头 苍蝇 芝麻 舒服 舒坦 舌头 自在 膏药 脾气 脑袋 脊梁 能耐 胳膊 胭脂 胡萝 胡琴 胡同 聪明 耽误 耽搁 耷拉 耳朵 老爷 老实 老婆 戏弄 将军 翻腾 罗嗦 罐头 编辑 结实 红火 累赘 糨糊 糊涂 精神 粮食 簸箕 篱笆 算计 算盘 答应 笤帚 笑语 笑话 窟窿 窝囊 窗户 稳当 稀罕 称呼 秧歌 秀气 秀才 福气 祖宗 砚台 码头 石榴 石头 石匠 知识 眼睛 眯缝 眨巴 眉毛 相声 盘算 白净 痢疾 痛快 疟疾 疙瘩 疏忽 畜生 生意 甘蔗 琵琶 琢磨 琉璃 玻璃 玫瑰 玄乎 狐狸 状元 特务 牲口 牙碜 牌楼 爽快 爱人 热闹 烧饼 烟筒 烂糊 点心 炊帚 灯笼 火候 漂亮 滑溜 溜达 温和 清楚 消息 浪头 活泼 比方 正经 欺负 模糊 槟榔 棺材 棒槌 棉花 核桃 栅栏 柴火 架势 枕头 枇杷 机灵 本事 木头 木匠 朋友 月饼 月亮 暖和 明白 时候 新鲜 故事 收拾 收成 提防 挖苦 挑剔 指甲 指头 拾掇 拳头 拨弄 招牌 招呼 抬举 护士 折腾 扫帚 打量 打算 打扮 打听 打发 扎实 扁担 戒指 懒得 意识 意思 悟性 怪物 思量 怎么 念头 念叨 别人 快活 忙活 志气 心思 得罪 张罗 弟兄 开通 应酬 庄稼 干事 帮手 帐篷 希罕 师父 师傅 巴结 巴掌 差事 工夫 岁数 屁股 尾巴 少爷 小气 小伙 将就 对头 对付 寡妇 家伙 客气 实在 官司 学问 字号 嫁妆 媳妇 媒人 婆家 娘家 委屈 姑娘 姐夫 妯娌 妥当 妖精 奴才 女婿 头发 太阳 大爷 大方 大意 大夫 多少 多么 外甥 壮实 地道 地方 在乎 困难 嘴巴 嘱咐 嘟囔 嘀咕 喜欢 喇嘛 喇叭 商量 唾沫 哑巴 哈欠 哆嗦 咳嗽 和尚 告诉 告示 含糊 吓唬 后头 名字 名堂 合同 吆喝 叫唤 口袋 厚道 厉害 千斤 包袱 包涵 匀称 勤快 动静 动弹 功夫 力气 前头 刺猬 刺激 别扭 利落 利索 利害 分析 出息 凑合 凉快 冷战 冤枉 冒失 养活 关系 先生 兄弟 便宜 使唤 佩服 作坊 体面 位置 似的 伙计 休息 什么 人家 亲戚 亲家 交情 云彩 事情 买卖 主意 丫头 丧气 两口 东西 东家 世故 不由 下水 下巴 上头 上司 丈夫 丈人 一辈 那个 菩萨 父亲 母亲 咕噜 邋遢 费用 冤家 甜头 介绍 荒唐 大人 泥鳅 幸福 熟悉 计划 扑腾 蜡烛 姥爷 照顾 喉咙 吉他 弄堂 蚂蚱 凤凰 拖沓 寒碜 糟蹋 倒腾 报复 逻辑 盘缠 喽啰 牢骚 咖喱 扫把 惦记";
const NOT_NEUTRAL: &str = "男子 女子 分子 原子 量子 莲子 石子 瓜子 电子 人人 虎虎 幺幺 干嘛 学子 哈哈 数数 袅袅 局地 以下 娃哈哈 花花草草 留得 耕地 想想 熙熙 攘攘 卵子 死死 冉冉 恳恳 佼佼 吵吵 打打 考考 整整 莘莘 落地 算子 家家户户 青青";

/// Characters that are numbers (Python's str.isnumeric).
fn numeric(c: char) -> bool {
    c.is_numeric() || "㐅㒃㠪㭍一七万三九二五亖亿什仟仨伍佰億兆兩八六十千卄卅卌叁参參叄四壱壹幺廾廿弌弍弎弐拾捌柒漆玖百肆萬貮貳贰阡陆陌陸零參拾兩零六陸什𠀁𠁤𠃢𠄡𠤪𠦃𠦌𠦜𠫪𠫽𠬙𢎐𢦘𣬛𦉭廾".contains(c)
}

/// A word in two: how long the first one is, and the second one. Where jieba's shortest part does not begin the word, that is the
/// second one, even if it stands in the middle: misaki takes it so.
fn split(word: &[char]) -> (usize, Vec<char>) {
    let part: Vec<char> = TABLES.first_part(&word.iter().collect::<String>()).chars().collect();
    if word.starts_with(&part) { (part.len(), word[part.len()..].to_vec()) } else { (word.len() - part.len(), part) }
}

fn tones(word: &[char], tag: &str, ends: &mut [String]) {
    // (a syllable for each character, or it is not a word of this kind)
    if ends.len() != word.len() || ends.is_empty() {
        return;
    }
    bu(word, ends);
    yi(word, ends);
    neutral(word, tag, ends);
    three(word, ends);
}

fn bu(word: &[char], ends: &mut [String]) {
    if word.len() == 3 && word[1] == '不' {
        set(&mut ends[1], '5');
        return;
    }
    for i in 0..word.len() - 1 {
        if word[i] == '不' && tone(&ends[i + 1]) == '4' {
            set(&mut ends[i], '2');
        }
    }
}

fn yi(word: &[char], ends: &mut [String]) {
    let n = word.len();
    if word.contains(&'一') && word.iter().all(|&c| c == '一' || numeric(c)) {
        // (a number, digit by digit)
    } else if n == 3 && word[1] == '一' && word[0] == word[2] {
        set(&mut ends[1], '5');
    } else if word.starts_with(&['第', '一']) {
        set(&mut ends[1], '1');
    } else {
        for i in 0..n - 1 {
            if word[i] == '一' {
                if matches!(tone(&ends[i + 1]), '4' | '5') {
                    set(&mut ends[i], '2');
                } else if !"、：，；。？！“”‘’':,;.?!".contains(word[i + 1]) {
                    set(&mut ends[i], '4');
                }
            }
        }
    }
}

fn neutral(word: &[char], tag: &str, ends: &mut [String]) {
    if listed(NOT_NEUTRAL, word) {
        return;
    }
    let n = word.len();
    let soft = |w: &[char]| listed(NEUTRAL, w) || (w.len() > 2 && listed(NEUTRAL, &w[w.len() - 2..]));
    for i in 1..n {
        if word[i] == word[i - 1] && tag.starts_with(['n', 'v', 'a']) {
            set(&mut ends[i], '5');
        }
    }
    let (last, ge) = (word[n - 1], word.iter().position(|&c| c == '个'));
    let is = |set: &str| set.contains(last);
    if is("吧呢啊呐噻嘛吖嗨呐哦哒滴哩哟喽啰耶喔诶的地得")
        || (n == 1 && is("了着过") && matches!(tag, "ul" | "uz" | "ug"))
        || (n > 1 && is("们子") && matches!(tag, "r" | "n"))
        || (n > 1 && is("上下") && matches!(tag, "s" | "l" | "f"))
        || (n > 1 && is("来去") && "上下进出回过起开".contains(word[n - 2]))
    {
        set(&mut ends[n - 1], '5');
    } else if let Some(g) = ge.filter(|&g| n == 1 || (g >= 1 && (numeric(word[g - 1]) || "几有两半多各整每做是".contains(word[g - 1])))) {
        set(&mut ends[g], '5');
    } else if soft(word) {
        set(&mut ends[n - 1], '5');
    }
    let (cut, second) = split(word);
    if soft(&word[..cut]) {
        set(&mut ends[cut - 1], '5');
    }
    if cut < n && soft(&second) {
        set(&mut ends[n - 1], '5');
    }
}

fn three(word: &[char], ends: &mut [String]) {
    let all = |e: &[String]| e.iter().all(|e| tone(e) == '3');
    match word.len() {
        2 if all(ends) => set(&mut ends[0], '2'),
        3 => {
            let cut = split(word).0;
            if all(ends) {
                // 蒙古/包, 纸/老虎
                match cut {
                    2 => {
                        set(&mut ends[0], '2');
                        set(&mut ends[1], '2');
                    }
                    1 => set(&mut ends[1], '2'),
                    _ => {}
                }
            } else {
                let (a, b) = ends.split_at_mut(cut);
                if all(a) && a.len() == 2 {
                    // 所有/人
                    set(&mut a[0], '2');
                }
                if all(b) && b.len() == 2 {
                    set(&mut b[0], '2');
                } else if !all(b) && b.first().is_some_and(|e| tone(e) == '3') && a.last().is_some_and(|e| tone(e) == '3') {
                    // 好/喜欢
                    set(&mut a[cut - 1], '2');
                }
            }
        }
        4 => {
            for half in ends.chunks_mut(2).filter(|h| h.iter().all(|e| tone(e) == '3')) {
                set(&mut half[0], '2');
            }
        }
        _ => {}
    }
}

/// Words put together that jieba cut apart, so that their tones meet: 不, 一, a word twice, third tones in a row, 儿.
fn joined(seg: Vec<Seg>) -> Vec<Seg> {
    let is = |w: &[char], c: char| w.len() == 1 && w[0] == c;
    let mut new: Vec<Seg> = Vec::new();
    for (i, (word, tag)) in seg.iter().enumerate() {
        let mut word = word.clone();
        if !foreign(tag) && i > 0 && is(&seg[i - 1].0, '不') {
            word.insert(0, '不');
        }
        if !is(&word, '不') || seg.get(i + 1).is_none_or(|n| foreign(&n.1)) {
            new.push((word, tag.clone()));
        }
    }
    let seg = std::mem::take(&mut new);
    let mut skip = false;
    for (i, (word, tag)) in seg.iter().enumerate() {
        if std::mem::take(&mut skip) {
            continue;
        }
        if i > 0 && is(word, '一') && i + 1 < seg.len() && seg[i - 1].0 == seg[i + 1].0 && seg[i - 1].1 == "v" && !foreign(&seg[i + 1].1) {
            // 听一听
            let l = new.last_mut().expect("the one before");
            l.0.push('一');
            l.0.extend(&seg[i + 1].0);
            skip = true;
        } else {
            new.push((word.clone(), tag.clone()));
        }
    }
    let seg = std::mem::take(&mut new);
    for (word, tag) in seg {
        match new.last_mut() {
            Some(l) if is(&l.0, '一') && !foreign(&tag) => l.0.extend(word),
            _ => new.push((word, tag)),
        }
    }
    let seg = std::mem::take(&mut new);
    for (word, tag) in seg {
        match new.last_mut() {
            Some(l) if l.0 == word && !foreign(&tag) => l.0.extend(word),
            _ => new.push((word, tag)),
        }
    }
    for ends_only in [false, true] {
        let seg = std::mem::take(&mut new);
        let threes: Vec<Vec<bool>> = seg.iter().map(|(w, t)| if foreign(t) { vec![false] } else { sounds(w).1.iter().map(|e| tone(e) == '3').collect() }).collect();
        let mut before_joined = false;
        for i in 0..seg.len() {
            let (word, tag) = &seg[i];
            let meet = i > 0 && !foreign(tag) && !before_joined && {
                let (a, b) = (&threes[i - 1], &threes[i]);
                if ends_only { a.last() == Some(&true) && b.first() == Some(&true) } else { a.iter().chain(b).all(|t| *t) }
            };
            before_joined = false;
            if meet {
                // (not a word said twice: its second half is soft)
                let before = &seg[i - 1].0;
                let twice = before.len() == 2 && before[0] == before[1];
                if !twice && before.len() + word.len() <= 3 {
                    new.last_mut().expect("the one before").0.extend(word);
                    before_joined = true;
                    continue;
                }
            }
            new.push((word.clone(), tag.clone()));
        }
    }
    let seg = std::mem::take(&mut new);
    for (word, tag) in seg {
        match new.last_mut() {
            Some(l) if is(&word, '儿') && !foreign(&l.1) => l.0.extend(word),
            _ => new.push((word, tag)),
        }
    }
    new
}
