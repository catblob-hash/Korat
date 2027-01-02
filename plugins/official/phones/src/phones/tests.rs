//! Checks of the whole, and what data/misaki_ref.py is given to answer.

use super::*;
use serde_json::{json, Value};

fn said(text: &str, lang: Lang) -> String {
    pieces(text, lang, None).unwrap().iter().map(|p| p.phonemes.as_str()).collect::<Vec<_>>().join(" | ")
}

/// What misaki's README and Kokoro's model card print. (The README is older than the code: its "a" was still "ə".)
#[test]
fn published_english() {
    let a = Lang::American;
    assert_eq!(said("[Misaki](/misˈɑki/) is a G2P engine designed for [Kokoro](/kˈOkəɹO/) models.", a), "misˈɑki ɪz ɐ ʤˈitəpˈi ˈɛnʤən dəzˈInd fɔɹ kˈOkəɹO mˈɑdᵊlz.");
    assert_eq!(
        said("[Kokoro](/kˈOkəɹO/) is an open-weight TTS model with 82 million parameters. Despite its lightweight architecture, it delivers comparable quality to larger models while being significantly faster and more cost-efficient. With Apache-licensed weights, [Kokoro](/kˈOkəɹO/) can be deployed anywhere from production environments to personal projects.", a),
        "kˈOkəɹO ɪz ɐn ˈOpᵊnwˌAt tˌitˌiˈɛs mˈɑdᵊl wɪð ˈATi tˈu mˈɪljᵊn pəɹˈæməTəɹz. dəspˈIt ɪts lˈItwˌAt ˈɑɹkətˌɛkʧəɹ, ɪt dəlˈɪvəɹz kˈɑmpəɹəbᵊl kwˈɑləTi tə lˈɑɹʤəɹ mˈɑdᵊlz wˌIl bˈiɪŋ səɡnˈɪfəkəntli fˈæstəɹ ænd mˈɔɹ kˈɔstəfˌɪʃənt. wˌɪð əpˌæʧilˈIsᵊnst wˈAts, kˈOkəɹO kæn bi dəplˈYd ˈɛniwˌɛɹ fɹʌm pɹədˈʌkʃən ənvˈIɹənmᵊnts tə pˈɜɹsᵊnəl pɹˈɑʤˌɛkts."
    );
}

/// Answers of data/misaki_ref.py, a few of the many: with the tokens and tags of the day they were made.
#[test]
fn as_the_reference_says() {
    let mut n = 0;
    for l in include_str!("data/answers.jsonl").lines() {
        let c: Value = serde_json::from_str(l).unwrap();
        let (text, want) = (c["text"].as_str().unwrap(), c["said"].as_array().unwrap());
        let mut got: Vec<Piece> = Vec::new();
        if let Some(lines) = c["tokens"].as_array() {
            let lang = Lang::of_voice(c["lang"].as_str().unwrap(), false).unwrap();
            for (l, tokens) in strip(text).split('\n').filter(|l| !strip(l).is_empty()).zip(lines) {
                let (plain, marked) = english::marks(l, lang);
                let at: Vec<usize> = plain.char_indices().map(|x| x.0).chain([plain.len()]).collect();
                let tag = |t: &Value| &*Box::leak(t.as_str().unwrap().to_owned().into_boxed_str());
                let token = |t: &Value| {
                    let mut one = english::Token::plain(t[0].as_str().unwrap(), tag(&t[1]), t[2] == " ");
                    one.alias = t.get(4).map(tag);
                    (one, at[t[3].as_u64().unwrap() as usize])
                };
                cut(english::by_tokens(tokens.as_array().unwrap().iter().map(token).collect(), &marked, lang, Some(&made_up)), &mut got);
            }
        } else if c["lang"] == "1" {
            let ps = chinese::new(text, |w| c["english"][w].as_str().unwrap().to_owned());
            got.push(Piece { phonemes: strip(&ps).to_owned(), ..Default::default() });
        } else {
            got = pieces(text, Lang::Chinese, None).unwrap();
        }
        assert_eq!(got.iter().map(|p| p.phonemes.as_str()).collect::<Vec<_>>(), want.iter().map(|w| w.as_str().unwrap()).collect::<Vec<_>>(), "{text}");
        n += 1;
    }
    assert!(n > 200);
}

/// spaCy's own tests of its English tokenizer (spacy/tests/lang/en, MIT).
#[test]
fn tokens_as_spacy_cuts_them() {
    for (text, want) in [
        ("I'll visit J.K.'s well-known U.S. flat (for $5.99)...", "I|'ll|visit|J.K.|'s|well|-|known|U.S.|flat|(|for|$|5.99|)|..."),
        ("Can't we, y'all? Gonna go, cannot stay.", "Ca|n't|we|,|y'|all|?|Gon|na|go|,|can|not|stay|."),
        ("best(best) 0.1-13.5 ab-cd A,B best.Known 5km.", "best(best|)|0.1|-|13.5|ab|-|cd|A|,|B|best|.|Known|5|km|."),
        ("www.google.com?q=google http://example.com/x-y and/or 11:00pm", "www.google.com?q=google|http://example.com/x-y|and/or|11:00pm"),
        ("Hello,world.Hello :) it's 8pm.", "Hello|,|world|.|Hello|:)|it|'s|8|pm|."),
    ] {
        let got: Vec<&str> = tokenize::tokenize(text).iter().map(|t| &text[t.start..t.end]).collect();
        assert_eq!(got.join("|"), want);
    }
}

#[test]
fn words_said_in_two_ways() {
    for (text, want) in [
        ("I read books every day, but yesterday I read none.", "ˌI ɹˈid bˈʊks ˈɛvəɹi dˈA, bˌʌt jˈɛstəɹdˌA ˌI ɹˈɛd nˈʌn."),
        ("They live near a live wire; close the door, it is close to us.", "ðˌA lˈɪv nˌɪɹ ɐ lˈIv wˈIəɹ; klˈOz ðə dˈɔɹ, ɪt ɪz klˈOs tʊ ˌʌs."),
        ("We record a record and present a present.", "wˌi ɹəkˈɔɹd ɐ ɹˈɛkəɹd ænd pɹizˈɛnt ɐ pɹˈɛzᵊnt."),
        ("No use to use it. I used to object to the object.", "nˈO jˈus tə jˈuz ɪt. ˌI jˈust tʊ əbʤˈɛkt tə ði ˈɑbʤəkt."),
        ("The wind will wind the clock in a minute, with minute steps.", "ðə wˈɪnd wɪl wˈInd ðə klˈɑk ɪn ɐ mˈɪnət, wɪð mInˈut stˈɛps."),
        ("Don't tear it, or there will be a tear in her eye.", "dˈOnt tˈɛɹ ɪt, ɔɹ ðɛɹ wɪl bi ɐ tˈɪɹ ɪn hɜɹ ˈI."),
        ("He will lead us past the lead pipes. The content made them content.", "hˌi wɪl lˈid ˌʌs pˈæst ðə lˈɛd pˈIps. ðə kˈɑntɛnt mˌAd ðˌɛm kəntˈɛnt."),
        ("He took a bow with his bow and arrow; he plays bass guitar; he caught a bass in the lake.", "hˌi tˈʊk ɐ bˈW wɪð hɪz bˈO ænd ˈɛɹO; hi plˈAz bˈAs ɡətˈɑɹ; hi kˈɔt ɐ bˈæs ɪn ðə lˈAk."),
        ("She wound the bandage around the wound. Did the company produce fresh produce?", "ʃˌi wˈWnd ðə bˈændɪʤ əɹˈWnd ðə wˈund. dˈɪd ðə kˈʌmpᵊni pɹədˈus fɹˈɛʃ pɹˈOdˌus?"),
        ("Do not desert him in the desert.", "dˈu nˌɑt dəzˈɜɹt hˌɪm ɪn ðə dˈɛzəɹt."),
    ] {
        assert_eq!(said(text, Lang::American), want, "{text}");
    }
}

/// Phonemes between slashes stand for themselves, in every language; other slashes are text.
#[test]
fn phonemes_as_they_stand() {
    let a = Lang::American;
    assert_eq!(said("Say /həlˈO wˈɜɹld/, (/hˈI/) \"/bˈI/\".", a), "sˈA həlˈO wˈɜɹld, (hˈI) “bˈI”.");
    assert_eq!(said("/həlˈO/", a), "həlˈO");
    for text in ["and/or", "/usr/bin", "24/7", "1/2", "he / she / they", "/not a Ω symbol/", "x/y/z", "//"] {
        assert_eq!(english::marks(text, a).1.len(), 0, "{text}");
    }
    let p = &pieces("Now /həlˈO wˈɜɹld/ again.", a, None).unwrap()[0];
    assert_eq!(p.text, "Now /həlˈO wˈɜɹld/ again.");
    assert_eq!(p.words[1], Word { text: "/həlˈO".to_owned(), phonemes: "həlˈO".to_owned(), space: true });
    assert_eq!(said("/ˈola/, /mˈundo/!", Lang::Spanish), "ˈola, mˈundo!");
    assert_eq!(said("你好 /nˈi xˈau/，好", Lang::Chinese), "ni↓xau↓ nˈi xˈau, xau↓");
    assert_eq!(said("你好 /ㄋㄧ2/ 好", Lang::Chinese11), "ㄋㄧ2ㄏㄠ3 ㄋㄧ2 ㄏㄠ3");
    assert_eq!(said("[Kokoro](/kˈOkəɹO/)说：好", Lang::Chinese11), "kˈOkəɹO ㄕ我1: ㄏㄠ3");
    assert_eq!(said("これ /kˈoɾe/ だよ", Lang::Japanese), "koɾe kˈoɾe dajo");
}

#[test]
fn what_cannot_be_said_is_told() {
    let e = |t: &str, l| pieces(t, l, None).unwrap_err().to_string();
    assert_eq!(e("Привет /ˈola/", Lang::French), "French is read from Latin letters: write \"привет\" so, or in IPA between slashes, as in /ˈola/");
    assert_eq!(e("これは日本語です", Lang::Japanese), "Japanese is read from kana only: write \"日本語\" in hiragana or katakana");
    assert_eq!(pieces(" \n ", Lang::American, None).unwrap(), []);
}

#[test]
fn voices_have_their_language() {
    let of = |v, n| Lang::of_voice(v, n).unwrap();
    assert_eq!([of("af_heart", false), of("bf_vale", true), of("zf_001", true), of("zf_xiaobei", false), of("jf_alpha", false)], [Lang::American, Lang::British, Lang::Chinese11, Lang::Chinese, Lang::Japanese]);
    assert_eq!([of("ef_dora", false), of("ff_siwis", false), of("hf_beta", false), of("im_nicola", false), of("pm_santa", false)], [Lang::Spanish, Lang::French, Lang::Hindi, Lang::Italian, Lang::Portuguese]);
    assert_eq!(Lang::of_voice("xx", false), None);
}

/// Nothing is lost where a text is cut, no piece is longer than the network takes.
#[test]
fn long_texts_in_pieces() {
    let en = "The quick brown fox jumps over the lazy dog, again and again; it never tires. ".repeat(30);
    let p = pieces(&en, Lang::American, None).unwrap();
    assert!(p.len() > 3 && p.iter().all(|p| count(&p.phonemes) <= MOST && p.phonemes.ends_with('.')));
    assert_eq!(p.iter().map(|p| p.text.as_str()).collect::<Vec<_>>().join(" "), en.trim());
    for (lang, text) in [(Lang::Chinese, "今天天气真不错，我们一起去公园散步吧。"), (Lang::Chinese11, "他说好的，那就这样吧！"), (Lang::Japanese, "きょうは いい てんき ですね。")] {
        let long = text.repeat(60);
        let p = pieces(&long, lang, None).unwrap();
        assert!(p.iter().all(|p| count(&p.phonemes) <= MOST));
        assert_eq!(p.iter().map(|p| p.text.as_str()).collect::<String>().replace(' ', ""), long.replace(' ', ""));
    }
}

/// The examples of jieba's README and tests, of cn2an's tests, of pypinyin's README.
#[test]
fn chinese_words_numbers_syllables() {
    let t = &*jieba::TABLES;
    assert_eq!(t.cut("我来到北京清华大学").join("/"), "我/来到/北京/清华大学");
    assert_eq!(t.cut("他来到了网易杭研大厦").join("/"), "他/来到/了/网易/杭研/大厦");
    let tagged: Vec<String> = t.tagged("我爱北京天安门").into_iter().map(|(w, t)| format!("{w}/{t}")).collect();
    assert_eq!(tagged.join(" "), "我/r 爱/v 北京/ns 天安门/ns");
    for (a, b) in [
        ("小王捡了100块钱", "小王捡了一百块钱"),
        ("小王的生日是2012年12月12日", "小王的生日是二零一二年十二月十二日"),
        ("第2天股价下降了-3.8%", "第二天股价下降了百分之负三点八"),
        ("抛出去的硬币为正面的概率是1/2", "抛出去的硬币为正面的概率是二分之一"),
        ("现在室内温度为39℃，很热啊！", "现在室内温度为三十九摄氏度，很热啊！"),
        ("在1-2个月时间内", "在一到二个月时间内"),
        ("0", "零"),
        ("1000054", "一百万零五十四"),
        ("1903971", "一百九十万三千九百七十一"),
        ("150006355", "一亿五千万六千三百五十五"),
        ("9876543298765432", "九千八百七十六万五千四百三十二亿九千八百七十六万五千四百三十二"),
        ("10000000000000", "十万亿"),
        ("0.000500050005005", "零点零零零五零零零五零零零五零零五"),
        ("12.0", "十二点零"),
        ("12345678901234567", "12345678901234567"),
    ] {
        assert_eq!(chinese::numbers(a), b);
    }
    let syllables_of = |s: &str, v11| t.syllables(&s.chars().collect::<Vec<_>>(), v11).into_iter().map(|s| s.map_or("?".to_owned(), |s| format!("{}{}", s.initial, s.end))).collect::<Vec<_>>().join(" ");
    let syllables = |s| syllables_of(s, false);
    assert_eq!(syllables("中心"), "zhong1 xin1");
    assert_eq!(syllables("衣裳"), "i1 shang5");
    assert_eq!(syllables("战略"), "zhan4 lve4");
    assert_eq!(syllables("朝阳银行"), "zhao1 iang2 in2 hang2");
    // (1.1 with the list of our own, data/zh_own.txt: whole words, and one that ends as an entry does)
    for (word, want) in [("华为", "hua2 uei2"), ("朝鲜", "chao2 xian3"), ("晚上", "uan3 shang5"), ("感兴趣", "gan3 xing4 qv4"), ("应力", "ing4 li4"), ("十余处", "shi2 v2 chu4")] {
        assert_eq!(syllables_of(word, true), want, "{word}");
    }
}

/// A made-up answer for unknown words, the same in data/misaki_ref.py.
fn made_up(word: &str) -> Option<String> {
    let w: String = word.to_lowercase().chars().filter(|&c| letter(c)).map(|c| if "bdfhjklmnpstvwz".contains(c) { c } else { 'ə' }).collect();
    Some(format!("ˈ{w}ʌt"))
}

fn as_json(p: &Piece) -> Value {
    json!([p.text, p.phonemes, p.words.iter().map(|w| json!([w.text, w.phonemes, w.space])).collect::<Vec<_>>()])
}

const ANY: &[&str] = &["NN", "NNS", "NNP", "NNPS", "VB", "VBD", "VBG", "VBN", "VBP", "VBZ", "JJ", "JJR", "RB", "DT", "IN", "TO", "PRP", "CD", "ADD", "UH", "FW", "SYM", "RP", "NFP", "."];

/// Texts to be answered by both: PHONES_IN (JSON lines {"lang": "a", "text": .., "hook": true}; false: unknown words
/// are silent, none: they are said by our own rules) -> PHONES_OUT, with tokens and pieces.
#[test]
#[ignore]
fn answers() {
    let (Ok(from), Ok(to)) = (std::env::var("PHONES_IN"), std::env::var("PHONES_OUT")) else { return };
    let mut out = String::new();
    for l in std::fs::read_to_string(from).unwrap().lines() {
        let mut case: Value = serde_json::from_str(l).unwrap();
        let text = case["text"].as_str().unwrap().to_owned();
        let lang = match case["lang"].as_str().unwrap() {
            "1" => Lang::Chinese11,
            v => Lang::of_voice(v, false).unwrap(),
        };
        let silent = |_: &str| Some(String::new());
        let hook: Option<Hook> = match case["hook"].as_bool() {
            Some(true) => Some(&made_up),
            Some(false) => Some(&silent),
            None => None,
        };
        if lang == Lang::American || lang == Lang::British {
            // ("any": tags without sense, so that each of them meets each word)
            let mut dice = case["any"].as_u64();
            let mut found = Vec::new();
            let mut all = Vec::new();
            for l in strip(&text).split('\n').filter(|l| !strip(l).is_empty()) {
                let (text, marked) = english::marks(l, lang);
                let mut tokens = english::tokens(&text, &marked);
                for (t, _) in tokens.iter_mut().filter(|t| t.0.text.contains(letter)) {
                    if let Some(d) = &mut dice {
                        *d = d.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        t.tag = ANY[(*d >> 33) as usize % ANY.len()];
                    }
                }
                all.push(tokens.iter().map(|(t, a)| json!([t.text, t.tag, t.space, count(&text[..*a]), t.alias])).collect::<Vec<_>>());
                cut(english::by_tokens(tokens, &marked, lang, hook), &mut found);
            }
            case["tokens"] = json!(all);
            if dice.is_some() {
                case["out"] = found.iter().map(as_json).collect();
                out += &(case.to_string() + "\n");
                continue;
            }
        }
        if lang == Lang::Chinese11 {
            // (what stands in Latin letters, as our English says it)
            let mut said = serde_json::Map::new();
            for l in strip(&text).split('\n') {
                chinese::new(l, |w| {
                    let ps = phonemes_of(&english::words(w, Lang::American, hook));
                    said.insert(w.to_owned(), json!(ps));
                    ps
                });
            }
            case["english"] = Value::Object(said);
        }
        case["out"] = match pieces(&text, lang, hook) {
            Ok(p) => p.iter().map(as_json).collect(),
            Err(e) => json!({"error": e.to_string()}),
        };
        out += &(case.to_string() + "\n");
    }
    std::fs::write(to, out).unwrap();
}

/// The tagger against a tagged corpus (PHONES_CONLLU): its tags, and what matters: whether words are said the same with them.
#[test]
#[ignore]
fn tags_measured() {
    let Ok(from) = std::env::var("PHONES_CONLLU") else { return };
    let (mut n, mut right, mut said, mut same, mut several, mut several_same) = (0, 0, 0, 0, 0, 0);
    let mut confused: std::collections::HashMap<(String, String), usize> = Default::default();
    let mut wrong: std::collections::HashMap<String, usize> = Default::default();
    let mut unlike: std::collections::HashMap<String, usize> = Default::default();
    let show = std::env::var("PHONES_SHOW").ok();
    let lexicon = lexicon::Lexicon::of(false);
    for s in std::fs::read_to_string(from).unwrap().split("\n\n") {
        let rows: Vec<Vec<&str>> = s.lines().filter(|l| !l.starts_with('#')).map(|l| l.split('\t').collect::<Vec<_>>()).filter(|r: &Vec<&str>| r.len() > 9 && r[0].bytes().all(|b| b.is_ascii_digit())).collect();
        if rows.is_empty() {
            continue;
        }
        let (words, spaces): (Vec<&str>, Vec<bool>) = rows.iter().map(|r| (r[1], !r[9].contains("SpaceAfter=No"))).unzip();
        let tags = tagger::tags(&words, &spaces);
        // (the corpus's own names for a few signs)
        let gold: Vec<&'static str> = rows.iter().map(|r| &*Box::leak(r[4].to_owned().into_boxed_str())).collect();
        let speak = |tags: &[&'static str]| {
            let tokens = (0..words.len()).map(|i| (english::Token::plain(words[i], tags[i], spaces[i]), i)).collect();
            english::by_tokens(tokens, &[], Lang::American, None)
        };
        for i in 0..words.len() {
            n += 1;
            if tags[i] == gold[i] {
                right += 1;
            } else {
                *confused.entry((gold[i].to_owned(), tags[i].to_owned())).or_default() += 1;
                if show.as_deref() == Some(&format!("{}>{}", gold[i], tags[i])) || show.as_deref() == Some(words[i]) {
                    println!("{} {}>{}: {}", words[i], gold[i], tags[i], (i.saturating_sub(5)..(i + 5).min(words.len())).map(|k| format!("{}/{}", words[k], tags[k])).collect::<Vec<_>>().join(" "));
                }
            }
            if !lexicon.readings(words[i]).iter().all(|r| r.0 == "DEFAULT" || r.0 == "None") {
                several += 1;
                let class = |t: &str| lexicon.say(words[i], t, lexicon::Ahead { vowel: Some(false), to: false }, &lexicon::How::default());
                if class(tags[i]) == class(gold[i]) {
                    several_same += 1;
                } else {
                    *wrong.entry(format!("{} {}>{}", words[i].to_lowercase(), gold[i], tags[i])).or_default() += 1;
                    if show.as_deref() == Some("several") {
                        println!("{} {}>{}: {}", words[i], gold[i], tags[i], (i.saturating_sub(6)..(i + 6).min(words.len())).map(|k| format!("{}/{}", words[k], tags[k])).collect::<Vec<_>>().join(" "));
                    }
                }
            }
        }
        let (a, b) = (speak(&tags), speak(&gold));
        said += a.len();
        let (all, other) = (a.iter().map(|w| w.text.as_str()).collect::<Vec<_>>(), b.iter().map(|w| w.text.as_str()).collect::<Vec<_>>());
        if all == other {
            same += a.iter().zip(&b).filter(|(a, b)| a.phonemes == b.phonemes).count();
            for (a, b) in a.iter().zip(&b).filter(|(a, b)| a.phonemes != b.phonemes) {
                *unlike.entry(format!("{} {}|{}", a.text, b.phonemes, a.phonemes)).or_default() += 1;
            }
        } else {
            // (words put together otherwise: count those of the sentence that are said alike)
            let mut left: Vec<&str> = b.iter().map(|w| w.phonemes.as_str()).collect();
            for w in &a {
                if let Some(k) = left.iter().position(|p| *p == w.phonemes) {
                    left.swap_remove(k);
                    same += 1;
                } else {
                    *unlike.entry(format!("~{} {}", w.text, w.phonemes)).or_default() += 1;
                }
            }
        }
    }
    println!("tags {right}/{n} = {:.4}, words said the same {same}/{said} = {:.4}, with several readings {several_same}/{several} = {:.4}", right as f64 / n as f64, same as f64 / said as f64, several_same as f64 / several as f64);
    let most = |m: Vec<(String, usize)>| {
        let mut m = m;
        m.sort_by_key(|x| std::cmp::Reverse(x.1));
        m.iter().take(70).map(|(k, n)| format!("{k} {n}")).collect::<Vec<_>>().join(", ")
    };
    println!("tags: {}", most(confused.into_iter().map(|((a, b), n)| (format!("{a}>{b}"), n)).collect()));
    println!("readings: {}", most(wrong.into_iter().collect()));
    println!("said otherwise: {}", most(unlike.into_iter().collect()));
}

/// Words of several readings in sentences (PHONES_HOMOGRAPHS: a folder of WikipediaHomographData's .tsv files, Apache-2.0): how
/// often the reading is the one people heard. PHONES_EXPECT: homograph, its label there, the reading here.
#[test]
#[ignore]
fn homographs_measured() {
    let (Ok(folder), Ok(expect)) = (std::env::var("PHONES_HOMOGRAPHS"), std::env::var("PHONES_EXPECT")) else { return };
    let show = std::env::var("PHONES_SHOW").ok();
    let expect: std::collections::HashMap<(String, String), String> =
        std::fs::read_to_string(expect).unwrap().lines().map(|l| l.split('\t').map(str::to_owned).collect::<Vec<_>>()).map(|v| ((v[0].clone(), v[1].clone()), v[2].clone())).collect();
    let lexicon = lexicon::Lexicon::of(false);
    let (mut n, mut right) = (0, 0);
    let mut by: Vec<(f64, usize, String)> = Vec::new();
    let mut files: Vec<_> = std::fs::read_dir(folder).unwrap().map(|f| f.unwrap().path()).collect();
    files.sort();
    for f in files {
        let (mut k, mut ok, mut first) = (0, 0, String::new());
        for l in std::fs::read_to_string(&f).unwrap().lines().skip(1) {
            let c: Vec<&str> = l.split('\t').collect();
            let un = |s: &str| s.trim_matches('"').replace("\"\"", "\"");
            let (word, id, text) = (un(c[0]), un(c[1]), un(c[2]));
            let Some(want) = expect.get(&(word.clone(), id.clone())) else { continue };
            let at: usize = un(c[3]).parse().unwrap();
            let tokens = english::tokens(&text, &[]);
            let Some(i) = tokens.iter().position(|(t, a)| *a <= at && at < *a + t.text.len()) else { continue };
            first = word.clone();
            k += 1;
            let t = &tokens[i].0;
            let got = lexicon.say(t.alias.unwrap_or(&t.text), t.tag, lexicon::Ahead { vowel: Some(false), to: false }, &lexicon::How::default()).unwrap_or_default();
            if got == *want || got == lexicon::stressed(want, Some(0.5)) {
                ok += 1;
            } else if show.as_deref() == Some(&word) || show.as_deref() == Some("all") {
                println!("{id}: {}", (i.saturating_sub(7)..(i + 7).min(tokens.len())).map(|k| format!("{}{}/{}", if k == i { ">>" } else { "" }, tokens[k].0.text, tokens[k].0.tag)).collect::<Vec<_>>().join(" "));
            }
        }
        if k > 0 {
            n += k;
            right += ok;
            by.push((ok as f64 / k as f64, k, first));
        }
    }
    by.sort_by(|a, b| a.0.total_cmp(&b.0));
    println!("homographs {right}/{n} = {:.4}; of {} words the mean {:.4}", right as f64 / n as f64, by.len(), by.iter().map(|b| b.0).sum::<f64>() / by.len() as f64);
    println!("{}", by.iter().take(60).map(|b| format!("{} {:.2}", b.2, b.0)).collect::<Vec<_>>().join(", "));
}

/// The letter-to-sound table on words it has not seen: PHONES_GUESS (a model of nine tenths), PHONES_HELD (the last tenth).
#[test]
#[ignore]
fn guesses_measured() {
    let (Ok(model), Ok(held)) = (std::env::var("PHONES_GUESS"), std::env::var("PHONES_HELD")) else { return };
    let pairs: Vec<(String, String)> = std::fs::read_to_string(held).unwrap().lines().filter_map(|l| l.split_once('\t')).map(|(a, b)| (a.to_owned(), b.to_owned())).collect();
    let start = std::time::Instant::now();
    let (words, sounds, bad) = guess::measure(&std::fs::read(model).unwrap(), &pairs);
    println!("{} words, right {words:.4}, sounds right {sounds:.4}, {:.0} us a word", pairs.len(), start.elapsed().as_micros() as f64 / pairs.len() as f64);
    let plain = |s: &str| s.replace(['ˈ', 'ˌ'], "");
    println!("without the stress: {:.4}", 1.0 - bad.iter().filter(|b| plain(&b.1) != plain(&b.2)).count() as f64 / pairs.len() as f64);
    println!("{}", bad.iter().step_by(bad.len() / 25 + 1).map(|b| format!("{} {}|{}", b.0, b.1, b.2)).collect::<Vec<_>>().join(", "));
}

/// Texts for data/spacy_ref.py: PHONES_IN (a JSON string a line) -> PHONES_OUT, the tokens and whether a space follows.
#[test]
#[ignore]
fn tokens_for_the_reference() {
    let (Ok(from), Ok(to)) = (std::env::var("PHONES_IN"), std::env::var("PHONES_OUT")) else { return };
    let tokens = |l: &str| {
        let text: String = serde_json::from_str(l).unwrap();
        json!(tokenize::tokenize(&text).iter().map(|t| json!([&text[t.start..t.end], t.space])).collect::<Vec<_>>()).to_string() + "\n"
    };
    std::fs::write(to, std::fs::read_to_string(from).unwrap().lines().map(tokens).collect::<String>()).unwrap();
}

/// Words whose sounds any grammar says, in Kokoro's symbols.
#[test]
fn languages_read_by_their_spelling() {
    let say = |t: &str, l: Lang| pieces(t, l, None).unwrap().into_iter().map(|p| p.phonemes).collect::<Vec<_>>().join(" | ");
    for (l, cases) in [
        (Lang::Spanish, &[
            ("Hola, ¿cómo estás?", "ˈola, kˈomo estˈas?"), ("ciudad", "θjuðˈað"), ("bueno", "bwˈeno"), ("aire", "ˈIɾe"), ("rey", "rˈA"), ("muy", "mwˈi"), ("causa", "kˈWsa"), ("perro", "pˈero"), ("pero", "pˈeɾo"), ("guitarra", "ɡitˈara"),
            ("pingüino", "piŋɡwˈino"), ("queso", "kˈeso"), ("jugar", "xuɣˈaɾ"), ("gente", "xˈente"), ("mañana", "maɲˈana"), ("llave", "ʎˈaβe"), ("chico", "ʧˈiko"), ("día", "dˈia"), ("país", "paˈis"), ("canción", "kanθjˈon"), ("examen", "eksˈamen"),
            ("rápidamente", "rˌapiðamˈente"), ("blanco", "blˈaŋko"), ("enviar", "embjˈaɾ"), ("la casa y el niño", "la kˈasa i el nˈiɲo"), ("tiene 21 años", "tjˈene bAntjˈuno ˈaɲos"), ("hoy", "ˈoɪ"), ("alrededor", "alreðeðˈoɾ")][..]),
        (Lang::Italian, &[
            ("Ciao, come stai?", "ʧˈao, kˈome stˈI?"), ("pizza", "pˈitʦa"), ("gnocchi", "ɲˈokki"), ("famiglia", "famˈiʎa"), ("figlio", "fˈiʎo"), ("scienza", "ʃˈɛnʦa"), ("città", "ʧittˈa"), ("perché", "perkˈe"), ("cappuccino", "kapputʧˈino"), ("giorno", "ʤˈorno"),
            ("bello", "bˈɛllo"), ("casa", "kˈaza"), ("buono", "bwˈɔno"), ("piede", "pjˈɛde"), ("medico", "mˈɛdiko"), ("bellissimo", "bellˈissimo"), ("telefono", "telˈɛfono"), ("farmacia", "farmaʧˈia"), ("bianco", "bjˈaŋko"), ("l'opera", "lˈɔpera"),
            ("zucchero", "ʣˈukkero"), ("sbaglio", "zbˈaʎo"), ("chiesa", "kjˈɛza"), ("acqua", "ˈakkwa"), ("28", "ventˈotto"), ("maggio", "mˈadʤo"), ("pesce", "pˈeʃe"), ("c'è", "ʧɛ"), ("vorrei", "vorrˈA"), ("cantano", "kˈantano"), ("vivono", "vˈivono"), ("gennaio", "ʤennˈajo"), ("negozio", "neɡˈoʦjo"), ("libreria", "librerˈia"), ("materia", "matˈerja"), ("zio", "ʣˈio")][..]),
        (Lang::Portuguese, &[
            ("Olá, tudo bem?", "olˈa, tˈudʊ bˈeɪ\u{303}?"), ("Brasil", "bɾazˈiʊ"), ("coração", "koɾasˈɐ\u{303}ʊ\u{303}"), ("noite", "nˈoɪʧɪ"), ("dia", "ʤˈiɐ"), ("cidade", "sidˈaʤɪ"), ("carro", "kˈaxʊ"), ("rua", "xˈuɐ"), ("filho", "fˈiʎʊ"), ("senhora", "seɲˈoɾɐ"),
            ("casa", "kˈazɐ"), ("chuva", "ʃˈuvɐ"), ("gente", "ʒˈe\u{303}ʧɪ"), ("quente", "kˈe\u{303}ʧɪ"), ("quando", "kwˈɐ\u{303}dʊ"), ("falam", "fˈalɐ\u{303}ʊ\u{303}"), ("mães", "mˈɐ\u{303}ɪ\u{303}s"), ("alto", "ˈWtʊ"), ("exemplo", "ezˈe\u{303}plʊ"),
            ("você", "vosˈe"), ("mulher", "muʎˈeɾ"), ("português", "poɾtuɡˈes"), ("nascer", "nasˈeɾ"), ("muito", "mˈuɪ\u{303}tʊ"), ("táxi", "tˈaksi"), ("35", "tɾˈi\u{303}tɐ i sˈi\u{303}kʊ")][..]),
        (Lang::French, &[
            ("Bonjour, comment allez-vous ?", "bɔ\u{303}ʒˈuʁ, kɔmˈɑ\u{303} alˈe vu?"), ("le chat est sur la table", "lə ʃˈa ɛ syʁ la tˈabl"), ("merci beaucoup", "mɛʁsˈi bokˈu"), ("les amis", "lez amˈi"), ("les héros", "le eʁˈo"), ("l'homme", "lˈɔm"),
            ("aujourd'hui", "oʒuʁdɥˈi"), ("un petit garçon", "œ\u{303} pətˈi ɡaʁsˈɔ\u{303}"), ("la nation", "la nasjˈɔ\u{303}"), ("question", "kɛstjˈɔ\u{303}"), ("heureux", "øʁˈø"), ("fleur", "flˈœʁ"), ("oiseau", "wazˈo"), ("fille", "fˈij"), ("travail", "tʁavˈaj"),
            ("soleil", "sɔlˈɛj"), ("feuille", "fˈœj"), ("montagne", "mɔ\u{303}tˈaɲ"), ("mangeons", "mɑ\u{303}ʒˈɔ\u{303}"), ("samedi", "samdˈi"), ("ils parlent", "il pˈaʁl"), ("leurs parents discutent", "lœʁ paʁˈɑ\u{303} diskˈyt"), ("gouvernement", "ɡuvɛʁnəmˈɑ\u{303}"), ("chaise", "ʃˈɛz"), ("rouge", "ʁˈuʒ"),
            ("bague", "bˈaɡ"), ("musique", "myzˈik"), ("place", "plˈas"), ("vient", "vjˈɛ\u{303}"), ("chien", "ʃjˈɛ\u{303}"), ("loin", "lwˈɛ\u{303}"), ("pain", "pˈɛ\u{303}"), ("simple", "sˈɛ\u{303}pl"), ("nuit", "nɥˈi"), ("pluie", "plɥˈi"), ("manger", "mɑ\u{303}ʒˈe"),
            ("crier", "kʁijˈe"), ("exemple", "ɛɡzˈɑ\u{303}pl"), ("temps", "tˈɑ\u{303}"), ("longtemps", "lɔ\u{303}tˈɑ\u{303}"), ("voyage", "vwajˈaʒ"), ("photo", "fɔtˈo"), ("était", "etˈɛ"), ("parlaient", "paʁlˈɛ"), ("71", "swasˈɑ\u{303}t e ˈɔ\u{303}z"), ("bonne", "bˈɔn"),
            ("grande", "ɡʁˈɑ\u{303}d"), ("fatigue", "fatˈiɡ"), ("rose", "ʁˈoz"), ("vérité", "veʁitˈe"), ("mère", "mˈɛʁ"), ("cuisine", "kɥizˈin"), ("sœur, soeur", "sˈœʁ, sˈœʁ"), ("coquille", "kɔkˈij"), ("paiement", "pɛmˈɑ\u{303}"), ("client", "klijˈɑ\u{303}"), ("devient", "dəvjˈɛ\u{303}"), ("technique", "tɛknˈik"), ("psychologie", "psikɔlɔʒˈi")][..]),
        (Lang::Hindi, &[
            ("नमस्ते दुनिया", "nəmˈʌsteː dˈʊnɪjˌaː"), ("भारत", "bʰˈaːɾət"), ("हिंदी", "hˈɪndiː"), ("घर", "ɡʰˈʌɾ"), ("लड़का", "lˈʌɽkaː"), ("ज़िंदगी", "zˈɪndəɡiː"), ("ज्ञान", "ɡjˈaːn"), ("हाँ।", "hˈa\u{303}ː."), ("में", "me\u{303}ː"), ("आपका", "ˈaːpkaː"), ("कृपया", "kɾˈɪpjaː"), ("बच्चा", "bˈʌccaː"),
            ("फ़िल्म", "fˈɪlm"), ("२५", "pˈʌcciːs"), ("समझना", "səmˈʌɟʰnaː")][..]),
    ] {
        let wrong: Vec<String> = cases.iter().filter(|(t, want)| say(t, l) != *want).map(|(t, want)| format!("{t}: {} for {want}", say(t, l))).collect();
        assert!(wrong.is_empty(), "{l:?}: {}", wrong.join("; "));
    }
    for l in [Lang::Spanish, Lang::Italian, Lang::Portuguese, Lang::French, Lang::Hindi] {
        // (every symbol is one the network has)
        let t = if l == Lang::Hindi { "यह एक लंबा वाक्य है, 1250 रुपये! ऋषि औरत ऑफ़िस ठंड झूठ ढोल णमोकार अतः" } else { "«L'exàmple» (àèìòùâêôãõüç kwxyz ñ) 1.234.567 — quinze, 1000 100 71 ß æ" };
        for p in pieces(t, l, None).unwrap() {
            assert!(p.phonemes.chars().all(|c| l.is_symbol(c)), "{l:?}: {}", p.phonemes);
        }
    }
    assert!(pieces("hello", Lang::Hindi, None).is_err() && pieces("привет", Lang::Italian, None).is_err());
}
