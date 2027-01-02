//! The words of the nodes' choices, and the runner's words for them.

/// The languages offered to a speech model, by their codes. (It knows some 600: another one's code or English name can be wired in as a text.)
pub const LANGUAGES: &[(&str, &str)] = &[
    ("自动", ""), ("普通话", "zh"), ("粤语", "yue"), ("英语", "en"), ("日语", "ja"), ("韩语", "ko"), ("法语", "fr"), ("德语", "de"), ("西班牙语", "es"), ("葡萄牙语", "pt"),
    ("意大利语", "it"), ("俄语", "ru"), ("乌克兰语", "uk"), ("波兰语", "pl"), ("荷兰语", "nl"), ("瑞典语", "sv"), ("丹麦语", "da"), ("挪威语", "no"), ("芬兰语", "fi"),
    ("冰岛语", "is"), ("希腊语", "el"), ("捷克语", "cs"), ("斯洛伐克语", "sk"), ("匈牙利语", "hu"), ("罗马尼亚语", "ro"), ("保加利亚语", "bg"), ("塞尔维亚语", "sr"), ("克罗地亚语", "hr"),
    ("斯洛文尼亚语", "sl"), ("立陶宛语", "lt"), ("拉脱维亚语", "lv"), ("爱沙尼亚语", "et"), ("加泰罗尼亚语", "ca"), ("土耳其语", "tr"), ("阿拉伯语", "arb"), ("希伯来语", "he"),
    ("波斯语", "fa"), ("乌尔都语", "ur"), ("印地语", "hi"), ("孟加拉语", "bn"), ("泰米尔语", "ta"), ("泰语", "th"), ("越南语", "vi"), ("印尼语", "id"), ("马来语", "ms"),
    ("菲律宾语", "fil"), ("哈萨克语", "kk"), ("维吾尔语", "ug"), ("蒙古语", "mn"), ("藏语", "bo"), ("斯瓦希里语", "sw"), ("世界语", "eo"),
];
/// Languages some models call by another code than OmniVoice, whose codes the others are.
pub const OTHER_CODES: &[(&str, &str)] = &[("阿拉伯语", "ar"), ("菲律宾语", "tl"), ("马其顿语", "mk")];
/// The languages of the models that go by names.
pub const NAMES: &[(&str, &str)] = &[
    ("普通话", "Chinese"), ("粤语", "Cantonese"), ("英语", "English"), ("日语", "Japanese"), ("韩语", "Korean"), ("法语", "French"), ("德语", "German"),
    ("西班牙语", "Spanish"), ("葡萄牙语", "Portuguese"), ("意大利语", "Italian"), ("俄语", "Russian"), ("波兰语", "Polish"), ("荷兰语", "Dutch"), ("瑞典语", "Swedish"),
    ("丹麦语", "Danish"), ("芬兰语", "Finnish"), ("希腊语", "Greek"), ("捷克语", "Czech"), ("匈牙利语", "Hungarian"), ("罗马尼亚语", "Romanian"), ("马其顿语", "Macedonian"),
    ("土耳其语", "Turkish"), ("阿拉伯语", "Arabic"), ("波斯语", "Persian"), ("印地语", "Hindi"), ("泰语", "Thai"), ("越南语", "Vietnamese"), ("印尼语", "Indonesian"),
    ("马来语", "Malay"), ("菲律宾语", "Filipino"), ("美式英语", "American English"), ("英式英语", "British English"),
];

/// What a speech model is told of a language: its code, else (one that has none of its own) its name.
pub fn tongue(v: &str) -> String {
    let v = v.trim();
    if LANGUAGES.iter().any(|x| x.0 == v) { word(LANGUAGES, v) } else { word(NAMES, v) }
}
/// The traits of a voice: its sex (what is left at 自动 the model chooses).
pub const SEX: &[(&str, &str)] = &[
    ("自动", ""), ("男", "male"), ("女", "female"),
];
/// The traits of a voice: its age (what is left at 自动 the model chooses).
pub const AGE: &[(&str, &str)] = &[
    ("自动", ""), ("儿童", "child"), ("少年", "teenager"), ("青年", "young adult"), ("中年", "middle-aged"), ("老年", "elderly"),
];
/// The traits of a voice: its pitch (what is left at 自动 the model chooses).
pub const PITCH: &[(&str, &str)] = &[
    ("自动", ""), ("极低", "very low pitch"), ("低", "low pitch"), ("适中", "moderate pitch"), ("高", "high pitch"), ("极高", "very high pitch"),
];
/// The traits of a voice: its accent (what is left at 自动 the model chooses).
pub const ACCENT: &[(&str, &str)] = &[
    ("自动", ""), ("美国口音", "american accent"), ("英国口音", "british accent"), ("澳大利亚口音", "australian accent"), ("加拿大口音", "canadian accent"),
    ("印度口音", "indian accent"), ("中国口音", "chinese accent"), ("日本口音", "japanese accent"), ("韩国口音", "korean accent"), ("俄罗斯口音", "russian accent"),
    ("葡萄牙口音", "portuguese accent"), ("东北话", "东北话"), ("河南话", "河南话"), ("陕西话", "陕西话"), ("四川话", "四川话"), ("贵州话", "贵州话"), ("云南话", "云南话"), ("桂林话", "桂林话"),
    ("济南话", "济南话"), ("石家庄话", "石家庄话"), ("甘肃话", "甘肃话"), ("宁夏话", "宁夏话"), ("青岛话", "青岛话"),
];
/// The widgets of a voice's traits, which together are the runner's one `voice`.
pub const TRAITS: [(&str, &[(&str, &str)]); 4] = [("sex", SEX), ("age", AGE), ("pitch", PITCH), ("accent", ACCENT)];

// OmniVoice also compiles this module on its own, without the image executor.
pub fn word(list: &[(&str, &str)], v: &str) -> String {
    let v = v.trim();
    list.iter().find(|x| x.0 == v).map_or(v, |x| x.1).to_owned()
}
