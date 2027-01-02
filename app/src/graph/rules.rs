//! The expressions of a node library (`docs/node-protocol.md`): when a part of a node shows, what a choice offers, what stops a run. Read
//! once, with the library; worked out against what is known of a node ([`Env`]). What is not there is null, and working one out never fails.

use std::cmp::Ordering;

use serde_json::Value;

/// What is known where an expression is worked out.
pub struct Env<'a> {
    /// `v`: the node's values.
    pub v: &'a dyn Fn(&str) -> Option<&'a Value>,
    /// `in`: the kind of what is wired to an input; `out`: whether an output has a wire.
    pub ins: &'a dyn Fn(&str) -> Option<&'static str>,
    pub outs: &'a dyn Fn(&str) -> bool,
    /// `m`, `f`, `d`: the model it goes by, its family's row in the library, and what the backend says of the family.
    pub m: Option<&'a Value>,
    pub f: Option<&'a Value>,
    pub d: Option<&'a Value>,
    /// `from`: the values of the loader the model came from.
    pub from: &'a dyn Fn(&str) -> Option<&'a Value>,
    /// `by`: what is wired to an input ({node, v}: its kind and its values).
    pub by: &'a dyn Fn(&str) -> Value,
    /// `said`: what the node wired to an input says to those behind it ({name: value}).
    pub said: &'a dyn Fn(&str) -> Value,
    /// `start`: what a number of the node starts at.
    pub start: &'a dyn Fn(&str) -> Value,
    /// `to`: the nodes it is wired to ({node, input, f, m} each).
    pub to: &'a Value,
    pub models: &'a Value,
    pub families: &'a Value,
    pub sets: &'a Value,
    /// `it`: the item at hand.
    pub it: Option<Val<'a>>,
}

/// A value: one that is there, one made, or a list of such.
#[derive(Clone, Debug)]
pub enum Val<'a> {
    Ref(&'a Value),
    Own(Value),
    List(Vec<Val<'a>>),
}

const NULL: Val<'static> = Val::Own(Value::Null);

#[derive(Clone, Copy, Debug, PartialEq)]
enum Root {
    V,
    In,
    Out,
    From,
    By,
    Said,
    Start,
    M,
    F,
    D,
    To,
    Models,
    Families,
    Sets,
    It,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Cmp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    In,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Func {
    Len,
    Lower,
    Where,
    Some,
    First,
    Pick,
    If,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Expr {
    Lit(Value),
    Root(Root_),
    /// `v.key`, `in.key`, `out.key`, `from.key`.
    Named(Root_, String),
    At(Box<Expr>, Box<Expr>),
    List(Vec<Expr>),
    Not(Box<Expr>),
    And(Box<Expr>, Box<Expr>),
    Or(Box<Expr>, Box<Expr>),
    Is(Cmp_, Box<Expr>, Box<Expr>),
    Add(Box<Expr>, Box<Expr>),
    Times(Box<Expr>, Box<Expr>),
    Call(Func_, Vec<Expr>),
}

/// (the parts nobody outside names)
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Root_(Root);
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cmp_(Cmp);
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Func_(Func);

// ---------------------------------------------------------------- reading

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Name(String),
    Text(String),
    Num(f64),
    Sign(&'static str),
}

const SIGNS: [&str; 16] = ["==", "!=", "<=", ">=", "<", ">", "(", ")", "[", "]", ",", ".", "+", "-", "*", "'"];

fn tokens(s: &str) -> Result<Vec<Tok>, String> {
    let mut out = Vec::new();
    let mut rest = s.trim_start();
    while let Some(c) = rest.chars().next() {
        if c == '\'' {
            let end = rest[1..].find('\'').ok_or("a text without its end")?;
            out.push(Tok::Text(rest[1..1 + end].to_owned()));
            rest = &rest[end + 2..];
        } else if c.is_ascii_digit() {
            let end = rest.find(|c: char| !c.is_ascii_digit() && c != '.').unwrap_or(rest.len());
            out.push(Tok::Num(rest[..end].parse().map_err(|_| format!("no number: {}", &rest[..end]))?));
            rest = &rest[end..];
        } else if c.is_alphabetic() || c == '_' {
            let end = rest.find(|c: char| !c.is_alphanumeric() && c != '_' && c != '-').unwrap_or(rest.len());
            out.push(Tok::Name(rest[..end].to_owned()));
            rest = &rest[end..];
        } else {
            let sign = SIGNS.into_iter().find(|x| rest.starts_with(x)).ok_or_else(|| format!("unknown sign {c}"))?;
            out.push(Tok::Sign(sign));
            rest = &rest[sign.len()..];
        }
        rest = rest.trim_start();
    }
    Ok(out)
}

struct Reader {
    toks: Vec<Tok>,
    at: usize,
    deep: usize,
}

impl Reader {
    fn sign(&mut self, s: &str) -> bool {
        let is = matches!(self.toks.get(self.at), Some(Tok::Sign(x)) if *x == s);
        self.at += usize::from(is);
        is
    }

    fn word(&mut self, s: &str) -> bool {
        let is = matches!(self.toks.get(self.at), Some(Tok::Name(x)) if x == s);
        self.at += usize::from(is);
        is
    }

    fn need(&mut self, s: &str) -> Result<(), String> {
        if self.sign(s) { Ok(()) } else { Err(format!("{s} is missing")) }
    }

    fn or(&mut self) -> Result<Expr, String> {
        self.deep += 1;
        if self.deep > 60 {
            return Err("too deep".into());
        }
        let mut l = self.and()?;
        while self.word("or") {
            l = Expr::Or(l.into(), self.and()?.into());
        }
        self.deep -= 1;
        Ok(l)
    }

    fn and(&mut self) -> Result<Expr, String> {
        let mut l = self.not()?;
        while self.word("and") {
            l = Expr::And(l.into(), self.not()?.into());
        }
        Ok(l)
    }

    fn not(&mut self) -> Result<Expr, String> {
        if self.word("not") { Ok(Expr::Not(self.not()?.into())) } else { self.compared() }
    }

    fn compared(&mut self) -> Result<Expr, String> {
        let l = self.sum()?;
        for (s, c) in [("==", Cmp::Eq), ("!=", Cmp::Ne), ("<=", Cmp::Le), (">=", Cmp::Ge), ("<", Cmp::Lt), (">", Cmp::Gt)] {
            if self.sign(s) {
                return Ok(Expr::Is(Cmp_(c), l.into(), self.sum()?.into()));
            }
        }
        if self.word("in") {
            return Ok(Expr::Is(Cmp_(Cmp::In), l.into(), self.sum()?.into()));
        }
        Ok(l)
    }

    fn sum(&mut self) -> Result<Expr, String> {
        let mut l = self.product()?;
        while self.sign("+") {
            l = Expr::Add(l.into(), self.product()?.into());
        }
        Ok(l)
    }

    fn product(&mut self) -> Result<Expr, String> {
        let mut l = self.part()?;
        while self.sign("*") {
            l = Expr::Times(l.into(), self.part()?.into());
        }
        Ok(l)
    }

    fn part(&mut self) -> Result<Expr, String> {
        let mut e = self.atom()?;
        loop {
            if self.sign(".") {
                let Some(Tok::Name(k)) = self.toks.get(self.at).cloned() else { return Err("a name is missing after .".into()) };
                self.at += 1;
                e = match e {
                    Expr::Root(r @ Root_(Root::V | Root::In | Root::Out | Root::From | Root::By | Root::Said | Root::Start)) => Expr::Named(r, k),
                    e => Expr::At(e.into(), Expr::Lit(k.into()).into()),
                };
            } else if self.sign("[") {
                let k = self.or()?;
                self.need("]")?;
                e = Expr::At(e.into(), k.into());
            } else {
                return Ok(e);
            }
        }
    }

    fn list(&mut self, end: &str) -> Result<Vec<Expr>, String> {
        let mut v = Vec::new();
        while !self.sign(end) {
            if !v.is_empty() {
                self.need(",")?;
            }
            v.push(self.or()?);
        }
        Ok(v)
    }

    fn atom(&mut self) -> Result<Expr, String> {
        if self.sign("(") {
            let e = self.or()?;
            self.need(")")?;
            return Ok(e);
        }
        if self.sign("[") {
            return self.list("]").map(Expr::List);
        }
        let minus = self.sign("-");
        let t = self.toks.get(self.at).cloned().ok_or("it ends too early")?;
        self.at += 1;
        let name = match t {
            Tok::Num(n) => return Ok(Expr::Lit(serde_json::json!(if minus { -n } else { n }))),
            _ if minus => return Err("a number is missing after -".into()),
            Tok::Text(s) => return Ok(Expr::Lit(s.into())),
            Tok::Sign(s) => return Err(format!("{s} is not expected")),
            Tok::Name(n) => n,
        };
        if self.sign("(") {
            let (f, takes) = match name.as_str() {
                "len" => (Func::Len, 1),
                "lower" => (Func::Lower, 1),
                "first" => (Func::First, 1),
                "where" => (Func::Where, 2),
                "some" => (Func::Some, 2),
                "pick" => (Func::Pick, 2),
                "if" => (Func::If, 3),
                _ => return Err(format!("unknown function {name}")),
            };
            let args = self.list(")")?;
            return if args.len() == takes { Ok(Expr::Call(Func_(f), args)) } else { Err(format!("{name} takes {takes}")) };
        }
        let root = match name.as_str() {
            "true" => return Ok(Expr::Lit(true.into())),
            "false" => return Ok(Expr::Lit(false.into())),
            "null" => return Ok(Expr::Lit(Value::Null)),
            "v" => Root::V,
            "in" => Root::In,
            "out" => Root::Out,
            "from" => Root::From,
            "by" => Root::By,
            "said" => Root::Said,
            "start" => Root::Start,
            "m" => Root::M,
            "f" => Root::F,
            "d" => Root::D,
            "to" => Root::To,
            "models" => Root::Models,
            "families" => Root::Families,
            "sets" => Root::Sets,
            "it" => Root::It,
            _ => return Err(format!("unknown name {name}")),
        };
        Ok(Expr::Root(Root_(root)))
    }
}

impl Expr {
    /// Whether it holds for one item, with nothing else known.
    pub fn holds_for(&self, it: &Value) -> bool {
        const NONE: Value = Value::Null;
        self.holds(&Env { v: &|_| None, ins: &|_| None, outs: &|_| false, m: None, f: None, d: None, from: &|_| None, by: &|_| NONE, said: &|_| NONE, start: &|_| NONE, to: &NONE, models: &NONE, families: &NONE, sets: &NONE, it: Some(Val::Ref(it)) })
    }

    pub fn read(s: &str) -> Result<Expr, String> {
        let mut r = Reader { toks: tokens(s).map_err(|e| format!("{e}: {s}"))?, at: 0, deep: 0 };
        let e = r.or().map_err(|e| format!("{e}: {s}"))?;
        if r.at < r.toks.len() { Err(format!("more than one expression: {s}")) } else { Ok(e) }
    }
}

// ---------------------------------------------------------------- working out

impl<'a> Val<'a> {
    pub fn value(&self) -> Value {
        match self {
            Val::Ref(v) => (*v).clone(),
            Val::Own(v) => v.clone(),
            Val::List(l) => l.iter().map(Val::value).collect(),
        }
    }

    fn plain(&self) -> Option<&Value> {
        match self {
            Val::Ref(v) => Some(v),
            Val::Own(v) => Some(v),
            Val::List(_) => None,
        }
    }

    /// Whether it counts as true.
    pub fn holds(&self) -> bool {
        match self.plain() {
            None => self.count() > 0,
            Some(Value::Null) => false,
            Some(Value::Bool(b)) => *b,
            Some(Value::Number(n)) => n.as_f64() != Some(0.0),
            Some(Value::String(s)) => !s.trim().is_empty(),
            Some(Value::Array(a)) => !a.is_empty(),
            Some(Value::Object(_)) => true,
        }
    }

    fn count(&self) -> usize {
        match self {
            Val::List(l) => l.len(),
            v => match v.plain() {
                Some(Value::Array(a)) => a.len(),
                Some(Value::Object(o)) => o.len(),
                Some(Value::String(s)) => s.chars().count(),
                _ => 0,
            },
        }
    }

    /// Its items, where it is a list.
    pub fn items(self) -> Vec<Val<'a>> {
        match self {
            Val::List(l) => l,
            Val::Ref(Value::Array(a)) => a.iter().map(Val::Ref).collect(),
            Val::Own(Value::Array(a)) => a.into_iter().map(Val::Own).collect(),
            _ => Vec::new(),
        }
    }

    fn at(self, k: &Val) -> Val<'a> {
        let k = k.plain();
        let n = k.and_then(Value::as_f64).filter(|n| *n >= 0.0).map(|n| n as usize);
        match (self, k.and_then(Value::as_str)) {
            (Val::Ref(v), Some(s)) => v.get(s).map_or(NULL, Val::Ref),
            (Val::Ref(v), None) => n.and_then(|n| v.get(n)).map_or(NULL, Val::Ref),
            (Val::Own(mut v), Some(s)) => v.get_mut(s).map_or(NULL, |v| Val::Own(v.take())),
            (Val::Own(mut v), None) => n.and_then(|n| v.get_mut(n)).map_or(NULL, |v| Val::Own(v.take())),
            (Val::List(mut l), None) => n.filter(|n| *n < l.len()).map_or(NULL, |n| l.swap_remove(n)),
            (Val::List(_), Some(_)) => NULL,
        }
    }
}

fn same(a: &Value, b: &Value) -> bool {
    match (a.as_f64(), b.as_f64()) {
        (Some(x), Some(y)) => x == y,
        _ => a == b,
    }
}

fn equal(a: &Val, b: &Val) -> bool {
    match (a.plain(), b.plain()) {
        (Some(x), Some(y)) => same(x, y),
        _ => a.value() == b.value(),
    }
}

fn order(a: &Val, b: &Val) -> Option<Ordering> {
    match (a.plain()?, b.plain()?) {
        (Value::String(x), Value::String(y)) => Some(x.cmp(y)),
        (x, y) => x.as_f64()?.partial_cmp(&y.as_f64()?),
    }
}

impl Expr {
    fn inside(&self) -> Vec<&Expr> {
        match self {
            Expr::Lit(_) | Expr::Root(_) | Expr::Named(..) => vec![],
            Expr::Not(a) => vec![a],
            Expr::At(a, b) | Expr::And(a, b) | Expr::Or(a, b) | Expr::Is(_, a, b) | Expr::Add(a, b) | Expr::Times(a, b) => vec![a, b],
            Expr::List(l) | Expr::Call(_, l) => l.iter().collect(),
        }
    }

    /// Whether it reads what a node is wired to.
    pub fn reads_to(&self) -> bool {
        *self == Expr::Root(Root_(Root::To)) || self.inside().into_iter().any(Expr::reads_to)
    }

    /// The model lists it reads (`models.<list>`).
    pub fn lists(&self) -> Vec<&str> {
        match self {
            Expr::At(of, k) if **of == Expr::Root(Root_(Root::Models)) => match &**k {
                Expr::Lit(Value::String(s)) if s != "fit" => vec![s],
                _ => vec![],
            },
            e => e.inside().into_iter().flat_map(Expr::lists).collect(),
        }
    }

    /// Whether it holds.
    pub fn holds(&self, env: &Env) -> bool {
        self.work_out(env).holds()
    }

    pub fn work_out<'a>(&self, env: &Env<'a>) -> Val<'a> {
        let one = |v: Option<&'a Value>| v.map_or(NULL, Val::Ref);
        match self {
            Expr::Lit(v) => Val::Own(v.clone()),
            Expr::Root(Root_(r)) => match r {
                Root::M => one(env.m),
                Root::F => one(env.f),
                Root::D => one(env.d),
                Root::It => env.it.clone().unwrap_or(NULL),
                Root::To => Val::Ref(env.to),
                Root::Models => Val::Ref(env.models),
                Root::Families => Val::Ref(env.families),
                Root::Sets => Val::Ref(env.sets),
                // (these have no value but by name)
                Root::V | Root::In | Root::Out | Root::From | Root::By | Root::Said | Root::Start => NULL,
            },
            Expr::Named(Root_(r), k) => match r {
                Root::V => one((env.v)(k)),
                Root::From => one((env.from)(k)),
                Root::By => Val::Own((env.by)(k)),
                Root::Said => Val::Own((env.said)(k)),
                Root::Start => Val::Own((env.start)(k)),
                Root::In => (env.ins)(k).map_or(NULL, |t| Val::Own(t.into())),
                _ => Val::Own((env.outs)(k).into()),
            },
            Expr::At(e, k) => e.work_out(env).at(&k.work_out(env)),
            Expr::List(l) => Val::List(l.iter().map(|e| e.work_out(env)).collect()),
            Expr::Not(e) => Val::Own((!e.holds(env)).into()),
            Expr::And(a, b) => Some(a.work_out(env)).filter(|a| !a.holds()).unwrap_or_else(|| b.work_out(env)),
            Expr::Or(a, b) => Some(a.work_out(env)).filter(Val::holds).unwrap_or_else(|| b.work_out(env)),
            Expr::Add(a, b) => match (a.work_out(env), b.work_out(env)) {
                (Val::Own(Value::String(a)), Val::Own(Value::String(b))) => Val::Own((a + &b).into()),
                (a, b) => Val::List(a.items().into_iter().chain(b.items()).collect()),
            },
            // (two numbers)
            Expr::Times(a, b) => {
                let of = |e: &Expr| e.work_out(env).plain().and_then(Value::as_f64);
                of(a).zip(of(b)).map_or(NULL, |(a, b)| Val::Own((a * b).into()))
            }
            Expr::Is(Cmp_(c), a, b) => {
                let (a, b) = (a.work_out(env), b.work_out(env));
                Val::Own(match c {
                    Cmp::Eq => equal(&a, &b),
                    Cmp::Ne => !equal(&a, &b),
                    Cmp::In => match (a.plain().and_then(Value::as_str), b.plain().and_then(Value::as_str)) {
                        (Some(a), Some(b)) => b.contains(a),
                        _ => b.items().iter().any(|x| equal(&a, x)),
                    },
                    c => order(&a, &b).is_some_and(|o| match c {
                        Cmp::Lt => o.is_lt(),
                        Cmp::Le => o.is_le(),
                        Cmp::Gt => o.is_gt(),
                        _ => o.is_ge(),
                    }),
                }
                .into())
            }
            Expr::Call(Func_(f), a) => match f {
                Func::Len => Val::Own(a[0].work_out(env).count().into()),
                Func::Lower => match a[0].work_out(env).plain().and_then(Value::as_str) {
                    Some(s) => Val::Own(s.to_lowercase().into()),
                    None => NULL,
                },
                Func::First => a[0].work_out(env).items().into_iter().next().unwrap_or(NULL),
                Func::If => if a[0].holds(env) { a[1].work_out(env) } else { a[2].work_out(env) },
                Func::Where => Val::List(a[0].work_out(env).items().into_iter().filter(|x| with(env, x, |e| a[1].holds(e))).collect()),
                Func::Some => Val::Own(a[0].work_out(env).items().iter().any(|x| with(env, x, |e| a[1].holds(e))).into()),
                // (the entries of these names, in the names' order; a list of lists: from each of them)
                Func::Pick => {
                    let all: Vec<Val<'a>> = a[0].work_out(env).items().into_iter().flat_map(|x| if matches!(x, Val::List(_)) || x.plain().is_some_and(Value::is_array) { x.items() } else { vec![x] }).collect();
                    let name = |v: &Val| v.plain().and_then(|v| v["name"].as_str()).map(str::to_owned);
                    let at: std::collections::HashMap<String, usize> = all.iter().enumerate().rev().filter_map(|(i, v)| Some((name(v)?, i))).collect();
                    Val::List(a[1].work_out(env).items().iter().filter_map(|n| {
                        // (a name, or a list that begins with one: a LoRA with its strength)
                        let n = n.plain()?;
                        all.get(*at.get(n.as_str().or_else(|| n[0].as_str())?)?).cloned()
                    }).collect())
                }
            },
        }
    }
}

/// Works something out with `x` as the item at hand.
fn with<'a>(env: &Env<'a>, x: &Val<'a>, f: impl FnOnce(&Env<'a>) -> bool) -> bool {
    f(&Env { it: Some(x.clone()), ..*env })
}

/// What an expression names, each from its root on: `v.mode`, `m.can.voices`.
#[cfg(test)]
impl Expr {
    pub fn names(&self) -> Vec<String> {
        // (the path so far, of one that is a path)
        fn path(e: &Expr) -> Option<String> {
            match e {
                Expr::Root(r) => Some(format!("{:?}", r.0).to_lowercase()),
                Expr::Named(r, k) => Some(format!("{:?}.{k}", r.0).to_lowercase()),
                Expr::At(of, k) => match &**k {
                    Expr::Lit(Value::String(k)) => Some(format!("{}.{k}", path(of)?)),
                    _ => None,
                },
                _ => None,
            }
        }
        if let Some(p) = path(self) {
            return vec![p];
        }
        match self {
            Expr::Lit(_) | Expr::Root(_) | Expr::Named(..) => Vec::new(),
            Expr::Not(a) => a.names(),
            Expr::At(a, b) | Expr::And(a, b) | Expr::Or(a, b) | Expr::Is(_, a, b) | Expr::Add(a, b) | Expr::Times(a, b) => [a.names(), b.names()].concat(),
            Expr::List(l) | Expr::Call(_, l) => l.iter().flat_map(Expr::names).collect(),
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    /// An expression against a node with a family, a model, some values and wires.
    fn said(s: &str) -> Value {
        let v = json!({"mode": "宽高", "seed": 0, "words": "  ", "marks": [{"x": 0.5}, {"box": [0, 0, 1, 1], "keep": false}]});
        let (m, f) = (json!({"family": "ltx23", "kind": "distilled", "can": {"voices": ["a", "b"], "guidance": 0.0}}), json!({"key": "ltx23", "pictures": 3}));
        let models = json!({"te": [{"name": "x", "family": "a"}, {"name": "y", "family": "b"}], "llm": [{"name": "z"}], "fit": {"te": {"": ["y", "gone", "x"], "ltx23": ["z"]}}});
        let loader = json!({"planner": "不用", "loras": [["f", 0.5]]});
        let empty = json!([]);
        let env = Env {
            v: &|k| v.get(k),
            ins: &|k| (k == "image").then_some("video"),
            outs: &|k| k == "mask",
            m: Some(&m),
            f: Some(&f),
            d: None,
            from: &|k| loader.get(k),
            by: &|k| if k == "a" { json!({"node": "sample", "v": {"streams": "sound"}}) } else { Value::Null },
            said: &|k| if k == "a" { json!({"fps": 30}) } else { Value::Null },
            start: &|k| if k == "seed" { json!(24.0) } else { Value::Null },
            to: &empty,
            models: &models,
            families: &Value::Null,
            sets: &Value::Null,
            it: None,
        };
        Expr::read(s).unwrap().work_out(&env).value()
    }

    #[test]
    fn expressions() {
        for s in [
            "v.mode == '宽高'", "not v.words", "not v.seed", "v.seed == 0", "in.image == 'video' and not in.mask", "out.mask and not out.image", "f.pictures >= 3", "not f.pictures >= 4", "m.kind != 'x' and m.kind in ['distilled', null]",
            "some(v.marks, it.box)", "not some(v.marks, it.nothing)", "some(v.marks, it.keep != false)", "len(m.can.voices) == 2", "m.can.guidance == 0", "m.nothing.at.all == null", "not m.nothing > 3", "'.pdf' in lower('A.PDF')", "from.planner == '不用'",
            "some(from.loras, it[0] and it[1] != 0)", "m.gone in ['ace', null]", "v.mode in ['倍数'] or true", "d.samplers == null", "-1 < 0", "'a' + 'b' == 'ab'", "by.a.v.streams == 'sound' and by.a.node == 'sample' and not by.image", "[1, 2] + [3] == [1, 2, 3]",
            "said.a.fps * 2 == 60 and said.b.fps == null and said.b.fps * 2 == null and v.mode * 2 == null", "start.seed == 24 and v.seed != start.seed and start.mode == null", "2 * 3 == 6 and f.pictures * 2 > 5",
        ] {
            assert_eq!(said(&format!("({s}) and true")), json!(true), "{s}");
        }
        let names = |s: &str| said(s).as_array().unwrap().iter().map(|v| v["name"].as_str().unwrap().to_owned()).collect::<Vec<_>>();
        assert_eq!(names("where(models.te, it.family == 'b')"), ["y"]);
        assert_eq!(names("pick(models.te, models.fit.te[''])"), ["y", "x"], "in the order of the names, the listed ones");
        assert_eq!(names("pick([models.te, models.llm], models.fit.te[f.key or ''])"), ["z"]);
        assert_eq!(said("d.samplers or ['euler']"), json!(["euler"]));
        assert_eq!(said("if(m.kind == 'distilled', 1, 2)"), json!(1.0));
        assert_eq!(said("first(m.can.voices)"), json!("a"));
    }

    #[test]
    fn what_is_no_expression_is_said() {
        for s in ["", "v.", "a.b", "v.x ==", "(v.x", "'open", "v.x v.y", "nothing(1)", "len(1, 2)", "v.x ? 1", "in ["] {
            assert!(Expr::read(s).is_err(), "{s}");
        }
        assert!(Expr::read(&"(".repeat(500)).is_err(), "it ends");
    }
}
