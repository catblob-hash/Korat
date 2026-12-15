//! Math Expression's evaluator: ComfyUI's node evaluates a Python expression with simpleeval, over the inputs named
//! a … z (and `values`, all of them in order) and a fixed set of functions. This is that subset of Python: numbers,
//! True / False, + - * / // % ** (powers bind tighter than a sign on their left), comparisons (chained, as Python's),
//! `not` / `and` / `or` (which give one of their operands, as Python's), `x if c else y`, brackets, lists `[…]` and the
//! functions sum min max abs round pow sqrt ceil floor log log2 log10 sin cos tan int float. Python's ints are kept
//! apart from its floats where it shows: `/` gives a float, `//` and `%` floor, `round` rounds half to even and gives
//! an int.

use std::collections::HashMap;

/// A value: a number (an int, as Python keeps it, or a float), true / false, or a list.
#[derive(Clone, Debug, PartialEq)]
pub enum V {
    Int(f64),
    Float(f64),
    Bool(bool),
    List(Vec<V>),
}

impl V {
    pub fn num(&self) -> Result<f64, String> {
        match self {
            V::Int(x) | V::Float(x) => Ok(*x),
            V::Bool(b) => Ok(f64::from(u8::from(*b))),
            V::List(_) => Err("这里要一个数，不是列表".into()),
        }
    }

    pub fn truthy(&self) -> bool {
        match self {
            V::Int(x) | V::Float(x) => *x != 0.0,
            V::Bool(b) => *b,
            V::List(v) => !v.is_empty(),
        }
    }

    fn is_float(&self) -> bool {
        matches!(self, V::Float(_))
    }
}

/// The limit on a power's exponent (ComfyUI's, against huge numbers).
const MAX_EXPONENT: f64 = 4000.0;

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Num(f64, bool),
    Name(String),
    Op(&'static str),
}

fn lex(s: &str) -> Result<Vec<Tok>, String> {
    const OPS: [&str; 20] = ["**", "//", "<=", ">=", "==", "!=", "+", "-", "*", "/", "%", "<", ">", "(", ")", ",", "[", "]", "=", "!"];
    let c: Vec<char> = s.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < c.len() {
        let ch = c[i];
        if ch.is_whitespace() {
            i += 1;
            continue;
        }
        if ch.is_ascii_digit() || (ch == '.' && c.get(i + 1).is_some_and(char::is_ascii_digit)) {
            let start = i;
            let mut float = false;
            while i < c.len() && (c[i].is_ascii_digit() || c[i] == '_' || c[i] == '.') {
                float |= c[i] == '.';
                i += 1;
            }
            if i < c.len() && (c[i] == 'e' || c[i] == 'E') {
                let mut j = i + 1;
                if j < c.len() && (c[j] == '+' || c[j] == '-') {
                    j += 1;
                }
                if j < c.len() && c[j].is_ascii_digit() {
                    float = true;
                    i = j;
                    while i < c.len() && c[i].is_ascii_digit() {
                        i += 1;
                    }
                }
            }
            let text: String = c[start..i].iter().filter(|x| **x != '_').collect();
            let v: f64 = text.parse().map_err(|_| format!("看不懂数「{text}」"))?;
            out.push(Tok::Num(v, float));
            continue;
        }
        if ch.is_alphabetic() || ch == '_' {
            let start = i;
            while i < c.len() && (c[i].is_alphanumeric() || c[i] == '_') {
                i += 1;
            }
            out.push(Tok::Name(c[start..i].iter().collect()));
            continue;
        }
        let rest: String = c[i..c.len().min(i + 2)].iter().collect();
        let Some(op) = OPS.iter().find(|o| rest.starts_with(**o)) else {
            return Err(format!("看不懂「{ch}」"));
        };
        if matches!(*op, "=" | "!") {
            return Err(format!("看不懂「{ch}」（相等写 ==，不等写 !=）"));
        }
        out.push(Tok::Op(op));
        i += op.chars().count();
    }
    Ok(out)
}

struct P<'a> {
    t: Vec<Tok>,
    at: usize,
    names: &'a HashMap<String, V>,
}

impl P<'_> {
    fn peek(&self) -> Option<&Tok> {
        self.t.get(self.at)
    }

    fn eat_op(&mut self, op: &str) -> bool {
        if matches!(self.peek(), Some(Tok::Op(o)) if *o == op) {
            self.at += 1;
            true
        } else {
            false
        }
    }

    fn eat_word(&mut self, w: &str) -> bool {
        if matches!(self.peek(), Some(Tok::Name(n)) if n == w) {
            self.at += 1;
            true
        } else {
            false
        }
    }

    fn expect(&mut self, op: &str) -> Result<(), String> {
        if self.eat_op(op) { Ok(()) } else { Err(format!("这里少一个「{op}」")) }
    }

    // (each level evaluates as it parses: what a branch does not take is still parsed, with errors held back)
    fn ternary(&mut self) -> Result<V, String> {
        let body = self.or();
        if self.eat_word("if") {
            let cond = self.or()?;
            if !self.eat_word("else") {
                return Err("「if」后面少一个「else」".into());
            }
            let other = self.ternary();
            return if cond.truthy() { body } else { other };
        }
        body
    }

    fn or(&mut self) -> Result<V, String> {
        let mut v = self.and();
        while self.eat_word("or") {
            let r = self.and();
            v = match v {
                Ok(x) if x.truthy() => Ok(x),
                Ok(_) => r,
                e => e,
            };
        }
        v
    }

    fn and(&mut self) -> Result<V, String> {
        let mut v = self.not();
        while self.eat_word("and") {
            let r = self.not();
            v = match v {
                Ok(x) if !x.truthy() => Ok(x),
                Ok(_) => r,
                e => e,
            };
        }
        v
    }

    fn not(&mut self) -> Result<V, String> {
        if self.eat_word("not") {
            return Ok(V::Bool(!self.not()?.truthy()));
        }
        self.compare()
    }

    fn compare(&mut self) -> Result<V, String> {
        let first = self.arith()?;
        let mut left = first.clone();
        let mut all = true;
        let mut any = false;
        loop {
            let op = match self.peek() {
                Some(Tok::Op(o @ ("<" | ">" | "<=" | ">=" | "==" | "!="))) => *o,
                _ => break,
            };
            self.at += 1;
            any = true;
            let right = self.arith()?;
            let ok = match op {
                "==" => eq(&left, &right),
                "!=" => !eq(&left, &right),
                _ => {
                    let (a, b) = (left.num()?, right.num()?);
                    match op {
                        "<" => a < b,
                        ">" => a > b,
                        "<=" => a <= b,
                        _ => a >= b,
                    }
                }
            };
            all &= ok;
            left = right;
        }
        Ok(if any { V::Bool(all) } else { first })
    }

    fn arith(&mut self) -> Result<V, String> {
        let mut v = self.term()?;
        loop {
            if self.eat_op("+") {
                v = num_op(&v, &self.term()?, |a, b| a + b)?;
            } else if self.eat_op("-") {
                v = num_op(&v, &self.term()?, |a, b| a - b)?;
            } else {
                return Ok(v);
            }
        }
    }

    fn term(&mut self) -> Result<V, String> {
        let mut v = self.unary()?;
        loop {
            if self.eat_op("*") {
                v = num_op(&v, &self.unary()?, |a, b| a * b)?;
            } else if self.eat_op("//") {
                let r = self.unary()?;
                if r.num()? == 0.0 {
                    return Err("除以 0".into());
                }
                v = num_op(&v, &r, |a, b| (a / b).floor())?;
            } else if self.eat_op("/") {
                let r = self.unary()?;
                if r.num()? == 0.0 {
                    return Err("除以 0".into());
                }
                v = V::Float(v.num()? / r.num()?);
            } else if self.eat_op("%") {
                let r = self.unary()?;
                if r.num()? == 0.0 {
                    return Err("除以 0".into());
                }
                v = num_op(&v, &r, |a, b| a - b * (a / b).floor())?;
            } else {
                return Ok(v);
            }
        }
    }

    fn unary(&mut self) -> Result<V, String> {
        if self.eat_op("-") {
            let v = self.unary()?;
            return Ok(if v.is_float() { V::Float(-v.num()?) } else { V::Int(-v.num()?) });
        }
        if self.eat_op("+") {
            let v = self.unary()?;
            return Ok(if v.is_float() { V::Float(v.num()?) } else { V::Int(v.num()?) });
        }
        self.power()
    }

    fn power(&mut self) -> Result<V, String> {
        let base = self.atom()?;
        if self.eat_op("**") {
            let exp = self.unary()?;
            return pow(&base, &exp);
        }
        Ok(base)
    }

    fn atom(&mut self) -> Result<V, String> {
        match self.peek().cloned() {
            Some(Tok::Num(v, float)) => {
                self.at += 1;
                Ok(if float { V::Float(v) } else { V::Int(v) })
            }
            Some(Tok::Op("(")) => {
                self.at += 1;
                let v = self.ternary()?;
                self.expect(")")?;
                Ok(v)
            }
            Some(Tok::Op("[")) => {
                self.at += 1;
                let mut items = Vec::new();
                if !self.eat_op("]") {
                    loop {
                        items.push(self.ternary()?);
                        if self.eat_op("]") {
                            break;
                        }
                        self.expect(",")?;
                        if self.eat_op("]") {
                            break;
                        }
                    }
                }
                Ok(V::List(items))
            }
            Some(Tok::Name(name)) => {
                self.at += 1;
                if self.eat_op("(") {
                    let mut args = Vec::new();
                    if !self.eat_op(")") {
                        loop {
                            args.push(self.ternary()?);
                            if self.eat_op(")") {
                                break;
                            }
                            self.expect(",")?;
                        }
                    }
                    return call(&name, args);
                }
                match name.as_str() {
                    "True" => Ok(V::Bool(true)),
                    "False" => Ok(V::Bool(false)),
                    _ => self.names.get(&name).cloned().ok_or_else(|| format!("「{name}」没有：输入没接，或者不认识这个名字")),
                }
            }
            Some(Tok::Op(o)) => Err(format!("这里不该有「{o}」")),
            None => Err("算式没写完".into()),
        }
    }
}

fn eq(a: &V, b: &V) -> bool {
    match (a, b) {
        (V::List(x), V::List(y)) => x.len() == y.len() && x.iter().zip(y).all(|(p, q)| eq(p, q)),
        (V::List(_), _) | (_, V::List(_)) => false,
        _ => a.num().ok() == b.num().ok(),
    }
}

/// An operation on two numbers: an int if both are (true / false count as ints), else a float.
fn num_op(a: &V, b: &V, f: impl Fn(f64, f64) -> f64) -> Result<V, String> {
    let r = f(a.num()?, b.num()?);
    Ok(if a.is_float() || b.is_float() { V::Float(r) } else { V::Int(r) })
}

fn pow(base: &V, exp: &V) -> Result<V, String> {
    let (b, e) = (base.num()?, exp.num()?);
    if e.abs() > MAX_EXPONENT {
        return Err(format!("指数 {e} 太大（最多 {MAX_EXPONENT}）"));
    }
    if b == 0.0 && e < 0.0 {
        return Err("0 不能取负数次方".into());
    }
    let r = b.powf(e);
    // (an int to a non-negative int power stays an int, as Python's)
    Ok(if base.is_float() || exp.is_float() || e < 0.0 { V::Float(r) } else { V::Int(r) })
}

/// Python's round(): half to even, to `digits` places (none: an int).
fn round_half_even(x: f64, digits: Option<i32>) -> V {
    let scale = 10f64.powi(digits.unwrap_or(0));
    let y = x * scale;
    let r = y.round();
    let r = if (y - y.trunc()).abs() == 0.5 && r % 2.0 != 0.0 { r - y.signum() } else { r };
    match digits {
        None => V::Int(r),
        Some(_) => V::Float(r / scale),
    }
}

fn call(name: &str, args: Vec<V>) -> Result<V, String> {
    let n = args.len();
    let one = |what: &str| -> Result<f64, String> {
        if n != 1 {
            return Err(format!("{what}() 要一个数"));
        }
        args[0].num()
    };
    // (sum / min / max take a list or several numbers)
    let flat = || -> Vec<V> {
        match args.as_slice() {
            [V::List(v)] => v.clone(),
            _ => args.clone(),
        }
    };
    let float = |x: f64| -> Result<V, String> { if x.is_finite() { Ok(V::Float(x)) } else { Err(format!("{name}() 算不出数")) } };
    match name {
        "sum" => flat().iter().try_fold(V::Int(0.0), |acc, x| num_op(&acc, x, |a, b| a + b)),
        "min" | "max" => {
            let v = flat();
            let mut best: Option<V> = None;
            for x in v {
                let k = x.num()?;
                let better = match &best {
                    None => true,
                    Some(b) => (name == "min" && k < b.num()?) || (name == "max" && k > b.num()?),
                };
                if better {
                    best = Some(x);
                }
            }
            best.ok_or_else(|| format!("{name}() 没有可比的数"))
        }
        "abs" => {
            let x = one("abs")?;
            Ok(if args[0].is_float() { V::Float(x.abs()) } else { V::Int(x.abs()) })
        }
        "round" => match args.as_slice() {
            [x] => Ok(round_half_even(x.num()?, None)),
            [x, d] => Ok(round_half_even(x.num()?, Some(d.num()? as i32))),
            _ => Err("round() 要一个数（和几位小数）".into()),
        },
        "pow" => match args.as_slice() {
            [b, e] => pow(b, e),
            _ => Err("pow() 要两个数".into()),
        },
        "sqrt" => {
            let x = one("sqrt")?;
            if x < 0.0 { Err("负数不能开方".into()) } else { float(x.sqrt()) }
        }
        "ceil" => Ok(V::Int(one("ceil")?.ceil())),
        "floor" => Ok(V::Int(one("floor")?.floor())),
        "log" => match args.as_slice() {
            [x] if x.num()? > 0.0 => float(x.num()?.ln()),
            [x, b] if x.num()? > 0.0 && b.num()? > 0.0 && b.num()? != 1.0 => float(x.num()?.ln() / b.num()?.ln()),
            [_] | [_, _] => Err("log() 的数要大于 0".into()),
            _ => Err("log() 要一个数（和底数）".into()),
        },
        "log2" | "log10" => {
            let x = one(name)?;
            if x <= 0.0 { Err(format!("{name}() 的数要大于 0")) } else { float(if name == "log2" { x.log2() } else { x.log10() }) }
        }
        "sin" => float(one("sin")?.sin()),
        "cos" => float(one("cos")?.cos()),
        "tan" => float(one("tan")?.tan()),
        "int" => Ok(V::Int(one("int")?.trunc())),
        "float" => float(one("float")?),
        _ => Err(format!("没有函数 {name}()")),
    }
}

/// The value of `expression` with these names.
pub fn eval(expression: &str, names: &HashMap<String, V>) -> Result<V, String> {
    if expression.trim().is_empty() {
        return Err("算式是空的".into());
    }
    let mut p = P { t: lex(expression)?, at: 0, names };
    let v = p.ternary()?;
    if p.at < p.t.len() {
        return Err("算式后面多了东西".into());
    }
    Ok(v)
}

/// The three outputs of Math Expression: the result as a float, an int (towards zero) and true / false; a result that
/// is not a number, or not a finite one, is refused.
pub fn outputs(v: &V) -> Result<(f64, f64, bool), String> {
    let x = match v {
        V::List(_) => return Err("算出来的是列表，不是一个数".into()),
        _ => v.num()?,
    };
    if !x.is_finite() {
        return Err("算出来不是有限的数".into());
    }
    Ok((x, x.trunc(), v.truthy()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ev(s: &str) -> V {
        let names: HashMap<String, V> = [("a".to_owned(), V::Int(7.0)), ("b".to_owned(), V::Int(2.0)), ("c".to_owned(), V::Float(0.5))].into_iter().collect();
        let mut names = names;
        names.insert("values".into(), V::List(vec![V::Int(7.0), V::Int(2.0), V::Float(0.5)]));
        eval(s, &names).unwrap()
    }

    #[test]
    fn as_python_does() {
        assert_eq!(ev("a + b"), V::Int(9.0));
        assert_eq!(ev("a / b"), V::Float(3.5));
        assert_eq!(ev("a // b"), V::Int(3.0));
        assert_eq!(ev("-a // b"), V::Int(-4.0));
        assert_eq!(ev("-a % b"), V::Int(1.0));
        assert_eq!(ev("-2 ** 2"), V::Int(-4.0));
        assert_eq!(ev("2 ** -1"), V::Float(0.5));
        assert_eq!(ev("2 ** 3 ** 2"), V::Int(512.0));
        assert_eq!(ev("1 < b < a"), V::Bool(true));
        assert_eq!(ev("1 < a < b"), V::Bool(false));
        assert_eq!(ev("a if a > b else b"), V::Int(7.0));
        assert_eq!(ev("0 or c"), V::Float(0.5));
        assert_eq!(ev("a and 0"), V::Int(0.0));
        assert_eq!(ev("not a"), V::Bool(false));
        assert_eq!(ev("round(2.5)"), V::Int(2.0));
        assert_eq!(ev("round(3.5)"), V::Int(4.0));
        assert_eq!(ev("round(-2.5)"), V::Int(-2.0));
        assert_eq!(ev("sum(values)"), V::Float(9.5));
        assert_eq!(ev("max(a, b, 3)"), V::Int(7.0));
        assert_eq!(ev("min([4, 1.5])"), V::Float(1.5));
        assert_eq!(ev("int(-3.7)"), V::Int(-3.0));
        assert_eq!(ev("floor(c) + ceil(c)"), V::Int(1.0));
        assert_eq!(ev("True + True"), V::Int(2.0));
        assert_eq!(ev("(a + 1) * 2"), V::Int(16.0));
        assert_eq!(outputs(&ev("a / b")).unwrap(), (3.5, 3.0, true));
        let none = HashMap::new();
        assert!(eval("a / 0", &[("a".to_owned(), V::Int(1.0))].into_iter().collect()).is_err());
        assert!(eval("x + 1", &none).is_err());
        assert!(eval("1 +", &none).is_err());
        assert!(eval("2 ** 5000", &none).is_err());
        assert!(eval("a = 1", &none).is_err());
        // (what a branch does not take may fail: it is not taken)
        assert_eq!(eval("1 if True else 1 / 0", &none).unwrap(), V::Int(1.0));
    }
}
