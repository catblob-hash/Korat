//! A table (CSV, TSV or a JSON list) as numbers and words a request can hold.

use serde_json::{Map, Value, json};

/// `columns` (by name), `numbers` (the last column that is all numbers), `names`, `rows` and `count`.
pub fn read(b: &[u8]) -> Result<Value, String> {
    let s = String::from_utf8_lossy(b.strip_prefix(b"\xef\xbb\xbf").unwrap_or(b));
    if let Ok(Value::Array(a)) = serde_json::from_str::<Value>(&s) {
        if !a.is_empty() && a.iter().all(Value::is_number) {
            return Ok(json!({"columns": {}, "names": [], "count": a.len(), "numbers": a, "rows": []}));
        }
        return Err("表格读不了：JSON 要是一列数字".into());
    }
    let first = s.lines().next().unwrap_or_default();
    let by = ['\t', ';'].into_iter().find(|c| first.contains(*c) && !first.contains(',')).unwrap_or(',');
    let mut rows = cells(&s, by).into_iter().filter(|r| r.iter().any(|c| !c.trim().is_empty()));
    let names = rows.next().ok_or("表格是空的")?;
    let rows: Vec<Vec<Value>> = rows.map(|r| (0..names.len()).map(|i| value(r.get(i).map_or("", |c| c.trim()))).collect()).collect();
    if rows.is_empty() {
        return Err("表格里只有表头".into());
    }
    let column = |i: usize| rows.iter().map(|r| r[i].clone()).collect::<Vec<_>>();
    let numbers = (0..names.len()).rev().map(column).find(|c| c.iter().all(Value::is_number)).ok_or("表格里没有一列全是数字")?;
    let columns: Map<String, Value> = names.iter().enumerate().map(|(i, n)| (n.trim().to_owned(), Value::Array(column(i)))).collect();
    Ok(json!({"columns": columns, "names": names, "count": rows.len(), "numbers": numbers, "rows": rows}))
}

fn value(s: &str) -> Value {
    match s.parse::<f64>() {
        Ok(n) if n.is_finite() => s.parse::<i64>().map_or_else(|_| json!(n), |i| json!(i)),
        _ if s.is_empty() => Value::Null,
        _ => json!(s),
    }
}

fn cells(s: &str, by: char) -> Vec<Vec<String>> {
    let (mut all, mut row, mut cell, mut quoted) = (Vec::new(), Vec::new(), String::new(), false);
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '"' if quoted && chars.peek() == Some(&'"') => cell.extend(chars.next()),
            '"' if quoted || cell.is_empty() => quoted = !quoted,
            '\r' if !quoted => {}
            '\n' if !quoted => {
                row.push(std::mem::take(&mut cell));
                all.push(std::mem::take(&mut row));
            }
            c if c == by && !quoted => row.push(std::mem::take(&mut cell)),
            c => cell.push(c),
        }
    }
    if !cell.is_empty() || !row.is_empty() {
        row.push(cell);
        all.push(row);
    }
    all
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_table_is_columns_and_numbers() {
        let t = read("\u{feff}ds,y,\"what, else\"\r\n2026-01-01,1.5,a\n2026-01-02,2,\"b \"\"c\"\"\"\n".as_bytes()).unwrap();
        assert_eq!(t["numbers"], json!([1.5, 2]));
        assert_eq!(t["columns"]["what, else"], json!(["a", "b \"c\""]));
        assert_eq!((t["count"].clone(), t["names"][0].clone()), (json!(2), json!("ds")));
        assert_eq!(read(b"a\tb\n1\t2\n").unwrap()["columns"]["b"], json!([2]));
        assert_eq!(read(b"[1, 2.5]").unwrap()["numbers"], json!([1, 2.5]));
        assert!(read(b"a,b\n").is_err() && read(b"a,b\n1,\nx,2\n").is_err());
    }
}
