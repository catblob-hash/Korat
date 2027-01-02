//! The signatures services ask for in place of a plain key: a JWT (HS256), Tencent Cloud's TC3 and Volcengine's V4.

use sha2::{Digest, Sha256};

pub fn sha256(b: &[u8]) -> [u8; 32] {
    Sha256::digest(b).into()
}

pub fn hex(b: &[u8]) -> String {
    b.iter().map(|b| format!("{b:02x}")).collect()
}

/// HMAC-SHA256 (RFC 2104).
pub fn hmac(key: &[u8], message: &[u8]) -> [u8; 32] {
    let mut k = [0u8; 64];
    if key.len() > 64 {
        k[..32].copy_from_slice(&sha256(key));
    } else {
        k[..key.len()].copy_from_slice(key);
    }
    let inner = Sha256::new().chain_update(k.map(|b| b ^ 0x36)).chain_update(message).finalize();
    Sha256::new().chain_update(k.map(|b| b ^ 0x5c)).chain_update(inner).finalize().into()
}

/// A token of `iss`, good for half an hour.
pub fn jwt(iss: &str, secret: &str, now: u64) -> String {
    let part = |v: serde_json::Value| base64_simd::URL_SAFE_NO_PAD.encode_to_string(v.to_string().as_bytes());
    let head = part(serde_json::json!({"alg": "HS256", "typ": "JWT"}));
    let body = part(serde_json::json!({"iss": iss, "exp": now + 1800, "nbf": now.saturating_sub(5)}));
    let signed = format!("{head}.{body}");
    format!("{signed}.{}", base64_simd::URL_SAFE_NO_PAD.encode_to_string(hmac(secret.as_bytes(), signed.as_bytes())))
}

/// (year, month, day, hour, minute, second) of a Unix time, in UTC.
fn civil(secs: u64) -> (i64, u32, u32, u32, u32, u32) {
    let days = (secs / 86_400) as i64;
    let s = (secs % 86_400) as u32;
    // (days to a date: Howard Hinnant's algorithm)
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (yoe + era * 400 + i64::from(m <= 2), m, d, s / 3600, s / 60 % 60, s % 60)
}

/// Tencent Cloud's headers for a JSON POST to `host` (TC3-HMAC-SHA256).
#[allow(clippy::too_many_arguments)]
pub fn tc3(id: &str, secret: &str, host: &str, service: &str, version: &str, region: &str, action: &str, body: &[u8], now: u64) -> Vec<(String, String)> {
    let (y, m, d, ..) = civil(now);
    let date = format!("{y:04}-{m:02}-{d:02}");
    let signed = "content-type;host;x-tc-action";
    let canonical = format!("POST\n/\n\ncontent-type:application/json; charset=utf-8\nhost:{host}\nx-tc-action:{}\n\n{signed}\n{}", action.to_lowercase(), hex(&sha256(body)));
    let scope = format!("{date}/{service}/tc3_request");
    let to_sign = format!("TC3-HMAC-SHA256\n{now}\n{scope}\n{}", hex(&sha256(canonical.as_bytes())));
    let k = hmac(format!("TC3{secret}").as_bytes(), date.as_bytes());
    let k = hmac(&hmac(&k, service.as_bytes()), b"tc3_request");
    let signature = hex(&hmac(&k, to_sign.as_bytes()));
    let mut h = vec![
        ("content-type".to_owned(), "application/json; charset=utf-8".to_owned()),
        ("authorization".to_owned(), format!("TC3-HMAC-SHA256 Credential={id}/{scope}, SignedHeaders={signed}, Signature={signature}")),
        ("x-tc-action".to_owned(), action.to_owned()),
        ("x-tc-version".to_owned(), version.to_owned()),
        ("x-tc-timestamp".to_owned(), now.to_string()),
    ];
    if !region.is_empty() {
        h.push(("x-tc-region".to_owned(), region.to_owned()));
    }
    h
}

/// Volcengine's headers for a request (its V4 signature); `query` as it is in the address.
#[allow(clippy::too_many_arguments)]
pub fn volc4(id: &str, secret: &str, method: &str, host: &str, path: &str, query: &str, service: &str, region: &str, content_type: &str, body: &[u8], now: u64) -> Vec<(String, String)> {
    let (y, mo, d, h, mi, s) = civil(now);
    let date = format!("{y:04}{mo:02}{d:02}");
    let stamp = format!("{date}T{h:02}{mi:02}{s:02}Z");
    let hash = hex(&sha256(body));
    let mut pairs: Vec<&str> = query.split('&').filter(|s| !s.is_empty()).collect();
    pairs.sort_unstable();
    let signed = "content-type;host;x-content-sha256;x-date";
    let canonical = format!("{method}\n{}\n{}\ncontent-type:{content_type}\nhost:{host}\nx-content-sha256:{hash}\nx-date:{stamp}\n\n{signed}\n{hash}", if path.is_empty() { "/" } else { path }, pairs.join("&"));
    let scope = format!("{date}/{region}/{service}/request");
    let to_sign = format!("HMAC-SHA256\n{stamp}\n{scope}\n{}", hex(&sha256(canonical.as_bytes())));
    let k = [date.as_str(), region, service, "request"].iter().fold(secret.as_bytes().to_vec(), |k, part| hmac(&k, part.as_bytes()).to_vec());
    let signature = hex(&hmac(&k, to_sign.as_bytes()));
    vec![
        ("content-type".to_owned(), content_type.to_owned()),
        ("x-date".to_owned(), stamp),
        ("x-content-sha256".to_owned(), hash),
        ("authorization".to_owned(), format!("HMAC-SHA256 Credential={id}/{scope}, SignedHeaders={signed}, Signature={signature}")),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hmac_as_the_rfc_has_it() {
        // (RFC 4231, cases 2 and 6)
        assert_eq!(hex(&hmac(b"Jefe", b"what do ya want for nothing?")), "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843");
        assert_eq!(hex(&hmac(&[0xaa; 131], b"Test Using Larger Than Block-Size Key - Hash Key First")), "60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54");
    }

    #[test]
    fn dates() {
        assert_eq!(civil(0), (1970, 1, 1, 0, 0, 0));
        assert_eq!(civil(951_827_696), (2000, 2, 29, 12, 34, 56));
        assert_eq!(civil(1_797_811_199), (2026, 12, 20, 23, 59, 59));
    }

    #[test]
    fn a_token_has_its_three_parts() {
        let t = jwt("access", "secret", 1_700_000_000);
        let p: Vec<&str> = t.split('.').collect();
        let body: serde_json::Value = serde_json::from_slice(&base64_simd::URL_SAFE_NO_PAD.decode_to_vec(p[1]).unwrap()).unwrap();
        assert_eq!(body, serde_json::json!({"iss": "access", "exp": 1_700_001_800, "nbf": 1_699_999_995}));
        assert_eq!(p[2], base64_simd::URL_SAFE_NO_PAD.encode_to_string(hmac(b"secret", format!("{}.{}", p[0], p[1]).as_bytes())));
    }
}
