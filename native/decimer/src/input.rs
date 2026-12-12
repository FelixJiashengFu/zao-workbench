use crate::Result;
use reqwest::Url;
use std::env;
use std::net::IpAddr;

pub fn endpoint() -> Result<String> {
    let raw = match env::var("ZAO_DECIMER_URL") {
        Ok(value) => value,
        Err(env::VarError::NotPresent) => "https://decimer.ai".into(),
        Err(_) => return Err("Invalid ZAO_DECIMER_URL.".into()),
    };
    origin(&raw)
}

fn origin(raw: &str) -> Result<String> {
    let url = Url::parse(raw).map_err(|_| "Invalid DECIMER address.")?;
    let host = url.host_str().ok_or("Missing DECIMER host.")?;
    let local = host == "localhost"
        || host
            .trim_matches(['[', ']'])
            .parse::<IpAddr>()
            .is_ok_and(|ip| ip.is_loopback());
    if !(url.scheme() == "https" || (local && url.scheme() == "http"))
        || !url.username().is_empty()
        || url.password().is_some()
        || url.path() != "/"
        || url.query().is_some()
        || url.fragment().is_some()
        || url.port() == Some(0)
        || raw.contains(['\\', '@'])
        || raw.chars().any(char::is_whitespace)
    {
        return Err("Use an HTTPS origin or a loopback HTTP origin for DECIMER.".into());
    }
    Ok(url.origin().ascii_serialization())
}

fn heic_brand(b: &[u8]) -> bool {
    matches!(
        b,
        b"heic" | b"heix" | b"heim" | b"heis" | b"hevc" | b"hevx" | b"hevm" | b"hevs"
    )
}

/// Mirror DECIMER's file signatures. Only the generic extension is sent,
/// never the user's original filename. Full parsing belongs to its ingest service.
pub fn format(data: &[u8]) -> Option<(&'static str, &'static str)> {
    if data.starts_with(b"\x89PNG\r\n\x1a\n") {
        return Some(("png", "image/png"));
    }
    if data.starts_with(b"\xff\xd8\xff") {
        return Some(("jpg", "image/jpeg"));
    }
    if data.starts_with(b"RIFF") && data.get(8..12) == Some(b"WEBP") {
        return Some(("webp", "image/webp"));
    }
    if data.get(4..8) == Some(b"ftyp") {
        let brand = data.get(8..12)?;
        let end = (u32::from_be_bytes(data[..4].try_into().ok()?) as usize)
            .min(data.len())
            .min(2048);
        let (brands, _) = data.get(16..end)?.as_chunks::<4>();
        return (heic_brand(brand)
            || (matches!(brand, b"mif1" | b"msf1")
                && brands.iter().any(|brand| heic_brand(brand))))
        .then_some(("heic", "image/heic"));
    }
    data[..data.len().min(1024)]
        .windows(5)
        .any(|s| s == b"%PDF-")
        .then_some(("pdf", "application/pdf"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn origins_are_normalized_and_no_secrets_or_paths_are_allowed() {
        assert_eq!(
            origin("https://DECIMER.ai:443/").unwrap(),
            "https://decimer.ai"
        );
        for good in [
            "http://127.0.0.1:8090",
            "http://[::1]:8090",
            "http://localhost:8090",
        ] {
            assert_eq!(origin(good).unwrap(), good);
        }
        for bad in [
            "http://decimer.ai",
            "file:///tmp/test",
            "https://name:password@example.org",
            "https://example.org/api",
            "https://example.org?key=1",
            "https://example.org#id",
            "http://localhost.evil",
            "https://x:0",
            "",
            "https://x\\",
        ] {
            assert!(origin(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn sniff_supported_formats_only() {
        for (data, expected) in [
            (b"\x89PNG\r\n\x1a\n".as_slice(), "png"),
            (b"\xff\xd8\xff", "jpg"),
            (b" \n%PDF-1.7", "pdf"),
            (b"RIFF0000WEBP", "webp"),
            (b"\0\0\0\x14ftypmif1\0\0\0\0heic", "heic"),
        ] {
            assert_eq!(format(data).unwrap().0, expected);
        }
        for data in [
            b"".as_slice(),
            b"\0\0\0\x10ftyp",
            b"\0\0\0\x10ftypavif\0\0\0\0",
            b"RIFF0000WAVE",
            b"<svg/>",
        ] {
            assert!(format(data).is_none());
        }
    }
}
