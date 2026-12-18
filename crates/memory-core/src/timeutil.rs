//! Dependency-free time helpers: date parsing for CLI filters and
//! human-readable timestamps for memory excerpts.

/// Convert a civil date to days since Unix epoch (Howard Hinnant's algorithm).
fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let mp = (m + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// Parse a point in time into epoch milliseconds.
///
/// Accepts:
/// - `now`
/// - relative lookback: `30m`, `12h`, `7d`, `2w`
/// - `YYYY-MM-DD`
/// - `YYYY-MM-DDTHH:MM` (also with a space instead of `T`)
pub fn parse_point(s: &str, now_ms: i64) -> Result<i64, String> {
    let s = s.trim();
    if s.eq_ignore_ascii_case("now") {
        return Ok(now_ms);
    }

    let rel = s.strip_prefix('-').unwrap_or(s);
    if let Some(unit) = rel.chars().last() {
        let (num, known) = match unit {
            'm' | 'h' | 'd' | 'w' => (rel[..rel.len() - 1].parse::<i64>(), true),
            _ => (Ok(0), false),
        };
        if known {
            let n = num.map_err(|_| format!("bad relative time: {s}"))?;
            let ms = match unit {
                'm' => n * 60_000,
                'h' => n * 3_600_000,
                'd' => n * 86_400_000,
                'w' => n * 7 * 86_400_000,
                _ => unreachable!(),
            };
            return Ok(now_ms - ms);
        }
    }

    let (date, time) = match s.split_once(|c| c == 'T' || c == ' ') {
        Some((d, t)) => (d, Some(t)),
        None => (s, None),
    };
    let mut parts = date.split('-');
    let y: i64 = parts
        .next()
        .ok_or("empty date")?
        .parse()
        .map_err(|_| format!("bad date: {s}"))?;
    let m: i64 = parts
        .next()
        .ok_or("need YYYY-MM-DD")?
        .parse()
        .map_err(|_| format!("bad date: {s}"))?;
    let d: i64 = parts
        .next()
        .ok_or("need YYYY-MM-DD")?
        .parse()
        .map_err(|_| format!("bad date: {s}"))?;
    if !(1..=12).contains(&m) || !(1..=31).contains(&d) {
        return Err(format!("bad date: {s}"));
    }
    let (hh, mm) = match time {
        Some(t) => {
            let mut tp = t.split(':');
            let hh: i64 = tp
                .next()
                .ok_or("bad time")?
                .parse()
                .map_err(|_| format!("bad time: {s}"))?;
            let mm: i64 = tp.next().unwrap_or("0").parse().unwrap_or(0);
            (hh, mm)
        }
        None => (0, 0),
    };
    Ok((days_from_civil(y, m, d) * 86_400 + hh * 3600 + mm * 60) * 1000)
}

/// Parse a duration into milliseconds: `30s`, `10m`, `2h`, `7d`, `2w`,
/// or a bare integer (already milliseconds).
pub fn parse_duration_ms(s: &str) -> Result<i64, String> {
    let s = s.trim();
    if s.is_empty() {
        return Err("empty duration".into());
    }
    let (num, unit) = match s.chars().last() {
        Some(c) if c.is_ascii_alphabetic() => (&s[..s.len() - c.len_utf8()], Some(c)),
        _ => (s, None),
    };
    let n: i64 = num
        .parse()
        .map_err(|_| format!("bad duration: {s}"))?;
    if n < 0 {
        return Err(format!("duration must be non-negative: {s}"));
    }
    let mult = match unit {
        None => 1,
        Some('s') => 1_000,
        Some('m') => 60_000,
        Some('h') => 3_600_000,
        Some('d') => 86_400_000,
        Some('w') => 7 * 86_400_000,
        Some(other) => return Err(format!("unknown duration unit '{other}' in {s}")),
    };
    Ok(n * mult)
}

/// Format epoch millis as `YYYY-MM-DD HH:MM` in UTC (compact, dependency-free).
pub fn format_point(ms: i64) -> String {
    let total_seconds = ms.div_euclid(1000);
    let days = total_seconds.div_euclid(86_400);
    let secs = total_seconds.rem_euclid(86_400);
    // inverse of days_from_civil
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!(
        "{y:04}-{m:02}-{d:02} {:02}:{:02}",
        secs / 3600,
        (secs % 3600) / 60
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_absolute_and_relative() {
        let now = 1_700_000_000_000; // 2023-11-14T22:13:20Z
        assert_eq!(parse_point("now", now).unwrap(), now);
        assert_eq!(parse_point("1d", now).unwrap(), now - 86_400_000);
        assert_eq!(parse_point("2w", now).unwrap(), now - 14 * 86_400_000);
        let a = parse_point("2023-11-14", now).unwrap();
        let b = parse_point("2023-11-15", now).unwrap();
        assert_eq!(b - a, 86_400_000);
    }

    #[test]
    fn parses_durations() {
        assert_eq!(parse_duration_ms("10m").unwrap(), 600_000);
        assert_eq!(parse_duration_ms("2h").unwrap(), 7_200_000);
        assert_eq!(parse_duration_ms("7d").unwrap(), 7 * 86_400_000);
        assert_eq!(parse_duration_ms("1500").unwrap(), 1500);
        assert!(parse_duration_ms("10x").is_err());
        assert!(parse_duration_ms("").is_err());
    }

    #[test]
    fn formats_roundtrip_date() {
        let ms = parse_point("2026-12-18 10:30", 0).unwrap();
        assert_eq!(format_point(ms), "2026-12-18 10:30");
    }
}
