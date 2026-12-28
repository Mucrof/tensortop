//! Formats sizes, durations, counts and names.

const KIB: u64 = 1 << 10;
const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;
const SECOND: u64 = 1_000_000_000;
const MILLISECOND: u64 = 1_000_000;

/// Formats a size with a suitable unit: `59.0 GiB`, `93 MiB`, `0`. Exact multiples of the unit have
/// no decimals: `64 GiB`.
pub(crate) fn bytes(bytes: u64) -> String {
    let unit = unit_of(bytes);
    if bytes > 0 && bytes.is_multiple_of(unit) {
        return format!("{} {}", bytes / unit, unit_name(unit));
    }
    in_unit(bytes, unit)
}

/// Formats a size with the unit that suits `total`, so that the two are easy to compare. A size
/// that is too small for this unit gets its own, because `0.00 GiB` would look like zero.
pub(crate) fn bytes_in_unit_of(bytes: u64, total: u64) -> String {
    let unit = unit_of(total);
    in_unit(
        bytes,
        if bytes < unit / 20 {
            unit_of(bytes)
        } else {
            unit
        },
    )
}

/// Formats a size for a table whose heading contains the unit, see [`unit_name_of`]: `0.69`. All
/// numbers with the same `total` have the same number of decimals.
pub(crate) fn number_in_unit_of(bytes: u64, total: u64) -> String {
    let unit = unit_of(total);
    let decimals = match total / unit {
        0..10 => 2,
        10..100 => 1,
        _ => 0,
    };
    let scale = 10_u128.pow(decimals);
    let number = div_rounded(bytes.into(), unit.into(), scale);
    match decimals {
        0 => number.to_string(),
        decimals => {
            let width = usize::try_from(decimals).unwrap_or(0);
            format!("{}.{:0width$}", number / scale, number % scale)
        }
    }
}

/// Returns the unit that suits `total`.
pub(crate) fn unit_name_of(total: u64) -> &'static str {
    unit_name(unit_of(total))
}

/// Formats a size and its percentage of `total`: `0.69 GiB 18 %`.
pub(crate) fn bytes_and_percent(bytes: u64, total: u64) -> String {
    match bytes {
        0 => "0".to_owned(),
        _ => format!(
            "{} {}",
            bytes_in_unit_of(bytes, total),
            percent(bytes, total)
        ),
    }
}

fn unit_of(bytes: u64) -> u64 {
    match bytes {
        GIB.. => GIB,
        MIB.. => MIB,
        KIB.. => KIB,
        _ => 1,
    }
}

fn unit_name(unit: u64) -> &'static str {
    match unit {
        GIB => "GiB",
        MIB => "MiB",
        KIB => "KiB",
        _ => "B",
    }
}

fn in_unit(bytes: u64, unit: u64) -> String {
    let (digits, decimals) = match unit {
        GIB => (3, 2),
        MIB | KIB => (2, 2),
        _ => (1, 0),
    };
    match bytes {
        0 => "0".to_owned(),
        _ => format!(
            "{} {}",
            decimal(bytes, unit, digits, decimals),
            unit_name(unit)
        ),
    }
}

/// Returns 2^`exponent` bytes as a number and a unit, such as `64` and `MiB`.
pub(crate) fn power_of_two(exponent: u32) -> (u64, &'static str) {
    const UNITS: [&str; 7] = ["B", "KiB", "MiB", "GiB", "TiB", "PiB", "EiB"];
    let unit = usize::try_from(exponent / 10).unwrap_or(usize::MAX);
    (
        1 << (exponent % 10),
        UNITS.get(unit).copied().unwrap_or("EiB"),
    )
}

/// Formats a percentage. Only an exact zero is shown as `0 %`, and only the whole as `100 %`.
pub(crate) fn percent(part: u64, total: u64) -> String {
    if part == 0 || total == 0 {
        return "0 %".to_owned();
    }
    if part >= total {
        return "100 %".to_owned();
    }
    match div_rounded(part.into(), total.into(), 1000) {
        0 => "<0.1 %".to_owned(),
        tenths @ (1..10 | 991..1000) => format!("{}.{} %", tenths / 10, tenths % 10),
        1000.. => ">99.9 %".to_owned(),
        _ => format!("{} %", div_rounded(part.into(), total.into(), 100)),
    }
}

/// Formats how long something took: `12 s`, `0.40 s`, `0.018 s`, `1.8 ms`.
pub(crate) fn duration(ns: u64) -> String {
    if ns < 10 * MILLISECOND {
        format!("{} ms", decimal(ns, MILLISECOND, 2, 2))
    } else {
        format!("{} s", decimal(ns, SECOND, 2, 3))
    }
}

/// Formats how long something has lasted so far: `12 s`, `3 min`, `5 h`, `4 days`.
pub(crate) fn elapsed(ns: u64) -> String {
    let seconds = ns / SECOND;
    match seconds {
        0..60 => format!("{seconds} s"),
        60..3600 => format!("{} min", seconds / 60),
        3600..172_800 => format!("{} h", seconds / 3600),
        _ => format!("{} days", seconds / 86_400),
    }
}

/// Formats a rate per second: `1,111`, `56`, `2.5`, `0.87`. `None` if `ns` is 0.
pub(crate) fn rate(number: u64, ns: u64) -> Option<String> {
    let in_a_second = number.saturating_mul(SECOND);
    match in_a_second.checked_div(ns)? {
        total @ 1000.. => Some(count(total)),
        _ => Some(decimal(in_a_second, ns, 2, 2)),
    }
}

/// `1,842`
pub(crate) fn count(count: u64) -> String {
    let digits = count.to_string();
    let mut text = String::new();
    for (index, digit) in digits.chars().enumerate() {
        if index > 0 && (digits.len() - index).is_multiple_of(3) {
            text.push(',');
        }
        text.push(digit);
    }
    text
}

/// `1 pass`, `1,842 passes`
pub(crate) fn plural(number: u64, one: &str, more: &str) -> String {
    format!("{} {}", count(number), if number == 1 { one } else { more })
}

/// `121`, `121 and 122`, `121, 122 and 123`
pub(crate) fn enumerate(items: &[String]) -> String {
    match items {
        [] => String::new(),
        [one] => one.clone(),
        [several @ .., last] => format!("{} and {last}", several.join(", ")),
    }
}

/// Escapes a name that comes from a file or from another process. It may contain control
/// characters, which a terminal would interpret, or characters that change the text direction.
pub(crate) fn escape(name: &str) -> String {
    let mut text = String::new();
    for character in name.chars() {
        match character {
            '\'' | '"' | '\\' => text.push(character),
            _ => text.extend(character.escape_debug()),
        }
    }
    text
}

/// Formats `value / unit` with `digits` significant digits. Digits before the decimal point are
/// never dropped, and there are at most `decimals` after it.
fn decimal(value: u64, unit: u64, digits: u32, decimals: u32) -> String {
    let scaled =
        |decimal_places: u32| div_rounded(value.into(), unit.into(), 10_u128.pow(decimal_places));
    let least = 10_u128.pow(digits.saturating_sub(1));
    let decimal_places = (0..decimals)
        .find(|decimal_places| scaled(*decimal_places) >= least)
        .unwrap_or(decimals);
    let number = scaled(decimal_places);
    if decimal_places == 0 {
        return number.to_string();
    }
    let one = 10_u128.pow(decimal_places);
    let width = usize::try_from(decimal_places).unwrap_or(0);
    format!("{}.{:0width$}", number / one, number % one)
}

fn div_rounded(value: u128, unit: u128, scale: u128) -> u128 {
    let unit = unit.max(1);
    (value * scale + unit / 2) / unit
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_have_a_suitable_unit_and_precision() {
        for (amount, text) in [
            (0, "0"),
            (1, "1 B"),
            (1023, "1023 B"),
            (1536, "1.5 KiB"),
            (72 * KIB, "72 KiB"),
            (10 * MIB - 1, "10 MiB"),
            (93 * MIB, "93 MiB"),
            (4_213_511_776, "3.92 GiB"),
            (59 * GIB + 1, "59.0 GiB"),
            (64 * GIB, "64 GiB"),
            (10 * GIB - 1, "10.0 GiB"),
            (590 * GIB, "590 GiB"),
            (u64::MAX, "17179869184 GiB"),
        ] {
            assert_eq!(bytes(amount), text);
        }
    }

    #[test]
    fn part_has_the_unit_of_the_whole_unless_it_is_too_small() {
        let total = 4_213_511_776;
        assert_eq!(bytes_and_percent(740_884_480, total), "0.69 GiB 18 %");
        assert_eq!(bytes_and_percent(123 * MIB, total), "0.12 GiB 3 %");
        assert_eq!(bytes_and_percent(5 * MIB, total), "5.0 MiB 0.1 %");
        assert_eq!(bytes_and_percent(0, total), "0");
        assert_eq!(bytes_and_percent(113 * KIB, 2150 * KIB), "0.11 MiB 5 %");
        assert_eq!(bytes_and_percent(total, total), "3.92 GiB 100 %");
        assert_eq!(number_in_unit_of(740_884_480, total), "0.69");
        assert_eq!(number_in_unit_of(5 * MIB, total), "0.00");
        assert_eq!(number_in_unit_of(5 * GIB / 4, 12 * GIB), "1.3");
        assert_eq!(number_in_unit_of(12 * GIB, 590 * GIB), "12");
        assert_eq!(unit_name_of(total), "GiB");
    }

    #[test]
    fn percentages_are_only_0_or_100_if_exact() {
        for (share, total, text) in [
            (0, 1000, "0 %"),
            (1, 100_000, "<0.1 %"),
            (4, 1000, "0.4 %"),
            (18, 100, "18 %"),
            (995, 1000, "99.5 %"),
            (99_999, 100_000, ">99.9 %"),
            (1000, 1000, "100 %"),
            (0, 0, "0 %"),
        ] {
            assert_eq!(percent(share, total), text);
        }
    }

    #[test]
    fn durations_and_rates_have_two_significant_digits() {
        for (ns, text) in [
            (12_300_000_000, "12 s"),
            (1_230_000_000, "1.2 s"),
            (398_200_000, "0.40 s"),
            (18_000_000, "0.018 s"),
            (1_800_000, "1.8 ms"),
            (200_000, "0.20 ms"),
        ] {
            assert_eq!(duration(ns), text);
        }
        assert_eq!(rate(1, 398_200_000).as_deref(), Some("2.5"));
        assert_eq!(rate(1, 18_000_000).as_deref(), Some("56"));
        assert_eq!(rate(1, 1_150_000_000).as_deref(), Some("0.87"));
        assert_eq!(rate(1, 900_000).as_deref(), Some("1,111"));
        assert_eq!(rate(1, 0), None);
        for (seconds, text) in [
            (12, "12 s"),
            (200, "3 min"),
            (7300, "2 h"),
            (360_000, "4 days"),
        ] {
            assert_eq!(elapsed(seconds * SECOND), text);
        }
    }

    #[test]
    fn counts_and_lists_are_formatted_as_text() {
        assert_eq!(count(943), "943");
        assert_eq!(count(1842), "1,842");
        assert_eq!(count(1_234_567), "1,234,567");
        assert_eq!(plural(1, "pass", "passes"), "1 pass");
        assert_eq!(plural(1842, "pass", "passes"), "1,842 passes");
        let passes: Vec<String> = (121..=123).map(|n: u32| n.to_string()).collect();
        assert_eq!(enumerate(&passes[..1]), "121");
        assert_eq!(enumerate(&passes[..2]), "121 and 122");
        assert_eq!(enumerate(&passes), "121, 122 and 123");
    }

    #[test]
    fn control_characters_in_names_are_escaped() {
        assert_eq!(escape("It's OLMoE-1B \"7B\""), "It's OLMoE-1B \"7B\"");
        assert_eq!(escape("a\x1b[31mb\u{9b}0m"), "a\\u{1b}[31mb\\u{9b}0m");
        assert_eq!(
            escape("left\u{202e}right\u{200b}"),
            "left\\u{202e}right\\u{200b}"
        );
    }
}
