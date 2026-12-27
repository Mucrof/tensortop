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
        return format!("{} {}", bytes / unit, name_of(unit));
    }
    in_unit(bytes, unit)
}

/// Formats a size with the unit that suits `whole`, so that the two are easy to compare. A size
/// that is too small for this unit gets its own, because `0.00 GiB` would look like zero.
pub(crate) fn like(bytes: u64, whole: u64) -> String {
    let unit = unit_of(whole);
    in_unit(
        bytes,
        if bytes < unit / 20 {
            unit_of(bytes)
        } else {
            unit
        },
    )
}

/// Formats a size and its percentage of `whole`: `0.69 GiB 18 %`.
pub(crate) fn part(bytes: u64, whole: u64) -> String {
    match bytes {
        0 => "0".to_owned(),
        _ => format!("{} {}", like(bytes, whole), percent(bytes, whole)),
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

fn name_of(unit: u64) -> &'static str {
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
            name_of(unit)
        ),
    }
}

/// Returns 2^`power` bytes as a number and a unit, such as `64` and `MiB`.
pub(crate) fn power_of_two(power: u32) -> (u64, &'static str) {
    const UNITS: [&str; 7] = ["B", "KiB", "MiB", "GiB", "TiB", "PiB", "EiB"];
    let unit = usize::try_from(power / 10).unwrap_or(usize::MAX);
    (1 << (power % 10), UNITS.get(unit).copied().unwrap_or("EiB"))
}

/// Formats a percentage. Only an exact zero is shown as `0 %`, and only the whole as `100 %`.
pub(crate) fn percent(part: u64, whole: u64) -> String {
    if part == 0 || whole == 0 {
        return "0 %".to_owned();
    }
    if part >= whole {
        return "100 %".to_owned();
    }
    match rounded(part.into(), whole.into(), 1000) {
        0 => "<0.1 %".to_owned(),
        tenths @ (1..10 | 991..1000) => format!("{}.{} %", tenths / 10, tenths % 10),
        1000.. => ">99.9 %".to_owned(),
        _ => format!("{} %", rounded(part.into(), whole.into(), 100)),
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
pub(crate) fn since(ns: u64) -> String {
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
        whole @ 1000.. => Some(count(whole)),
        _ => Some(decimal(in_a_second, ns, 2, 2)),
    }
}

/// `1,842`
pub(crate) fn count(count: u64) -> String {
    let digits = count.to_string();
    let mut text = String::new();
    for (place, digit) in digits.chars().enumerate() {
        if place > 0 && (digits.len() - place).is_multiple_of(3) {
            text.push(',');
        }
        text.push(digit);
    }
    text
}

/// `1 pass`, `1,842 passes`
pub(crate) fn several(number: u64, one: &str, more: &str) -> String {
    format!("{} {}", count(number), if number == 1 { one } else { more })
}

/// `121`, `121 and 122`, `121, 122 and 123`
pub(crate) fn list(items: &[String]) -> String {
    match items {
        [] => String::new(),
        [one] => one.clone(),
        [several @ .., last] => format!("{} and {last}", several.join(", ")),
    }
}

/// Escapes a name that comes from a file or from another process. It may contain control
/// characters, which a terminal would interpret, or characters that change the text direction.
pub(crate) fn plain(name: &str) -> String {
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
    let scaled = |places: u32| rounded(value.into(), unit.into(), 10_u128.pow(places));
    let least = 10_u128.pow(digits.saturating_sub(1));
    let places = (0..decimals)
        .find(|places| scaled(*places) >= least)
        .unwrap_or(decimals);
    let number = scaled(places);
    if places == 0 {
        return number.to_string();
    }
    let one = 10_u128.pow(places);
    let width = usize::try_from(places).unwrap_or(0);
    format!("{}.{:0width$}", number / one, number % one)
}

fn rounded(value: u128, unit: u128, scale: u128) -> u128 {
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
        let whole = 4_213_511_776;
        assert_eq!(part(740_884_480, whole), "0.69 GiB 18 %");
        assert_eq!(part(123 * MIB, whole), "0.12 GiB 3 %");
        assert_eq!(part(5 * MIB, whole), "5.0 MiB 0.1 %");
        assert_eq!(part(0, whole), "0");
        assert_eq!(part(113 * KIB, 2150 * KIB), "0.11 MiB 5 %");
        assert_eq!(part(whole, whole), "3.92 GiB 100 %");
    }

    #[test]
    fn percentages_are_only_0_or_100_if_exact() {
        for (share, whole, text) in [
            (0, 1000, "0 %"),
            (1, 100_000, "<0.1 %"),
            (4, 1000, "0.4 %"),
            (18, 100, "18 %"),
            (995, 1000, "99.5 %"),
            (99_999, 100_000, ">99.9 %"),
            (1000, 1000, "100 %"),
            (0, 0, "0 %"),
        ] {
            assert_eq!(percent(share, whole), text);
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
            assert_eq!(since(seconds * SECOND), text);
        }
    }

    #[test]
    fn counts_and_lists_are_formatted_as_text() {
        assert_eq!(count(943), "943");
        assert_eq!(count(1842), "1,842");
        assert_eq!(count(1_234_567), "1,234,567");
        assert_eq!(several(1, "pass", "passes"), "1 pass");
        assert_eq!(several(1842, "pass", "passes"), "1,842 passes");
        let passes: Vec<String> = (121..=123).map(|n: u32| n.to_string()).collect();
        assert_eq!(list(&passes[..1]), "121");
        assert_eq!(list(&passes[..2]), "121 and 122");
        assert_eq!(list(&passes), "121, 122 and 123");
    }

    #[test]
    fn control_characters_in_names_are_escaped() {
        assert_eq!(plain("It's OLMoE-1B \"7B\""), "It's OLMoE-1B \"7B\"");
        assert_eq!(plain("a\x1b[31mb\u{9b}0m"), "a\\u{1b}[31mb\\u{9b}0m");
        assert_eq!(
            plain("left\u{202e}right\u{200b}"),
            "left\\u{202e}right\\u{200b}"
        );
    }
}
