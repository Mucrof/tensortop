//! Colors of the map, which show where the bytes are.

use ratatui::style::{Color, Style};

use crate::ColorSupport;
use crate::frame_data::UsageSource;

/// Location of bytes, as far as the colors distinguish it.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub(crate) enum DataLocation {
    /// In RAM, in the page cache of the model file.
    File,
    /// In RAM, in a repacked or plain copy.
    Copy,
    /// In a GPU buffer.
    Gpu,
    /// In RAM, and read from disk in this pass or, without a pass, in the last second.
    Disk,
    NotInRam,
    Unknown,
}

impl DataLocation {
    /// Returns the shade of this location's color if the brightness doesn't show usage.
    pub(crate) fn default_brightness(self) -> Brightness {
        match self {
            // A bright gray would stand out more than the colors.
            DataLocation::NotInRam => Brightness::Normal,
            _ => Brightness::Bright,
        }
    }
}

/// Brightness of a color. In cells without room for a symbol, it shows when something was used.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum Brightness {
    Bright,
    Normal,
    Dim,
}

/// The color of a location, in several shades, and its description.
pub(crate) struct LocationColor {
    pub location: DataLocation,
    /// Bright, normal and dim, each as RGB and as the closest of the 256 terminal colors.
    shades: [([u8; 3], u8); 3],
    ansi: Color,
    /// Description for the legend and the help page, and a shorter one in case it doesn't fit.
    descriptions: [&'static str; 2],
}

impl LocationColor {
    /// Returns the long and the short description. Without a pass, disk reads are counted per
    /// second.
    pub(crate) fn descriptions(&self, source: UsageSource) -> [&'static str; 2] {
        match self.location {
            DataLocation::Disk if source != UsageSource::Pass => {
                ["read from disk in the last second", "from disk"]
            }
            _ => self.descriptions,
        }
    }
}

pub(crate) const LOCATION_COLORS: [LocationColor; 6] = [
    LocationColor {
        location: DataLocation::File,
        shades: [
            ([0x53, 0x91, 0xf4], 69),
            ([0x29, 0x60, 0xce], 26),
            ([0x05, 0x49, 0x82], 24),
        ],
        ansi: Color::LightBlue,
        descriptions: ["in RAM, from the file", "file"],
    },
    LocationColor {
        location: DataLocation::Copy,
        shades: [
            ([0xca, 0xa2, 0xff], 183),
            ([0x97, 0x71, 0xda], 104),
            ([0x6c, 0x39, 0xb4], 55),
        ],
        ansi: Color::LightMagenta,
        descriptions: ["in RAM, copied", "copy"],
    },
    LocationColor {
        location: DataLocation::Gpu,
        shades: [
            ([0x63, 0xe2, 0x8d], 78),
            ([0x42, 0xab, 0x6a], 35),
            ([0x1d, 0x73, 0x4d], 29),
        ],
        ansi: Color::Green,
        descriptions: ["in GPU memory", "GPU"],
    },
    LocationColor {
        location: DataLocation::Disk,
        shades: [
            ([0xf7, 0x91, 0x25], 208),
            ([0xba, 0x68, 0x11], 130),
            ([0x78, 0x3c, 0x01], 88),
        ],
        ansi: Color::LightYellow,
        descriptions: ["read from disk in this pass", "from disk"],
    },
    LocationColor {
        location: DataLocation::NotInRam,
        shades: [
            ([0x9c, 0x9e, 0xa1], 247),
            ([0x5c, 0x5e, 0x61], 59),
            ([0x2a, 0x2c, 0x2f], 234),
        ],
        ansi: Color::DarkGray,
        descriptions: ["not in RAM", "not in RAM"],
    },
    LocationColor {
        location: DataLocation::Unknown,
        shades: [
            ([0xff, 0xff, 0xff], 231),
            ([0xd1, 0xd1, 0xd1], 252),
            ([0x95, 0x95, 0x95], 246),
        ],
        ansi: Color::Reset,
        descriptions: ["location unknown", "location unknown"],
    },
];

/// Returns the color of a symbol. For an unknown location, this is the terminal's default color.
pub(crate) fn symbol_color(
    location: DataLocation,
    light: Brightness,
    colors: ColorSupport,
) -> Color {
    match location {
        DataLocation::Unknown => Color::Reset,
        _ => cell_color(location, light, colors),
    }
}

/// Returns the style of a word that names a location. Such words explain the colors of the map
/// where there is no room for a legend. Without colors they look like the text next to them, whose
/// style is `default`.
pub(crate) fn text_style(location: DataLocation, colors: ColorSupport, default: Style) -> Style {
    match (location, colors) {
        (DataLocation::Unknown, _) | (_, ColorSupport::None) => default,
        _ => Style::new().fg(cell_color(location, Brightness::Bright, colors)),
    }
}

/// Returns the color of a cell without a symbol. Unknown locations have a gray of their own here,
/// because the terminal's default color isn't the same for text and background, and half-height
/// cells use both.
pub(crate) fn cell_color(
    location: DataLocation,
    brightness: Brightness,
    colors: ColorSupport,
) -> Color {
    let Some(entry) = LOCATION_COLORS
        .iter()
        .find(|entry| entry.location == location)
    else {
        return Color::Reset;
    };
    let [bright, normal, dim] = entry.shades;
    let ([red, green, blue], indexed) = match brightness {
        Brightness::Bright => bright,
        Brightness::Normal => normal,
        Brightness::Dim => dim,
    };
    match colors {
        ColorSupport::Full => Color::Rgb(red, green, blue),
        ColorSupport::Ansi256 => Color::Indexed(indexed),
        ColorSupport::Ansi16 => entry.ansi,
        ColorSupport::None => Color::Reset,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Matrices that simulate color blindness on linear RGB, each for one completely missing type
    /// of cone. From Machado, Oliveira and Fernandes, "A Physiologically-based Model for Simulation
    /// of Color Vision Deficiency", 2009.
    const COLOR_BLINDNESS: [(&str, [[f64; 3]; 3]); 4] = [
        (
            "all colors",
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        ),
        (
            "no red",
            [
                [0.152286, 1.052583, -0.204868],
                [0.114503, 0.786281, 0.099216],
                [-0.003882, -0.048116, 1.051998],
            ],
        ),
        (
            "no green",
            [
                [0.367322, 0.860646, -0.227968],
                [0.280085, 0.672501, 0.047413],
                [-0.011820, 0.042940, 0.968881],
            ],
        ),
        (
            "no blue",
            [
                [1.255528, -0.076749, -0.178779],
                [-0.078411, 0.930809, 0.147602],
                [0.004733, 0.691367, 0.303900],
            ],
        ),
    ];

    fn multiply(matrix: &[[f64; 3]; 3], vector: [f64; 3]) -> [f64; 3] {
        matrix.map(|row| row.iter().zip(vector).map(|(m, v)| m * v).sum())
    }

    /// Converts a color, as seen with this type of vision, to OKLab. Distances in this color space
    /// roughly match the differences that people perceive. From Björn Ottosson, "A perceptual color
    /// space for image processing", 2020.
    fn to_oklab(rgb: [u8; 3], matrix: &[[f64; 3]; 3]) -> [f64; 3] {
        let light = rgb.map(|part| {
            let part = f64::from(part) / 255.0;
            if part <= 0.04045 {
                part / 12.92
            } else {
                ((part + 0.055) / 1.055).powf(2.4)
            }
        });
        let light = multiply(matrix, light).map(|part| part.clamp(0.0, 1.0));
        let receptors = multiply(
            &[
                [0.4122214708, 0.5363325363, 0.0514459929],
                [0.2119034982, 0.6806995451, 0.1073969566],
                [0.0883024619, 0.2817188376, 0.6299787005],
            ],
            light,
        );
        multiply(
            &[
                [0.2104542553, 0.7936177850, -0.0040720468],
                [1.9779984951, -2.4285922050, 0.4505937099],
                [0.0259040371, 0.7827717662, -0.8086757660],
            ],
            receptors.map(f64::cbrt),
        )
    }

    fn distance(a: [u8; 3], b: [u8; 3], matrix: &[[f64; 3]; 3]) -> f64 {
        let (a, b) = (to_oklab(a, matrix), to_oklab(b, matrix));
        let squares = a.iter().zip(b).map(|(a, b)| (a - b).powi(2));
        100.0 * squares.sum::<f64>().sqrt()
    }

    /// Returns the RGB value of a color from the xterm palette. `number` is at least 16.
    fn xterm_color(number: u8) -> [u8; 3] {
        if number >= 232 {
            return [8 + 10 * (number - 232); 3];
        }
        let steps = [0, 95, 135, 175, 215, 255];
        let number = usize::from(number - 16);
        [number / 36, number / 6 % 6, number % 6].map(|step| steps[step])
    }

    type Shades = [[u8; 3]; 3];

    fn both_depths() -> [(&'static str, Vec<(DataLocation, Shades)>); 2] {
        let full = LOCATION_COLORS
            .iter()
            .map(|p| (p.location, p.shades.map(|(rgb, _)| rgb)));
        let darker = LOCATION_COLORS
            .iter()
            .map(|p| (p.location, p.shades.map(|(_, number)| xterm_color(number))));
        [("24 bit", full.collect()), ("256", darker.collect())]
    }

    #[test]
    fn location_colors_are_distinguishable_with_color_blindness() {
        for (depth, locations) in both_depths() {
            for light in 0..3 {
                for (i, (a, shades_a)) in locations.iter().enumerate() {
                    for (b, shades_b) in &locations[i + 1..] {
                        for (subject, matrix) in &COLOR_BLINDNESS {
                            let least = if *subject == "all colors" { 15.0 } else { 8.0 };
                            let distance = distance(shades_a[light], shades_b[light], matrix);
                            assert!(
                                distance >= least,
                                "{depth}, {a:?} and {b:?}, shade {light}, {subject}: {distance:.1}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn shades_of_a_location_are_distinguishable() {
        for (depth, locations) in both_depths() {
            for (location, [bright, normal, dim]) in locations {
                for (subject, matrix) in &COLOR_BLINDNESS {
                    let steps = [
                        distance(bright, normal, matrix),
                        distance(normal, dim, matrix),
                    ];
                    assert!(
                        steps.iter().all(|step| *step >= 7.0),
                        "{depth}, {location:?}, {subject}: {steps:.1?}"
                    );
                    let [bright, normal, dim] =
                        [bright, normal, dim].map(|c| to_oklab(c, matrix)[0]);
                    assert!(
                        bright > normal && normal > dim,
                        "{depth}, {location:?}, {subject}"
                    );
                }
            }
        }
    }

    #[test]
    fn color_blindness_check_detects_similar_colors() {
        // A red and a green that are hard to distinguish without green cones.
        let (red, green) = ([0xb0, 0x50, 0x30], [0x70, 0x78, 0x20]);
        assert!(distance(red, green, &COLOR_BLINDNESS[0].1) > 15.0);
        assert!(distance(red, green, &COLOR_BLINDNESS[2].1) < 8.0);
    }

    #[test]
    fn every_location_has_its_own_color_in_16_color_mode() {
        let mut names: Vec<Color> = LOCATION_COLORS.iter().map(|entry| entry.ansi).collect();
        names.sort_by_key(|color| format!("{color:?}"));
        names.dedup();
        assert_eq!(names.len(), LOCATION_COLORS.len());
    }
}
