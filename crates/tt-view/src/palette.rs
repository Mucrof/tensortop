//! The colours of the map. They say where bytes are.

use ratatui::style::{Color, Style};

use crate::Colours;

/// Where bytes are, as far as a colour says it.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub(crate) enum Place {
    /// In RAM, from the model file.
    File,
    /// In RAM, in a converted or plain copy.
    Copy,
    /// In a buffer of the GPU.
    Gpu,
    /// In RAM, and read from the disk in this pass.
    Disk,
    NotInRam,
    Unknown,
}

/// How much something stands out. Where there is no room for a sign, this says when it was used.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum Light {
    Bright,
    Normal,
    Dim,
}

/// Everything about the colour of a place.
pub(crate) struct Paint {
    pub place: Place,
    /// Bright, normal and dim: red, green and blue, then the nearest of the 256 colours.
    shades: [([u8; 3], u8); 3],
    of_16: Color,
    /// For the legend and the help, and in fewer letters when there are many places.
    pub words: [&'static str; 2],
}

pub(crate) const PAINTS: [Paint; 6] = [
    Paint {
        place: Place::File,
        shades: [
            ([0x53, 0x91, 0xf4], 69),
            ([0x29, 0x60, 0xce], 26),
            ([0x05, 0x49, 0x82], 24),
        ],
        of_16: Color::LightBlue,
        words: ["in RAM, from the file", "file"],
    },
    Paint {
        place: Place::Copy,
        shades: [
            ([0xca, 0xa2, 0xff], 183),
            ([0x97, 0x71, 0xda], 104),
            ([0x6c, 0x39, 0xb4], 55),
        ],
        of_16: Color::LightMagenta,
        words: ["in RAM, a copy", "copy"],
    },
    Paint {
        place: Place::Gpu,
        shades: [
            ([0x63, 0xe2, 0x8d], 78),
            ([0x42, 0xab, 0x6a], 35),
            ([0x1d, 0x73, 0x4d], 29),
        ],
        of_16: Color::Green,
        words: ["in the GPU's memory", "GPU"],
    },
    Paint {
        place: Place::Disk,
        shades: [
            ([0xf7, 0x91, 0x25], 208),
            ([0xba, 0x68, 0x11], 130),
            ([0x78, 0x3c, 0x01], 88),
        ],
        of_16: Color::LightYellow,
        words: ["from the disk in this pass", "from disk"],
    },
    Paint {
        place: Place::NotInRam,
        shades: [
            ([0x9c, 0x9e, 0xa1], 247),
            ([0x5c, 0x5e, 0x61], 59),
            ([0x2a, 0x2c, 0x2f], 234),
        ],
        of_16: Color::DarkGray,
        words: ["not in RAM", "not in RAM"],
    },
    Paint {
        place: Place::Unknown,
        shades: [
            ([0xff, 0xff, 0xff], 231),
            ([0xd1, 0xd1, 0xd1], 252),
            ([0x95, 0x95, 0x95], 246),
        ],
        of_16: Color::Reset,
        words: ["place not known", "place not known"],
    },
];

/// The colour of a sign. What is not known has the terminal's own colour.
pub(crate) fn of_sign(place: Place, light: Light, colours: Colours) -> Color {
    match place {
        Place::Unknown => Color::Reset,
        _ => shade(place, light, colours),
    }
}

/// The style of a word that names a place. Such words explain the colours of the map where there is
/// no room for a legend. Without colours they look like the words beside them.
pub(crate) fn of_word(place: Place, colours: Colours, beside: Style) -> Style {
    match (place, colours) {
        (Place::Unknown, _) | (_, Colours::None) => beside,
        _ => Style::new().fg(shade(place, Light::Bright, colours)),
    }
}

/// The colour of a cell without a sign. The terminal's own colour is one for text and another for
/// what lies behind it, so what is not known has a grey of its own here.
pub(crate) fn shade(place: Place, light: Light, colours: Colours) -> Color {
    let Some(paint) = PAINTS.iter().find(|paint| paint.place == place) else {
        return Color::Reset;
    };
    let [bright, normal, dim] = paint.shades;
    let ([red, green, blue], of_256) = match light {
        Light::Bright => bright,
        Light::Normal => normal,
        Light::Dim => dim,
    };
    match colours {
        Colours::Full => Color::Rgb(red, green, blue),
        Colours::Of256 => Color::Indexed(of_256),
        Colours::Of16 => paint.of_16,
        Colours::None => Color::Reset,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// How people see who lack one kind of the three receptors: from red, green and blue light to
    /// what they see of it. Machado, Oliveira and Fernandes, "A Physiologically-based Model for
    /// Simulation of Color Vision Deficiency", 2009, for a complete lack.
    const EYES: [(&str, [[f64; 3]; 3]); 4] = [
        (
            "all colours",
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

    fn times(matrix: &[[f64; 3]; 3], vector: [f64; 3]) -> [f64; 3] {
        matrix.map(|row| row.iter().zip(vector).map(|(m, v)| m * v).sum())
    }

    /// A colour as somebody sees it, in the space OKLab: distances there are about as large as the
    /// differences that people see. Björn Ottosson, "A perceptual color space for image
    /// processing", 2020.
    fn seen(rgb: [u8; 3], eyes: &[[f64; 3]; 3]) -> [f64; 3] {
        let light = rgb.map(|part| {
            let part = f64::from(part) / 255.0;
            if part <= 0.04045 {
                part / 12.92
            } else {
                ((part + 0.055) / 1.055).powf(2.4)
            }
        });
        let light = times(eyes, light).map(|part| part.clamp(0.0, 1.0));
        let receptors = times(
            &[
                [0.4122214708, 0.5363325363, 0.0514459929],
                [0.2119034982, 0.6806995451, 0.1073969566],
                [0.0883024619, 0.2817188376, 0.6299787005],
            ],
            light,
        );
        times(
            &[
                [0.2104542553, 0.7936177850, -0.0040720468],
                [1.9779984951, -2.4285922050, 0.4505937099],
                [0.0259040371, 0.7827717662, -0.8086757660],
            ],
            receptors.map(f64::cbrt),
        )
    }

    fn distance(a: [u8; 3], b: [u8; 3], eyes: &[[f64; 3]; 3]) -> f64 {
        let (a, b) = (seen(a, eyes), seen(b, eyes));
        let squares = a.iter().zip(b).map(|(a, b)| (a - b).powi(2));
        100.0 * squares.sum::<f64>().sqrt()
    }

    /// The colour behind one of the numbers from 16 to 255, as xterm defined them.
    fn of_256(number: u8) -> [u8; 3] {
        if number >= 232 {
            return [8 + 10 * (number - 232); 3];
        }
        let steps = [0, 95, 135, 175, 215, 255];
        let number = usize::from(number - 16);
        [number / 36, number / 6 % 6, number % 6].map(|step| steps[step])
    }

    type Shades = [[u8; 3]; 3];

    fn both_depths() -> [(&'static str, Vec<(Place, Shades)>); 2] {
        let full = PAINTS
            .iter()
            .map(|p| (p.place, p.shades.map(|(rgb, _)| rgb)));
        let less = PAINTS
            .iter()
            .map(|p| (p.place, p.shades.map(|(_, no)| of_256(no))));
        [("24 bit", full.collect()), ("256", less.collect())]
    }

    #[test]
    fn places_can_be_told_apart_by_people_who_do_not_see_all_colours() {
        for (depth, places) in both_depths() {
            for light in 0..3 {
                for (i, (a, shades_a)) in places.iter().enumerate() {
                    for (b, shades_b) in &places[i + 1..] {
                        for (who, eyes) in &EYES {
                            let least = if *who == "all colours" { 15.0 } else { 8.0 };
                            let distance = distance(shades_a[light], shades_b[light], eyes);
                            assert!(
                                distance >= least,
                                "{depth}, {a:?} and {b:?}, shade {light}, {who}: {distance:.1}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn the_brightness_of_a_place_can_be_told_apart_as_well() {
        for (depth, places) in both_depths() {
            for (place, [bright, normal, dim]) in places {
                for (who, eyes) in &EYES {
                    let steps = [distance(bright, normal, eyes), distance(normal, dim, eyes)];
                    assert!(
                        steps.iter().all(|step| *step >= 7.0),
                        "{depth}, {place:?}, {who}: {steps:.1?}"
                    );
                    let [bright, normal, dim] = [bright, normal, dim].map(|c| seen(c, eyes)[0]);
                    assert!(bright > normal && normal > dim, "{depth}, {place:?}, {who}");
                }
            }
        }
    }

    #[test]
    fn the_test_for_colour_blindness_notices_colours_that_look_the_same() {
        // A red and a green that somebody without the receptors for green cannot tell apart.
        let (red, green) = ([0xb0, 0x50, 0x30], [0x70, 0x78, 0x20]);
        assert!(distance(red, green, &EYES[0].1) > 15.0);
        assert!(distance(red, green, &EYES[2].1) < 8.0);
    }

    #[test]
    fn sixteen_colours_have_one_for_every_place() {
        let mut names: Vec<Color> = PAINTS.iter().map(|paint| paint.of_16).collect();
        names.sort_by_key(|colour| format!("{colour:?}"));
        names.dedup();
        assert_eq!(names.len(), PAINTS.len());
    }
}
