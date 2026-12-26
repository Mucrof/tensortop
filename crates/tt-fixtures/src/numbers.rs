//! Numbers that look random and are the same in every run.

/// A generator of the kind called SplitMix64.
pub(crate) struct Numbers {
    state: u64,
}

impl Numbers {
    pub(crate) fn new() -> Numbers {
        Numbers { state: 1 }
    }

    pub(crate) fn bytes(&mut self) -> [u8; 8] {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut mixed = self.state;
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (mixed ^ (mixed >> 31)).to_le_bytes()
    }

    pub(crate) fn many_bytes(&mut self, count: usize) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(count + 8);
        while bytes.len() < count {
            bytes.extend(self.bytes());
        }
        bytes.truncate(count);
        bytes
    }

    /// Between -0.1 and 0.1, like the weights of a small model.
    pub(crate) fn weight(&mut self) -> f32 {
        let [low, high, ..] = self.bytes();
        (f32::from(u16::from_le_bytes([low, high])) / 65536.0 - 0.5) * 0.2
    }
}
