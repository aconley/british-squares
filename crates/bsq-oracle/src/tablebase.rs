//! Tablebase files, which hold a [`Solution`] so that it need not be solved
//! again.
//!
//! | Bytes | Content |
//! | --- | --- |
//! | 8 | `BSQTABLE` |
//! | 1 | Format version, [`VERSION`] |
//! | 1 | Topology: 0 for the plane, 1 for the torus |
//! | 8 per position | The entries, sorted by key |
//! | 8 | [`checksum`] of everything before it |
//!
//! All integers are little-endian. The low 51 bits of an entry are the
//! [`PositionKey`], and the top 8 bits the margin before komi, in two's
//! complement. The bits between are zero.

use std::error::Error;
use std::fmt;

use bsq_core::Topology;

use crate::Solution;
use crate::position_map::{PositionKey, PositionMap};

const MAGIC: &[u8; 8] = b"BSQTABLE";

/// Must change whenever the layout of the file does, and also whenever
/// [`Position::canonical`](bsq_core::Position::canonical) picks different
/// representatives, since the keys are made from them.
const VERSION: u8 = 1;

/// Where the margin starts in an entry.
const MARGIN_SHIFT: usize = 56;

/// The error from reading bytes that are not an intact tablebase file of this
/// version. Displays as the reason.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InvalidTablebase {
    reason: &'static str,
}

impl fmt::Display for InvalidTablebase {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.reason)
    }
}

impl Error for InvalidTablebase {}

impl Solution {
    /// The contents of a tablebase file with this solution, for
    /// [`Solution::from_bytes`]. The same solution always gives the same bytes.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut entries: Vec<(PositionKey, i8)> = self.margins.iter().collect();
        entries.sort_unstable_by_key(|(key, _)| key.bits());

        // The magic, version and topology, then the entries and the checksum.
        let mut bytes = Vec::with_capacity(MAGIC.len() + 2 + 8 * (entries.len() + 1));
        bytes.extend(MAGIC);
        bytes.extend([VERSION, topology_code(self.topology)]);
        for (key, margin) in entries {
            let entry = key.bits() | u64::from(margin as u8) << MARGIN_SHIFT;
            bytes.extend(entry.to_le_bytes());
        }
        let sum = checksum(&bytes);
        bytes.extend(sum.to_le_bytes());
        bytes
    }

    /// Reads the contents of a tablebase file written by
    /// [`Solution::to_bytes`].
    ///
    /// Fails if they are something else, come from an incompatible version of
    /// this program, or have been damaged or cut short. The checksum guards
    /// against accidents only, not against a file forged on purpose.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, InvalidTablebase> {
        let invalid = |reason| InvalidTablebase { reason };
        let rest = bytes
            .strip_prefix(MAGIC)
            .ok_or(invalid("not a tablebase file"))?;
        // Checked before the checksum, which another version may do differently.
        if rest.first().is_some_and(|&version| version != VERSION) {
            return Err(invalid(
                "the tablebase was written by another version; solve again",
            ));
        }
        let damaged = invalid("the tablebase is damaged or cut short; solve again");
        let ([_, topology, entries @ ..], sum) = rest.split_last_chunk().ok_or(damaged.clone())?
        else {
            return Err(damaged);
        };
        let (entries, partial_entry) = entries.as_chunks();
        let summed = &bytes[..bytes.len() - sum.len()];
        if !partial_entry.is_empty() || checksum(summed) != u64::from_le_bytes(*sum) {
            return Err(damaged);
        }
        let topology = [Topology::Plane, Topology::Torus]
            .into_iter()
            .find(|&known| topology_code(known) == *topology)
            .ok_or(damaged)?;

        let mut margins = PositionMap::with_capacity(entries.len());
        for &entry in entries {
            let entry = u64::from_le_bytes(entry);
            let margin = (entry >> MARGIN_SHIFT) as i8;
            margins.insert(PositionKey::from_bits(entry), margin);
        }
        Ok(Self { topology, margins })
    }
}

/// The byte that stands for `topology` in a file.
const fn topology_code(topology: Topology) -> u8 {
    match topology {
        Topology::Plane => 0,
        Topology::Torus => 1,
    }
}

/// The 64-bit FNV-1a hash of `bytes`. Every step can be undone, so changing any
/// one byte always changes the result.
fn checksum(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    })
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use bsq_core::{Position, Rules};

    use super::*;
    use crate::solution::solve;

    /// The tablebase of British Donuts, the variant that is quick to solve.
    static DONUTS: LazyLock<Vec<u8>> =
        LazyLock::new(|| Solution::compute(Topology::Torus).to_bytes());

    fn reason_against(bytes: &[u8]) -> &'static str {
        match Solution::from_bytes(bytes) {
            Ok(_) => panic!("the file should be rejected"),
            Err(error) => error.reason,
        }
    }

    #[test]
    fn a_solution_survives_the_round_trip() {
        let solution = Solution::compute(Topology::Torus);
        let read = Solution::from_bytes(&DONUTS).unwrap();
        assert_eq!(read.topology(), Topology::Torus);
        assert_eq!(read.margins.len(), solution.margins.len());
        for (key, margin) in solution.margins.iter() {
            assert_eq!(read.margins.get(key), Some(margin));
        }
    }

    /// If this fails, files written before the change can no longer be read
    /// correctly: increase [`VERSION`] along with the expected value here.
    #[test]
    fn donuts_files_change_only_with_the_version() {
        assert_eq!((VERSION, checksum(&DONUTS)), (1, 0x7a5f_df4f_39dc_17ca));
    }

    /// As above, but only for the positions that can follow five moves, since a
    /// whole British Squares file takes too long.
    #[test]
    fn squares_files_change_only_with_the_version() {
        let mut position = Position::new(Rules::BRITISH_SQUARES);
        for name in ["b2", "d3", "c5", "a4", "e1"] {
            position.play(name.parse().unwrap()).unwrap();
        }
        let mut margins = PositionMap::new();
        solve(&position, &mut margins);
        let topology = Topology::Plane;
        let bytes = Solution { topology, margins }.to_bytes();
        assert_eq!((VERSION, checksum(&bytes)), (1, 0x4bf1_017c_8aca_1a06));
    }

    #[test]
    fn a_file_of_another_kind_is_rejected() {
        for bytes in [&b""[..], b"a text file, not a tablebase"] {
            assert_eq!(reason_against(bytes), "not a tablebase file");
        }
    }

    #[test]
    fn another_version_is_rejected() {
        let mut bytes = DONUTS.clone();
        bytes[8] += 1;
        assert!(reason_against(&bytes).contains("another version"));
    }

    #[test]
    fn a_changed_byte_is_rejected() {
        // The topology, the first and a later entry, and the checksum.
        for index in [9, 10, 5000, DONUTS.len() - 1] {
            let mut bytes = DONUTS.clone();
            bytes[index] ^= 1;
            assert!(reason_against(&bytes).contains("damaged"), "byte {index}");
        }
    }

    #[test]
    fn a_file_cut_short_is_rejected() {
        // Within the header, the checksum missing, and part of an entry missing.
        for len in [8, 9, 10, 17, DONUTS.len() - 8, DONUTS.len() - 1] {
            assert!(
                reason_against(&DONUTS[..len]).contains("cut short"),
                "{len} bytes"
            );
        }
    }

    #[test]
    fn extra_data_is_rejected() {
        let mut bytes = DONUTS.clone();
        bytes.push(0);
        assert!(reason_against(&bytes).contains("damaged"));
    }
}
