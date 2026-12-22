//! A compact name for a position, for use in hash tables.

use crate::{Position, Side, Square};

/// Names a position up to symmetry: positions of the same variant have equal
/// keys exactly when a symmetry of the board carries one to the other and the
/// same side is to move.
///
/// Packs the [canonical form](Position::canonical) into 51 bits: from the
/// lowest, the second player's pieces, the first player's, and the side to
/// move. The rules are left out, so keys from different variants must not be
/// mixed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PositionKey(u64);

impl PositionKey {
    /// The number of bits in a key.
    pub const BITS: usize = 2 * Square::COUNT + 1;

    /// The key of `position`.
    #[inline]
    pub fn new(position: &Position) -> Self {
        Self::from_canonical(&position.canonical())
    }

    /// The key of a position that is already in canonical form, which saves
    /// finding it again. For any other position the result is meaningless;
    /// debug builds check this and panic.
    #[inline]
    pub fn from_canonical(canonical: &Position) -> Self {
        debug_assert_eq!(*canonical, canonical.canonical());
        let first = u64::from(canonical.pieces(Side::First).bits());
        let second = u64::from(canonical.pieces(Side::Second).bits());
        let to_move = canonical.to_move() as u64;
        Self(((to_move << Square::COUNT | first) << Square::COUNT) | second)
    }

    /// Where to look for the key in a hash table with `2.pow(slot_bits)` slots.
    /// `slot_bits` is from 1 to 63. Different keys can have the same slot, so a
    /// table has to store the key too, and compare it.
    #[inline]
    pub const fn slot(self, slot_bits: u32) -> usize {
        // Fibonacci hashing: multiplying by 2^64 divided by the golden ratio
        // spreads the key over the high bits, which pick the slot. In the solver's
        // table this spreads positions as evenly as random numbers would, and the
        // general-purpose hash functions we tried were not faster.
        const MULTIPLIER: u64 = 0x9e37_79b9_7f4a_7c15;
        (self.0.wrapping_mul(MULTIPLIER) >> (u64::BITS - slot_bits)) as usize
    }

    /// The 51 bits of the key.
    #[inline]
    pub const fn bits(self) -> u64 {
        self.0
    }

    /// The key with these bits. Bits past the 51st are ignored.
    #[inline]
    pub const fn from_bits(bits: u64) -> Self {
        Self(bits & ((1 << Self::BITS) - 1))
    }
}

#[cfg(test)]
mod tests {
    use crate::{Move, Rules};

    use super::*;

    fn key_after<S: AsRef<str>>(rules: Rules, moves: &[S]) -> PositionKey {
        let mut position = Position::new(rules);
        for mv in moves {
            position.play(mv.as_ref().parse().unwrap()).unwrap();
        }
        PositionKey::new(&position)
    }

    /// The start of a game that no symmetry of either board leaves as it is.
    const MOVES: [&str; 4] = ["b1", "d2", "a3", "d4"];

    /// A symmetry of the board, as steps to carry out in this order. It is worked
    /// out from the names of the squares, to be independent of the code under test.
    #[derive(Clone, Copy, Debug, Default)]
    struct Image {
        is_mirrored: bool,
        quarter_turns: u8,
        columns_right: u8,
        rows_up: u8,
    }

    impl Image {
        /// Where this takes the square with this name.
        fn of(self, square: &str) -> String {
            let &[col, row] = square.as_bytes() else {
                panic!("{square} is not a square");
            };
            let (mut col, mut row) = (col - b'a', row - b'1');
            if self.is_mirrored {
                col = 4 - col;
            }
            for _ in 0..self.quarter_turns {
                (col, row) = (row, 4 - col);
            }
            col = (col + self.columns_right) % 5;
            row = (row + self.rows_up) % 5;
            format!("{}{}", char::from(b'a' + col), char::from(b'1' + row))
        }
    }

    /// Checks that `MOVES` and its image lead to positions with the same key.
    fn check_shares_key(rules: Rules, image: Image) {
        let moves = MOVES.map(|square| image.of(square));
        assert_eq!(
            key_after(rules, &moves),
            key_after(rules, &MOVES),
            "{image:?} gives {moves:?}"
        );
    }

    #[test]
    fn rotated_positions_share_a_key() {
        for rules in [Rules::BRITISH_SQUARES, Rules::BRITISH_DONUTS] {
            for quarter_turns in 1..4 {
                let image = Image {
                    quarter_turns,
                    ..Image::default()
                };
                check_shares_key(rules, image);
            }
        }
    }

    #[test]
    fn mirrored_positions_share_a_key() {
        for rules in [Rules::BRITISH_SQUARES, Rules::BRITISH_DONUTS] {
            // With the turns, these are the reflections in all four axes.
            for quarter_turns in 0..4 {
                let image = Image {
                    is_mirrored: true,
                    quarter_turns,
                    ..Image::default()
                };
                check_shares_key(rules, image);
            }
        }
    }

    #[test]
    fn shifted_positions_share_a_key_on_the_torus() {
        for columns_right in 0..5 {
            for rows_up in 0..5 {
                let image = Image {
                    columns_right,
                    rows_up,
                    ..Image::default()
                };
                check_shares_key(Rules::BRITISH_DONUTS, image);
            }
        }
    }

    #[test]
    fn turned_and_shifted_positions_share_a_key_on_the_torus() {
        for is_mirrored in [false, true] {
            for quarter_turns in 0..4 {
                for shift in 0..25 {
                    let image = Image {
                        is_mirrored,
                        quarter_turns,
                        columns_right: shift % 5,
                        rows_up: shift / 5,
                    };
                    check_shares_key(Rules::BRITISH_DONUTS, image);
                }
            }
        }
    }

    #[test]
    fn a_shifted_position_has_another_key_on_the_plane() {
        let rules = Rules::BRITISH_SQUARES;
        assert_ne!(
            key_after(rules, &["b1", "d2"]),
            key_after(rules, &["c1", "e2"])
        );
    }

    #[test]
    fn openings_on_different_kinds_of_square_have_different_keys() {
        let rules = Rules::BRITISH_SQUARES;
        assert_ne!(key_after(rules, &["a1"]), key_after(rules, &["b1"]));
    }

    #[test]
    fn exchanging_the_players_pieces_changes_the_key() {
        for rules in [Rules::BRITISH_SQUARES, Rules::BRITISH_DONUTS] {
            // O's two pieces touch and X's do not, so no symmetry exchanges them.
            assert_ne!(
                key_after(rules, &["a1", "c3", "e2", "c4"]),
                key_after(rules, &["c4", "a1", "c3", "e2"])
            );
        }
    }

    #[test]
    fn the_side_to_move_is_part_of_the_key() {
        // This game leaves the second player stuck, and passing changes nothing but the side to move.
        let mut position = Position::new(Rules::BRITISH_SQUARES);
        while let Some(square) = position.legal_placements().iter().next() {
            position.play(Move::Place(square)).unwrap();
        }
        let before = PositionKey::new(&position);
        position.play(Move::Pass).unwrap();
        assert_ne!(PositionKey::new(&position), before);
    }
}
