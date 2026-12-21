//! Both players' pieces in one integer, so that finding the canonical form can
//! reflect and compare them together.

use crate::symmetry::PlaneSymmetry;
use crate::{Bitboard, Square};

/// Both players' pieces packed into a `u64`: the second player's
/// [`Bitboard::bits`] in the low 25 bits, and the first player's in the 25 above
/// them.
///
/// Pairs are ordered as integers, so by the first player's pieces and then by
/// the second's. The canonical form is the smallest image in this order on the
/// flat board, and on the torus the smallest that has an anchor in the center.
///
/// The masks and distances below rely on the layout of [`Square`]'s index, five
/// bits to a row starting at `a1`; tests compare them with the definition of the
/// symmetries, which goes through `Square`.
///
/// Each reflection moves groups of squares that travel the same distance with
/// one mask and one bit shift, in both boards at once. That beats looking the
/// images up in a table, as [`PlaneSymmetry::apply`] does, when all eight images
/// of a position are needed, because they share most of the work: see
/// [`BoardPair::smallest_plane_image`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct BoardPair(u64);

impl BoardPair {
    #[inline]
    pub(crate) const fn new(first: Bitboard, second: Bitboard) -> Self {
        Self((first.bits() as u64) << Square::COUNT | second.bits() as u64)
    }

    /// The smallest of the images under the eight plane symmetries, and a
    /// symmetry that gives it.
    #[inline]
    pub(crate) fn smallest_plane_image(self) -> (Self, PlaneSymmetry) {
        let transposed = self.transpose();
        let mirrored = self.mirror_columns();
        let transposed_mirrored = transposed.mirror_columns();
        // In the order of `PlaneSymmetry::ALL`.
        let images = [
            self,
            transposed_mirrored,
            mirrored.mirror_rows(),
            transposed.mirror_rows(),
            mirrored,
            self.mirror_rows(),
            transposed,
            transposed_mirrored.mirror_rows(),
        ];
        let mut best = (images[0], 0);
        for (index, &image) in images.iter().enumerate() {
            if image < best.0 {
                best = (image, index);
            }
        }
        (best.0, PlaneSymmetry::ALL[best.1])
    }

    /// The first player's pieces and the second's.
    #[inline]
    pub(crate) const fn boards(self) -> [Bitboard; 2] {
        [
            Bitboard::from_bits((self.0 >> Square::COUNT) as u32),
            Bitboard::from_bits(self.0 as u32),
        ]
    }

    /// Swaps columns `a` and `e`, and `b` and `d`.
    #[inline]
    const fn mirror_columns(self) -> Self {
        const A: u64 = in_both_boards(0b00001_00001_00001_00001_00001);
        const B: u64 = A << 1;
        const C: u64 = A << 2;
        // Columns `a` and `e` are 4 bits apart, and `b` and `d` are 2 bits apart.
        Self(self.swap(A, 4) | self.swap(B, 2) | self.0 & C)
    }

    /// Swaps rows 1 and 5, and 2 and 4.
    #[inline]
    const fn mirror_rows(self) -> Self {
        const ROW_1: u64 = in_both_boards(0b11111);
        const ROW_2: u64 = ROW_1 << 5;
        const ROW_3: u64 = ROW_1 << 10;
        // Rows 1 and 5 are 20 bits apart, and 2 and 4 are 10 bits apart.
        Self(self.swap(ROW_1, 20) | self.swap(ROW_2, 10) | self.0 & ROW_3)
    }

    /// Swaps each square's column and row.
    #[inline]
    const fn transpose(self) -> Self {
        // The squares whose column number is their row number plus 0, 1, ...
        const DIAGONAL_0: u64 = in_both_boards(0b10000_01000_00100_00010_00001);
        const DIAGONAL_1: u64 = in_both_boards(0b00000_10000_01000_00100_00010);
        const DIAGONAL_2: u64 = in_both_boards(0b00000_00000_10000_01000_00100);
        const DIAGONAL_3: u64 = in_both_boards(0b00000_00000_00000_10000_01000);
        const DIAGONAL_4: u64 = in_both_boards(0b00000_00000_00000_00000_10000);
        // A square `n` columns to the right of the `a1`-`e5` diagonal is `4 * n`
        // bits below its image, so each of these diagonals moves as one.
        Self(
            self.0 & DIAGONAL_0
                | self.swap(DIAGONAL_1, 4)
                | self.swap(DIAGONAL_2, 8)
                | self.swap(DIAGONAL_3, 12)
                | self.swap(DIAGONAL_4, 16),
        )
    }

    /// The pieces on the squares of `low` and on those `distance` bits above
    /// them, with the two groups swapped. All other bits are zero.
    #[inline]
    const fn swap(self, low: u64, distance: u32) -> u64 {
        (self.0 & low) << distance | (self.0 >> distance) & low
    }
}

const fn in_both_boards(board: u64) -> u64 {
    board << Square::COUNT | board
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    /// Any set of squares. The two players' sets may overlap, which no game
    /// reaches but the bit tricks should not mind.
    fn any_bitboard() -> impl Strategy<Value = Bitboard> {
        prop::collection::vec(
            prop::sample::select(Square::all().collect::<Vec<_>>()),
            0..25,
        )
        .prop_map(Bitboard::from_squares)
    }

    proptest! {
        #[test]
        fn reflections_agree_with_the_plane_symmetries(
            first in any_bitboard(),
            second in any_bitboard(),
        ) {
            let pair = BoardPair::new(first, second);
            for (image, symmetry) in [
                (pair.mirror_columns(), PlaneSymmetry::MirrorColumns),
                (pair.mirror_rows(), PlaneSymmetry::MirrorRows),
                (pair.transpose(), PlaneSymmetry::Transpose),
            ] {
                let expected = BoardPair::new(symmetry.apply(first), symmetry.apply(second));
                prop_assert_eq!(image, expected, "{:?}", symmetry);
            }
        }

        #[test]
        fn the_smallest_plane_image_is_the_least_of_all_eight(
            first in any_bitboard(),
            second in any_bitboard(),
        ) {
            let image = |symmetry: PlaneSymmetry| {
                BoardPair::new(symmetry.apply(first), symmetry.apply(second))
            };
            let (smallest, symmetry) = BoardPair::new(first, second).smallest_plane_image();
            prop_assert_eq!(Some(smallest), PlaneSymmetry::ALL.map(image).into_iter().min());
            prop_assert_eq!(image(symmetry), smallest);
        }

        #[test]
        fn boards_gives_back_the_packed_boards(first in any_bitboard(), second in any_bitboard()) {
            prop_assert_eq!(BoardPair::new(first, second).boards(), [first, second]);
        }
    }

    #[test]
    fn pairs_are_ordered_by_the_first_players_pieces_before_the_seconds() {
        let set = |name: &str| Bitboard::from_square(name.parse().unwrap());
        let low = BoardPair::new(set("a1"), set("e5"));
        let high = BoardPair::new(set("b1"), set("a1"));
        assert!(low < high);
    }
}
