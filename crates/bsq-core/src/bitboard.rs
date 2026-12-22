//! A set of squares packed into the low 25 bits of a `u32`.

use std::fmt;
use std::iter::FusedIterator;
use std::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign, Not, Sub, SubAssign};

use crate::Square;

/// A set of squares. Bit `i` is the square with index `i` (see [`Square`]).
///
/// The indexing is row-major: `i = 5 * row + col`, with `row` and `col`
/// counted from zero at `a1`. Consecutive bits run along a row, and moving up
/// one row adds 5. On the board:
///
/// ```text
/// 5  20 21 22 23 24
/// 4  15 16 17 18 19
/// 3  10 11 12 13 14
/// 2   5  6  7  8  9
/// 1   0  1  2  3  4
///     a  b  c  d  e
/// ```
///
/// Bits 25 and above are always zero. A set always takes these 4 bytes, however
/// many squares it holds, so it never allocates or grows.
///
/// The operators are set operations: `|` is union, `&` intersection, `-`
/// difference, and `!` the complement within the board.
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct Bitboard(u32);

impl Bitboard {
    /// No squares.
    pub const EMPTY: Self = Self(0);

    /// Every square on the board.
    pub const FULL: Self = Self((1 << Square::COUNT) - 1);

    /// The set holding only `square`.
    #[inline]
    pub const fn from_square(square: Square) -> Self {
        Self(1 << square.index())
    }

    /// The set holding each of `squares`. Repeats are harmless.
    ///
    /// ```
    /// use bsq_core::{Bitboard, Square};
    ///
    /// let column_a = Bitboard::from_squares(Square::all().filter(|s| s.col() == 0));
    /// assert_eq!(column_a.count(), 5);
    /// ```
    pub fn from_squares(squares: impl IntoIterator<Item = Square>) -> Self {
        let mut board = Self::EMPTY;
        for square in squares {
            board.insert(square);
        }
        board
    }

    /// The squares in column `col`, counted from zero at `a`.
    pub(crate) const fn column(col: usize) -> Self {
        let mut board = Self::EMPTY;
        // `while`, not `for`: `for` loops are not allowed in `const fn`.
        let mut row = 0;
        while row < Square::SIDE {
            board.insert(Square::from_col_row(col, row).unwrap());
            row += 1;
        }
        board
    }

    /// The squares in row `row`, counted from zero at row 1.
    pub(crate) const fn row(row: usize) -> Self {
        let mut board = Self::EMPTY;
        // `while`, not `for`: `for` loops are not allowed in `const fn`.
        let mut col = 0;
        while col < Square::SIDE {
            board.insert(Square::from_col_row(col, row).unwrap());
            col += 1;
        }
        board
    }

    /// The raw 25-bit mask.
    #[inline]
    pub const fn bits(self) -> u32 {
        self.0
    }

    /// The set whose raw mask is the low 25 bits of `bits`. The rest are
    /// ignored.
    #[inline]
    pub(crate) const fn from_bits(bits: u32) -> Self {
        Self(bits & Self::FULL.0)
    }

    /// Whether `square` is in the set.
    #[inline]
    pub const fn contains(self, square: Square) -> bool {
        self.0 & Self::from_square(square).0 != 0
    }

    /// Adds `square`; does nothing if it is already there.
    #[inline]
    pub const fn insert(&mut self, square: Square) {
        self.0 |= Self::from_square(square).0;
    }

    /// Removes `square`; does nothing if it is absent.
    #[inline]
    pub const fn remove(&mut self, square: Square) {
        self.0 &= !Self::from_square(square).0;
    }

    /// Number of squares in the set.
    #[inline]
    pub const fn count(self) -> usize {
        self.0.count_ones() as usize
    }

    /// Whether the set has no squares.
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// The set with every column moved `by` places to the right, where the
    /// rightmost columns wrap around to the left edge: a square in column `c`
    /// (counted from zero at `a`) moves to column `(c + by) % 5`. Rows stay
    /// put. `by` must be less than 5.
    ///
    /// Each row is five consecutive bits, and we want to rotate those five
    /// bits within every row at once. The squares in the leftmost `5 - by`
    /// columns move up `by` bits, which stays inside their row. The squares
    /// in the other `by` columns would overflow into the next row, so instead
    /// they move down `5 - by` bits, to the start of their own row. Two masks
    /// pick out the two groups; shifting each group and combining them rotates
    /// all five rows together.
    ///
    /// ```text
    /// a b c d e     a b c d e
    /// 1 . . 1 .  -> . 1 . . 1     by 1: a moves to b, d to e
    /// . . . . 1     1 . . . .     by 1: e wraps around to a
    /// ```
    #[inline]
    pub(crate) const fn cycle_columns(self, by: usize) -> Self {
        let staying = LEFT_COLUMNS[Square::SIDE - by];
        let wrapping = Self::FULL.0 & !staying;
        Self(((self.0 & staying) << by) | ((self.0 & wrapping) >> (Square::SIDE - by)))
    }

    /// The set with every row moved up `by` places, where the top rows wrap
    /// around to the bottom: a square in row `r` (counted from zero at row 1)
    /// moves to row `(r + by) % 5`. Columns stay put. `by` must be less than
    /// 5.
    ///
    /// A row is five consecutive bits, so moving up `by` rows is moving up
    /// `5 * by` bits; the bits that would fall off the top of the 25-bit
    /// board come back in at the bottom. That is a rotation of the 25 bits.
    #[inline]
    pub(crate) const fn cycle_rows(self, by: usize) -> Self {
        let up = Square::SIDE * by;
        Self(((self.0 << up) | (self.0 >> (Square::COUNT - up))) & Self::FULL.0)
    }

    /// The squares in either set; the `|` operator, usable in `const` code.
    pub(crate) const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Which squares of row `row` (counted from zero at row 1) are in the set,
    /// as a number from 0 to 31: bit `c` is set when column `c` (`a` is 0) of
    /// that row is in the set.
    #[inline]
    pub(crate) const fn row_pattern(self, row: usize) -> usize {
        (self.0 >> (Square::SIDE * row)) as usize & ((1 << Square::SIDE) - 1)
    }

    /// The squares in the set, in index order.
    #[inline]
    pub const fn iter(self) -> SquareIter {
        SquareIter(self)
    }
}

/// `LEFT_COLUMNS[n]` is the squares in the leftmost `n` columns, `a` onward,
/// for `n` from 0 to 5.
///
/// Column `a` has one bit per row, and rows are five bits apart. Multiplying
/// it by the `n` ones `0b11..1` places a copy of those ones in each row; with
/// at most five ones, the copies never overlap or carry into the next row. (A
/// table is a little faster than doing this multiplication each time.)
const LEFT_COLUMNS: [u32; Square::SIDE + 1] = {
    // `while`, not `for`, throughout: `for` loops are not allowed in const
    // contexts.
    let column_a = Bitboard::column(0).0;
    let mut table = [0; Square::SIDE + 1];
    let mut n = 0;
    while n <= Square::SIDE {
        table[n] = ((1 << n) - 1) * column_a;
        n += 1;
    }
    table
};

/// Union.
impl BitOr for Bitboard {
    type Output = Self;

    #[inline]
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

impl BitOrAssign for Bitboard {
    #[inline]
    fn bitor_assign(&mut self, rhs: Self) {
        *self = *self | rhs;
    }
}

/// Intersection.
impl BitAnd for Bitboard {
    type Output = Self;

    #[inline]
    fn bitand(self, rhs: Self) -> Self {
        Self(self.0 & rhs.0)
    }
}

impl BitAndAssign for Bitboard {
    #[inline]
    fn bitand_assign(&mut self, rhs: Self) {
        *self = *self & rhs;
    }
}

/// Difference: the squares in `self` that are not in `rhs`.
impl Sub for Bitboard {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self(self.0 & !rhs.0)
    }
}

impl SubAssign for Bitboard {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}

/// Complement within the board.
impl Not for Bitboard {
    type Output = Self;

    #[inline]
    fn not(self) -> Self {
        Self::FULL - self
    }
}

impl IntoIterator for Bitboard {
    type Item = Square;
    type IntoIter = SquareIter;

    #[inline]
    fn into_iter(self) -> SquareIter {
        self.iter()
    }
}

impl fmt::Debug for Bitboard {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Bitboard")?;
        f.debug_set().entries(self.iter()).finish()
    }
}

/// Iterator over the squares of a [`Bitboard`], lowest index first.
#[derive(Clone, Debug)]
pub struct SquareIter(Bitboard);

impl Iterator for SquareIter {
    type Item = Square;

    #[inline]
    fn next(&mut self) -> Option<Square> {
        // An empty set has 32 trailing zeros, which is off the board.
        let square = Square::from_index(self.0.0.trailing_zeros() as usize)?;
        self.0.remove(square);
        Some(square)
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let len = self.0.count();
        (len, Some(len))
    }
}

impl ExactSizeIterator for SquareIter {}

impl FusedIterator for SquareIter {}

#[cfg(test)]
mod tests {
    use super::*;

    fn sq(name: &str) -> Square {
        name.parse().unwrap()
    }

    fn board(names: &[&str]) -> Bitboard {
        Bitboard::from_squares(names.iter().map(|name| sq(name)))
    }

    #[test]
    fn empty_and_full() {
        assert_eq!(Bitboard::default(), Bitboard::EMPTY);
        assert_eq!(Bitboard::EMPTY.count(), 0);
        assert!(Bitboard::EMPTY.is_empty());
        assert_eq!(Bitboard::FULL.count(), 25);
        assert_eq!(Bitboard::FULL.bits(), 0x01ff_ffff);
        assert!(!Bitboard::FULL.is_empty());
    }

    #[test]
    fn from_square_holds_only_that_square() {
        for square in Square::all() {
            let single = Bitboard::from_square(square);
            assert_eq!(single.count(), 1);
            assert_eq!(single.bits(), 1 << square.index());
            for other in Square::all() {
                assert_eq!(single.contains(other), other == square);
            }
        }
    }

    #[test]
    fn from_squares_ignores_repeats() {
        assert_eq!(Bitboard::from_squares([]), Bitboard::EMPTY);
        let repeated = Bitboard::from_squares([sq("b2"), sq("b2")]);
        assert_eq!(repeated, Bitboard::from_square(sq("b2")));
    }

    #[test]
    fn insert_and_remove_are_idempotent() {
        let mut set = Bitboard::EMPTY;
        set.insert(sq("c3"));
        set.insert(sq("c3"));
        assert_eq!(set, board(&["c3"]));
        set.remove(sq("a1"));
        assert_eq!(set, board(&["c3"]));
        set.remove(sq("c3"));
        set.remove(sq("c3"));
        assert_eq!(set, Bitboard::EMPTY);
    }

    #[test]
    fn set_operations() {
        let left = board(&["a1", "b2", "c3"]);
        let right = board(&["c3", "d4"]);
        assert_eq!(left | right, board(&["a1", "b2", "c3", "d4"]));
        assert_eq!(left & right, board(&["c3"]));
        assert_eq!(left - right, board(&["a1", "b2"]));
        assert_eq!(right - left, board(&["d4"]));
    }

    #[test]
    fn assigning_operations_match_binary_ones() {
        let left = board(&["a1", "b2", "c3"]);
        let right = board(&["c3", "d4"]);

        let mut set = left;
        set |= right;
        assert_eq!(set, left | right);

        set = left;
        set &= right;
        assert_eq!(set, left & right);

        set = left;
        set -= right;
        assert_eq!(set, left - right);
    }

    #[test]
    fn complement_stays_on_the_board() {
        assert_eq!(!Bitboard::EMPTY, Bitboard::FULL);
        assert_eq!(!Bitboard::FULL, Bitboard::EMPTY);
        let set = board(&["a1", "e5"]);
        assert_eq!((!set).count(), 23);
        assert_eq!(set & !set, Bitboard::EMPTY);
        assert_eq!(set | !set, Bitboard::FULL);
    }

    #[test]
    fn iterates_in_index_order() {
        let set = board(&["e5", "a1", "c2", "e1"]);
        let squares: Vec<Square> = set.into_iter().collect();
        assert_eq!(squares, [sq("a1"), sq("e1"), sq("c2"), sq("e5")]);
    }

    #[test]
    fn iterator_length_tracks_remaining_squares() {
        let mut squares = Bitboard::FULL.iter();
        for remaining in (1..=25).rev() {
            assert_eq!(squares.len(), remaining);
            assert!(squares.next().is_some());
        }
        assert_eq!(squares.len(), 0);
        assert_eq!(squares.next(), None);
        assert_eq!(squares.next(), None);
    }

    #[test]
    fn left_columns_hold_whole_columns() {
        for (n, &columns) in LEFT_COLUMNS.iter().enumerate() {
            let expected = Bitboard::from_squares(Square::all().filter(|square| square.col() < n));
            assert_eq!(columns, expected.bits(), "n = {n}");
        }
    }

    #[test]
    fn from_squares_inverts_iter() {
        for bits in [0, 1, 0x0155_5555, 0x00aa_aaaa, 0x01ff_ffff] {
            let set = Bitboard(bits);
            assert_eq!(Bitboard::from_squares(set.iter()), set);
        }
    }

    #[test]
    fn debug_lists_squares() {
        assert_eq!(
            format!("{:?}", board(&["b1", "a2"])),
            "Bitboard{Square(b1), Square(a2)}"
        );
        assert_eq!(format!("{:?}", Bitboard::EMPTY), "Bitboard{}");
    }
}
