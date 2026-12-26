//! A single square of the board and its `a1`..`e5` notation.

use std::fmt::{self, Write};
use std::str::FromStr;

use serde_with::{DeserializeFromStr, SerializeDisplay};

/// One of the 25 squares.
///
/// Columns are lettered `a` to `e` and rows numbered `1` to `5`. Squares are
/// indexed row by row from `a1`: `a1` is 0, `e1` is 4, `a2` is 5, `e5` is 24.
///
/// In JSON and other data, a square is its name, such as `"c2"`.
#[derive(
    Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, SerializeDisplay, DeserializeFromStr,
)]
pub struct Square(u8);

impl Square {
    /// Number of columns, and of rows.
    pub const SIDE: usize = 5;

    /// Number of squares on the board.
    pub const COUNT: usize = Self::SIDE * Self::SIDE;

    /// The middle square, `c3`.
    pub const CENTER: Self = Self((Self::COUNT / 2) as u8);

    /// The square with the given index, or `None` if `index` is off the board.
    #[inline]
    pub const fn from_index(index: usize) -> Option<Self> {
        if index < Self::COUNT {
            Some(Self(index as u8))
        } else {
            None
        }
    }

    /// The square at zero-based `col` and `row`, or `None` if either is off the
    /// board.
    #[inline]
    pub const fn from_col_row(col: usize, row: usize) -> Option<Self> {
        if col < Self::SIDE && row < Self::SIDE {
            Some(Self((row * Self::SIDE + col) as u8))
        } else {
            None
        }
    }

    /// Index in `0..25`.
    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }

    /// Zero-based column: 0 is `a`.
    #[inline]
    pub const fn col(self) -> usize {
        self.index() % Self::SIDE
    }

    /// Zero-based row: 0 is row `1`.
    #[inline]
    pub const fn row(self) -> usize {
        self.index() / Self::SIDE
    }

    /// All squares in index order.
    #[inline]
    pub fn all() -> impl DoubleEndedIterator<Item = Self> + ExactSizeIterator {
        (0..Self::COUNT as u8).map(Self)
    }
}

impl fmt::Display for Square {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_char(char::from(b'a' + self.col() as u8))?;
        f.write_char(char::from(b'1' + self.row() as u8))
    }
}

impl fmt::Debug for Square {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Square({self})")
    }
}

/// The error from parsing a string that does not name a square.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("invalid square {input:?}: expected a1 to e5")]
pub struct ParseSquareError {
    input: String,
}

impl FromStr for Square {
    type Err = ParseSquareError;

    /// Parses exactly a lowercase column letter followed by a row digit.
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let square = match *s.as_bytes() {
            [col @ b'a'..=b'e', row @ b'1'..=b'5'] => {
                Self::from_col_row(usize::from(col - b'a'), usize::from(row - b'1'))
            }
            _ => None,
        };
        square.ok_or_else(|| ParseSquareError {
            input: s.to_owned(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_index_accepts_exactly_the_board() {
        for index in (0..100).chain([usize::MAX]) {
            let square = Square::from_index(index);
            assert_eq!(square.map(Square::index), (index < 25).then_some(index));
        }
    }

    #[test]
    fn from_col_row_accepts_exactly_the_board() {
        for col in (0..10).chain([usize::MAX]) {
            for row in (0..10).chain([usize::MAX]) {
                let square = Square::from_col_row(col, row);
                if col < 5 && row < 5 {
                    let square = square.unwrap();
                    assert_eq!((square.col(), square.row()), (col, row));
                } else {
                    assert_eq!(square, None);
                }
            }
        }
    }

    #[test]
    fn notation_matches_row_major_indices() {
        for (name, index) in [("a1", 0), ("e1", 4), ("a2", 5), ("a5", 20), ("e5", 24)] {
            assert_eq!(name.parse::<Square>().unwrap().index(), index, "{name}");
        }
    }

    #[test]
    fn center_is_c3() {
        assert_eq!(Square::CENTER.to_string(), "c3");
    }

    #[test]
    fn all_yields_every_square_in_order() {
        let indices: Vec<usize> = Square::all().map(Square::index).collect();
        assert_eq!(indices, (0..25).collect::<Vec<_>>());
    }

    #[test]
    fn display_and_parse_round_trip() {
        for square in Square::all() {
            assert_eq!(square.to_string().parse(), Ok(square));
        }
    }

    #[test]
    fn debug_uses_notation() {
        assert_eq!(
            format!("{:?}", Square::from_index(7).unwrap()),
            "Square(c2)"
        );
    }

    #[test]
    fn parse_rejects_bad_input() {
        for input in [
            "", "a", "1", "a0", "a6", "f1", "A1", "1a", "a11", " a1", "a1 ", "é1",
        ] {
            let error = input.parse::<Square>().unwrap_err();
            assert_eq!(error.input, input);
        }
    }

    #[test]
    fn parse_error_message_names_the_input() {
        let error = "z9".parse::<Square>().unwrap_err();
        assert_eq!(
            error.to_string(),
            r#"invalid square "z9": expected a1 to e5"#
        );
    }
}
