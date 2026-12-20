//! A text grid showing both players' pieces.

use std::fmt::{self, Write};

use crate::{Bitboard, Square};

struct BoardDisplay {
    first: Bitboard,
    second: Bitboard,
}

/// Draws the board as text, with row 5 at the top and column `a` on the left.
/// `first` holds the first player's pieces, drawn as `X`, and `second` the
/// second player's, drawn as `O`.
///
/// A square held by both players, which no legal game reaches, is drawn as `#`
/// so that the mistake shows. The output has no trailing newline.
pub fn display_board(first: Bitboard, second: Bitboard) -> impl fmt::Display {
    BoardDisplay { first, second }
}

impl fmt::Display for BoardDisplay {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for row in (0..Square::SIDE).rev() {
            f.write_char(char::from(b'1' + row as u8))?;
            for col in 0..Square::SIDE {
                let square = Square::from_col_row(col, row).expect("col and row are on the board");
                let mark = match (self.first.contains(square), self.second.contains(square)) {
                    (false, false) => '.',
                    (true, false) => 'X',
                    (false, true) => 'O',
                    (true, true) => '#',
                };
                f.write_char(' ')?;
                f.write_char(mark)?;
            }
            f.write_char('\n')?;
        }
        f.write_str("  a b c d e")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn board(names: &[&str]) -> Bitboard {
        Bitboard::from_squares(names.iter().map(|name| name.parse().unwrap()))
    }

    fn render(first: &[&str], second: &[&str]) -> String {
        display_board(board(first), board(second)).to_string()
    }

    #[test]
    fn empty_board() {
        let expected = "\
5 . . . . .
4 . . . . .
3 . . . . .
2 . . . . .
1 . . . . .
  a b c d e";
        assert_eq!(render(&[], &[]), expected);
    }

    #[test]
    fn pieces_appear_at_their_coordinates() {
        // Deliberately asymmetric, so a flipped or transposed grid fails.
        let expected = "\
5 O . . . .
4 . . . . .
3 . . . X .
2 . . . . .
1 . X . . O
  a b c d e";
        assert_eq!(render(&["b1", "d3"], &["e1", "a5"]), expected);
    }

    #[test]
    fn overlap_is_marked() {
        let expected = "\
5 . . . . .
4 . . . . .
3 . . # . .
2 . . . . .
1 X . . . .
  a b c d e";
        assert_eq!(render(&["a1", "c3"], &["c3"]), expected);
    }
}
