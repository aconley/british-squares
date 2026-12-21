//! The report on one position that `query` prints.

use std::fmt;

use bsq_core::{Move, Position, Side, Square, display_board};
use bsq_oracle::Solution;

/// Describes `position`: the board, its margin under perfect play, and the
/// margin that each legal move leads to, as a grid.
pub fn report<'a>(solution: &'a Solution, position: &'a Position) -> impl fmt::Display + 'a {
    Report { solution, position }
}

struct Report<'a> {
    solution: &'a Solution,
    position: &'a Position,
}

impl Report<'_> {
    /// The margin before komi, which every position in a solved game has.
    fn margin(&self, position: &Position) -> i8 {
        self.solution
            .margin_before_komi(position)
            .expect("a position reached by legal moves is in the solution")
    }
}

impl fmt::Display for Report<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let position = self.position;
        let (first, second) = (position.pieces(Side::First), position.pieces(Side::Second));
        writeln!(f, "{}\n", display_board(first, second))?;

        let margin = self.margin(position);
        if position.is_over() {
            return write!(f, "The game is over: X minus O is {margin:+} before komi.");
        }
        let to_move = match position.to_move() {
            Side::First => "X",
            Side::Second => "O",
        };
        writeln!(
            f,
            "{to_move} to move. Perfect play ends with X minus O at {margin:+} before komi."
        )?;

        let placements = position.legal_placements();
        if placements.is_empty() {
            return write!(f, "{to_move} has no legal placement and must pass.");
        }
        writeln!(f, "After each legal move:\n")?;
        for row in (0..Square::SIDE).rev() {
            write!(f, "{}", row + 1)?;
            for col in 0..Square::SIDE {
                let square = Square::from_col_row(col, row).expect("col and row are on the board");
                if placements.contains(square) {
                    let mut next = *position;
                    next.play_unchecked(Move::Place(square));
                    write!(f, " {:>+3}", self.margin(&next))?;
                } else {
                    write!(f, "   .")?;
                }
            }
            writeln!(f)?;
        }
        write!(f, "    a   b   c   d   e")
    }
}
