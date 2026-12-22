//! Estimates of positions whose result is not certain.

use bsq_core::Position;

use crate::evaluation::margin_for_mover;

/// Estimates how a game will end from a position, without looking ahead.
///
/// What it estimates is the *margin*: how many points a side wins by, or loses by if
/// it is negative. A side has one point for each of its pieces, and the second
/// player also has the komi. For example, if X ends with 9 pieces and O with 8, and
/// the komi is 2, then X has 9 points and O has 10. The margin is -1 for X and 1 for
/// O.
///
/// The search uses it where it stops before the result is certain. It never asks
/// about a position whose result is already certain, so a bad heuristic makes the
/// search play worse, but cannot make it wrong about an exact result.
pub trait Heuristic {
    /// The margin to expect at the end of the game, for the side to move and in
    /// hundredths of a point: 150 means that it should win by one and a half points,
    /// and -200 that it should lose by two. Whole points are multiples of [`POINT`].
    /// Must be between -20,000 and 20,000.
    fn estimate(&self, position: &Position) -> i16;
}

/// One point, in the unit of [`Heuristic::estimate`].
pub const POINT: i16 = 100;

/// The limit on [`Heuristic::estimate`], in either direction. No real margin reaches
/// it: a side has at most 25 pieces, and the komi is at most 128 either way.
pub(crate) const MAX_ESTIMATE: i16 = 200 * POINT;

/// A [`Heuristic`] that estimates that the game will end with the margin that the
/// pieces on the board give now, as if no more were placed.
#[derive(Clone, Copy, Debug)]
pub struct PieceMargin;

impl Heuristic for PieceMargin {
    #[inline]
    fn estimate(&self, position: &Position) -> i16 {
        // The margin is in whole points, and an estimate in hundredths of a point.
        POINT * margin_for_mover(position)
    }
}

#[cfg(test)]
mod tests {
    use bsq_core::Rules;

    use super::*;

    #[test]
    fn the_piece_margin_is_seen_from_the_side_to_move() {
        let mut position = Position::new(Rules::BRITISH_SQUARES);
        // X has no pieces and O has two points of komi.
        assert_eq!(PieceMargin.estimate(&position), -2 * POINT);
        position.play("a1".parse().unwrap()).unwrap();
        assert_eq!(PieceMargin.estimate(&position), POINT);
    }
}
