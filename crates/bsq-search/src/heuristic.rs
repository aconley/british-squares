//! Estimates of positions whose result is not certain.

use bsq_core::Position;

use crate::evaluation::{OpenSquares, margin_for_mover};

/// Estimates how a game will end from a position, without looking ahead.
///
/// What it estimates is the *margin*: how many points a side wins by, or loses by if
/// it is negative. A side has one point for each of its pieces, and the second
/// player also has the komi. For example, if X ends with 9 pieces and O with 8, and
/// the komi is 2, then X has 9 points and O has 10. The margin is -1 for X and 1 for
/// O.
///
/// The search uses it where it stops before the result is certain, and to try
/// promising moves first. It never asks about a position whose result is already
/// certain, so a bad heuristic makes the search play worse, but cannot make it
/// wrong about an exact result.
pub trait Heuristic {
    /// The margin to expect at the end of the game, for the side to move and in
    /// hundredths of a point: 150 means that it should win by one and a half points,
    /// and -200 that it should lose by two. Whole points are multiples of [`POINT`].
    /// Must be between -20,000 and 20,000.
    ///
    /// Positions that are the same up to symmetry must get the same value, since
    /// the search treats them as one.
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

/// A [`Heuristic`] that estimates that each side will fill its safe squares and half
/// of its contested ones, and that the side to move will gain a point and a half
/// from its turn.
///
/// A square is safe if the opponent can never take or block it, and contested if
/// it can. For example, if both sides have 2 pieces and 17 contested squares, X
/// also has 1 safe square, X is to move, and there is no komi, then X should win by
/// 1 + 1½ points.
///
/// This is much closer than [`PieceMargin`]: while the result is open, it is
/// typically off by 0.8 points (root mean square) and `PieceMargin` by 2.1.
#[derive(Clone, Copy, Debug)]
pub struct SquareControl;

// The two weights are rounded from a least-squares fit to the exact margins of the
// undecided positions in 40,000 sample games of each variant, half of whose moves
// were random and half perfect. Both variants give nearly the same weights.

/// The value of a contested square.
const CONTESTED: i16 = POINT / 2;

/// The value of being the side to move.
const TO_MOVE: i16 = 3 * POINT / 2;

impl Heuristic for SquareControl {
    #[inline]
    fn estimate(&self, position: &Position) -> i16 {
        let mover = OpenSquares::of(position, position.to_move());
        let opponent = OpenSquares::of(position, position.to_move().other());
        let safe = mover.safe.count() as i16 - opponent.safe.count() as i16;
        let contested = mover.contested.count() as i16 - opponent.contested.count() as i16;
        POINT * (margin_for_mover(position) + safe) + CONTESTED * contested + TO_MOVE
    }
}

#[cfg(test)]
mod tests {
    use bsq_core::{Move, Rules, Side, Topology};
    use bsq_oracle::Solution;
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use rand::seq::IteratorRandom;

    use super::*;
    use crate::evaluation::evaluate;

    fn position_after(moves: &str) -> Position {
        let mut position = Position::new(Rules::BRITISH_SQUARES);
        for mv in moves.split_whitespace() {
            position.play(mv.parse().unwrap()).unwrap();
        }
        position
    }

    #[test]
    fn a_contested_square_is_half_a_point_and_the_turn_one_and_a_half() {
        // X has 21 open squares and O has 19, all of them contested.
        let position = position_after("c2 a1");
        let komi = -200;
        assert_eq!(
            SquareControl.estimate(&position),
            komi + 50 * (21 - 19) + 150
        );
    }

    #[test]
    fn a_safe_square_is_a_whole_point() {
        // X has cut off a1. Both sides have 17 contested squares.
        let position = position_after("b1 e5 a2 e4");
        let (komi, a1) = (-200, 100);
        assert_eq!(SquareControl.estimate(&position), komi + a1 + 150);
    }

    #[test]
    fn square_control_is_closer_to_the_truth_than_the_piece_margin() {
        let solution = Solution::compute(Topology::Torus);
        let rules = Rules::BRITISH_DONUTS;
        let mut rng = StdRng::seed_from_u64(0);
        // The sums of the squared errors.
        let (mut square_control, mut piece_margin) = (0i64, 0i64);
        for _ in 0..200 {
            let mut position = Position::new(rules);
            while !evaluate(&position, &PieceMargin).exact {
                let margin = solution.margin_before_komi(&position).unwrap() - rules.komi;
                let expected = match position.to_move() {
                    Side::First => i32::from(POINT) * i32::from(margin),
                    Side::Second => i32::from(-POINT) * i32::from(margin),
                };
                let squared_error =
                    |estimate: i16| i64::from(i32::from(estimate) - expected).pow(2);
                square_control += squared_error(SquareControl.estimate(&position));
                piece_margin += squared_error(PieceMargin.estimate(&position));
                let square = position.legal_placements().iter().choose(&mut rng);
                position.play_unchecked(Move::Place(square.unwrap()));
            }
        }
        assert!(
            square_control * 4 < piece_margin,
            "{square_control} {piece_margin}"
        );
    }

    #[test]
    fn the_piece_margin_is_seen_from_the_side_to_move() {
        let mut position = Position::new(Rules::BRITISH_SQUARES);
        // X has no pieces and O has two points of komi.
        assert_eq!(PieceMargin.estimate(&position), -2 * POINT);
        position.play("a1".parse().unwrap()).unwrap();
        assert_eq!(PieceMargin.estimate(&position), POINT);
    }
}
