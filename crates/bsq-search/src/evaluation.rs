//! What a position is worth without looking ahead.
//!
//! The idea is to count the squares that each side will still fill. A square is
//! *open* to a side that could place there if it were its turn. The open squares
//! of a side are of two kinds:
//!
//! - A square is *safe* if the opponent can place neither on it, which would take
//!   it, nor next to it, which would block it. Pieces never move or leave the
//!   board, so a square that is closed to the opponent stays closed. A safe square
//!   therefore stays safe, and its owner will fill it sooner or later: it is
//!   worth exactly one point.
//! - Any other open square is *contested*. Who gets it depends on the play.
//!
//! For example, X has cut off the corner a1 here:
//!
//! ```text
//! 3  . . .
//! 2  X . .
//! 1  . X .
//!    a b c
//! ```
//!
//! O cannot place on a1, which is next to X's pieces, nor on its neighbors a2 and
//! b1, which are taken. So a1 is safe for X.
//!
//! Once no square is contested, neither side can affect the other any more. The
//! final margin is then known, though many moves may be left, and the search does
//! not have to look at them. Until then, a [`Heuristic`] gives an estimate.

use std::ops::Neg;

use bsq_core::{Bitboard, Position, Side};

use crate::heuristic::{Heuristic, MAX_ESTIMATE, POINT};

/// What a position is worth to the side to move, after komi.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Evaluation {
    /// The margin in hundredths of a point, as a [`Heuristic`] gives it.
    pub(crate) centipoints: i16,
    /// Whether this is certain, and not based on a heuristic. When a search has
    /// found only a bound on the value, whether that bound is certain.
    pub(crate) exact: bool,
}

/// The same position seen from the other side.
impl Neg for Evaluation {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self {
        Self {
            centipoints: -self.centipoints,
            ..self
        }
    }
}

/// The open squares of one side. See the [module documentation](self).
pub(crate) struct OpenSquares {
    pub(crate) safe: Bitboard,
    pub(crate) contested: Bitboard,
}

impl OpenSquares {
    #[inline]
    pub(crate) fn of(position: &Position, side: Side) -> Self {
        let own = position.open_squares(side);
        let opponents = position.open_squares(side.other());
        // The opponent can interfere with a square by placing on it, if it is open
        // to both, or by placing next to it.
        let topology = position.rules().topology;
        let contested = own & (opponents | topology.neighbors_of_all(opponents));
        Self {
            safe: own - contested,
            contested,
        }
    }
}

/// How many points the side to move is ahead by now, or behind by if negative:
/// its pieces minus the opponent's, with the komi counted for the second player.
#[inline]
pub(crate) fn margin_for_mover(position: &Position) -> i16 {
    match position.to_move() {
        Side::First => position.margin(),
        Side::Second => -position.margin(),
    }
}

/// The value of `position` if it is certain without looking ahead, which it is once
/// no square is contested.
#[inline]
pub(crate) fn certain_value(position: &Position) -> Option<Evaluation> {
    let mover = OpenSquares::of(position, position.to_move());
    // It is enough to check one side, because contested squares come in pairs. If
    // the opponent can place on my square, it is open to both of us, so it is
    // contested for both. If they can place on a neighbor of my square, I can
    // place next to that neighbor, so that neighbor is contested for them.
    if !mover.contested.is_empty() {
        return None;
    }
    // Each side will fill all of its open squares, since all are safe.
    let opponent = OpenSquares::of(position, position.to_move().other());
    let safe = mover.safe.count() as i16 - opponent.safe.count() as i16;
    Some(Evaluation {
        centipoints: POINT * (margin_for_mover(position) + safe),
        exact: true,
    })
}

/// Evaluates `position` without looking ahead: exactly if possible, and otherwise
/// with `heuristic`.
#[inline]
pub(crate) fn evaluate(position: &Position, heuristic: &impl Heuristic) -> Evaluation {
    certain_value(position).unwrap_or_else(|| {
        let centipoints = heuristic.estimate(position);
        debug_assert!(
            (-MAX_ESTIMATE..=MAX_ESTIMATE).contains(&centipoints),
            "the heuristic's estimate {centipoints} is out of range"
        );
        Evaluation {
            centipoints,
            exact: false,
        }
    })
}

#[cfg(test)]
mod tests {
    use bsq_core::{Move, Rules};
    use proptest::prelude::*;
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use rand::seq::IteratorRandom;

    use super::*;
    use crate::PieceMargin;

    proptest! {
        #[test]
        fn an_exact_evaluation_holds_however_the_game_goes_on(seed in any::<u64>()) {
            let mut rng = StdRng::seed_from_u64(seed);
            for rules in [Rules::BRITISH_SQUARES, Rules::BRITISH_DONUTS] {
                let mut position = Position::new(rules);
                let mut certain = None;
                while !position.is_over() {
                    let evaluation = evaluate(&position, &PieceMargin);
                    if evaluation.exact {
                        let first = match position.to_move() {
                            Side::First => evaluation,
                            Side::Second => -evaluation,
                        };
                        certain.get_or_insert(first.centipoints);
                        prop_assert_eq!(certain, Some(first.centipoints));
                    }
                    let square = position.legal_placements().iter().choose(&mut rng);
                    position.play_unchecked(square.map_or(Move::Pass, Move::Place));
                }
                let end = evaluate(&position, &PieceMargin);
                prop_assert!(end.exact);
                if let Some(centipoints) = certain {
                    prop_assert_eq!(centipoints, POINT * position.margin());
                }
            }
        }
    }

    #[test]
    fn a_square_the_opponent_cannot_reach_is_safe() {
        let mut position = Position::new(Rules::BRITISH_SQUARES);
        for mv in ["b1", "e5", "a2", "e4"] {
            position.play(mv.parse().unwrap()).unwrap();
        }
        let first = OpenSquares::of(&position, Side::First);
        assert_eq!(first.safe, Bitboard::from_square("a1".parse().unwrap()));
        assert_eq!(first.contested.count(), 17);
        let second = OpenSquares::of(&position, Side::Second);
        assert_eq!(second.safe, Bitboard::EMPTY);
    }

    #[test]
    fn the_heuristic_decides_while_a_square_is_contested() {
        let position = Position::new(Rules::BRITISH_SQUARES);
        let expected = Evaluation {
            centipoints: -2 * POINT,
            exact: false,
        };
        assert_eq!(evaluate(&position, &PieceMargin), expected);
    }
}
