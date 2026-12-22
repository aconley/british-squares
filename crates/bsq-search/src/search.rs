//! Alpha-beta search.
//!
//! # Minimax
//!
//! To find what a position is worth, try every move, find what each resulting
//! position is worth to the opponent, and take the best for the side to move. That
//! looks ahead one ply (one side's turn) at a time, until the result is certain or
//! the depth runs out. In the second case, a [`Heuristic`] estimates the value.
//!
//! What is good for one side is equally bad for the other, so the value of a move
//! is the opponent's value of the position after it, negated. With that, one
//! function serves both sides: this form is called *negamax*.
//!
//! # Alpha-beta
//!
//! Most of these positions cannot affect the result, and need not be searched.
//! Say that I have found a move worth 3 points to me. I try a second move, and see
//! that one of the opponent's replies leaves me only 1 point. The second move is
//! then worth 1 at most, so I will not play it, and what the other replies lead to
//! does not matter.
//!
//! The search keeps track of this with two numbers, both seen from the side to
//! move:
//!
//! - `alpha` is what the side to move can already get by playing differently here
//!   or earlier. Anything up to `alpha` is of no use to it.
//! - `beta` is the most that the opponent will let it have, because the opponent
//!   can hold it to `beta` by playing differently earlier. Once a move is worth
//!   `beta` or more, the opponent has no reason to allow this position, so the
//!   search skips the other moves. This is a *cutoff*.
//!
//! One ply deeper the sides swap roles, so the two numbers swap places and signs:
//! `(alpha, beta)` becomes `(-beta, -alpha)`.
//!
//! In the example, `alpha` is 3 for me once I have found the first move. After my
//! second move it is the opponent's turn, and there `beta` is -3. The reply that
//! leaves me 1 point is worth -1 to the opponent. That is more than -3, so it is a
//! cutoff.
//!
//! The price is that a value outside this window may be only a bound on the true
//! one. That does no harm, since such a value never decides the move, and the
//! first position is searched with a window wide enough for every value.
//!
//! # Exact results
//!
//! A value that rests on an estimate anywhere is itself an estimate. The value of
//! the best move is therefore exact only if the values of all the moves are, since
//! a move that was only estimated might really be better. A cutoff needs less: one
//! move that is certain to be worth `beta` is enough, whatever the others are
//! worth. The same holds for bounds. If every move is certain to be worth at most
//! 3, then so is the position.

use bsq_core::{Move, Position, Side, Square};

use crate::evaluation::{Evaluation, certain_value, evaluate};
use crate::{Heuristic, POINT};

/// A prediction of the final margin, in points after komi. Positive favors the
/// first player.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Score {
    /// The predicted margin.
    pub points: f32,
    /// Whether this is certain to be the result of perfect play, and not an
    /// estimate.
    pub exact: bool,
}

/// What [`search`] found.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SearchResult {
    /// The best move for the side to move, or `None` if the game is over.
    pub best_move: Option<Move>,
    /// How the game ends if both sides play the best moves the search found.
    pub score: Score,
}

/// Finds the best move in `position` by looking `depth` plies (one side's turn
/// each) ahead. Where play is not decided by then, `heuristic` estimates the result.
/// A `depth` of 0 counts as 1.
pub fn search(position: &Position, depth: u32, heuristic: &impl Heuristic) -> SearchResult {
    if position.legal_placements().is_empty() {
        // The side to move has no open square, so the result is certain.
        return SearchResult {
            best_move: (!position.is_over()).then_some(Move::Pass),
            score: score(evaluate(position, heuristic), position.to_move()),
        };
    }
    let mut best_move = None;
    let mut best = LOWEST;
    let mut all_exact = true;
    for square in position.legal_placements() {
        let after = position_after(position, square);
        // There is no `beta` yet, and `alpha` is the best move so far. From the
        // opponent's side the window is `(-beta, -alpha)`.
        let value = -negamax(&after, depth.saturating_sub(1), LOWEST, -best, heuristic);
        if value.centipoints > best {
            best = value.centipoints;
            best_move = Some(Move::Place(square));
        }
        all_exact &= value.exact;
    }
    let value = Evaluation {
        centipoints: best,
        exact: all_exact,
    };
    SearchResult {
        best_move,
        score: score(value, position.to_move()),
    }
}

/// Below every value that a position can have, estimated or not, and its negation
/// above, whatever the komi.
const LOWEST: i16 = -300 * POINT;

/// The value of `position`, looking `depth` plies ahead. The
/// [module documentation](self) explains the method.
///
/// The value is only needed if it lies strictly between `alpha` and `beta`, in
/// hundredths of a point for the side to move. Otherwise the result may be a bound:
/// at most `alpha` and not below the value, or at least `beta` and not above it.
fn negamax(
    position: &Position,
    depth: u32,
    alpha: i16,
    beta: i16,
    heuristic: &impl Heuristic,
) -> Evaluation {
    if depth == 0 {
        return evaluate(position, heuristic);
    }
    if let Some(value) = certain_value(position) {
        return value;
    }
    // Some squares are contested, so the side to move has a placement and never
    // has to pass here.
    let mut best = LOWEST;
    let mut all_exact = true;
    for square in position.legal_placements() {
        let after = position_after(position, square);
        // From now on, a move has to beat the best one so far to be of use.
        let value = -negamax(&after, depth - 1, -beta, -best.max(alpha), heuristic);
        if value.centipoints >= beta {
            // A cutoff. It is certain if the value of this one move is.
            return value;
        }
        best = best.max(value.centipoints);
        all_exact &= value.exact;
    }
    Evaluation {
        centipoints: best,
        exact: all_exact,
    }
}

fn position_after(position: &Position, square: Square) -> Position {
    let mut after = *position;
    after.play_unchecked(Move::Place(square));
    after
}

/// Turns the value for the side to move into a score for the first player.
fn score(value: Evaluation, to_move: Side) -> Score {
    let points = f32::from(value.centipoints) / f32::from(POINT);
    Score {
        points: match to_move {
            Side::First => points,
            Side::Second => -points,
        },
        exact: value.exact,
    }
}

#[cfg(test)]
mod tests {
    use bsq_core::{Rules, Topology};
    use bsq_oracle::Solution;
    use proptest::prelude::*;
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use rand::seq::IteratorRandom;
    use std::cell::Cell;
    use std::hash::{DefaultHasher, Hash, Hasher};
    use std::sync::LazyLock;

    use super::*;
    use crate::PieceMargin;

    const VARIANTS: [Rules; 2] = [Rules::BRITISH_SQUARES, Rules::BRITISH_DONUTS];

    /// The solution of British Donuts, which is quick to compute.
    static DONUTS: LazyLock<Solution> = LazyLock::new(|| Solution::compute(Topology::Torus));

    /// The position after up to `plies` random moves, fewer if the game ends.
    fn random_position(rules: Rules, seed: u64, plies: usize) -> Position {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut position = Position::new(rules);
        for _ in 0..plies {
            if position.is_over() {
                break;
            }
            let square = position.legal_placements().iter().choose(&mut rng);
            position.play_unchecked(square.map_or(Move::Pass, Move::Place));
        }
        position
    }

    /// Gives each position a made-up value that depends on the seed. A search that
    /// is right with this does not rely on the heuristic making sense.
    struct MadeUp {
        seed: u64,
    }

    impl Heuristic for MadeUp {
        fn estimate(&self, position: &Position) -> i16 {
            let pieces = [Side::First, Side::Second].map(|side| position.pieces(side).bits());
            let mut hasher = DefaultHasher::new();
            (self.seed, pieces, position.to_move() as u8).hash(&mut hasher);
            // Few different values, so that moves are often equally good. Not round
            // ones, to show that the search does not need them to be.
            29 * ((hasher.finish() % 21) as i16 - 10)
        }
    }

    /// Counts how often the search asks for an estimate.
    #[derive(Default)]
    struct Counting {
        calls: Cell<u32>,
    }

    impl Heuristic for Counting {
        fn estimate(&self, position: &Position) -> i16 {
            self.calls.set(self.calls.get() + 1);
            PieceMargin.estimate(position)
        }
    }

    /// The value of `position` by the definition of minimax: without a window,
    /// and playing every game to its last move if `depth` allows.
    fn minimax(position: &Position, depth: u32, heuristic: &impl Heuristic) -> Evaluation {
        let estimate = evaluate(position, heuristic);
        if depth == 0 || position.is_over() {
            return estimate;
        }
        let placements = position.legal_placements();
        let mut moves: Vec<Move> = placements.iter().map(Move::Place).collect();
        if moves.is_empty() {
            moves.push(Move::Pass);
        }
        let values = moves.into_iter().map(|mv| {
            let mut after = *position;
            after.play_unchecked(mv);
            -minimax(&after, depth - 1, heuristic)
        });
        let best = values.reduce(|a, b| Evaluation {
            centipoints: a.centipoints.max(b.centipoints),
            exact: a.exact && b.exact,
        });
        best.expect("a game that is not over has a move")
    }

    /// The lowest and the highest value that a position can have, in hundredths of
    /// a point for the side to move.
    #[derive(Debug, PartialEq)]
    struct ProvenRange {
        lowest: i16,
        highest: i16,
    }

    /// What `depth` plies prove about `position`, without any estimates.
    fn proven_range(position: &Position, depth: u32) -> ProvenRange {
        let estimate = evaluate(position, &PieceMargin);
        if estimate.exact {
            return ProvenRange {
                lowest: estimate.centipoints,
                highest: estimate.centipoints,
            };
        }
        if depth == 0 {
            return ProvenRange {
                lowest: LOWEST,
                highest: -LOWEST,
            };
        }
        let mut range = ProvenRange {
            lowest: LOWEST,
            highest: LOWEST,
        };
        for square in position.legal_placements() {
            let reply = proven_range(&position_after(position, square), depth - 1);
            range.lowest = range.lowest.max(-reply.highest);
            range.highest = range.highest.max(-reply.lowest);
        }
        range
    }

    proptest! {
        #[test]
        fn an_exact_score_is_proven(seed in any::<u64>(), plies in 0..25usize, depth in 1..4u32) {
            for rules in VARIANTS {
                let position = random_position(rules, seed, plies);
                let found = search(&position, depth, &MadeUp { seed }).score;
                if found.exact {
                    let points = match position.to_move() {
                        Side::First => found.points,
                        Side::Second => -found.points,
                    };
                    let proven = (points * f32::from(POINT)).round() as i16;
                    let expected = ProvenRange { lowest: proven, highest: proven };
                    prop_assert_eq!(proven_range(&position, depth), expected);
                }
            }
        }

        #[test]
        fn search_finds_the_minimax_value_with_any_heuristic(seed in any::<u64>(), plies in 0..25usize, depth in 1..4u32) {
            for rules in VARIANTS {
                let position = random_position(rules, seed, plies);
                let heuristic = MadeUp { seed };
                let expected = score(minimax(&position, depth, &heuristic), position.to_move());
                let found = search(&position, depth, &heuristic).score;
                prop_assert_eq!(found.points, expected.points);
                // The search may be certain without seeing every position.
                prop_assert!(found.exact || !expected.exact);
            }
        }

        #[test]
        fn exact_scores_agree_with_the_solution(seed in any::<u64>(), plies in 4..25usize, depth in 1..6u32) {
            let position = random_position(Rules::BRITISH_DONUTS, seed, plies);
            let score = search(&position, depth, &MadeUp { seed }).score;
            let margin = DONUTS.margin_before_komi(&position).unwrap();
            if score.exact {
                prop_assert_eq!(score.points, f32::from(margin - position.rules().komi));
            }
        }

        #[test]
        fn a_search_to_the_end_plays_perfectly_with_any_heuristic(seed in any::<u64>(), plies in 4..25usize) {
            let mut position = random_position(Rules::BRITISH_DONUTS, seed, plies);
            let margin = DONUTS.margin_before_komi(&position);
            let result = search(&position, u32::MAX, &MadeUp { seed });
            prop_assert!(result.score.exact);
            if let Some(mv) = result.best_move {
                position.play(mv).unwrap();
                prop_assert_eq!(DONUTS.margin_before_komi(&position), margin);
            }
        }
    }

    #[test]
    fn a_finished_game_has_no_best_move_and_its_final_score() {
        let position = random_position(Rules::BRITISH_SQUARES, 0, usize::MAX);
        let result = search(&position, 3, &PieceMargin);
        assert_eq!(result.best_move, None);
        assert_eq!(result.score.points, f32::from(position.margin()));
        assert!(result.score.exact);
    }

    #[test]
    fn the_best_move_is_to_pass_when_no_placement_is_legal() {
        let stuck = (0..1000)
            .flat_map(|seed| (1..25).map(move |plies| (seed, plies)))
            .map(|(seed, plies)| random_position(Rules::BRITISH_SQUARES, seed, plies))
            .find(|position| position.is_legal(Move::Pass))
            .expect("some random game reaches a forced pass");
        let result = search(&stuck, 3, &PieceMargin);
        assert_eq!(result.best_move, Some(Move::Pass));
        assert!(result.score.exact);
    }

    #[test]
    fn a_depth_of_zero_counts_as_one() {
        let position = Position::new(Rules::BRITISH_SQUARES);
        assert_eq!(
            search(&position, 0, &PieceMargin),
            search(&position, 1, &PieceMargin)
        );
    }

    #[test]
    fn the_heuristic_is_asked_only_where_the_search_stops() {
        /// Checks the number of pieces on the board.
        struct AfterFourPlies;

        impl Heuristic for AfterFourPlies {
            fn estimate(&self, position: &Position) -> i16 {
                let pieces = position.pieces(Side::First) | position.pieces(Side::Second);
                assert_eq!(pieces.count(), 4);
                0
            }
        }

        search(&Position::new(Rules::BRITISH_SQUARES), 4, &AfterFourPlies);
    }

    #[test]
    fn hopeless_moves_are_skipped() {
        let heuristic = Counting::default();
        search(&Position::new(Rules::BRITISH_SQUARES), 4, &heuristic);
        // 916 estimates. Without any cutoffs it takes 171,665, and 1,270 if
        // `negamax` forgets what the side to move can get earlier.
        let calls = heuristic.calls.get();
        assert!(calls < 1100, "{calls} estimates");
    }
}
