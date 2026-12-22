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
//!
//! # Remembering positions
//!
//! Many orders of moves lead to the same position, and symmetry makes more
//! positions equivalent. The [`table`](crate::table) keeps what was found for each
//! one, bounds included, so a [`Searcher`] seldom searches a position twice. It
//! also keeps the best move found. Trying that move first when the position is
//! searched again leads to earlier cutoffs.

use bsq_core::{Bitboard, Move, Position, PositionKey, Rules, Side, Square};
use bsq_players::Score;

use crate::evaluation::{Evaluation, evaluate};
use crate::table::{Bound, Entry, Table};
use crate::{Heuristic, POINT};

/// What a [`Searcher`] found.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SearchResult {
    /// The best move for the side to move, or `None` if the game is over.
    pub best_move: Option<Move>,
    /// How the game ends if both sides play the best moves the search found.
    pub score: Score,
    /// How many times the search looked at the moves of a position.
    pub nodes: u64,
}

/// Searches for the best move, and remembers what it learns about positions, so
/// that a later search of the same game is faster.
pub struct Searcher<H> {
    heuristic: H,
    /// Every position in it is under `rules`, which its keys leave out.
    table: Table,
    rules: Rules,
    /// How many times any search so far looked at the moves of a position.
    nodes: u64,
}

impl<H: Heuristic> Searcher<H> {
    /// Creates a searcher for games under `rules`, which estimates undecided
    /// positions with `heuristic`.
    pub fn new(rules: Rules, heuristic: H) -> Self {
        Self {
            heuristic,
            table: Table::new(),
            rules,
            nodes: 0,
        }
    }

    /// How many positions all searches so far have looked at.
    pub(crate) fn nodes(&self) -> u64 {
        self.nodes
    }

    /// Finds the best move in `position` by looking at least `depth` plies (one
    /// side's turn each) ahead, and estimates the result where play is not
    /// decided by then. A `depth` of 0 counts as 1.
    ///
    /// # Panics
    ///
    /// Panics if `position` has other rules than this searcher.
    pub fn search(&mut self, position: &Position, depth: u32) -> SearchResult {
        assert_eq!(position.rules(), self.rules, "the searcher's rules");
        let nodes_before = self.nodes;
        let estimate = evaluate(position, &self.heuristic);
        let (best_move, value) = if position.legal_placements().is_empty() {
            // The side to move has no open square, so the estimate is certain.
            ((!position.is_over()).then_some(Move::Pass), estimate)
        } else {
            let (canonical, symmetry) = position.canonical_with_symmetry();
            let found = self.negamax(&canonical, depth.max(1), LOWEST, -LOWEST);
            let best = symmetry.move_square_back(found.best);
            (Some(Move::Place(best)), found.value)
        };
        SearchResult {
            best_move,
            score: score(value, position.to_move()),
            nodes: self.nodes - nodes_before,
        }
    }

    /// Finds the placements that look as good as the best one, under the same
    /// conditions as [`search`](Self::search). If the score is exact, they are
    /// certain to be as good, but some whose value is not yet certain may be
    /// missing. There are none if the side to move has no legal
    /// placement.
    pub(crate) fn best_placements(&mut self, position: &Position, depth: u32) -> Bitboard {
        let result = self.search(position, depth);
        let best = centipoints(result.score, position.to_move());
        let mut placements = Bitboard::EMPTY;
        // Always include the move that the search chose: the table may know more
        // about some positions than `depth` asks for, and then even that move can
        // look worse here.
        if let Some(Move::Place(square)) = result.best_move {
            placements.insert(square);
        }
        for child in children(position, &self.heuristic) {
            // A window this narrow only tells whether the child is worth `best`,
            // which is much faster than finding out how much it is worth.
            let value = -self.child_value(&child, depth.max(1) - 1, -best, 1 - best);
            if value.centipoints >= best && (value.exact || !result.score.exact) {
                placements.insert(child.square);
            }
        }
        placements
    }

    /// Searches `position`, which must be in canonical form and have a legal
    /// placement, `depth` plies ahead; `depth` is at least 1. The
    /// [module documentation](self) explains the method.
    ///
    /// The value is only needed if it lies strictly between `alpha` and `beta`, in
    /// hundredths of a point for the side to move. Otherwise the result may be a
    /// bound on it: at most `alpha`, or at least `beta`.
    fn negamax(&mut self, position: &Position, depth: u32, alpha: i16, beta: i16) -> Entry {
        // Use what an earlier search found, if that is enough.
        let key = PositionKey::from_canonical(position);
        let known = self.table.get(key);
        if let Some(entry) = known
            && entry.answers(depth, alpha, beta)
        {
            return entry;
        }
        self.nodes += 1;

        // The sooner a good move comes, the more of the others can be skipped.
        // What was best in an earlier search probably still is. After that, start
        // with what looks worst for the opponent.
        let mut children = children(position, &self.heuristic);
        let best_before = known.map(|entry| entry.best);
        children.sort_by_key(|child| {
            let was_best = Some(child.square) == best_before;
            (!was_best, child.estimate.centipoints)
        });

        let mut best = children[0].square;
        let mut value = Evaluation {
            centipoints: LOWEST,
            // Certain only if the value of every move is.
            exact: true,
        };
        // Until a move beats `alpha`, all we know is that none is worth more.
        let mut bound = Bound::AtMost;
        for child in &children {
            // A move has to beat the best one so far to be of use. The child is
            // seen from the opponent's side, which turns the window around.
            let child_alpha = value.centipoints.max(alpha);
            let child_value = -self.child_value(child, depth - 1, -beta, -child_alpha);
            if child_value.centipoints > value.centipoints {
                value.centipoints = child_value.centipoints;
                best = child.square;
            }
            if value.centipoints >= beta {
                // A cutoff. It is certain if the value of this one move is.
                value.exact = child_value.exact;
                bound = Bound::AtLeast;
                break;
            }
            value.exact &= child_value.exact;
            if value.centipoints > alpha {
                bound = Bound::Equal;
            }
        }

        let entry = Entry {
            value,
            bound,
            depth: u8::try_from(depth).unwrap_or(u8::MAX),
            best,
        };
        self.table.insert(key, entry);
        entry
    }

    /// The value of `child` for its side to move, `depth` plies ahead, within a
    /// window as in [`negamax`](Self::negamax).
    fn child_value(&mut self, child: &Child, depth: u32, alpha: i16, beta: i16) -> Evaluation {
        if depth == 0 || child.estimate.exact {
            return child.estimate;
        }
        // Some squares are contested, so the side to move has a placement and
        // never has to pass here.
        let canonical = child.position.canonical();
        self.negamax(&canonical, depth, alpha, beta).value
    }
}

/// Below every value that a position can have, estimated or not, and its negation
/// above, whatever the komi.
const LOWEST: i16 = -300 * POINT;

/// A position that can follow another.
struct Child {
    /// Where the piece was placed to reach it.
    square: Square,
    position: Position,
    /// Its value for its side to move, without looking ahead.
    estimate: Evaluation,
}

/// The positions after each legal placement in `position`.
fn children(position: &Position, heuristic: &impl Heuristic) -> Vec<Child> {
    let placements = position.legal_placements().iter();
    placements
        .map(|square| {
            let mut after = *position;
            after.play_unchecked(Move::Place(square));
            Child {
                square,
                position: after,
                estimate: evaluate(&after, heuristic),
            }
        })
        .collect()
}

/// Turns the value for the side to move into a score for the first player.
fn score(value: Evaluation, to_move: Side) -> Score {
    let for_first = match to_move {
        Side::First => value,
        Side::Second => -value,
    };
    Score {
        points: f32::from(for_first.centipoints) / f32::from(POINT),
        exact: for_first.exact,
    }
}

/// Undoes [`score`]: the value for the side to move, in hundredths of
/// a point.
fn centipoints(score: Score, to_move: Side) -> i16 {
    let for_first = (score.points * f32::from(POINT)).round() as i16;
    match to_move {
        Side::First => for_first,
        Side::Second => -for_first,
    }
}

#[cfg(test)]
mod tests {
    use bsq_core::Topology;
    use bsq_oracle::Solution;
    use proptest::prelude::*;
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use rand::seq::IteratorRandom;
    use std::hash::{DefaultHasher, Hash, Hasher};
    use std::sync::LazyLock;

    use super::*;
    use crate::{PieceMargin, SquareControl};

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
            // Mirror images must get the same value.
            let position = position.canonical();
            let pieces = [Side::First, Side::Second].map(|side| position.pieces(side).bits());
            let mut hasher = DefaultHasher::new();
            (self.seed, pieces, position.to_move() as u8).hash(&mut hasher);
            // Few different values, so that moves are often equally good. Not round
            // ones, to show that the search does not need them to be.
            29 * ((hasher.finish() % 21) as i16 - 10)
        }
    }

    /// Searches with nothing remembered.
    fn search(position: &Position, depth: u32, heuristic: impl Heuristic) -> SearchResult {
        Searcher::new(position.rules(), heuristic).search(position, depth)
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
        for child in children(position, &PieceMargin) {
            let reply = proven_range(&child.position, depth - 1);
            range.lowest = range.lowest.max(-reply.highest);
            range.highest = range.highest.max(-reply.lowest);
        }
        range
    }

    /// Some moves here look as good as the best at this depth, but are not certain
    /// to be, and lose a point.
    #[test]
    fn best_placements_leaves_out_moves_that_only_look_as_good_as_a_certain_one() {
        let mut position = Position::new(Rules::BRITISH_DONUTS);
        for square in "a4 c1 d3 d1 c4 a1 e3".split(' ') {
            position.play_unchecked(Move::Place(square.parse().unwrap()));
        }
        let mut searcher = Searcher::new(position.rules(), SquareControl);
        assert!(searcher.search(&position, 6).score.exact);
        let placements = searcher.best_placements(&position, 6);
        for square in placements.iter() {
            let mut after = position;
            after.play_unchecked(Move::Place(square));
            assert_eq!(
                DONUTS.margin_before_komi(&after),
                DONUTS.margin_before_komi(&position),
                "{square}"
            );
        }
    }

    proptest! {
        #[test]
        fn an_exact_score_is_proven(seed in any::<u64>(), plies in 0..25usize, depth in 1..4u32) {
            for rules in VARIANTS {
                let position = random_position(rules, seed, plies);
                let found = search(&position, depth, MadeUp { seed }).score;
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
                let expected = minimax(&position, depth, &MadeUp { seed });
                let expected = score(expected, position.to_move());
                let found = search(&position, depth, MadeUp { seed }).score;
                prop_assert_eq!(found.points, expected.points);
                // The search may be certain without seeing every position.
                prop_assert!(found.exact || !expected.exact);
            }
        }

        #[test]
        fn exact_scores_agree_with_the_solution(seed in any::<u64>(), plies in 4..25usize, depth in 1..6u32) {
            let position = random_position(Rules::BRITISH_DONUTS, seed, plies);
            let score = search(&position, depth, MadeUp { seed }).score;
            let margin = DONUTS.margin_before_komi(&position).unwrap();
            if score.exact {
                prop_assert_eq!(score.points, f32::from(margin - position.rules().komi));
            }
        }

        #[test]
        fn a_searcher_that_remembers_the_game_stays_right(seed in any::<u64>(), depth in 1..8u32) {
            let mut rng = StdRng::seed_from_u64(seed);
            let mut position = Position::new(Rules::BRITISH_DONUTS);
            let mut searcher = Searcher::new(position.rules(), SquareControl);
            while !position.is_over() {
                let SearchResult { best_move, score, .. } = searcher.search(&position, depth);
                let mut after = position;
                prop_assert_eq!(after.play(best_move.unwrap()), Ok(()));
                if score.exact {
                    let margin = DONUTS.margin_before_komi(&position).unwrap();
                    prop_assert_eq!(score.points, f32::from(margin - position.rules().komi));
                    prop_assert_eq!(DONUTS.margin_before_komi(&after), Some(margin));
                }
                let square = position.legal_placements().iter().choose(&mut rng);
                position.play_unchecked(square.map_or(Move::Pass, Move::Place));
            }
        }

        #[test]
        fn deeper_searches_ignore_shallower_estimates(seed in any::<u64>(), plies in 0..15usize) {
            for rules in VARIANTS {
                let position = random_position(rules, seed, plies);
                let mut searcher = Searcher::new(rules, MadeUp { seed });
                for depth in 1..4 {
                    let points = searcher.search(&position, depth).score.points;
                    prop_assert_eq!(points, search(&position, depth, MadeUp { seed }).score.points);
                }
            }
        }

        #[test]
        fn best_placements_are_all_that_keep_the_margin(seed in any::<u64>(), plies in 0..25usize) {
            let position = random_position(Rules::BRITISH_DONUTS, seed, plies);
            let margin = DONUTS.margin_before_komi(&position);
            let keep_margin = position.legal_placements().iter().filter(|&square| {
                let mut after = position;
                after.play_unchecked(Move::Place(square));
                DONUTS.margin_before_komi(&after) == margin
            });
            let expected = Bitboard::from_squares(keep_margin);
            let mut searcher = Searcher::new(position.rules(), SquareControl);
            prop_assert_eq!(searcher.best_placements(&position, u32::MAX), expected);
        }

        #[test]
        fn best_placements_keep_the_margin_when_the_score_is_exact(
            seed in any::<u64>(),
            plies in 0..25usize,
            depth in 1..8u32,
        ) {
            let position = random_position(Rules::BRITISH_DONUTS, seed, plies);
            let mut searcher = Searcher::new(position.rules(), SquareControl);
            prop_assume!(searcher.search(&position, depth).score.exact);
            for square in searcher.best_placements(&position, depth).iter() {
                let mut after = position;
                after.play_unchecked(Move::Place(square));
                prop_assert_eq!(
                    DONUTS.margin_before_komi(&after),
                    DONUTS.margin_before_komi(&position),
                    "{}", square
                );
            }
        }

        #[test]
        fn best_placements_are_all_that_look_best_when_the_score_is_an_estimate(
            seed in any::<u64>(),
            plies in 6..25usize,
            depth in 1..4u32,
        ) {
            let position = random_position(Rules::BRITISH_DONUTS, seed, plies);
            let result = search(&position, depth, MadeUp { seed });
            prop_assume!(!result.score.exact);
            let looks_best = |square: &Square| {
                let mut after = position;
                after.play_unchecked(Move::Place(*square));
                let value = -minimax(&after, depth - 1, &MadeUp { seed });
                value.centipoints == centipoints(result.score, position.to_move())
            };
            let expected = Bitboard::from_squares(position.legal_placements().iter().filter(looks_best));
            let mut searcher = Searcher::new(position.rules(), MadeUp { seed });
            let placements = searcher.best_placements(&position, depth);
            prop_assert_eq!(placements, expected);
            prop_assert!(!placements.is_empty());
        }

        #[test]
        fn a_search_to_the_end_plays_perfectly_with_any_heuristic(seed in any::<u64>(), plies in 8..25usize) {
            let mut position = random_position(Rules::BRITISH_DONUTS, seed, plies);
            let margin = DONUTS.margin_before_komi(&position);
            let result = search(&position, u32::MAX, MadeUp { seed });
            prop_assert!(result.score.exact);
            if let Some(mv) = result.best_move {
                position.play(mv).unwrap();
                prop_assert_eq!(DONUTS.margin_before_komi(&position), margin);
            }
        }
    }

    #[test]
    fn a_full_search_finds_that_perfect_play_is_a_draw() {
        for rules in VARIANTS {
            let result = search(&Position::new(rules), u32::MAX, SquareControl);
            assert_eq!(
                result.score,
                Score {
                    points: 0.0,
                    exact: true
                }
            );
        }
    }

    #[test]
    fn a_full_search_skips_most_positions() {
        // British Donuts has 85,497 positions up to symmetry. The search needs 2,802.
        let result = search(
            &Position::new(Rules::BRITISH_DONUTS),
            u32::MAX,
            SquareControl,
        );
        assert!(result.nodes < 10_000, "{} nodes", result.nodes);
    }

    #[test]
    fn deepening_starts_with_what_was_best_before() {
        // 6,219 nodes; without trying the earlier best move first, 10,528.
        let position = Position::new(Rules::BRITISH_DONUTS);
        let mut searcher = Searcher::new(position.rules(), SquareControl);
        let nodes: u64 = (1..16)
            .map(|depth| searcher.search(&position, depth).nodes)
            .sum();
        assert!(nodes < 8_000, "{nodes} nodes");
    }

    #[test]
    #[should_panic(expected = "the searcher's rules")]
    fn a_position_under_other_rules_is_refused() {
        let mut searcher = Searcher::new(Rules::BRITISH_SQUARES, SquareControl);
        searcher.search(&Position::new(Rules::BRITISH_DONUTS), 1);
    }

    #[test]
    fn a_second_search_uses_what_the_first_one_learned() {
        let position = Position::new(Rules::BRITISH_DONUTS);
        let mut searcher = Searcher::new(position.rules(), SquareControl);
        let first = searcher.search(&position, 6);
        let second = searcher.search(&position, 6);
        assert_eq!(second.nodes, 0);
        assert_eq!(
            (second.best_move, second.score),
            (first.best_move, first.score)
        );
    }

    #[test]
    fn a_finished_game_has_no_best_move_and_its_final_score() {
        let position = random_position(Rules::BRITISH_SQUARES, 0, usize::MAX);
        let result = search(&position, 3, SquareControl);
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
        let result = search(&stuck, 3, SquareControl);
        assert_eq!(result.best_move, Some(Move::Pass));
        assert!(result.score.exact);
    }

    #[test]
    fn a_depth_of_zero_counts_as_one() {
        let position = Position::new(Rules::BRITISH_SQUARES);
        assert_eq!(
            search(&position, 0, SquareControl),
            search(&position, 1, SquareControl)
        );
    }
}
