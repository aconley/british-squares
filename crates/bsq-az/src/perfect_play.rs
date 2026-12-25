//! Positions with what a perfect player would do, for the net to learn from.
//!
//! This is an experiment, to compare with learning from self-play. There, the net
//! learns from its own searches and from the results of its own games, which are
//! often wrong at first. Here, the exact solution of the game supplies both, so every
//! example is right from the start.
//!
//! The positions come from games in which each player moves at random with some chance,
//! and perfectly otherwise. Each one teaches the net:
//!
//! - **Moves:** every placement that keeps the best result is equally good. After komi,
//!   if two placements both win, it does not matter which one wins by more, as in
//!   self-play and in the grade.
//! - **The final board:** where the game ends if both sides play perfectly from here on.
//!   The rest of the actual game would be misleading, because of its random moves. So a
//!   game is played to its end again from each of its positions.
//!
//! The positions that the net will be graded on are left out, also turned or mirrored.
//! Otherwise the net could know many answers by heart, since both kinds of positions come
//! from random games: in 275 rounds of 500 games, 40% of the graded ones would come up.
//! The same board can still come up at another komi.
//!
//! The empty board and the boards with one piece stay in, even though nets are graded on
//! them. There are so few that nearly all would be left out, and the net would never
//! learn how to open a game.

use std::collections::HashSet;

use bsq_az::TrainingRecord;
use bsq_core::{Bitboard, Move, Position, Rules, Side, Square};
use bsq_oracle::Solution;
use rand::{Rng, RngExt, seq::IteratorRandom};

use crate::grade::{SolvedPosition, correct_placements};

/// The games to take positions from.
pub struct PerfectPlaySettings {
    /// The rules, with the komi in the middle of the range to play with.
    pub rules: Rules,
    /// How far the komi of a game may be from the one in `rules`, up or down.
    pub komi_spread: i8,
    /// How many games to play.
    pub games: usize,
    /// The chance that a move is picked at random from all legal ones, from 0 to 1.
    pub random_moves: f64,
}

/// Graded positions with fewer pieces than this are learned from all the same, because
/// every game goes through one of the few that there are.
const MIN_PIECES_TO_LEAVE_OUT: usize = 2;

/// Plays the games, and returns the solved positions in which a player had a choice,
/// except for those in `graded` with at least [`MIN_PIECES_TO_LEAVE_OUT`] pieces.
pub fn solved_records(
    settings: &PerfectPlaySettings,
    graded: &[SolvedPosition],
    rng: &mut impl Rng,
) -> Vec<TrainingRecord> {
    let left_out = positions_to_leave_out(graded);
    let solution = Solution::shared(settings.rules.topology);
    let spread = settings.komi_spread;
    let mut records = Vec::new();
    for _ in 0..settings.games {
        let rules = Rules {
            komi: settings.rules.komi + rng.random_range(-spread..=spread),
            ..settings.rules
        };
        let mut positions = play_game(rules, settings.random_moves, solution, rng);
        positions.retain(|(position, _)| !is_among(position, &left_out));
        for (position, correct) in positions {
            let end = play_perfectly(position, solution, rng);
            records.push(TrainingRecord::new(&position, equal_shares(correct), &end));
        }
    }
    records
}

/// The canonical forms of the graded positions that the net may not learn from.
fn positions_to_leave_out(graded: &[SolvedPosition]) -> HashSet<Position> {
    graded
        .iter()
        .map(SolvedPosition::position)
        .filter(|position| piece_count(position) >= MIN_PIECES_TO_LEAVE_OUT)
        .map(Position::canonical)
        .collect()
}

/// How many pieces are on the board, of both sides.
fn piece_count(position: &Position) -> usize {
    position.pieces(Side::First).count() + position.pieces(Side::Second).count()
}

/// Whether `position`, or a turned, mirrored or shifted copy of it, is in
/// `canonical_forms`.
fn is_among(position: &Position, canonical_forms: &HashSet<Position>) -> bool {
    canonical_forms.contains(&position.canonical())
}

/// Plays a game, and returns the positions in which a player had a choice, each with the
/// placements that keep the best result.
fn play_game(
    rules: Rules,
    random_moves: f64,
    solution: &Solution,
    rng: &mut impl Rng,
) -> Vec<(Position, Bitboard)> {
    let mut position = Position::new(rules);
    let mut positions = Vec::new();
    while !position.is_over() {
        let legal = position.legal_placements();
        let correct = correct_placements(&position, solution);
        if legal.count() > 1 {
            positions.push((position, correct));
        }
        let choices = if rng.random_bool(random_moves) {
            legal
        } else {
            correct
        };
        position.play_unchecked(random_placement(choices, rng));
    }
    positions
}

/// Plays on from `position` to the end of the game. Both sides get the best margin that
/// they can, and choose at random between moves that are equally good.
fn play_perfectly(mut position: Position, solution: &Solution, rng: &mut impl Rng) -> Position {
    let margin = |position: &Position| {
        solution
            .margin_before_komi(position)
            .expect("the solution holds every position")
    };
    // Perfect play never changes the margin that the game will end with.
    let final_margin = margin(&position);
    while !position.is_over() {
        let keeps_margin = |square: &Square| {
            let mut after = position;
            after.play_unchecked(Move::Place(*square));
            margin(&after) == final_margin
        };
        let best = Bitboard::from_squares(position.legal_placements().iter().filter(keeps_margin));
        position.play_unchecked(random_placement(best, rng));
    }
    position
}

/// One of `placements`, or a pass if there are none.
fn random_placement(placements: Bitboard, rng: &mut impl Rng) -> Move {
    placements
        .iter()
        .choose(rng)
        .map_or(Move::Pass, Move::Place)
}

/// The same share for each of `squares`, adding up to 1.
fn equal_shares(squares: Bitboard) -> [f32; Square::COUNT] {
    let mut shares = [0.0; Square::COUNT];
    for square in squares.iter() {
        shares[square.index()] = 1.0 / squares.count() as f32;
    }
    shares
}

#[cfg(test)]
mod tests {
    use rand::{SeedableRng, rngs::StdRng};

    use super::*;
    use crate::grade::graded_positions;

    const RULES: Rules = Rules::BRITISH_DONUTS;

    /// The positions of a few games with this share of random moves.
    fn positions(random_moves: f64) -> Vec<(Position, Bitboard)> {
        let solution = Solution::shared(RULES.topology);
        let mut rng = StdRng::seed_from_u64(0);
        (0..20)
            .flat_map(|_| play_game(RULES, random_moves, solution, &mut rng))
            .collect()
    }

    /// The share of the positions in which perfect play ends in a draw.
    fn share_of_draws(positions: &[(Position, Bitboard)]) -> f64 {
        let solution = Solution::shared(RULES.topology);
        let draws = positions
            .iter()
            .filter(|(position, _)| solution.margin_before_komi(position) == Some(RULES.komi));
        draws.count() as f64 / positions.len() as f64
    }

    #[test]
    fn only_random_moves_give_away_the_result() {
        // At the usual komi, the game is a draw under perfect play.
        assert_eq!(share_of_draws(&positions(0.0)), 1.0);
        assert!(share_of_draws(&positions(1.0)) < 0.7);
    }

    #[test]
    fn positions_offer_a_choice_and_a_correct_placement() {
        for (position, correct) in positions(1.0) {
            let legal = position.legal_placements();
            assert!(legal.count() > 1);
            assert!(!correct.is_empty());
            assert_eq!(correct & legal, correct);
        }
    }

    #[test]
    fn perfect_play_ends_with_the_margin_of_the_solution() {
        let solution = Solution::shared(RULES.topology);
        let mut rng = StdRng::seed_from_u64(0);
        for (position, _) in positions(1.0) {
            let end = play_perfectly(position, solution, &mut rng);
            assert!(end.is_over());
            let margin = end.margin() + i16::from(RULES.komi);
            assert_eq!(
                Some(margin),
                solution.margin_before_komi(&position).map(i16::from)
            );
        }
    }

    #[test]
    fn correct_placements_share_the_policy_equally() {
        let squares = Bitboard::from_squares(Square::all().skip(3).take(4));
        let shares = equal_shares(squares);
        for square in Square::all() {
            let expected = if squares.contains(square) { 0.25 } else { 0.0 };
            assert_eq!(shares[square.index()], expected);
        }
    }

    #[test]
    fn a_turned_position_counts_as_the_same_but_not_one_at_another_komi() {
        let after = |moves: &str, komi| {
            let mut position = Position::new(Rules {
                komi,
                ..Rules::BRITISH_SQUARES
            });
            for mv in moves.split_whitespace() {
                position.play(mv.parse().unwrap()).unwrap();
            }
            position
        };
        let graded = HashSet::from([after("a1 b3", 2).canonical()]);
        assert!(is_among(&after("a1 b3", 2), &graded));
        assert!(is_among(&after("e5 d3", 2), &graded));
        assert!(!is_among(&after("a1 c4", 2), &graded));
        assert!(!is_among(&after("a1 b3", 3), &graded));
    }

    #[test]
    fn graded_positions_are_left_out() {
        let settings = PerfectPlaySettings {
            rules: RULES,
            komi_spread: 0,
            games: 20,
            random_moves: 1.0,
        };
        let records = |graded: &[SolvedPosition]| {
            solved_records(&settings, graded, &mut StdRng::seed_from_u64(0)).len()
        };
        // These are enough to have every board with two pieces among them, and every
        // game goes through one.
        let graded = graded_positions(RULES, 5_000);
        assert!(records(&graded) + settings.games <= records(&[]));
    }

    #[test]
    fn the_first_two_moves_are_not_left_out() {
        let graded = graded_positions(RULES, 500);
        let fewest_pieces =
            |positions: &mut dyn Iterator<Item = &Position>| positions.map(piece_count).min();
        let mut all = graded.iter().map(SolvedPosition::position);
        assert!(fewest_pieces(&mut all) < Some(2));
        let left_out = positions_to_leave_out(&graded);
        assert_eq!(fewest_pieces(&mut left_out.iter()), Some(2));
    }

    #[test]
    fn the_seed_decides_the_records() {
        let settings = PerfectPlaySettings {
            rules: RULES,
            komi_spread: 4,
            games: 3,
            random_moves: 0.5,
        };
        let records = |seed| solved_records(&settings, &[], &mut StdRng::seed_from_u64(seed));
        assert_eq!(records(1), records(1));
        assert_ne!(records(1), records(2));
    }
}
