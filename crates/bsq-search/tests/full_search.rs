//! Checks full searches against the exact solution.

use bsq_core::{Move, Position, Rules};
use bsq_oracle::Solution;
use bsq_search::{Searcher, SquareControl};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::seq::IteratorRandom;

/// Plays random games, and in every position checks the score and the best move
/// of a full search.
fn check_random_games(rules: Rules) {
    let solution = Solution::compute(rules.topology);
    let mut rng = StdRng::seed_from_u64(0);
    for _ in 0..200 {
        let mut position = Position::new(rules);
        // New for each game, so that some searches start with an empty table.
        let mut searcher = Searcher::new(rules, SquareControl);
        while !position.is_over() {
            let margin = solution.margin_before_komi(&position).unwrap();
            let result = searcher.search(&position, u32::MAX);
            assert!(result.score.exact);
            assert_eq!(result.score.points, f32::from(margin - rules.komi));

            let mut after = position;
            after.play(result.best_move.unwrap()).unwrap();
            assert_eq!(solution.margin_before_komi(&after), Some(margin));

            let square = position.legal_placements().iter().choose(&mut rng);
            position.play_unchecked(square.map_or(Move::Pass, Move::Place));
        }
    }
}

#[test]
fn full_searches_of_donuts_agree_with_the_solution() {
    check_random_games(Rules::BRITISH_DONUTS);
}

#[test]
#[ignore = "solves British Squares; run with `cargo test --release -p bsq-search -- --include-ignored`"]
fn full_searches_of_squares_agree_with_the_solution() {
    check_random_games(Rules::BRITISH_SQUARES);
}
