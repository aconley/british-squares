//! Solves both variants completely and checks the results. British Squares is
//! compared with the published solution, Chris Wellons, "Solving 'British
//! Square'", 2020 (<https://nullprogram.com/blog/2020/10/19/>). It is slow
//! without optimization, so run these with
//! `cargo test --release -p bsq-oracle -- --include-ignored`.

use std::sync::LazyLock;

use bsq_core::{Move, Outcome, Position, Rules, Square, Topology};
use bsq_oracle::{GameCounts, PerfectPlayer, Solution, count_games};
use bsq_players::{Game, Player, SearchLimits};

#[test]
#[ignore = "visits 8.7 million positions; run with `cargo test --release -p bsq-oracle -- --include-ignored`"]
fn squares_counts_match_the_published_solution() {
    assert_eq!(
        count_games(Topology::Plane),
        GameCounts {
            games: 4_233_789_642_926_592,
            positions: 8_659_987,
            finished_positions: 6_955,
        }
    );
}

static SQUARES: LazyLock<Solution> = LazyLock::new(|| Solution::compute(Topology::Plane));

#[test]
#[ignore = "visits 8.7 million positions; run with `cargo test --release -p bsq-oracle -- --include-ignored`"]
fn the_first_player_wins_squares_by_two() {
    let start = Position::new(Rules::BRITISH_SQUARES);
    assert_eq!(SQUARES.margin_before_komi(&start), Some(2));
}

#[test]
#[ignore = "visits 8.7 million positions; run with `cargo test --release -p bsq-oracle -- --include-ignored`"]
fn squares_opening_margins_match_the_published_solution() {
    // Drawn with row 5 at the top; the center may not be opened.
    let published = [
        [Some(1), Some(1), Some(1), Some(1), Some(1)],
        [Some(1), Some(2), Some(0), Some(2), Some(1)],
        [Some(1), Some(0), None, Some(0), Some(1)],
        [Some(1), Some(2), Some(0), Some(2), Some(1)],
        [Some(1), Some(1), Some(1), Some(1), Some(1)],
    ];
    for square in Square::all() {
        let mut position = Position::new(Rules::BRITISH_SQUARES);
        let margin = match position.play(Move::Place(square)) {
            Ok(()) => SQUARES.margin_before_komi(&position),
            Err(_) => None,
        };
        let row = Square::SIDE - 1 - square.row();
        assert_eq!(margin, published[row][square.col()], "{square}");
    }
}

#[test]
#[ignore = "visits 8.7 million positions; run with `cargo test --release -p bsq-oracle -- --include-ignored`"]
fn perfect_players_draw_squares() {
    let mut player = PerfectPlayer::new(0);
    player.new_game(Rules::BRITISH_SQUARES).unwrap();
    // The solving happened in `new_game`, so the moves are quick.
    let start = std::time::Instant::now();
    let mut game = Game::new(Rules::BRITISH_SQUARES);
    while let Some(mv) = player.choose_move(&game, &SearchLimits::default()).unwrap() {
        game.play(mv).unwrap();
    }
    assert!(start.elapsed() < std::time::Duration::from_secs(1));
    assert_eq!(game.outcome(), Some(Outcome::Draw));
}

/// Nobody has published these. The number of games and the margin below were
/// confirmed once by a separate solver that did not use symmetry.
#[test]
fn donuts_counts_have_not_changed() {
    assert_eq!(
        count_games(Topology::Torus),
        GameCounts {
            games: 2_927_815_488_000,
            positions: 85_497,
            finished_positions: 298,
        }
    );
}

#[test]
fn the_first_player_wins_donuts_by_two() {
    let start = Position::new(Rules::BRITISH_DONUTS);
    let solution = Solution::compute(Topology::Torus);
    assert_eq!(solution.margin_before_komi(&start), Some(2));
}
