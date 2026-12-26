//! The player that searches for its moves.

use std::time::Instant;

use bsq_core::{Move, Position, Rules};
use bsq_players::{Game, Player, PlayerError, SearchLimits, SearchReport};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::seq::IteratorRandom;

use crate::{SearchResult, Searcher, SquareControl};

/// How strong an [`AlphaBetaPlayer`] is. Weaker ones look less far ahead.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Level {
    /// Looks only at its own next move.
    Easy,
    /// Looks five plies (one side's turn each) ahead.
    Medium,
    /// Looks as far ahead as the time allows, which is usually to the end of the
    /// game.
    Hard,
}

impl Level {
    /// The name of a player of this level.
    fn name(self) -> &'static str {
        match self {
            Self::Easy => "easy",
            Self::Medium => "medium",
            Self::Hard => "hard",
        }
    }

    /// The most plies to look ahead.
    fn max_depth(self) -> u32 {
        match self {
            Self::Easy => 1,
            Self::Medium => 5,
            Self::Hard => u32::MAX,
        }
    }
}

/// Plays by looking ahead with alpha-beta search, without the exact solution.
///
/// It looks one ply further at a time until it is certain of the result or meets a
/// limit, and picks at random among the moves that then look best. It checks the
/// time only before it looks further, so it can exceed a time limit. A search to the
/// end of the game takes milliseconds, so it does not exceed it by much.
pub struct AlphaBetaPlayer {
    level: Level,
    rng: StdRng,
    /// Kept for a whole game, since it remembers what it has searched.
    searcher: Searcher<SquareControl>,
    rules: Rules,
    /// See [`Player::last_search`].
    report: Option<SearchReport>,
}

impl AlphaBetaPlayer {
    /// Creates a player whose choices among equally good moves are determined by
    /// `seed`.
    pub fn new(level: Level, seed: u64) -> Self {
        let rules = Rules::BRITISH_SQUARES;
        Self {
            level,
            rng: StdRng::seed_from_u64(seed),
            searcher: Searcher::new(rules, SquareControl),
            rules,
            report: None,
        }
    }

    /// Searches one ply ahead, then two, and so on, until the result is certain or
    /// the level or `limits` allow no more. Each search is faster for what the one
    /// before it left in the table.
    fn search_with_growing_depth(
        &mut self,
        position: &Position,
        limits: &SearchLimits,
    ) -> DeepestSearch {
        let start = Instant::now();
        let has_time = || limits.move_time.is_none_or(|limit| start.elapsed() < limit);
        let max_depth = self.level.max_depth().min(limits.depth.unwrap_or(u32::MAX));
        let mut depth = 1;
        let mut result = self.searcher.search(position, depth);
        while depth < max_depth && !result.score.exact && has_time() {
            depth += 1;
            result = self.searcher.search(position, depth);
        }
        DeepestSearch { depth, result }
    }
}

/// The last of a series of searches, each one ply deeper than the one before.
struct DeepestSearch {
    /// How many plies it looked ahead.
    depth: u32,
    result: SearchResult,
}

impl Player for AlphaBetaPlayer {
    fn name(&self) -> &str {
        self.level.name()
    }

    fn new_game(&mut self, rules: Rules) -> Result<(), PlayerError> {
        // Start afresh even under the same rules, so that what it remembers from
        // earlier games has no influence. Its random numbers do go on, or it would
        // play the same game again and again.
        self.searcher = Searcher::new(rules, SquareControl);
        self.rules = rules;
        Ok(())
    }

    fn choose_move(
        &mut self,
        game: &Game,
        limits: &SearchLimits,
    ) -> Result<Option<Move>, PlayerError> {
        if game.rules() != self.rules {
            self.new_game(game.rules())?;
        }
        self.report = None;
        let position = game.position();
        let start = Instant::now();
        let nodes_before = self.searcher.nodes();
        let DeepestSearch { depth, result } = self.search_with_growing_depth(position, limits);
        let Some(best_move) = result.best_move else {
            return Ok(None);
        };
        // Vary the play.
        let equally_good = self.searcher.best_placements(position, depth);
        let square = equally_good.iter().choose(&mut self.rng);

        self.report = Some(SearchReport {
            depth,
            nodes: self.searcher.nodes() - nodes_before,
            time: start.elapsed(),
            score: result.score,
        });
        Ok(Some(square.map_or(best_move, Move::Place)))
    }

    fn last_search(&self) -> Option<SearchReport> {
        self.report
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use bsq_core::{Outcome, Side, Topology};
    use bsq_oracle::Solution;
    use bsq_players::GreedyPlayer;

    use super::*;

    const DONUTS: Rules = Rules::BRITISH_DONUTS;

    /// Plays a whole game.
    fn play<'a>(first: &'a mut dyn Player, second: &'a mut dyn Player, rules: Rules) -> Game {
        let mut game = Game::new(rules);
        while !game.is_over() {
            let player = match game.position().to_move() {
                Side::First => &mut *first,
                Side::Second => &mut *second,
            };
            let mv = player.choose_move(&game, &SearchLimits::default());
            game.play(mv.unwrap().unwrap()).unwrap();
        }
        game
    }

    fn report(level: Level, limits: SearchLimits) -> SearchReport {
        let mut player = AlphaBetaPlayer::new(level, 0);
        let mv = player.choose_move(&Game::new(DONUTS), &limits).unwrap();
        assert!(mv.is_some());
        player.last_search().unwrap()
    }

    #[test]
    fn hard_never_gives_a_point_away() {
        let solution = Solution::compute(Topology::Torus);
        for seed in 0..10 {
            let mut hard = AlphaBetaPlayer::new(Level::Hard, seed);
            let mut greedy = GreedyPlayer::new(seed);
            let mut game = Game::new(DONUTS);
            while !game.is_over() {
                let before = solution.margin_before_komi(game.position());
                let hard_moves = game.position().to_move() == Side::First;
                let player: &mut dyn Player = if hard_moves { &mut hard } else { &mut greedy };
                let mv = player.choose_move(&game, &SearchLimits::default());
                game.play(mv.unwrap().unwrap()).unwrap();
                if hard_moves {
                    let after = solution.margin_before_komi(game.position());
                    assert_eq!(after, before, "seed {seed}: {:?}", game.moves());
                }
            }
        }
    }

    #[test]
    fn hard_reports_the_exact_result() {
        let report = report(Level::Hard, SearchLimits::default());
        // Perfect play is a draw at the normal komi.
        assert_eq!(report.score.points, 0.0);
        assert!(report.score.exact);
        // The count includes the depths before the last one.
        let last = Searcher::new(DONUTS, SquareControl).search(&Position::new(DONUTS), u32::MAX);
        assert!(report.nodes > last.nodes);
    }

    #[test]
    fn weaker_levels_stop_at_their_depth() {
        assert_eq!(report(Level::Easy, SearchLimits::default()).depth, 1);
        assert_eq!(report(Level::Medium, SearchLimits::default()).depth, 5);
    }

    #[test]
    fn the_depth_limit_lowers_the_depth_but_never_raises_it() {
        let depth = |level, depth| {
            let limits = SearchLimits {
                depth: Some(depth),
                ..SearchLimits::default()
            };
            report(level, limits).depth
        };
        assert_eq!(depth(Level::Hard, 4), 4);
        assert_eq!(depth(Level::Medium, 9), 5);
        assert_eq!(depth(Level::Hard, 0), 1);
    }

    #[test]
    fn a_player_without_time_still_looks_one_ply_ahead() {
        let limits = SearchLimits {
            move_time: Some(Duration::ZERO),
            ..SearchLimits::default()
        };
        assert_eq!(report(Level::Hard, limits).depth, 1);
    }

    #[test]
    fn the_seed_decides_among_equally_good_moves() {
        let first_move = |seed| {
            let mut player = AlphaBetaPlayer::new(Level::Hard, seed);
            let limits = SearchLimits::default();
            player.choose_move(&Game::new(DONUTS), &limits).unwrap()
        };
        assert_eq!(first_move(3), first_move(3));
        // Every opening of British Donuts is equally good.
        assert!((0..20).any(|seed| first_move(seed) != first_move(3)));
    }

    #[test]
    fn earlier_games_do_not_influence_a_new_one() {
        let game_after = |games| {
            let mut player = AlphaBetaPlayer::new(Level::Medium, 0);
            for _ in 0..games {
                play(&mut player, &mut GreedyPlayer::new(1), DONUTS);
            }
            player.rng = StdRng::seed_from_u64(7);
            player.new_game(DONUTS).unwrap();
            play(&mut player, &mut GreedyPlayer::new(2), DONUTS)
        };
        assert_eq!(game_after(0).moves(), game_after(3).moves());
    }

    #[test]
    fn a_player_can_change_rules_between_games() {
        let mut player = AlphaBetaPlayer::new(Level::Medium, 0);
        let mut greedy = GreedyPlayer::new(0);
        for rules in [Rules::BRITISH_SQUARES, DONUTS, Rules::BRITISH_SQUARES] {
            assert!(play(&mut player, &mut greedy, rules).is_over());
        }
    }

    #[test]
    fn a_finished_game_has_no_move_and_no_report() {
        let mut player = AlphaBetaPlayer::new(Level::Medium, 0);
        let mut greedy = GreedyPlayer::new(0);
        let game = play(&mut player, &mut greedy, DONUTS);
        let choice = player.choose_move(&game, &SearchLimits::default());
        assert_eq!(choice, Ok(None));
        assert_eq!(player.last_search(), None);
    }

    #[test]
    fn each_level_beats_the_one_below() {
        for (stronger, weaker) in [(Level::Medium, Level::Easy), (Level::Hard, Level::Medium)] {
            let (mut wins, mut losses) = (0, 0);
            for seed in 0..40 {
                let mut stronger = AlphaBetaPlayer::new(stronger, seed);
                let mut weaker = AlphaBetaPlayer::new(weaker, seed);
                let (game, side) = if seed % 2 == 0 {
                    (play(&mut stronger, &mut weaker, DONUTS), Side::First)
                } else {
                    (play(&mut weaker, &mut stronger, DONUTS), Side::Second)
                };
                match game.outcome().unwrap() {
                    Outcome::Win(winner) if winner == side => wins += 1,
                    Outcome::Win(_) => losses += 1,
                    Outcome::Draw => {}
                }
            }
            assert!(wins > losses, "{stronger:?} won {wins}, lost {losses}");
        }
    }
}
