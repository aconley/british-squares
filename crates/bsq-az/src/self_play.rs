//! Games that the agent plays against itself, for the net to learn from.
//!
//! Every move is chosen by a tree search, which finds better moves than the net
//! suggests on its own. The net then learns to suggest what the search found, and
//! to expect the result that the game had, which makes the next search better
//! still.
//!
//! The games must not all be the same, or the net would only learn about a few
//! positions. Two things vary them, both from AlphaZero:
//!
//! - **Sampled openings.** The first [`SAMPLED_PLACEMENTS`] placements of a game are
//!   picked at random, each with the share of the simulations that it got as its
//!   chance. After those, the most visited move is played, so that the result says
//!   something about the positions before.
//! - **Noise.** Before each search, random numbers are mixed into the priors of the
//!   moves at the root. So once in a while the search looks closely at a
//!   move that the net thinks nothing of, and the net finds out if that was wrong.
//!
//! The komi can vary from game to game too, for two reasons:
//!
//! - **One net can play at any komi.** The komi is one of its inputs, but it only
//!   learns what the input means if it sees different values.
//! - **It learns how far ahead each side is.** The net learns above all from who won.
//!   At a single komi, winning by 1 point looks the same as winning by 5. When the
//!   komi varies, such positions lead to different results.
//!
//! The price is that fewer games are played at the usual komi.
//!
//! Many games are played side by side. Each needs one position judged at a time, so
//! together they give the evaluator a batch, which a net judges much faster than
//! the same positions one by one.

use std::num::{NonZeroU32, NonZeroUsize};

use bsq_core::{Move, Position, Rules, Square};
use rand::{Rng, RngExt, seq::IndexedRandom};

use crate::{
    Evaluator, EvaluatorError, NetInput, TrainingRecord,
    tree_search::{Leaf, Tree},
};

/// How many placements of a game are picked at random instead of playing the most
/// visited move. That is about half of a game, so that the openings differ but
/// most endings are played well. Forced placements don't count.
const SAMPLED_PLACEMENTS: usize = 8;

/// The games to play.
#[derive(Clone, Copy, Debug)]
pub struct SelfPlaySettings {
    /// The rules, with the komi in the middle of the range to play with.
    pub rules: Rules,
    /// How far the komi of a game may be from the one in `rules`, up or down. All
    /// values in the range are equally likely. From 0 to 25: no margin is larger.
    pub komi_spread: i8,
    /// How many games to play.
    pub games: usize,
    /// How many games to play side by side, which is also the size of the batches
    /// for the evaluator.
    pub parallel_games: NonZeroUsize,
    /// How many simulations to run for each move.
    pub simulations: NonZeroU32,
}

/// Plays games in which `evaluator` guides both sides, and returns what there is to
/// learn from every position in which a player had a choice.
pub fn play_against_itself(
    settings: &SelfPlaySettings,
    evaluator: &mut impl Evaluator,
    rng: &mut impl Rng,
) -> Result<Vec<TrainingRecord>, EvaluatorError> {
    let mut records = Vec::new();
    let mut games_to_start = settings.games;
    let mut games: Vec<GameInProgress> = Vec::new();
    loop {
        // Every game that is started is also finished. Stopping early instead would
        // leave out mostly long games.
        while games.len() < settings.parallel_games.get() && games_to_start > 0 {
            games.push(GameInProgress::new(
                rules_with_random_komi(settings, rng),
                settings,
            ));
            games_to_start -= 1;
        }
        if games.is_empty() {
            return Ok(records);
        }

        let mut leaves = Vec::with_capacity(games.len());
        games.retain_mut(|game| match game.next_leaf(rng) {
            Some(leaf) => {
                leaves.push(leaf);
                true
            }
            None => {
                records.extend(game.records());
                false
            }
        });
        if leaves.is_empty() {
            continue;
        }

        let inputs: Vec<_> = leaves
            .iter()
            .map(|leaf| NetInput::new(&leaf.position))
            .collect();
        let judgments = evaluator.evaluate(&inputs)?;
        for ((game, leaf), judgment) in games.iter_mut().zip(leaves).zip(&judgments) {
            let judges_root = leaf.is_root();
            game.tree.expand(leaf, judgment);
            if judges_root {
                game.tree.add_noise_to_root(rng);
            }
        }
    }
}

fn rules_with_random_komi(settings: &SelfPlaySettings, rng: &mut impl Rng) -> Rules {
    let spread = settings.komi_spread;
    Rules {
        komi: settings.rules.komi + rng.random_range(-spread..=spread),
        ..settings.rules
    }
}

struct GameInProgress {
    position: Position,
    /// The search for the move in `position`.
    tree: Tree,
    /// How many more simulations that search needs.
    simulations_left: u32,
    simulations_per_move: u32,
    /// The positions so far in which a player had a choice, and how the search
    /// spread its simulations over the squares.
    searched: Vec<(Position, [f32; Square::COUNT])>,
}

impl GameInProgress {
    fn new(rules: Rules, settings: &SelfPlaySettings) -> Self {
        let position = Position::new(rules);
        // The first simulation only judges the position itself.
        let simulations_per_move = settings.simulations.get().saturating_add(1);
        Self {
            position,
            tree: Tree::new(position),
            simulations_left: simulations_per_move,
            simulations_per_move,
            searched: Vec::new(),
        }
    }

    /// Plays on until a position has to be judged, and returns it, or `None` once
    /// the game is over.
    fn next_leaf(&mut self, rng: &mut impl Rng) -> Option<Leaf> {
        while !self.position.is_over() {
            let placements = self.position.legal_placements();
            if placements.count() <= 1 {
                // A search would find nothing out about a forced move.
                self.play(placements.iter().next().map_or(Move::Pass, Move::Place));
            } else if self.simulations_left == 0 {
                let mv = self.choose_move(rng);
                self.play(mv);
            } else {
                self.simulations_left -= 1;
                if let Some(leaf) = self.tree.find_leaf() {
                    return Some(leaf);
                }
            }
        }
        None
    }

    /// Ends the search, and picks a move by what it found.
    fn choose_move(&mut self, rng: &mut impl Rng) -> Move {
        let result = self.tree.result();
        let sampled = self.searched.len() < SAMPLED_PLACEMENTS;
        self.searched.push((self.position, result.policy));
        if sampled {
            let squares: Vec<Square> = self.position.legal_placements().iter().collect();
            let square = squares
                .choose_weighted(rng, |square| result.policy[square.index()])
                .expect("the shares of the legal placements add up to 1");
            Move::Place(*square)
        } else {
            result.best_move.expect("the game is not over")
        }
    }

    fn play(&mut self, mv: Move) {
        self.position.play_unchecked(mv);
        self.tree = Tree::new(self.position);
        self.simulations_left = self.simulations_per_move;
    }

    /// What there is to learn from the finished game.
    fn records(&self) -> impl Iterator<Item = TrainingRecord> {
        self.searched
            .iter()
            .map(|(position, policy)| TrainingRecord::new(position, *policy, &self.position))
    }
}

#[cfg(test)]
mod tests {
    use rand::{SeedableRng, rngs::StdRng};

    use super::*;
    use crate::{
        Judgment,
        evaluator::{JudgeWith, uniform_judgment},
    };

    fn settings() -> SelfPlaySettings {
        SelfPlaySettings {
            rules: Rules::BRITISH_SQUARES,
            komi_spread: 0,
            games: 5,
            parallel_games: NonZeroUsize::new(3).unwrap(),
            simulations: NonZeroU32::new(20).unwrap(),
        }
    }

    fn play(settings: &SelfPlaySettings, seed: u64) -> Vec<TrainingRecord> {
        let mut rng = StdRng::seed_from_u64(seed);
        play_against_itself(settings, &mut JudgeWith(uniform_judgment), &mut rng).unwrap()
    }

    /// The records of positions with no pieces, so one for each game.
    fn openings(records: &[TrainingRecord]) -> Vec<&TrainingRecord> {
        let empty = |record: &&TrainingRecord| {
            (record.input.own_pieces | record.input.opponent_pieces).is_empty()
        };
        records.iter().filter(empty).collect()
    }

    /// The square of the placement between two positions that follow each other, or
    /// `None` if there were also forced placements in between.
    fn placed(before: &TrainingRecord, after: &TrainingRecord) -> Option<Square> {
        let pieces =
            |record: &TrainingRecord| record.input.own_pieces | record.input.opponent_pieces;
        let new: Vec<_> = Square::all()
            .filter(|&square| pieces(after).contains(square) && !pieces(before).contains(square))
            .collect();
        assert!(!new.is_empty());
        (new.len() == 1).then(|| new[0])
    }

    #[test]
    fn every_game_is_played_to_the_end() {
        let records = play(&settings(), 0);
        assert_eq!(openings(&records).len(), 5);
        for record in &records {
            // Placed pieces stay, and at the end nobody can place any more.
            let input = &record.input;
            assert_eq!(
                input.own_pieces & record.own_pieces_at_end,
                input.own_pieces
            );
            assert!(input.own_open.count() > 1);
            let pieces = record.own_pieces_at_end | record.opponent_pieces_at_end;
            assert!(pieces.count() >= 9, "{record:?}");
        }
    }

    #[test]
    fn the_opening_is_sampled_and_the_rest_is_the_most_visited_move() {
        let one_game = SelfPlaySettings {
            games: 1,
            ..settings()
        };
        let mut surprises = 0;
        for seed in 0..10 {
            let records = play(&one_game, seed);
            for (index, pair) in records.windows(2).enumerate() {
                let Some(square) = placed(&pair[0], &pair[1]) else {
                    continue;
                };
                let share = pair[0].policy[square.index()];
                let highest = pair[0].policy.iter().copied().fold(0.0, f32::max);
                assert!(share > 0.0);
                if index >= SAMPLED_PLACEMENTS {
                    assert_eq!(share, highest);
                } else if share < highest {
                    surprises += 1;
                }
            }
        }
        assert!(surprises > 10, "{surprises}");
    }

    #[test]
    fn openings_are_sampled_by_their_share_of_the_simulations() {
        // Half of the prior is on a1, so it gets far more simulations than others.
        let likes_a1 = |input: &NetInput| {
            let mut judgment = uniform_judgment(input);
            judgment.policy[0] = 1.0;
            judgment
        };
        // One after the other, so that the records of a game stay together.
        let settings = SelfPlaySettings {
            games: 300,
            parallel_games: NonZeroUsize::MIN,
            ..settings()
        };
        let mut rng = StdRng::seed_from_u64(0);
        let records = play_against_itself(&settings, &mut JudgeWith(likes_a1), &mut rng).unwrap();
        let a1 = Square::all().next().unwrap();
        let (mut expected, mut started_with_a1) = (0.0, 0.0);
        for pair in records.windows(2) {
            if (pair[0].input.own_pieces | pair[0].input.opponent_pieces).is_empty() {
                expected += pair[0].policy[0];
                if placed(&pair[0], &pair[1]) == Some(a1) {
                    started_with_a1 += 1.0;
                }
            }
        }
        assert!(60.0 < expected && expected < 270.0, "{expected}");
        let difference: f32 = started_with_a1 - expected;
        assert!(difference.abs() < 30.0, "{started_with_a1} {expected}");
    }

    #[test]
    fn every_move_gets_all_its_simulations() {
        for record in play(&settings(), 0) {
            for share in record.policy {
                let count = share * 20.0;
                assert!((count - count.round()).abs() < 1e-4, "{share}");
            }
            assert!((record.policy.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        }
    }

    #[test]
    fn noise_makes_the_search_try_moves_that_the_net_dismisses() {
        // All of the prior is on the first legal placement.
        let sure_of_the_first = |input: &NetInput| {
            let mut policy = [0.0; Square::COUNT];
            policy[input.own_open.iter().next().unwrap().index()] = 1.0;
            Judgment { policy, value: 0.0 }
        };
        let mut rng = StdRng::seed_from_u64(0);
        let settings = SelfPlaySettings {
            simulations: NonZeroU32::new(100).unwrap(),
            ..settings()
        };
        let records =
            play_against_itself(&settings, &mut JudgeWith(sure_of_the_first), &mut rng).unwrap();
        for opening in openings(&records) {
            let tried = opening.policy.iter().filter(|&&share| share > 0.0).count();
            assert!(tried > 3, "{tried}");
        }
    }

    #[test]
    fn every_game_gets_the_judgments_of_its_own_positions() {
        // All of the prior is on the last legal placement, which differs from game to
        // game, so that is where most simulations must go.
        let last = |record: &NetInput| record.own_open.iter().last().unwrap().index();
        let mut evaluator = JudgeWith(|input: &NetInput| {
            let mut policy = [0.0; Square::COUNT];
            policy[last(input)] = 1.0;
            Judgment { policy, value: 0.0 }
        });
        let settings = SelfPlaySettings {
            games: 20,
            parallel_games: NonZeroUsize::new(10).unwrap(),
            ..settings()
        };
        let mut rng = StdRng::seed_from_u64(0);
        let records = play_against_itself(&settings, &mut evaluator, &mut rng).unwrap();
        // Later, the search also sees finished games.
        let early = records.iter().filter(|r| r.input.own_open.count() > 12);
        for record in early {
            assert!(record.policy[last(&record.input)] > 0.5, "{record:?}");
        }
    }

    #[test]
    fn the_komi_takes_every_value_in_its_range() {
        let settings = SelfPlaySettings {
            komi_spread: 2,
            games: 100,
            simulations: NonZeroU32::new(1).unwrap(),
            ..settings()
        };
        let records = play(&settings, 0);
        let mut komis: Vec<i8> = openings(&records)
            .iter()
            .map(|record| record.input.komi)
            .collect();
        komis.sort_unstable();
        komis.dedup();
        // The first player gives the komi away.
        assert_eq!(komis, [-4, -3, -2, -1, 0]);
    }

    /// Remembers how many positions it was asked about each time.
    struct CountsPositions(Vec<usize>);

    impl Evaluator for CountsPositions {
        fn evaluate(&mut self, inputs: &[NetInput]) -> Result<Vec<Judgment>, EvaluatorError> {
            self.0.push(inputs.len());
            JudgeWith(uniform_judgment).evaluate(inputs)
        }
    }

    #[test]
    fn games_share_batches() {
        let mut evaluator = CountsPositions(Vec::new());
        let mut rng = StdRng::seed_from_u64(0);
        let settings = SelfPlaySettings {
            games: 30,
            ..settings()
        };
        play_against_itself(&settings, &mut evaluator, &mut rng).unwrap();
        let batches = evaluator.0;
        assert!(batches.iter().all(|size| (1..=3).contains(size)));
        let full = batches.iter().filter(|&&size| size == 3).count();
        assert!(full > batches.len() / 2, "{full} of {}", batches.len());
    }
}
