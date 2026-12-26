//! The player that chooses its moves with a net and a tree search.

use std::{num::NonZeroU32, slice, time::Instant};

use bsq_core::{Move, Rules, Topology};
use bsq_players::{Game, Player, PlayerError, SearchLimits};

use crate::{
    Evaluator, EvaluatorError,
    tree_search::{Tree, judge},
};

/// Plays with a tree search guided by an [`Evaluator`], normally a trained net, and
/// without the exact solution.
///
/// It always plays the move that the search visited most, so with the same evaluator
/// and enough time, it answers the same game with the same move. Each move gets a new
/// search. Of the [`SearchLimits`], it follows the move time but not the depth, since
/// this search looks further ahead in some places than in others.
///
/// It gives no [`last_search`](Player::last_search) report, which would need the margin
/// that it expects. The search only knows the chances of winning and losing.
pub struct AlphaZeroPlayer<E> {
    evaluator: E,
    topology: Topology,
    simulations: NonZeroU32,
}

impl<E: Evaluator> AlphaZeroPlayer<E> {
    /// Creates a player for the variant with this `topology`, which `evaluator` must
    /// be for. It looks at `simulations` positions for each move, or fewer if the time
    /// runs out.
    pub fn new(evaluator: E, topology: Topology, simulations: NonZeroU32) -> Self {
        Self {
            evaluator,
            topology,
            simulations,
        }
    }

    fn search(
        &mut self,
        game: &Game,
        limits: &SearchLimits,
    ) -> Result<Option<Move>, EvaluatorError> {
        let start = Instant::now();
        let has_time = || limits.move_time.is_none_or(|limit| start.elapsed() < limit);
        let mut tree = Tree::new(*game.position());
        // The first step only judges the position itself. The second always runs too,
        // so that there is a visited move to play.
        for step in 0..=self.simulations.get() {
            if step > 1 && !has_time() {
                break;
            }
            if let Some(leaf) = tree.find_leaf() {
                let judgments = judge(slice::from_ref(&leaf), &mut self.evaluator)?;
                tree.expand(leaf, &judgments[0]);
            }
        }
        Ok(tree.result().best_move)
    }
}

impl<E: Evaluator> Player for AlphaZeroPlayer<E> {
    fn name(&self) -> &str {
        "alphazero"
    }

    fn new_game(&mut self, rules: Rules) -> Result<(), PlayerError> {
        if rules.topology == self.topology {
            return Ok(());
        }
        Err(PlayerError::Failed(format!(
            "the net is for the {} board, not for the {}",
            self.topology, rules.topology
        )))
    }

    fn choose_move(
        &mut self,
        game: &Game,
        limits: &SearchLimits,
    ) -> Result<Option<Move>, PlayerError> {
        // Not every caller starts games with `new_game`.
        self.new_game(game.rules())?;
        // There is nothing to choose.
        if game.position().is_legal(Move::Pass) {
            return Ok(Some(Move::Pass));
        }
        self.search(game, limits)
            .map_err(|error| PlayerError::Failed(error.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use std::{cell::Cell, time::Duration};

    use super::*;
    use crate::NetInput;
    use crate::{
        evaluator::{JudgeWith, uniform_judgment},
        search_tree,
    };

    fn simulations(count: u32) -> NonZeroU32 {
        NonZeroU32::new(count).unwrap()
    }

    fn game_after(rules: Rules, moves: &str) -> Game {
        let moves = moves.split_whitespace().map(|mv| mv.parse().unwrap());
        Game::from_moves(rules, moves).unwrap()
    }

    /// How many positions a player with 1000 simulations judges for its first move.
    fn positions_judged(limits: &SearchLimits) -> u32 {
        let judged = Cell::new(0);
        let evaluator = JudgeWith(|input: &NetInput| {
            judged.set(judged.get() + 1);
            uniform_judgment(input)
        });
        let mut player = AlphaZeroPlayer::new(evaluator, Topology::Plane, simulations(1000));
        let game = Game::new(Rules::BRITISH_SQUARES);
        assert!(player.choose_move(&game, limits).unwrap().is_some());
        judged.get()
    }

    #[test]
    fn plays_the_move_that_the_tree_search_finds() {
        for moves in ["", "a1 c3 b1"] {
            let game = game_after(Rules::BRITISH_SQUARES, moves);
            let count = simulations(300);
            let found = search_tree(game.position(), &mut JudgeWith(uniform_judgment), count);
            let mut player =
                AlphaZeroPlayer::new(JudgeWith(uniform_judgment), Topology::Plane, count);
            assert_eq!(
                player.choose_move(&game, &SearchLimits::default()).unwrap(),
                found.unwrap().best_move,
                "after {moves:?}"
            );
        }
    }

    #[test]
    fn passes_without_searching() {
        let evaluator = JudgeWith(|_: &NetInput| panic!("there is nothing to judge"));
        let mut player = AlphaZeroPlayer::new(evaluator, Topology::Plane, simulations(10));
        let game = game_after(Rules::BRITISH_SQUARES, "e2 c5 e4 d1 c2 a3 b4 d3 a5 d5 a1");
        let choice = player.choose_move(&game, &SearchLimits::default());
        assert_eq!(choice, Ok(Some(Move::Pass)));
    }

    #[test]
    fn plays_a_legal_game_to_the_end_with_the_fewest_simulations() {
        let mut player =
            AlphaZeroPlayer::new(JudgeWith(uniform_judgment), Topology::Torus, simulations(1));
        let mut game = Game::new(Rules::BRITISH_DONUTS);
        while let Some(mv) = player.choose_move(&game, &SearchLimits::default()).unwrap() {
            game.play(mv).unwrap();
        }
        assert!(game.is_over());
    }

    #[test]
    fn stops_when_the_time_is_up() {
        let no_time = SearchLimits {
            move_time: Some(Duration::ZERO),
            ..SearchLimits::default()
        };
        // The position itself, and the one after the move that it plays.
        assert_eq!(positions_judged(&no_time), 2);
        assert_eq!(positions_judged(&SearchLimits::default()), 1001);
    }

    #[test]
    fn refuses_the_variant_that_the_net_is_not_for() {
        let mut player = AlphaZeroPlayer::new(
            JudgeWith(uniform_judgment),
            Topology::Plane,
            simulations(10),
        );
        let refused = Err(PlayerError::Failed(
            "the net is for the plane board, not for the torus".to_owned(),
        ));
        assert_eq!(player.new_game(Rules::BRITISH_DONUTS), refused);
        let donuts = Game::new(Rules::BRITISH_DONUTS);
        let choice = player.choose_move(&donuts, &SearchLimits::default());
        assert_eq!(choice.map(|_| ()), refused);
        // Any komi is fine.
        let rules = Rules {
            komi: -3,
            ..Rules::BRITISH_SQUARES
        };
        assert_eq!(player.new_game(rules), Ok(()));
    }

    #[test]
    fn an_evaluator_that_fails_makes_the_player_fail() {
        struct Broken;
        impl Evaluator for Broken {
            fn evaluate(&mut self, _: &[NetInput]) -> Result<Vec<crate::Judgment>, EvaluatorError> {
                Err(EvaluatorError("broken".to_owned()))
            }
        }
        let mut player = AlphaZeroPlayer::new(Broken, Topology::Plane, simulations(10));
        let game = Game::new(Rules::BRITISH_SQUARES);
        assert_eq!(
            player.choose_move(&game, &SearchLimits::default()),
            Err(PlayerError::Failed("broken".to_owned()))
        );
    }
}
