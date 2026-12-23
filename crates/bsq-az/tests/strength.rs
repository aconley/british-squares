//! Checks that the tree search makes a player stronger, by grading its moves
//! against the exact solution.

use std::num::NonZeroU32;

use bsq_az::{Evaluator, EvaluatorError, Judgment, NetInput, search_tree};
use bsq_core::{Move, Rules, Square};
use bsq_players::{Game, Player, PlayerError, RandomPlayer, SearchLimits};
use bsq_referee::run_tournament;

/// Stands in for a net that has learned a little: expects a player to win who has
/// more pieces, and more squares that only it can still use. It has no opinion
/// about moves.
struct CountsSquares;

impl Evaluator for CountsSquares {
    fn evaluate(&mut self, inputs: &[NetInput]) -> Result<Vec<Judgment>, EvaluatorError> {
        Ok(inputs.iter().map(Self::judge).collect())
    }
}

impl CountsSquares {
    fn judge(input: &NetInput) -> Judgment {
        let [own, opponent, own_open, opponent_open, komi] =
            input.planes().map(|plane| plane.iter().sum::<f32>());
        // The komi is on every square, so its sum counts it 25 times.
        let komi = komi / Square::COUNT as f32;
        let lead = own - opponent + 0.7 * (own_open - opponent_open) + komi;
        Judgment {
            policy: [1.0 / own_open; Square::COUNT],
            value: (lead / 2.0).tanh(),
        }
    }
}

struct TreeSearchPlayer {
    name: &'static str,
    simulations: u32,
}

impl Player for TreeSearchPlayer {
    fn name(&self) -> &str {
        self.name
    }

    fn choose_move(
        &mut self,
        game: &Game,
        _limits: &SearchLimits,
    ) -> Result<Option<Move>, PlayerError> {
        let simulations = NonZeroU32::new(self.simulations).unwrap();
        search_tree(game.position(), &mut CountsSquares, simulations)
            .map(|result| result.best_move)
            .map_err(|error| PlayerError::Failed(error.to_string()))
    }
}

#[test]
fn more_simulations_give_fewer_points_away() {
    let player = |name, simulations| Box::new(TreeSearchPlayer { name, simulations });
    let mut players: Vec<Box<dyn Player>> = vec![
        Box::new(RandomPlayer::new(0)),
        player("few", 20),
        player("many", 1000),
    ];
    let limits = SearchLimits::default();
    let standings = run_tournament(&mut players, 20, Rules::BRITISH_DONUTS, &limits, |_| ());
    let [random, few, many] =
        [0, 1, 2].map(|player| standings[player].grade.points_lost_per_placement());
    assert!(
        many < few / 2.0 && few < 0.8 * random,
        "{random} {few} {many}"
    );
}
