//! A player that looks its moves up in the exact solution.

use std::cmp::Ordering;
use std::sync::LazyLock;

use bsq_core::{Move, Position, Rules, Topology};
use bsq_players::{Game, Player, PlayerError, SearchLimits};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::seq::IndexedRandom;

use crate::Solution;

/// Plays perfectly: always a move that keeps the best final margin it can still
/// force, so it never gives a point away.
///
/// Several moves are often equally good. Among those it prefers the ones after
/// which the largest share of the opponent's replies are mistakes, meaning that
/// they lose at least a point, and picks one of these at random.
///
/// It solves the variant in [`new_game`](Player::new_game): at once for British
/// Donuts, but for British Squares in about ten seconds with optimization. The
/// result is kept until the program ends and shared by all perfect players, so
/// this happens once for each variant.
pub struct PerfectPlayer {
    rng: StdRng,
}

impl PerfectPlayer {
    /// Creates a player whose choices among equally good moves are determined by
    /// `seed`.
    pub fn new(seed: u64) -> Self {
        Self {
            rng: StdRng::seed_from_u64(seed),
        }
    }
}

impl Player for PerfectPlayer {
    fn name(&self) -> &str {
        "perfect"
    }

    fn new_game(&mut self, rules: Rules) -> Result<(), PlayerError> {
        shared_solution(rules.topology);
        Ok(())
    }

    fn choose_move(
        &mut self,
        game: &Game,
        _limits: &SearchLimits,
    ) -> Result<Option<Move>, PlayerError> {
        let position = game.position();
        if position.is_over() {
            return Ok(None);
        }
        if position.legal_placements().is_empty() {
            return Ok(Some(Move::Pass));
        }
        let solution = shared_solution(position.rules().topology);
        let moves = best_moves(solution, position);
        Ok(moves.choose(&mut self.rng).copied())
    }
}

/// The solution of a variant, computed when first asked for.
fn shared_solution(topology: Topology) -> &'static Solution {
    static PLANE: LazyLock<Solution> = LazyLock::new(|| Solution::compute(Topology::Plane));
    static TORUS: LazyLock<Solution> = LazyLock::new(|| Solution::compute(Topology::Torus));
    match topology {
        Topology::Plane => &PLANE,
        Topology::Torus => &TORUS,
    }
}

/// The placements that keep the margin of `position` and, among those, leave
/// the opponent the smallest share of correct replies. Empty if there is no
/// legal placement.
fn best_moves(solution: &Solution, position: &Position) -> Vec<Move> {
    let mut best = Vec::new();
    let mut fewest = Replies { correct: 1, all: 1 };
    for CorrectPlacement { mv, after } in correct_placements(solution, position) {
        let replies = Replies::to(solution, &after);
        match replies.compare_share(fewest) {
            Ordering::Less => {
                fewest = replies;
                best = vec![mv];
            }
            Ordering::Equal => best.push(mv),
            Ordering::Greater => {}
        }
    }
    best
}

/// A placement after which perfect play still ends with the same margin.
struct CorrectPlacement {
    mv: Move,
    /// The position that the placement leads to.
    after: Position,
}

/// The correct placements in `position`.
fn correct_placements(
    solution: &Solution,
    position: &Position,
) -> impl Iterator<Item = CorrectPlacement> {
    let margin = margin(solution, position);
    let placements = position.legal_placements().iter().map(Move::Place);
    placements
        .map(|mv| {
            let mut after = *position;
            after.play_unchecked(mv);
            CorrectPlacement { mv, after }
        })
        .filter(move |placement| self::margin(solution, &placement.after) == margin)
}

fn margin(solution: &Solution, position: &Position) -> i8 {
    solution
        .margin_before_komi(position)
        .expect("a position reached by legal moves is in the solution")
}

/// How many of the replies open to a player are correct.
#[derive(Clone, Copy)]
struct Replies {
    /// The number of replies that do not lose a point.
    correct: usize,
    /// The number of legal replies, correct or not.
    all: usize,
}

impl Replies {
    /// The replies in `position`. A player who has to pass, or whose game is
    /// over, cannot go wrong, which counts as one reply, a correct one.
    fn to(solution: &Solution, position: &Position) -> Self {
        let all = position.legal_placements().count();
        if all == 0 {
            return Self { correct: 1, all: 1 };
        }
        let correct = correct_placements(solution, position).count();
        Self { correct, all }
    }

    /// Compares the share of these replies that is correct with that of `other`.
    fn compare_share(self, other: Self) -> Ordering {
        // Compares the fractions `correct / all` without rounding.
        (self.correct * other.all).cmp(&(other.correct * self.all))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use bsq_players::RandomPlayer;
    use proptest::prelude::*;

    use super::*;

    /// British Donuts, which is quick to solve.
    const RULES: Rules = Rules::BRITISH_DONUTS;

    fn choose(player: &mut impl Player, game: &Game) -> Option<Move> {
        player.choose_move(game, &SearchLimits::default()).unwrap()
    }

    /// A game after up to `plies` random moves (fewer if it ends first).
    fn random_game(seed: u64, plies: usize) -> Game {
        let mut random = RandomPlayer::new(seed);
        let mut game = Game::new(RULES);
        for _ in 0..plies {
            match choose(&mut random, &game) {
                Some(mv) => game.play(mv).unwrap(),
                None => break,
            }
        }
        game
    }

    fn after(position: &Position, mv: Move) -> Position {
        let mut after = *position;
        after.play(mv).unwrap();
        after
    }

    /// The share of the replies in `position` that lose at least a point.
    fn share_of_mistakes(position: &Position) -> f64 {
        let solution = shared_solution(RULES.topology);
        let placements = position.legal_placements();
        if placements.is_empty() {
            return 0.0;
        }
        let mistakes = placements
            .iter()
            .filter(|&square| {
                margin(solution, &after(position, Move::Place(square)))
                    != margin(solution, position)
            })
            .count();
        mistakes as f64 / placements.count() as f64
    }

    proptest! {
        #[test]
        fn no_move_gives_a_point_away(seed in any::<u64>(), plies in 0..15usize) {
            let game = random_game(seed, plies);
            if let Some(mv) = choose(&mut PerfectPlayer::new(seed), &game) {
                let solution = shared_solution(RULES.topology);
                let position = game.position();
                prop_assert_eq!(
                    margin(solution, &after(position, mv)),
                    margin(solution, position)
                );
            }
        }

        #[test]
        fn no_equally_good_move_invites_more_mistakes(
            seed in any::<u64>(),
            plies in 0..15usize,
        ) {
            let game = random_game(seed, plies);
            let position = game.position();
            prop_assume!(!position.legal_placements().is_empty());
            let chosen = choose(&mut PerfectPlayer::new(seed), &game).unwrap();
            let chosen = share_of_mistakes(&after(position, chosen));
            let solution = shared_solution(RULES.topology);
            for square in position.legal_placements() {
                let other = after(position, Move::Place(square));
                if margin(solution, &other) == margin(solution, position) {
                    prop_assert!(share_of_mistakes(&other) <= chosen);
                }
            }
        }
    }

    #[test]
    fn different_seeds_choose_different_openings() {
        let game = Game::new(RULES);
        let openings: HashSet<Move> = (0..20)
            .map(|seed| choose(&mut PerfectPlayer::new(seed), &game).unwrap())
            .collect();
        assert!(openings.len() > 1, "every seed chose {openings:?}");
    }

    #[test]
    fn the_player_passes_when_no_placement_is_legal() {
        let game = (0..1000)
            .flat_map(|seed| (1..40).map(move |plies| random_game(seed, plies)))
            .find(|game| !game.is_over() && game.position().legal_placements().is_empty())
            .expect("some random game reaches a forced pass");
        assert_eq!(choose(&mut PerfectPlayer::new(0), &game), Some(Move::Pass));
    }

    #[test]
    fn there_is_no_move_when_the_game_is_over() {
        let game = random_game(0, usize::MAX);
        assert!(game.is_over());
        assert_eq!(choose(&mut PerfectPlayer::new(0), &game), None);
    }
}
