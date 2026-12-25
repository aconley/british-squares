//! Grades a net against the exact solution, to see how much it has learned.
//!
//! The net has to find a move in positions from random games, which cover much more
//! than the few lines of good play. Only positions count in which some placements
//! give away a win or a draw and others don't. How large the final margin is does
//! not matter, because the net only learns to get the best result.

use std::num::NonZeroU32;

use bsq_az::{Evaluator, EvaluatorError, NetInput, search_trees};
use bsq_core::{Bitboard, Move, Position, Rules, Square};
use bsq_oracle::Solution;
use rand::{RngExt, SeedableRng, rngs::StdRng, seq::IteratorRandom};

/// How far the komi of a position may be from the usual one, up or down. It is the same
/// for every net, so that their grades can be compared.
const KOMI_SPREAD: i8 = 4;

/// A position to test a net on, with the answer: the placements that keep the best
/// result that the player to move can get.
pub struct SolvedPosition {
    position: Position,
    correct: Bitboard,
}

impl SolvedPosition {
    pub fn position(&self) -> &Position {
        &self.position
    }
}

/// Finds `count` positions in which a player can go wrong, at komis around the one in
/// `rules`. A few of them can be the same.
///
/// They are the same positions every time, so that grades can be compared.
pub fn graded_positions(rules: Rules, count: usize) -> Vec<SolvedPosition> {
    let mut rng = StdRng::seed_from_u64(0);
    let solution = Solution::shared(rules.topology);
    let mut solved = Vec::with_capacity(count);
    while solved.len() < count {
        let mut position = Position::new(Rules {
            komi: rules.komi + rng.random_range(-KOMI_SPREAD..=KOMI_SPREAD),
            ..rules
        });
        let mut found = Vec::new();
        while !position.is_over() {
            let placements = position.legal_placements();
            let correct = correct_placements(&position, solution);
            if correct != placements {
                found.push(SolvedPosition { position, correct });
            }
            let mv = placements
                .iter()
                .choose(&mut rng)
                .map_or(Move::Pass, Move::Place);
            position.play_unchecked(mv);
        }
        // One from each game, so that they have little in common.
        solved.extend(found.into_iter().choose(&mut rng));
    }
    solved
}

/// The placements that keep the best result that the player to move can get.
pub fn correct_placements(position: &Position, solution: &Solution) -> Bitboard {
    let result = |position: &Position| {
        let margin = solution
            .margin_before_komi(position)
            .expect("the solution holds every position");
        (margin - position.rules().komi).signum()
    };
    let keeps_result = |square: &Square| {
        let mut after = *position;
        after.play_unchecked(Move::Place(*square));
        result(&after) == result(position)
    };
    Bitboard::from_squares(position.legal_placements().iter().filter(keeps_result))
}

/// The share of the positions that the net gets wrong with its first idea, without a
/// search: by the placement that it finds the most promising.
pub fn mistakes_without_search(
    solved: &[SolvedPosition],
    evaluator: &mut impl Evaluator,
) -> Result<f64, EvaluatorError> {
    let inputs: Vec<_> = positions(solved)
        .map(|position| NetInput::new(&position))
        .collect();
    let judgments = evaluator.evaluate(&inputs)?;
    let wrong = solved.iter().zip(&judgments).filter(|(solved, judgment)| {
        let promise = |square: &Square| judgment.policy[square.index()];
        let choice = (solved.position.legal_placements().iter())
            .max_by(|a, b| promise(a).total_cmp(&promise(b)));
        !choice.is_some_and(|square| solved.correct.contains(square))
    });
    Ok(wrong.count() as f64 / solved.len() as f64)
}

/// The share of the positions that the net gets wrong with a search of this many
/// simulations.
pub fn mistakes_with_search(
    solved: &[SolvedPosition],
    evaluator: &mut impl Evaluator,
    simulations: NonZeroU32,
) -> Result<f64, EvaluatorError> {
    let positions: Vec<_> = positions(solved).collect();
    let results = search_trees(&positions, evaluator, simulations)?;
    let wrong = solved.iter().zip(&results).filter(|(solved, result)| {
        !matches!(result.best_move, Some(Move::Place(square)) if solved.correct.contains(square))
    });
    Ok(wrong.count() as f64 / solved.len() as f64)
}

fn positions(solved: &[SolvedPosition]) -> impl Iterator<Item = Position> {
    solved.iter().map(|solved| solved.position)
}

#[cfg(test)]
mod tests {
    use super::*;
    use bsq_az::Judgment;

    /// Finds every placement equally promising.
    struct KnowsNothing;

    impl Evaluator for KnowsNothing {
        fn evaluate(&mut self, inputs: &[NetInput]) -> Result<Vec<Judgment>, EvaluatorError> {
            let judgment = Judgment {
                policy: [1.0 / Square::COUNT as f32; Square::COUNT],
                value: 0.0,
            };
            Ok(vec![judgment; inputs.len()])
        }
    }

    fn some_solved_positions(count: usize) -> Vec<SolvedPosition> {
        graded_positions(Rules::BRITISH_DONUTS, count)
    }

    #[test]
    fn every_position_has_correct_and_wrong_placements() {
        for SolvedPosition { position, correct } in some_solved_positions(100) {
            let wrong = position.legal_placements() & !correct;
            assert!(!correct.is_empty() && !wrong.is_empty());
        }
    }

    #[test]
    fn searching_far_enough_makes_fewer_mistakes() {
        let solved = some_solved_positions(200);
        let without = mistakes_without_search(&solved, &mut KnowsNothing).unwrap();
        let simulations = NonZeroU32::new(500).unwrap();
        let with = mistakes_with_search(&solved, &mut KnowsNothing, simulations).unwrap();
        assert!(0.3 < without && without < 0.9, "{without}");
        assert!(with < without - 0.1, "{with} {without}");
    }
}
