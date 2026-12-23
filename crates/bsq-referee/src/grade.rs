//! Grading moves against the exact solution.

use bsq_core::{Move, Position, Side};
use bsq_oracle::Solution;

use crate::GameRecord;

/// How well a player placed its pieces, compared with perfect play. Passes are
/// not counted, since they are forced.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Grade {
    /// How many pieces the player placed.
    pub placements: u32,
    /// How many of those were mistakes: another placement would have kept a
    /// better final margin within reach.
    pub mistakes: u32,
    /// By how many points the mistakes worsened the margin that the player could
    /// still force, added up.
    pub points_lost: u32,
}

impl Grade {
    /// The share of placements that were mistakes, from 0 to 1, or 0 if there
    /// were no placements.
    pub fn mistake_rate(&self) -> f64 {
        self.per_placement(self.mistakes)
    }

    /// The average number of points lost per placement, or 0 if there were no
    /// placements.
    pub fn points_lost_per_placement(&self) -> f64 {
        self.per_placement(self.points_lost)
    }

    fn per_placement(&self, count: u32) -> f64 {
        f64::from(count) / f64::from(self.placements.max(1))
    }

    /// Adds the moves of `other`, another grade of the same player.
    pub(crate) fn add(&mut self, other: &Self) {
        self.placements += other.placements;
        self.mistakes += other.mistakes;
        self.points_lost += other.points_lost;
    }
}

/// The grades of both players of a game.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct GameGrades {
    /// The grade of the player who moved first.
    pub first: Grade,
    /// The grade of the player who moved second.
    pub second: Grade,
}

/// Grades every move of `record`, which must be a game of the variant that
/// `solution` solves.
///
/// A move that keeps the value of the position loses nothing. Any other move
/// loses the difference: if the player could have forced a win by 3, and can
/// force only a win by 1 afterwards, the move lost 2 points.
///
/// # Panics
///
/// If `record` is a game of the other variant, or holds an illegal move.
pub(crate) fn grade_game(record: &GameRecord, solution: &Solution) -> GameGrades {
    let value = |position: &Position| {
        solution
            .margin_before_komi(position)
            .expect("the solution holds every position of its variant")
    };
    let mut grades = GameGrades::default();
    let mut position = Position::new(record.rules);
    let mut value_before = value(&position);
    for &mv in &record.moves {
        let side = position.to_move();
        position.play(mv).expect("a record holds only legal moves");
        let value_after = value(&position);
        if mv != Move::Pass {
            // Values are margins for the first player, so the second player
            // loses points when they rise. No move can improve on perfect play,
            // so the loss is never negative.
            let (grade, lost) = match side {
                Side::First => (&mut grades.first, value_before - value_after),
                Side::Second => (&mut grades.second, value_after - value_before),
            };
            grade.placements += 1;
            grade.mistakes += u32::from(lost > 0);
            grade.points_lost += u32::from(lost.unsigned_abs());
        }
        value_before = value_after;
    }
    grades
}

#[cfg(test)]
mod tests {
    use bsq_core::{Rules, Topology};
    use bsq_oracle::PerfectPlayer;
    use bsq_players::{Player, RandomPlayer, SearchLimits};

    use super::*;
    use crate::play_game;

    fn play(first: &mut dyn Player, second: &mut dyn Player) -> GameRecord {
        play_game(
            first,
            second,
            Rules::BRITISH_DONUTS,
            &SearchLimits::default(),
        )
    }

    fn grade(record: &GameRecord) -> GameGrades {
        grade_game(record, Solution::shared(Topology::Torus))
    }

    #[test]
    fn a_perfect_player_makes_no_mistakes_on_either_side() {
        for seed in 0..10 {
            let mut perfect = PerfectPlayer::new(seed);
            let mut random = RandomPlayer::new(seed);
            let as_first = grade(&play(&mut perfect, &mut random)).first;
            let as_second = grade(&play(&mut random, &mut perfect)).second;
            for grade in [as_first, as_second] {
                assert!(grade.placements > 0);
                assert_eq!((grade.mistakes, grade.points_lost), (0, 0));
            }
        }
    }

    #[test]
    fn the_points_lost_explain_the_final_margin() {
        // Perfect play ends with the value of the empty board. Every point that
        // the first player loses takes one off, and every point that the second
        // player loses adds one.
        let empty = Position::new(Rules::BRITISH_DONUTS);
        let value = Solution::shared(Topology::Torus)
            .margin_before_komi(&empty)
            .unwrap();
        for seed in 0..50 {
            let record = play(
                &mut RandomPlayer::new(seed),
                &mut RandomPlayer::new(seed + 100),
            );
            let grades = grade(&record);
            let margin_before_komi = record.margin.unwrap() + i16::from(record.rules.komi);
            assert_eq!(
                margin_before_komi,
                i16::from(value) - grades.first.points_lost as i16
                    + grades.second.points_lost as i16
            );
        }
    }

    #[test]
    fn passes_are_not_counted() {
        // Random games in which someone passes, found by trying seeds.
        let record = (0..100)
            .map(|seed| {
                play(
                    &mut RandomPlayer::new(seed),
                    &mut RandomPlayer::new(seed + 1),
                )
            })
            .find(|record| record.moves.contains(&Move::Pass))
            .expect("a game with a pass");
        let grades = grade(&record);
        let placed = record.moves.iter().filter(|&&mv| mv != Move::Pass).count();
        assert_eq!(
            (grades.first.placements + grades.second.placements) as usize,
            placed
        );
    }

    #[test]
    fn rates_are_averages_over_placements() {
        let grade = Grade {
            placements: 8,
            mistakes: 2,
            points_lost: 6,
        };
        assert_eq!(grade.mistake_rate(), 0.25);
        assert_eq!(grade.points_lost_per_placement(), 0.75);
        assert_eq!(Grade::default().mistake_rate(), 0.0);
    }
}
