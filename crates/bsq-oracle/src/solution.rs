//! The value of every position under perfect play.

use std::collections::HashMap;
use std::num::NonZeroUsize;
use std::sync::LazyLock;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use bsq_core::{Move, Position, PositionKey, Rules, Side, Topology};

use crate::game_tree::fold_game_tree;
use crate::margin_table::MarginTable;

/// The exact value of every position of one variant.
///
/// The value of a position is the margin under perfect play: the first
/// player's pieces minus the second player's at the end of the game, when both
/// sides play their best from there. Komi is left out. It is a constant taken
/// off every final score, so the best moves are the same at any komi and one
/// solution serves them all.
pub struct Solution {
    pub(crate) topology: Topology,
    pub(crate) margins: MarginTable,
}

impl Solution {
    /// Solves the variant with this topology by visiting every position that
    /// can arise, with as many threads as the computer can run at once.
    pub fn compute(topology: Topology) -> Self {
        let threads = thread::available_parallelism().unwrap_or(NonZeroUsize::MIN);
        Self {
            topology,
            margins: solve_with_threads(topology, threads),
        }
    }

    /// The solution of the variant with this topology, computed when first asked
    /// for and then kept until the program ends. For British Squares that takes
    /// a few seconds with optimization.
    pub fn shared(topology: Topology) -> &'static Self {
        static PLANE: LazyLock<Solution> = LazyLock::new(|| Solution::compute(Topology::Plane));
        static TORUS: LazyLock<Solution> = LazyLock::new(|| Solution::compute(Topology::Torus));
        match topology {
            Topology::Plane => &PLANE,
            Topology::Torus => &TORUS,
        }
    }

    /// The board of the variant this solves.
    pub fn topology(&self) -> Topology {
        self.topology
    }

    /// The margin from `position` under perfect play. Unlike
    /// [`Position::margin`], this leaves komi out, whatever the position's rules
    /// say.
    ///
    /// # Panics
    ///
    /// Panics if `position` is of another variant, or if no game reaches it.
    pub fn margin_before_komi(&self, position: &Position) -> i8 {
        assert_eq!(position.rules().topology, self.topology, "the variant");
        self.margins
            .get_margin(PositionKey::new(position))
            .expect("the solution holds every position that a game can reach")
    }
}

/// Finds the margin of every position of the variant with this topology.
///
/// The threads share one table, so that each can use what the others have found.
/// They don't start from the empty board: they would all look at the same moves
/// first, and so do the same work at the same time. Instead, each takes one of the
/// positions after the first few moves, solves it, and takes the next, until none
/// are left. Two threads can still meet the same position at the same time, and then
/// both solve it. That does no harm, since they find the same margin, and it is
/// rare: fewer than 100 times in a run with 4 threads on the plane.
fn solve_with_threads(topology: Topology, threads: NonZeroUsize) -> MarginTable {
    // Enough positions to keep every thread busy until the end: 5,363 on the plane
    // and 210 on the torus. One move more or less was not faster.
    const MOVES_BEFORE_SPLIT: usize = 4;

    let start = Position::new(Rules { topology, komi: 0 });
    let margins = MarginTable::with_capacity(position_count(topology));
    let positions = positions_after(&start, MOVES_BEFORE_SPLIT);
    let next = AtomicUsize::new(0);
    thread::scope(|scope| {
        for _ in 0..threads.get() {
            scope.spawn(|| {
                while let Some(position) = positions.get(next.fetch_add(1, Ordering::Relaxed)) {
                    solve(position, &margins);
                }
            });
        }
    });
    // Only the first few moves are left.
    solve(&start, &margins);
    margins
}

/// How many positions the variant with this topology has, up to symmetry. These are
/// the numbers that [`count_games`](crate::count_games) finds.
fn position_count(topology: Topology) -> usize {
    match topology {
        Topology::Plane => 8_659_987,
        Topology::Torus => 85_497,
    }
}

/// The positions that `moves` placements lead to from `start`, each once up to
/// symmetry.
fn positions_after(start: &Position, moves: usize) -> Vec<Position> {
    let mut positions = vec![*start];
    for _ in 0..moves {
        let next: HashMap<PositionKey, Position> = positions
            .iter()
            .flat_map(|position| {
                let placements = position.legal_placements().iter().map(Move::Place);
                placements.map(|mv| position.after(mv))
            })
            .map(|position| (PositionKey::new(&position), position))
            .collect();
        positions = next.into_values().collect();
    }
    positions
}

/// Finds the margin of `position` and of every position that can follow it, and
/// adds them to `margins`.
pub(crate) fn solve(position: &Position, mut margins: &MarginTable) -> i8 {
    let better = |side, a: i8, b: i8| match side {
        Side::First => a.max(b),
        Side::Second => a.min(b),
    };
    fold_game_tree(position, &mut margins, &mut piece_difference, &better)
}

/// The first player's pieces minus the second player's: [`Position::margin`]
/// before komi.
fn piece_difference(position: &Position) -> i8 {
    let count = |side| position.pieces(side).count() as i8;
    count(Side::First) - count(Side::Second)
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;
    use crate::game_tree::tests::{any_late_position, legal_moves};

    /// The margin under perfect play, found by trying every line of play
    /// without remembering anything.
    fn minimax(position: &Position) -> i16 {
        if position.is_over() {
            return position.margin();
        }
        let margins = legal_moves(position).into_iter().map(|mv| {
            let mut next = *position;
            next.play(mv).unwrap();
            minimax(&next)
        });
        match position.to_move() {
            Side::First => margins.max().unwrap(),
            Side::Second => margins.min().unwrap(),
        }
    }

    proptest! {
        #[test]
        fn solving_agrees_with_plain_minimax(position in any_late_position()) {
            let margins = MarginTable::with_capacity(10_000);
            prop_assert_eq!(i16::from(solve(&position, &margins)), minimax(&position));
        }
    }

    /// Checks that solving with several threads finds the same margins for the same
    /// positions as one search from the empty board does.
    fn check_threads_agree_with_one_search(topology: Topology) {
        let sorted = |margins: &MarginTable| {
            let mut entries: Vec<_> = margins.iter().collect();
            entries.sort_unstable_by_key(|entry| entry.key.bits());
            entries
        };
        let one_search = MarginTable::with_capacity(position_count(topology));
        solve(&Position::new(Rules { topology, komi: 0 }), &one_search);
        let expected = sorted(&one_search);
        assert_eq!(expected.len(), position_count(topology));
        for threads in [1, 2, 8] {
            let margins = solve_with_threads(topology, NonZeroUsize::new(threads).unwrap());
            // Not `assert_eq!`, which would print millions of entries.
            assert!(sorted(&margins) == expected, "{threads} threads");
        }
    }

    #[test]
    fn threads_find_the_same_donuts_margins_as_one_search() {
        check_threads_agree_with_one_search(Topology::Torus);
    }

    #[test]
    #[ignore = "visits 8.7 million positions; run with `cargo test --release -p bsq-oracle -- --include-ignored`"]
    fn threads_find_the_same_squares_margins_as_one_search() {
        check_threads_agree_with_one_search(Topology::Plane);
    }

    #[test]
    fn positions_that_are_the_same_up_to_symmetry_are_listed_once() {
        let start = Position::new(Rules::BRITISH_SQUARES);
        // One corner, two other kinds of edge square, and two kinds next to the
        // center, which itself may not be opened.
        assert_eq!(positions_after(&start, 1).len(), 5);
        assert_eq!(positions_after(&start, 4).len(), 5363);
    }

    #[test]
    fn komi_does_not_change_the_margin() {
        let solution = Solution::compute(Topology::Torus);
        let margin_at = |komi| {
            let topology = Topology::Torus;
            solution.margin_before_komi(&Position::new(Rules { topology, komi }))
        };
        assert_eq!(margin_at(7), margin_at(0));
    }

    #[test]
    #[should_panic(expected = "the variant")]
    fn a_position_of_the_other_variant_is_rejected() {
        let solution = Solution::compute(Topology::Torus);
        let squares = Position::new(Rules::BRITISH_SQUARES);
        solution.margin_before_komi(&squares);
    }
}
