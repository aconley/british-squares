//! The value of every position under perfect play.

use std::sync::LazyLock;

use bsq_core::{Position, PositionKey, Rules, Side, Topology};

use crate::game_tree::fold_game_tree;
use crate::position_map::PositionMap;

/// The exact value of every position of one variant.
///
/// The value of a position is the margin under perfect play: the first
/// player's pieces minus the second player's at the end of the game, when both
/// sides play their best from there. Komi is left out. It is a constant taken
/// off every final score, so the best moves are the same at any komi and one
/// solution serves them all.
pub struct Solution {
    pub(crate) topology: Topology,
    pub(crate) margins: PositionMap<i8>,
}

impl Solution {
    /// Solves the variant with this topology by visiting every position that
    /// can arise.
    pub fn compute(topology: Topology) -> Self {
        let mut margins = PositionMap::new();
        solve(&Position::new(Rules { topology, komi: 0 }), &mut margins);
        Self { topology, margins }
    }

    /// The solution of the variant with this topology, computed when first asked
    /// for and then kept until the program ends. For British Squares that takes
    /// about ten seconds with optimization.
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
            .get(PositionKey::new(position))
            .expect("the solution holds every position that a game can reach")
    }
}

/// Finds the margin of `position` and of every position that can follow it, and
/// adds them to `margins`.
pub(crate) fn solve(position: &Position, margins: &mut PositionMap<i8>) -> i8 {
    let better = |side, a: i8, b: i8| match side {
        Side::First => a.max(b),
        Side::Second => a.min(b),
    };
    fold_game_tree(position, margins, &mut piece_difference, &better)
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
            let mut margins = PositionMap::new();
            prop_assert_eq!(i16::from(solve(&position, &mut margins)), minimax(&position));
        }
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
