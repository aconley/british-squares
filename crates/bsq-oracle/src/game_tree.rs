//! Walks every position that can follow a given one.

use std::collections::HashMap;

use bsq_core::{Move, Position, PositionKey, Rules, Side, Topology};
use rustc_hash::FxBuildHasher;

/// Where [`fold_game_tree`] keeps the values of the positions already done.
pub(crate) trait Memo<Value> {
    /// The value remembered for `key`.
    fn recall(&self, key: PositionKey) -> Option<Value>;

    /// Remembers `value` for `key`.
    fn remember(&mut self, key: PositionKey, value: Value);
}

impl<Value: Copy> Memo<Value> for HashMap<PositionKey, Value, FxBuildHasher> {
    #[inline]
    fn recall(&self, key: PositionKey) -> Option<Value> {
        self.get(&key).copied()
    }

    #[inline]
    fn remember(&mut self, key: PositionKey, value: Value) {
        self.insert(key, value);
    }
}

/// Combines values over the whole game tree below `position`, from the ends of
/// the game back up to `position`, and returns the result there.
///
/// What a `Value` is depends on the caller, which is why it is a type parameter:
///
/// - The solver's is the margin under perfect play, an `i8`. `finished` scores a
///   finished game, and `combine` keeps the better of two moves for the side to
///   move.
/// - [`count_games`] uses the number of ways to play on, which needs a `u64`. A
///   finished game counts as 1, and `combine` adds.
///
/// The parameters:
///
/// - `finished` gives the value of a finished game.
/// - `combine` merges the values of two moves open to the given side. It is
///   applied to all the legal moves in turn, in no particular order.
/// - `values` holds the positions already done, so that none is worked out
///   twice. Afterwards it also holds `position` and every position that can
///   follow it. If other threads add to it at the same time, a position may be
///   worked out by more than one of them.
///
/// The values must be the same for symmetric positions.
pub(crate) fn fold_game_tree<Value: Copy>(
    position: &Position,
    values: &mut impl Memo<Value>,
    finished: &mut impl FnMut(&Position) -> Value,
    combine: &impl Fn(Side, Value, Value) -> Value,
) -> Value {
    // Recursion is safe because games are short: at most 32 positions deep in
    // British Squares. A loop with its own stack was about 10% slower.
    let key = PositionKey::new(position);
    if let Some(value) = values.recall(key) {
        return value;
    }
    let mut after = |mv| fold_game_tree(&position.after(mv), values, finished, combine);
    let side = position.to_move();
    let value = position
        .legal_placements()
        .iter()
        .map(|square| after(Move::Place(square)))
        .reduce(|a, b| combine(side, a, b));
    let value = match value {
        Some(value) => value,
        None if position.is_over() => finished(position),
        None => after(Move::Pass),
    };
    values.remember(key, value);
    value
}

/// How large a variant's game tree is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GameCounts {
    /// Complete games: the ways to play from the empty board to the end.
    pub games: u64,
    /// Positions that can arise, counting those that are the same up to
    /// symmetry once. The side to move is part of a position.
    pub positions: usize,
    /// How many of `positions` are finished games.
    pub finished_positions: usize,
}

/// Counts the games and positions of the variant with this topology. Komi does
/// not affect them.
pub fn count_games(topology: Topology) -> GameCounts {
    let start = Position::new(Rules { topology, komi: 0 });
    let mut values = HashMap::default();
    let mut finished_positions = 0;
    // Each finished position is visited once.
    let mut finished = |_: &Position| {
        finished_positions += 1;
        1
    };
    let games = fold_game_tree(&start, &mut values, &mut finished, &|_, a: u64, b| a + b);
    GameCounts {
        games,
        positions: values.len(),
        finished_positions,
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use bsq_core::Square;
    use proptest::prelude::*;

    use super::*;

    /// The legal moves in `position`, or none if the game is over.
    pub(crate) fn legal_moves(position: &Position) -> Vec<Move> {
        if position.is_over() {
            return Vec::new();
        }
        let placements = position.legal_placements();
        if placements.is_empty() {
            return vec![Move::Pass];
        }
        placements.iter().map(Move::Place).collect()
    }

    /// A position late in a game of either variant, where few enough moves are
    /// left to look at every continuation. Each entry of `choices` picks among
    /// the legal moves at that point.
    pub(crate) fn any_late_position() -> impl Strategy<Value = Position> {
        let topology = prop::sample::select(vec![Topology::Plane, Topology::Torus]);
        (
            topology,
            prop::collection::vec(any::<usize>(), Square::COUNT),
        )
            .prop_map(|(topology, choices)| {
                let mut position = Position::new(Rules { topology, komi: 0 });
                for choice in choices {
                    let moves = legal_moves(&position);
                    let open = position.legal_placements().count();
                    let late = open <= 4 && position.pieces(Side::Second).count() >= 4;
                    if late || moves.is_empty() {
                        break;
                    }
                    position.play(moves[choice % moves.len()]).unwrap();
                }
                position
            })
    }

    /// Counts complete games by playing out every one.
    fn count_one_by_one(position: &Position) -> u64 {
        if position.is_over() {
            return 1;
        }
        let after = |mv| {
            let mut next = *position;
            next.play(mv).unwrap();
            count_one_by_one(&next)
        };
        legal_moves(position).into_iter().map(after).sum()
    }

    proptest! {
        #[test]
        fn fold_game_tree_counts_every_game_once(position in any_late_position()) {
            let mut values = HashMap::default();
            let games = fold_game_tree(&position, &mut values, &mut |_| 1, &|_, a: u64, b| a + b);
            prop_assert_eq!(games, count_one_by_one(&position));
        }
    }
}
