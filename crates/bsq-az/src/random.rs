//! The random choices that several kinds of games have in common.

use bsq_core::{Bitboard, Move, Rules};
use rand::{Rng, RngExt, seq::IteratorRandom};

/// `rules` with a komi that is at most `spread` higher or lower. All those values are
/// equally likely. `spread` is not negative.
pub fn with_random_komi(rules: Rules, spread: i8, rng: &mut impl Rng) -> Rules {
    Rules {
        komi: rules.komi + rng.random_range(-spread..=spread),
        ..rules
    }
}

/// One of `placements`, or a pass if there are none.
pub fn random_placement(placements: Bitboard, rng: &mut impl Rng) -> Move {
    placements
        .iter()
        .choose(rng)
        .map_or(Move::Pass, Move::Place)
}
