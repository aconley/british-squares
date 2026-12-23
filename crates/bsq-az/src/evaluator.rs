//! What judges positions for the tree search.

use bsq_core::Square;

use crate::NetInput;

/// A judgment of a position, from the point of view of the player to move.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Judgment {
    /// How promising each placement looks, as a share for each square in the
    /// order of [`Square::index`]. The shares of the legal placements add up to 1,
    /// and the others are ignored.
    pub policy: [f32; Square::COUNT],
    /// How the game is expected to end: the chance of winning minus the chance
    /// of losing, from -1 to 1.
    pub value: f32,
}

/// Judges positions for the tree search. The neural net is one of these.
pub trait Evaluator {
    /// Judges a position in which the player to move can place a piece.
    fn evaluate(&mut self, input: &NetInput) -> Judgment;
}

/// Knows nothing: finds every placement equally promising, and expects every
/// game to be a draw. A search with this learns only from the finished games
/// that it reaches, which makes it a test of the search itself.
#[cfg(test)]
pub(crate) struct UniformEvaluator;

#[cfg(test)]
impl Evaluator for UniformEvaluator {
    fn evaluate(&mut self, input: &NetInput) -> Judgment {
        Judgment {
            policy: [1.0 / input.own_open.count() as f32; Square::COUNT],
            value: 0.0,
        }
    }
}
