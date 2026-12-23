//! What judges positions for the tree search.

use std::{error::Error, fmt};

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
///
/// It takes many positions at once, because a net is much faster that way.
pub trait Evaluator {
    /// Judges positions in which the player to move can place a piece. Returns
    /// one judgment for each of `inputs`, in the same order.
    fn evaluate(&mut self, inputs: &[NetInput]) -> Result<Vec<Judgment>, EvaluatorError>;
}

/// Why an evaluator could not be loaded, or could not judge positions. Holds a
/// short reason for logs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EvaluatorError(pub String);

impl fmt::Display for EvaluatorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl Error for EvaluatorError {}

/// Judges each position on its own with a function, and never fails.
#[cfg(test)]
pub(crate) struct JudgeWith<F>(pub(crate) F);

#[cfg(test)]
impl<F: Fn(&NetInput) -> Judgment> Evaluator for JudgeWith<F> {
    fn evaluate(&mut self, inputs: &[NetInput]) -> Result<Vec<Judgment>, EvaluatorError> {
        Ok(inputs.iter().map(&self.0).collect())
    }
}

/// Knows nothing: finds every placement equally promising, and expects every
/// game to be a draw. A search with this learns only from the finished games
/// that it reaches, which makes it a test of the search itself.
#[cfg(test)]
pub(crate) fn uniform_judgment(input: &NetInput) -> Judgment {
    Judgment {
        policy: [1.0 / input.own_open.count() as f32; Square::COUNT],
        value: 0.0,
    }
}
