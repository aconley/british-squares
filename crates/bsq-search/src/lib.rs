//! Finds moves by looking ahead, without the exact solution: alpha-beta search
//! to a fixed depth, with a [`Heuristic`] that estimates the positions where it
//! stops.
//!
//! The search often sees the result of a game long before its last move, because
//! it stops as soon as neither side can take a square away from the other. Such
//! results are exact, and [`Score::exact`] says whether the whole search rests on
//! them.

mod evaluation;
mod heuristic;
mod search;

pub use heuristic::{Heuristic, POINT, PieceMargin, SquareControl};
pub use search::{Score, SearchResult, search};
