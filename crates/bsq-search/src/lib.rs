//! Finds moves by looking ahead, without the exact solution: alpha-beta search
//! to a given depth, with a [`Heuristic`] that estimates the positions where it
//! stops.
//!
//! The search often sees the result of a game long before its last move, because
//! it stops as soon as neither side can take a square away from the other. Such
//! results are exact, and [`Score::exact`](bsq_players::Score::exact) says whether
//! the whole search rests on them.
//!
//! Positions that are the same up to symmetry, or that several orders of moves
//! lead to, are usually searched only once: a [`Searcher`] keeps a table of what it
//! has found.
//!
//! [`AlphaBetaPlayer`] plays with this search at a chosen [`Level`].

mod evaluation;
mod heuristic;
mod player;
mod search;
mod table;

pub use heuristic::{Heuristic, POINT, PieceMargin, SquareControl};
pub use player::{AlphaBetaPlayer, Level};
pub use search::{SearchResult, Searcher};
