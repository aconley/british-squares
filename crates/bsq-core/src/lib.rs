//! Core types and rules for British Squares, a two-player placement game on a
//! 5x5 board.
//!
//! Only [`Topology`] knows which squares are adjacent, so the rest can serve
//! the torus variant, British Donuts.

mod bitboard;
mod display;
mod position;
mod rules;
mod square;
mod symmetry;

pub use bitboard::{Bitboard, SquareIter};
pub use display::display_board;
pub use position::{IllegalMove, Move, Outcome, ParseMoveError, Position, Side};
pub use rules::{ParseTopologyError, Rules, Topology};
pub use square::{ParseSquareError, Square};
