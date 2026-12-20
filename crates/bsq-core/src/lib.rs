//! Core types for British Squares, a two-player placement game on a 5x5 board.
//!
//! Nothing here depends on the board's topology (which squares are adjacent),
//! so the same types can serve the torus variant, British Donuts.

mod bitboard;
mod display;
mod square;

pub use bitboard::{Bitboard, SquareIter};
pub use display::display_board;
pub use square::{ParseSquareError, Square};
