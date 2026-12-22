//! Core types and rules for British Squares, a two-player placement game on a
//! 5x5 board.
//!
//! Only [`Topology`] knows which squares are adjacent, so the rest can serve
//! the torus variant, British Donuts.

mod bitboard;
mod board_pair;
mod display;
mod position;
mod position_key;
mod rules;
mod square;
mod symmetry;

pub use bitboard::{Bitboard, SquareIter};
pub use display::display_board;
pub use position::{IllegalMove, Move, Outcome, ParseMoveError, Position, Side};
pub use position_key::PositionKey;
pub use rules::{ParseTopologyError, Rules, Topology};
pub use square::{ParseSquareError, Square};
pub use symmetry::TorusSymmetry;
