//! An agent for British Squares that learns by playing against itself, in the
//! style of AlphaZero: a neural net judges positions, a tree search uses those
//! judgments to choose moves, and the games it plays train the next net.
//!
//! This crate is the Rust side. So far it holds what the two sides exchange:
//! [`NetInput`] is what the net sees of a position, and [`write_records`] saves
//! what it should learn from finished games, for the trainer to read with NumPy.

mod net_input;
mod record;

pub use net_input::NetInput;
pub use record::{TrainingRecord, write_records};
