//! An agent for British Squares that learns by playing against itself, in the
//! style of AlphaZero: a neural net judges positions, a tree search uses those
//! judgments to choose moves, and the games it plays train the next net.
//!
//! This crate is the Rust side, with the program `bsq-az` that plays the games to
//! learn from. It holds:
//!
//! - [`search_tree`], the tree search, which asks an [`Evaluator`] about each
//!   position;
//! - [`NetEvaluator`], which answers with a neural net;
//! - [`AlphaZeroPlayer`], which plays with the two of them;
//! - [`play_against_itself`], which plays the games to learn from;
//! - what is exchanged with the trainer: [`NetInput`] is what the net sees of a
//!   position, and [`write_records`] saves what it should learn from finished
//!   games, to be read with NumPy.

mod evaluator;
mod net_evaluator;
mod net_input;
mod player;
mod random;
mod record;
mod self_play;
mod tree_search;

pub use evaluator::{Evaluator, EvaluatorError, Judgment};
pub use net_evaluator::{Device, NetEvaluator, OnnxRuntime};
pub use net_input::NetInput;
pub use player::AlphaZeroPlayer;
pub use random::{random_placement, with_random_komi};
pub use record::{TrainingRecord, write_records};
pub use self_play::{SelfPlaySettings, play_against_itself};
pub use tree_search::{TreeSearchResult, search_tree, search_trees};
