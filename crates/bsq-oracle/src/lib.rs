//! The exact solution of British Squares and British Donuts, for testing and
//! grading players, and for showing what each move is worth. The `bsq-oracle` program saves a solution to a file and looks
//! positions up in it.
//!
//! [`PerfectPlayer`] plays by looking its moves up here. The other engines have
//! to find their moves without it.
//!
//! Both games are small enough to visit every position. Positions that are the
//! same up to symmetry are visited once, which leaves about 8.7 million for
//! British Squares and about 85 thousand for British Donuts, whose board has more
//! symmetries and no edges, so that every piece blocks four squares.

mod game_tree;
mod perfect;
mod position_map;
mod solution;
mod tablebase;

pub use game_tree::{GameCounts, count_games};
pub use perfect::PerfectPlayer;
pub use solution::Solution;
pub use tablebase::InvalidTablebase;
