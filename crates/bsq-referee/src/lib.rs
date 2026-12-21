//! The referee: plays matches between British Squares players, checks every
//! move, and logs the games.
//!
//! Every contestant is a [`Player`](bsq_players::Player): an in-process one,
//! or an engine subprocess speaking the [protocol](bsq_protocol), which
//! [`player_from_spec`] builds from a command-line spec. [`play_game`] plays
//! one game and [`run_series`] plays several with alternating sides.
//! [`GameRecord::to_json_line`] writes a finished game as one line of JSON
//! Lines and [`GameRecord::from_json_line`] reads it back.

mod log;
mod runner;
mod spec;
mod subprocess;

pub use log::LogParseError;
pub use runner::{GameRecord, Tally, Termination, play_game, run_series};
pub use spec::player_from_spec;
