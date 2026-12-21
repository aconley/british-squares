//! `bsq-oracle`: solves British Squares or British Donuts exactly, saves the
//! solution, and looks positions up in it. Subcommands: `solve`, `query`.

mod query;

use std::fs::{self, File};
use std::io::Write;
use std::path::PathBuf;
use std::process::ExitCode;

use bsq_core::{Move, Position, Rules, Topology};
use bsq_oracle::Solution;
use clap::{Parser, Subcommand, ValueEnum};

use crate::query::report;

/// Solves British Squares or British Donuts exactly, and looks positions up
#[derive(Parser)]
#[command(version)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Solve a game completely and save the result
    ///
    /// British Squares takes ten to fifteen seconds in a release build and makes a
    /// file of 66 MiB. British Donuts takes a moment.
    Solve {
        /// The game to solve.
        #[arg(long, value_enum, default_value_t = RulesPreset::Squares)]
        rules: RulesPreset,

        /// The file to write, replacing it if it exists.
        #[arg(long, value_name = "FILE")]
        out: PathBuf,
    },

    /// Show who wins a position under perfect play, and the result of each move
    ///
    /// With no moves, this shows the empty board and the value of every opening.
    Query {
        /// A file written by `solve`.
        #[arg(long, value_name = "FILE")]
        table: PathBuf,

        /// The moves that lead to the position, such as `b2 d4 pass`.
        #[arg(value_name = "MOVE")]
        moves: Vec<Move>,
    },
}

/// A named set of rules, chosen with `--rules`.
#[derive(Clone, Copy, ValueEnum)]
enum RulesPreset {
    /// British Squares, on the plane board.
    Squares,
    /// British Donuts, on the torus board.
    Donuts,
}

impl RulesPreset {
    fn topology(self) -> Topology {
        match self {
            Self::Squares => Topology::Plane,
            Self::Donuts => Topology::Torus,
        }
    }
}

fn main() -> ExitCode {
    match run(Cli::parse().command) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("bsq-oracle: {message}");
            ExitCode::from(2)
        }
    }
}

fn run(command: Command) -> Result<(), String> {
    match command {
        Command::Solve { rules, out } => {
            let failed = |error| format!("cannot write {}: {error}", out.display());
            // Written under another name first, so that a failure part way does
            // not lose an earlier table. Created before the long solve, so that a
            // bad path fails at once.
            let mut partial = out.clone().into_os_string();
            partial.push(".partial");
            let mut file = File::create(&partial).map_err(failed)?;
            let solution = Solution::compute(rules.topology());
            file.write_all(&solution.to_bytes()).map_err(failed)?;
            fs::rename(&partial, &out).map_err(failed)?;
            print(report(&solution, &start(&solution)))
        }
        Command::Query { table, moves } => {
            let bytes = fs::read(&table)
                .map_err(|error| format!("cannot read {}: {error}", table.display()))?;
            let solution = Solution::from_bytes(&bytes)
                .map_err(|error| format!("cannot use {}: {error}", table.display()))?;
            let mut position = start(&solution);
            for mv in moves {
                position.play(mv).map_err(|error| error.to_string())?;
            }
            print(report(&solution, &position))
        }
    }
}

/// The empty board of the variant that `solution` solves.
fn start(solution: &Solution) -> Position {
    Position::new(Rules {
        topology: solution.topology(),
        komi: 0,
    })
}

/// Writes `text` to standard output. Unlike `println!`, returns an error rather
/// than panicking, for example when the reader of a pipe has gone.
fn print(text: impl std::fmt::Display) -> Result<(), String> {
    writeln!(std::io::stdout(), "{text}").map_err(|error| format!("cannot print: {error}"))
}

#[cfg(test)]
mod tests {
    use clap::CommandFactory;

    use super::*;

    #[test]
    fn the_command_line_definition_is_consistent() {
        Cli::command().debug_assert();
    }
}
