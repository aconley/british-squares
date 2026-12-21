//! `bsq-referee`: runs British Squares matches. Subcommands: `match`.

mod cli;
mod match_command;

use std::process::ExitCode;

use clap::{Parser, Subcommand};

use crate::match_command::MatchArgs;

/// Runs British Squares matches.
#[derive(Parser)]
#[command(version)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Play a series of games between two players and log them
    ///
    /// The players alternate who moves first, and the totals are printed at the
    /// end. A player SPEC is `random`, `greedy` (either may take a seed, as in
    /// `random:7`) or `cmd:<command line>` for an engine subprocess; the command
    /// line is split on whitespace, so its arguments cannot contain spaces or
    /// quotes.
    ///
    /// A subprocess that crashes, sends garbage or times out forfeits that game
    /// and every remaining one. If any game ends that way, a warning is printed
    /// and the exit status is 1. A resignation is an ordinary loss.
    #[command(verbatim_doc_comment)]
    Match(MatchArgs),
}

fn main() -> ExitCode {
    let result = match Cli::parse().command {
        Command::Match(args) => match_command::run(args),
    };
    match result {
        Ok(code) => code,
        Err(message) => {
            eprintln!("bsq-referee: {message}");
            ExitCode::from(2)
        }
    }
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
