//! `bsq-engine`: speaks the British Squares protocol on stdin and stdout.

use std::io::{self, BufWriter};
use std::process::ExitCode;

use bsq_players::{GreedyPlayer, Player, RandomPlayer};

const USAGE: &str = "\
Usage: bsq-engine [--player random|greedy] [--seed N]

Speaks the British Squares text protocol on stdin and stdout.

Options:
  --player NAME  The player that chooses moves (default: greedy)
  --seed N       Seed for the player's random choices (default: 0)
  -h, --help     Show this help";

/// What the command line asks for.
enum Cli {
    Help,
    Run { player: String, seed: u64 },
}

fn parse_args(args: impl IntoIterator<Item = String>) -> Result<Cli, String> {
    let mut player = "greedy".to_owned();
    let mut seed = 0;
    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => return Ok(Cli::Help),
            "--player" => player = args.next().ok_or("--player needs a value")?,
            "--seed" => {
                let value = args.next().ok_or("--seed needs a value")?;
                seed = value.parse().map_err(|_| {
                    format!("invalid seed {value:?}: expected a non-negative integer")
                })?;
            }
            other => return Err(format!("unknown argument {other:?}")),
        }
    }
    Ok(Cli::Run { player, seed })
}

fn make_player(name: &str, seed: u64) -> Result<Box<dyn Player>, String> {
    match name {
        "random" => Ok(Box::new(RandomPlayer::new(seed))),
        "greedy" => Ok(Box::new(GreedyPlayer::new(seed))),
        other => Err(format!(
            "unknown player {other:?}: expected `random` or `greedy`"
        )),
    }
}

fn main() -> ExitCode {
    let (player, seed) = match parse_args(std::env::args().skip(1)) {
        Ok(Cli::Help) => {
            println!("{USAGE}");
            return ExitCode::SUCCESS;
        }
        Ok(Cli::Run { player, seed }) => (player, seed),
        Err(message) => {
            eprintln!("bsq-engine: {message}\n\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    let mut player = match make_player(&player, seed) {
        Ok(player) => player,
        Err(message) => {
            eprintln!("bsq-engine: {message}");
            return ExitCode::from(2);
        }
    };
    match bsq_engine::run(
        &mut *player,
        io::stdin().lock(),
        BufWriter::new(io::stdout().lock()),
    ) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("bsq-engine: {error}");
            ExitCode::FAILURE
        }
    }
}
