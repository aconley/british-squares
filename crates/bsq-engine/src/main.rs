//! `bsq-engine`: speaks the British Squares protocol on stdin and stdout.

use std::io::{self, BufWriter};
use std::process::ExitCode;

use bsq_oracle::PerfectPlayer;
use bsq_players::{GreedyPlayer, Player, RandomPlayer};
use bsq_search::{AlphaBetaPlayer, Level};
use clap::{Parser, ValueEnum};

/// Speaks the British Squares text protocol on stdin and stdout.
#[derive(Parser)]
#[command(version)]
struct Cli {
    /// The player that chooses moves.
    #[arg(long, value_enum, default_value_t = PlayerKind::Greedy)]
    player: PlayerKind,

    /// Seed for the player's random choices.
    #[arg(long, default_value_t = 0)]
    seed: u64,
}

/// The players this engine can run.
#[derive(Clone, Copy, ValueEnum)]
enum PlayerKind {
    /// Picks a uniformly random legal move.
    Random,
    /// Leaves the opponent the fewest legal placements.
    Greedy,
    /// Never gives a point away: looks moves up in the solved game. Solves it
    /// when a game starts, which takes about ten seconds for British Squares.
    Perfect,
    /// Searches, looking only at its own next move.
    Easy,
    /// Searches five moves ahead, counting both sides'.
    Medium,
    /// Searches as far ahead as the time allows, usually to the end of the game.
    Hard,
}

impl PlayerKind {
    fn build(self, seed: u64) -> Box<dyn Player> {
        match self {
            Self::Random => Box::new(RandomPlayer::new(seed)),
            Self::Greedy => Box::new(GreedyPlayer::new(seed)),
            Self::Perfect => Box::new(PerfectPlayer::new(seed)),
            Self::Easy => Box::new(AlphaBetaPlayer::new(Level::Easy, seed)),
            Self::Medium => Box::new(AlphaBetaPlayer::new(Level::Medium, seed)),
            Self::Hard => Box::new(AlphaBetaPlayer::new(Level::Hard, seed)),
        }
    }
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let mut player = cli.player.build(cli.seed);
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
