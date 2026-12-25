//! `bsq-engine`: speaks the British Squares protocol on stdin and stdout.

use std::io::{self, BufWriter};
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use bsq_az::{AlphaZeroPlayer, Device, EvaluatorError, NetEvaluator, OnnxRuntime};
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

    /// Seed for the player's random choices. `alphazero` makes none.
    #[arg(long, default_value_t = 0)]
    seed: u64,

    /// The neural net of `alphazero`: an ONNX file from the training in `trainer/`.
    #[arg(long, value_name = "FILE", required_if_eq("player", "alphazero"))]
    net: Option<PathBuf>,

    /// The library that runs the net of `alphazero`. `python -m bsq_trainer.onnx_runtime`
    /// in `trainer/` prints where it is.
    #[arg(long, value_name = "FILE", required_if_eq("player", "alphazero"))]
    onnx_runtime: Option<PathBuf>,

    /// How many positions `alphazero` looks at for each move, if there is time.
    #[arg(long, default_value = "800")]
    simulations: NonZeroU32,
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
    /// Searches with a neural net that learned by playing against itself. Needs
    /// `--net` and `--onnx-runtime`.
    #[value(name = "alphazero")]
    AlphaZero,
}

impl Cli {
    fn build_player(&self) -> Result<Box<dyn Player>, String> {
        let has_net_options = self.net.is_some() || self.onnx_runtime.is_some();
        if has_net_options && !matches!(self.player, PlayerKind::AlphaZero) {
            return Err("--net and --onnx-runtime need --player alphazero".to_owned());
        }
        let seed = self.seed;
        Ok(match self.player {
            PlayerKind::Random => Box::new(RandomPlayer::new(seed)),
            PlayerKind::Greedy => Box::new(GreedyPlayer::new(seed)),
            PlayerKind::Perfect => Box::new(PerfectPlayer::new(seed)),
            PlayerKind::Easy => Box::new(AlphaBetaPlayer::new(Level::Easy, seed)),
            PlayerKind::Medium => Box::new(AlphaBetaPlayer::new(Level::Medium, seed)),
            PlayerKind::Hard => Box::new(AlphaBetaPlayer::new(Level::Hard, seed)),
            PlayerKind::AlphaZero => {
                let (Some(net), Some(library)) = (&self.net, &self.onnx_runtime) else {
                    unreachable!("clap requires both options for this player");
                };
                let player = alpha_zero(net, library, self.simulations);
                Box::new(player.map_err(|error| error.to_string())?)
            }
        })
    }
}

fn alpha_zero(
    net: &Path,
    library: &Path,
    simulations: NonZeroU32,
) -> Result<AlphaZeroPlayer<NetEvaluator>, EvaluatorError> {
    let runtime = OnnxRuntime::load(library)?;
    let evaluator = NetEvaluator::load(&runtime, net, Device::Cpu)?;
    let topology = evaluator.topology();
    Ok(AlphaZeroPlayer::new(evaluator, topology, simulations))
}

fn main() -> ExitCode {
    let result = Cli::parse().build_player().and_then(|mut player| {
        bsq_engine::run(
            &mut *player,
            io::stdin().lock(),
            BufWriter::new(io::stdout().lock()),
        )
        .map_err(|error| error.to_string())
    });
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("bsq-engine: {message}");
            ExitCode::FAILURE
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

    #[test]
    fn a_net_goes_with_alphazero_only() {
        assert!(Cli::try_parse_from(["bsq-engine", "--player", "hard"]).is_ok());
        let alphazero = ["bsq-engine", "--player", "alphazero"];
        assert!(Cli::try_parse_from(alphazero).is_err());
        let with_net = ["--net", "a.onnx", "--onnx-runtime", "library"];
        assert!(Cli::try_parse_from(alphazero.into_iter().chain(with_net)).is_ok());
        let other_player = ["bsq-engine", "--player", "hard"];
        let cli = Cli::try_parse_from(other_player.into_iter().chain(with_net)).unwrap();
        assert!(cli.build_player().is_err());
    }
}
