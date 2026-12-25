//! `bsq-az`: runs the parts of AlphaZero-style training that happen in Rust.
//! Subcommands: `self-play`, `perfect-play`, `grade`.

mod grade;
mod perfect_play;

use std::{
    fs::{self, File},
    io::BufWriter,
    num::{NonZeroU32, NonZeroUsize},
    path::{Path, PathBuf},
    process::ExitCode,
};

use bsq_az::{
    Device, EvaluatorError, NetEvaluator, OnnxRuntime, SelfPlaySettings, TrainingRecord,
    play_against_itself, write_records,
};
use bsq_core::{Rules, Topology};
use clap::{Args, Parser, Subcommand, ValueEnum, value_parser};
use rand::{SeedableRng, rngs::StdRng};

use crate::{
    grade::{graded_positions, mistakes_with_search, mistakes_without_search},
    perfect_play::{PerfectPlaySettings, solved_records},
};

/// How many positions a net is graded on, unless the command line says otherwise.
const GRADED_POSITIONS: NonZeroUsize = NonZeroUsize::new(2000).unwrap();

/// Plays British Squares with a neural net, to train the next one
#[derive(Parser)]
#[command(version)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Let a net play against itself, and save what there is to learn from it
    SelfPlay(SelfPlay),

    /// Save positions with what a perfect player would do in them
    ///
    /// The file is like the one from self-play, but the moves and the results come
    /// from the exact solution. No net is needed. The positions that `grade` uses by
    /// default are left out, apart from the first two moves of a game.
    PerfectPlay(PerfectPlay),

    /// Measure how often a net gives away a win or a draw
    ///
    /// The net has to find a move in positions from random games in which some
    /// moves are mistakes, and the exact solution checks it. Prints the share of
    /// mistakes with the net alone, and with a search, as JSON.
    Grade(Grade),
}

#[derive(Args)]
struct SelfPlay {
    #[command(flatten)]
    net: NetOptions,

    /// How many games to play.
    #[arg(long, default_value_t = 1000)]
    games: usize,

    /// How many positions to look at for each move.
    #[arg(long, default_value = "100")]
    simulations: NonZeroU32,

    /// How far the komi may be from 2, up or down. It is picked at random for
    /// each game.
    #[arg(long, value_name = "POINTS", default_value_t = 4,
          value_parser = value_parser!(i8).range(0..=25))]
    komi_spread: i8,

    /// How many games to play side by side. More are faster, up to a point.
    #[arg(long, value_name = "GAMES", default_value = "128")]
    parallel_games: NonZeroUsize,

    /// Picks the random choices: the same seed and options give the same
    /// games.
    #[arg(long, default_value_t = 0)]
    seed: u64,

    /// The training file to write, replacing it if it exists.
    #[arg(long, value_name = "FILE")]
    out: PathBuf,
}

#[derive(Args)]
struct PerfectPlay {
    /// The variant to play.
    #[arg(long, value_enum, default_value_t = RulesPreset::Squares)]
    rules: RulesPreset,

    /// How many games to take positions from.
    #[arg(long, default_value_t = 1000)]
    games: usize,

    /// How far the komi may be from 2, up or down. It is picked at random for
    /// each game.
    #[arg(long, value_name = "POINTS", default_value_t = 4,
          value_parser = value_parser!(i8).range(0..=25))]
    komi_spread: i8,

    /// The chance that a move is random instead of perfect, from 0 to 1.
    #[arg(long, value_name = "CHANCE", default_value_t = 1.0, value_parser = parse_chance)]
    random_moves: f64,

    /// Picks the random choices: the same seed and options give the same
    /// positions.
    #[arg(long, default_value_t = 0)]
    seed: u64,

    /// The training file to write, replacing it if it exists.
    #[arg(long, value_name = "FILE")]
    out: PathBuf,
}

#[derive(Args)]
struct Grade {
    #[command(flatten)]
    net: NetOptions,

    /// How many positions to try. They are the same every time.
    #[arg(long, default_value_t = GRADED_POSITIONS)]
    positions: NonZeroUsize,

    /// How many positions to look at for each move when searching.
    #[arg(long, default_value = "100")]
    simulations: NonZeroU32,
}

/// Which net to use, and how to run it.
#[derive(Args)]
struct NetOptions {
    /// The net, an ONNX file that `bsq_trainer.export` wrote.
    #[arg(long, value_name = "FILE")]
    net: PathBuf,

    /// The variant to play, which must be the one that the net is for.
    #[arg(long, value_enum, default_value_t = RulesPreset::Squares)]
    rules: RulesPreset,

    /// The library that runs the net. `python -m bsq_trainer.onnx_runtime` prints
    /// where it is.
    #[arg(long, value_name = "FILE")]
    onnx_runtime: PathBuf,

    /// What runs the net.
    #[arg(long, value_enum, default_value_t = Device::Cpu)]
    device: Device,
}

/// A named set of rules, chosen with `--rules`.
#[derive(Clone, Copy, ValueEnum)]
enum RulesPreset {
    /// British Squares: a plane board, komi 2.
    Squares,
    /// British Donuts: a torus board, komi 2.
    Donuts,
}

impl RulesPreset {
    fn rules(self) -> Rules {
        match self {
            Self::Squares => Rules::BRITISH_SQUARES,
            Self::Donuts => Rules::BRITISH_DONUTS,
        }
    }

    /// Fails unless a net for the variant with `net_topology` can play these rules.
    fn check_net(self, net_topology: Topology) -> Result<(), String> {
        if self.rules().topology == net_topology {
            return Ok(());
        }
        Err("the net is for the other variant than --rules says".to_owned())
    }
}

fn parse_chance(text: &str) -> Result<f64, String> {
    match text.parse() {
        Ok(chance) if (0.0..=1.0).contains(&chance) => Ok(chance),
        _ => Err("not a number from 0 to 1".to_owned()),
    }
}

impl NetOptions {
    fn load(&self) -> Result<NetEvaluator, String> {
        let runtime = OnnxRuntime::load(&self.onnx_runtime).map_err(|error| error.to_string())?;
        let evaluator = NetEvaluator::load(&runtime, &self.net, self.device)
            .map_err(|error| error.to_string())?;
        self.rules.check_net(evaluator.topology())?;
        Ok(evaluator)
    }
}

fn main() -> ExitCode {
    let result = match Cli::parse().command {
        Command::SelfPlay(options) => self_play(&options),
        Command::PerfectPlay(options) => perfect_play(&options),
        Command::Grade(options) => grade(&options),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("bsq-az: {message}");
            ExitCode::from(2)
        }
    }
}

fn self_play(options: &SelfPlay) -> Result<(), String> {
    let mut evaluator = options.net.load()?;
    let settings = SelfPlaySettings {
        rules: options.net.rules.rules(),
        komi_spread: options.komi_spread,
        games: options.games,
        parallel_games: options.parallel_games,
        simulations: options.simulations,
    };
    let mut rng = StdRng::seed_from_u64(options.seed);
    save_records(&options.out, options.games, || {
        play_against_itself(&settings, &mut evaluator, &mut rng).map_err(|error| error.to_string())
    })
}

fn perfect_play(options: &PerfectPlay) -> Result<(), String> {
    let settings = PerfectPlaySettings {
        rules: options.rules.rules(),
        komi_spread: options.komi_spread,
        games: options.games,
        random_moves: options.random_moves,
    };
    let mut rng = StdRng::seed_from_u64(options.seed);
    save_records(&options.out, options.games, || {
        let graded = graded_positions(settings.rules, GRADED_POSITIONS.get());
        Ok(solved_records(&settings, &graded, &mut rng))
    })
}

/// Saves what `play` returns, from this many games, in the file `out`.
fn save_records(
    out: &Path,
    games: usize,
    play: impl FnOnce() -> Result<Vec<TrainingRecord>, String>,
) -> Result<(), String> {
    // Created before playing, so that a mistake in its path shows at once. It gets its
    // real name last, so that nobody reads half a file.
    let failed = |error| format!("cannot write {}: {error}", out.display());
    let mut partial = out.to_owned().into_os_string();
    partial.push(".partial");
    let mut file = BufWriter::new(File::create(&partial).map_err(failed)?);

    let records = play()?;
    write_records(&mut file, &records).map_err(failed)?;
    file.into_inner()
        .map_err(|error| failed(error.into_error()))?;
    fs::rename(&partial, out).map_err(failed)?;
    println!("{} positions from {games} games", records.len());
    Ok(())
}

fn grade(options: &Grade) -> Result<(), String> {
    let mut evaluator = options.net.load()?;
    let solved = graded_positions(options.net.rules.rules(), options.positions.get());
    let failed = |error: EvaluatorError| error.to_string();
    let without_search = mistakes_without_search(&solved, &mut evaluator).map_err(failed)?;
    let with_search =
        mistakes_with_search(&solved, &mut evaluator, options.simulations).map_err(failed)?;
    println!(r#"{{"without_search": {without_search}, "with_search": {with_search}}}"#);
    Ok(())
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
    fn a_net_for_the_other_variant_is_refused() {
        assert!(RulesPreset::Squares.check_net(Topology::Plane).is_ok());
        assert!(RulesPreset::Donuts.check_net(Topology::Torus).is_ok());
        assert!(RulesPreset::Squares.check_net(Topology::Torus).is_err());
        assert!(RulesPreset::Donuts.check_net(Topology::Plane).is_err());
    }
}
