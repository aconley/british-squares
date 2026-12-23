//! The `tournament` subcommand.

use std::collections::HashSet;
use std::process::ExitCode;

use bsq_referee::{Standing, player_from_spec, run_tournament};
use clap::Args;

use crate::cli::{GameLog, SeriesOptions};

/// The options of `tournament`.
#[derive(Args)]
pub struct TournamentArgs {
    /// The players, at least two: random, greedy, easy, medium, hard or perfect,
    /// each with an optional :SEED, or cmd:<command line>.
    #[arg(value_name = "SPEC", required = true, num_args = 2..)]
    players: Vec<String>,

    /// Number of games between every two players.
    #[arg(
        long,
        value_name = "N",
        default_value_t = 100,
        value_parser = clap::value_parser!(u32).range(1..)
    )]
    games: u32,

    #[command(flatten)]
    series: SeriesOptions,
}

/// Runs the command. Succeeds with exit status 1 if a player failed.
pub fn run(args: TournamentArgs) -> Result<ExitCode, String> {
    let options = &args.series;
    let mut players = Vec::new();
    for (spec, index) in args.players.iter().zip(0..) {
        let seed = options.seed.wrapping_add(index);
        players.push(player_from_spec(spec, seed, options.timeout())?);
    }
    // The table and the log tell players apart by name.
    let mut names = HashSet::new();
    if let Some(player) = players.iter().find(|player| !names.insert(player.name())) {
        return Err(format!(
            "{} is listed twice; a built-in player can be listed again with another seed",
            player.name()
        ));
    }
    let mut log = GameLog::create(options)?;
    let mut standings = run_tournament(
        &mut players,
        args.games,
        options.game.rules(),
        &options.game.limits(),
        |record| log.add(record),
    );
    standings.sort_by(|a, b| b.elo.total_cmp(&a.elo));
    print_standings(&standings);
    log.finish()
}

fn print_standings(standings: &[Standing]) {
    let names = standings.iter().map(|s| s.tally.name.len());
    let width = names.max().unwrap_or(0).max("player".len());
    println!(
        "{:<width$}  {:>5}  {:>5}  {:>5}  {:>6}  {:>8}  {:>16}",
        "player", "Elo", "wins", "draws", "losses", "mistakes", "points lost/move"
    );
    for Standing { tally, elo, grade } in standings {
        println!(
            "{:<width$}  {:>+5.0}  {:>5}  {:>5}  {:>6}  {:>7.1}%  {:>16.3}",
            tally.name,
            elo,
            tally.wins,
            tally.draws,
            tally.losses,
            100.0 * grade.mistake_rate(),
            grade.points_lost_per_placement()
        );
    }
}
