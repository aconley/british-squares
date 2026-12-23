//! The `match` subcommand.

use std::process::ExitCode;

use bsq_referee::{Tally, player_from_spec, run_series};
use clap::Args;

use crate::cli::{GameLog, SeriesOptions};

/// The options of `match`.
#[derive(Args)]
pub struct MatchArgs {
    #[arg(
        long,
        value_name = "SPEC",
        help = "The first player: random, greedy, easy, medium, hard or perfect, each with an optional :SEED, or cmd:<command line>"
    )]
    first: String,

    #[arg(
        long,
        value_name = "SPEC",
        help = "The second player: random, greedy, easy, medium, hard or perfect, each with an optional :SEED, or cmd:<command line>"
    )]
    second: String,

    /// Number of games.
    #[arg(long, value_name = "N", default_value_t = 2)]
    games: u32,

    #[command(flatten)]
    series: SeriesOptions,
}

/// Runs the command. Succeeds with exit status 1 if a player failed.
pub fn run(args: MatchArgs) -> Result<ExitCode, String> {
    let options = &args.series;
    let mut first = player_from_spec(&args.first, options.seed, options.timeout())?;
    let mut second = player_from_spec(
        &args.second,
        options.seed.wrapping_add(1),
        options.timeout(),
    )?;
    let mut log = GameLog::create(options)?;
    let tallies = run_series(
        first.as_mut(),
        second.as_mut(),
        args.games,
        options.game.rules(),
        &options.game.limits(),
        |record| log.add(record),
    );
    print_summary(&tallies);
    log.finish()
}

fn print_summary(tallies: &[Tally; 2]) {
    let width = tallies
        .iter()
        .map(|t| t.name.len())
        .max()
        .unwrap_or(0)
        .max(6);
    println!(
        "{:<width$}  {:>5}  {:>5}  {:>6}",
        "player", "wins", "draws", "losses"
    );
    for t in tallies {
        println!(
            "{:<width$}  {:>5}  {:>5}  {:>6}",
            t.name, t.wins, t.draws, t.losses
        );
    }
}

#[cfg(test)]
mod tests {
    use bsq_core::Rules;
    use bsq_players::SearchLimits;
    use clap::Parser;

    use super::*;
    use crate::{Cli, Command};

    fn parse(options: &[&str]) -> MatchArgs {
        let base = [
            "bsq-referee",
            "match",
            "--first",
            "greedy",
            "--second",
            "random",
        ];
        let cli = Cli::try_parse_from(base.iter().chain(options)).unwrap();
        let Command::Match(args) = cli.command else {
            panic!("not parsed as `match`");
        };
        args
    }

    #[test]
    fn omitted_options_take_their_defaults() {
        let args = parse(&[]);
        let series = args.series;
        assert_eq!((args.games, series.seed, series.timeout_secs), (2, 0, 5));
        assert_eq!(series.game.rules(), Rules::BRITISH_SQUARES);
        assert_eq!(series.game.limits(), SearchLimits::default());
        assert!(series.log.is_none() && !series.log_times);
    }

    #[test]
    fn komi_overrides_only_komi() {
        for komi in [3, -3] {
            let rules = parse(&["--rules", "donuts", "--komi", &komi.to_string()])
                .series
                .game
                .rules();
            assert_eq!(
                rules,
                Rules {
                    komi,
                    ..Rules::BRITISH_DONUTS
                }
            );
        }
    }
}
