//! The `match` subcommand.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Duration;

use bsq_referee::{Tally, Termination, player_from_spec, run_series};
use clap::Args;

use crate::cli::{DEFAULT_TIMEOUT_SECS, GameOptions};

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
    game: GameOptions,

    /// Slack for subprocess replies, in seconds. The handshake and quick
    /// commands get T; getting ready for a game gets at least a minute; `choose`
    /// gets the movetime plus T, or no limit when there is no movetime.
    #[arg(long, value_name = "T", default_value_t = DEFAULT_TIMEOUT_SECS)]
    timeout_secs: u64,

    /// Base seed for built-in players without their own: the first gets S, the
    /// second S+1.
    #[arg(long, value_name = "S", default_value_t = 0)]
    seed: u64,

    /// Write one JSON object per game to PATH (JSON Lines).
    #[arg(long, value_name = "PATH")]
    log: Option<PathBuf>,

    /// Include per-move times in the log.
    #[arg(long)]
    log_times: bool,
}

/// Runs the command. Succeeds with exit status 1 if a player failed.
pub fn run(args: MatchArgs) -> Result<ExitCode, String> {
    let timeout = Duration::from_secs(args.timeout_secs);
    let mut first = player_from_spec(&args.first, args.seed, timeout)?;
    let mut second = player_from_spec(&args.second, args.seed.wrapping_add(1), timeout)?;
    let mut log = match &args.log {
        Some(path) => {
            Some(BufWriter::new(File::create(path).map_err(|e| {
                format!("cannot create {}: {e}", path.display())
            })?))
        }
        None => None,
    };
    let mut log_error = None;
    let mut failures = 0;
    let tallies = run_series(
        first.as_mut(),
        second.as_mut(),
        args.games,
        args.game.rules(),
        &args.game.limits(),
        |record| {
            if record.termination == Termination::PlayerFailure {
                failures += 1;
            }
            if let Some(log) = log.as_mut()
                && let Err(e) = writeln!(log, "{}", record.to_json_line(args.log_times))
                    .and_then(|()| log.flush())
            {
                log_error.get_or_insert(e);
            }
        },
    );
    print_summary(&tallies);
    if let Some(e) = log_error {
        return Err(format!("cannot write the log: {e}"));
    }
    if failures > 0 {
        eprintln!(
            "bsq-referee: warning: a player failed in {failures} of {} games (see the log \
             for reasons); a failed subprocess forfeits every remaining game",
            args.games
        );
        return Ok(ExitCode::FAILURE);
    }
    Ok(ExitCode::SUCCESS)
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
        assert_eq!((args.games, args.seed, args.timeout_secs), (2, 0, 5));
        assert_eq!(args.game.rules(), Rules::BRITISH_SQUARES);
        assert_eq!(args.game.limits(), SearchLimits::default());
        assert!(args.log.is_none() && !args.log_times);
    }

    #[test]
    fn komi_overrides_only_komi() {
        for komi in [3, -3] {
            let rules = parse(&["--rules", "donuts", "--komi", &komi.to_string()])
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
