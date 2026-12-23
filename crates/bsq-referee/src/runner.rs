use std::fmt;
use std::time::Instant;

use bsq_core::{Move, Outcome, Rules, Side};
use bsq_players::{Game, Player, PlayerError, SearchLimits};

/// Why a game ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Termination {
    /// Neither side could place a piece.
    Normal,
    /// A side resigned and lost.
    Resigned,
    /// A side played an illegal move and lost.
    IllegalMove,
    /// A side's player failed (crashed, timed out, sent garbage, or chose no
    /// move while the game was going on) and lost.
    PlayerFailure,
}

impl fmt::Display for Termination {
    /// Writes `normal`, `resigned`, `illegal-move` or `player-failure`, as in
    /// the log.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Normal => "normal",
            Self::Resigned => "resigned",
            Self::IllegalMove => "illegal-move",
            Self::PlayerFailure => "player-failure",
        })
    }
}

/// Everything known about one finished game.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GameRecord {
    /// The name of the player who moved first.
    pub first: String,
    /// The name of the player who moved second.
    pub second: String,
    /// The rules the game was played under.
    pub rules: Rules,
    /// The search limits every move was asked to respect.
    pub limits: SearchLimits,
    /// The legal moves played, oldest first, passes included. An illegal
    /// move that ended the game is not here; see `reason`.
    pub moves: Vec<Move>,
    /// The time each move in `moves` took to choose, in microseconds.
    pub move_micros: Vec<u64>,
    /// The winning side, or `None` for a draw.
    pub winner: Option<Side>,
    /// The final margin (first minus second minus komi), for a game that
    /// ended normally.
    pub margin: Option<i16>,
    /// How the game ended.
    pub termination: Termination,
    /// For a game that did not end normally, what happened.
    pub reason: Option<String>,
}

/// Plays one game of `rules`, checking every move, and returns the record.
/// Both players are told `new_game(rules)` first.
///
/// A side loses at once if its player resigns ([`Termination::Resigned`]),
/// plays an illegal move ([`Termination::IllegalMove`]), or fails or returns
/// no move while the game is going on ([`Termination::PlayerFailure`]).
pub fn play_game<'a>(
    first: &'a mut dyn Player,
    second: &'a mut dyn Player,
    rules: Rules,
    limits: &SearchLimits,
) -> GameRecord {
    let mut record = GameRecord {
        first: first.name().to_owned(),
        second: second.name().to_owned(),
        rules,
        limits: *limits,
        moves: Vec::new(),
        move_micros: Vec::new(),
        winner: None,
        margin: None,
        termination: Termination::Normal,
        reason: None,
    };
    let mut game = Game::new(rules);
    let mut forfeit = None;
    for (side, player) in [(Side::First, &mut *first), (Side::Second, &mut *second)] {
        if let Err(error) = player.new_game(rules) {
            forfeit = Some((side, forfeit_for(error, 0)));
            break;
        }
    }
    while forfeit.is_none() && !game.is_over() {
        let side = game.position().to_move();
        let player = match side {
            Side::First => &mut *first,
            Side::Second => &mut *second,
        };
        let start = Instant::now();
        let chosen = player.choose_move(&game, limits);
        let micros = start.elapsed().as_micros() as u64;
        let move_number = game.moves().len() + 1;
        match chosen {
            Err(error) => forfeit = Some((side, forfeit_for(error, move_number))),
            Ok(None) => {
                let reason =
                    format!("chose no move at move {move_number}, but the game is not over");
                forfeit = Some((side, (Termination::PlayerFailure, reason)));
            }
            Ok(Some(mv)) => match game.play(mv) {
                Ok(()) => record.move_micros.push(micros),
                Err(_) => {
                    let reason = format!("illegal move {mv} at move {move_number}");
                    forfeit = Some((side, (Termination::IllegalMove, reason)));
                }
            },
        }
    }
    record.moves = game.moves().to_vec();
    match forfeit {
        Some((loser, (termination, reason))) => {
            record.winner = Some(loser.other());
            record.termination = termination;
            record.reason = Some(reason);
        }
        None => {
            record.margin = Some(game.position().margin());
            record.winner = match game.outcome() {
                Some(Outcome::Win(side)) => Some(side),
                _ => None,
            };
        }
    }
    record
}

/// How a game ends when a player returns a [`PlayerError`] instead of a move;
/// `move_number` counts from 1, and 0 means before the first move.
fn forfeit_for(error: PlayerError, move_number: usize) -> (Termination, String) {
    match error {
        PlayerError::Resigned if move_number == 0 => {
            (Termination::Resigned, "resigned before the game".to_owned())
        }
        PlayerError::Resigned => (
            Termination::Resigned,
            format!("resigned at move {move_number}"),
        ),
        PlayerError::Failed(reason) => (Termination::PlayerFailure, reason),
    }
}

/// One player's results over a series.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tally {
    /// The player's name.
    pub name: String,
    /// Games won.
    pub wins: u32,
    /// Games drawn.
    pub draws: u32,
    /// Games lost.
    pub losses: u32,
}

impl Tally {
    /// The tally of a player that has not played yet.
    pub(crate) fn new(name: &str) -> Self {
        Self {
            name: name.to_owned(),
            wins: 0,
            draws: 0,
            losses: 0,
        }
    }

    /// Adds the games of `other`, another tally of the same player.
    pub(crate) fn add(&mut self, other: &Self) {
        self.wins += other.wins;
        self.draws += other.draws;
        self.losses += other.losses;
    }
}

/// Plays `games` games between `a` and `b`, with `a` moving first in the
/// even-numbered ones (counting from 0) and `b` in the odd ones. Calls
/// `on_game` with each record as it finishes, and returns the tallies for `a`
/// and `b`.
///
/// A subprocess player that fails forfeits that game and, since it is dead,
/// every remaining game too: the failures show up as
/// [`Termination::PlayerFailure`] records. A player that resigns loses only
/// that game.
///
/// The runner adds no randomness of its own: seed the players when
/// building them, and the series is reproducible.
pub fn run_series<'a>(
    a: &'a mut dyn Player,
    b: &'a mut dyn Player,
    games: u32,
    rules: Rules,
    limits: &SearchLimits,
    mut on_game: impl FnMut(&GameRecord),
) -> [Tally; 2] {
    let mut tallies = [Tally::new(a.name()), Tally::new(b.name())];
    for game in 0..games {
        let a_first = game % 2 == 0;
        let record = if a_first {
            play_game(a, b, rules, limits)
        } else {
            play_game(b, a, rules, limits)
        };
        on_game(&record);
        let a_side = if a_first { Side::First } else { Side::Second };
        match record.winner {
            None => tallies.iter_mut().for_each(|t| t.draws += 1),
            Some(side) if side == a_side => {
                tallies[0].wins += 1;
                tallies[1].losses += 1;
            }
            Some(_) => {
                tallies[1].wins += 1;
                tallies[0].losses += 1;
            }
        }
    }
    tallies
}
