//! Commands sent to a player.

use std::fmt;
use std::time::Duration;

use bsq_core::{Move, Rules, Topology};

use crate::ParseError;
use crate::text::{Tokens, expect, finish, parse_moves, parse_number, parse_value, write_moves};

/// The limits of a `choose` command. Both are optional; with neither, the player
/// decides how long to think.
///
/// These mirror the limits a search takes but are defined here so that the
/// protocol does not depend on the players; the engine converts them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ChooseLimits {
    /// The most time to spend. On the wire this is the `movetime` key, in
    /// whole milliseconds, so printing truncates any finer part.
    pub move_time: Option<Duration>,
    /// The deepest search, in plies (passes count).
    pub depth: Option<u32>,
}

/// One line sent to a player. See the [crate documentation](crate) for the
/// syntax of each.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Command {
    /// `protocol <version>`: the handshake.
    Protocol {
        /// The version the controller speaks.
        version: u32,
    },
    /// `rules topology=<plane|torus> komi=<int>`.
    Rules(Rules),
    /// `newgame`.
    NewGame,
    /// `position moves <move>...`: the moves played from the empty board.
    Position {
        /// The moves in order; may be empty.
        moves: Vec<Move>,
    },
    /// `play <move>`.
    Play(Move),
    /// `choose [movetime <ms>] [depth <n>]`.
    Choose(ChooseLimits),
    /// `eval`.
    Eval,
    /// `legal`.
    Legal,
    /// `show`.
    Show,
    /// `quit`.
    Quit,
}

impl Command {
    /// Parses one line, without its line terminator.
    ///
    /// Fails with [`ErrorKind::UnknownCommand`](crate::ErrorKind) for an
    /// unrecognized first word (including an empty line, which has none) and
    /// with [`ErrorKind::Syntax`](crate::ErrorKind) for bad arguments,
    /// unknown keys and repeated keys. A trailing `\r` is ignored.
    pub fn parse(line: &str) -> Result<Self, ParseError> {
        let line = line.strip_suffix('\r').unwrap_or(line);
        let mut tokens = line.split_whitespace();
        let Some(word) = tokens.next() else {
            return Err(ParseError::unknown_command(""));
        };
        let command = match word {
            "protocol" => {
                let version = parse_number(expect(&mut tokens, "version")?, "version")?;
                Self::Protocol { version }
            }
            "rules" => Self::Rules(parse_rules(&mut tokens)?),
            "newgame" => Self::NewGame,
            "position" => {
                if expect(&mut tokens, "`moves`")? != "moves" {
                    return Err(ParseError::syntax("expected `position moves ...`"));
                }
                return Ok(Self::Position {
                    moves: parse_moves(tokens)?,
                });
            }
            "play" => Self::Play(parse_value(expect(&mut tokens, "move")?)?),
            "choose" => Self::Choose(parse_choose_limits(&mut tokens)?),
            "eval" => Self::Eval,
            "legal" => Self::Legal,
            "show" => Self::Show,
            "quit" => Self::Quit,
            other => return Err(ParseError::unknown_command(other)),
        };
        finish(tokens)?;
        Ok(command)
    }
}

fn parse_rules(tokens: &mut Tokens<'_>) -> Result<Rules, ParseError> {
    let mut topology = None;
    let mut komi = None;
    for token in tokens {
        let (key, value) = token
            .split_once('=')
            .ok_or_else(|| ParseError::syntax(format!("expected key=value, got {token:?}")))?;
        let duplicate = match key {
            "topology" => topology.replace(parse_value::<Topology>(value)?).is_some(),
            "komi" => komi.replace(parse_number::<i8>(value, "komi")?).is_some(),
            _ => return Err(ParseError::syntax(format!("unknown rules key {key:?}"))),
        };
        if duplicate {
            return Err(ParseError::syntax(format!("repeated rules key {key:?}")));
        }
    }
    Ok(Rules {
        topology: topology.ok_or_else(|| ParseError::syntax("missing topology"))?,
        komi: komi.ok_or_else(|| ParseError::syntax("missing komi"))?,
    })
}

fn parse_choose_limits(tokens: &mut Tokens<'_>) -> Result<ChooseLimits, ParseError> {
    let mut limits = ChooseLimits::default();
    while let Some(key) = tokens.next() {
        let value = expect(tokens, "value")?;
        let duplicate = match key {
            "movetime" => limits
                .move_time
                .replace(Duration::from_millis(parse_number(value, "movetime")?))
                .is_some(),
            "depth" => limits
                .depth
                .replace(parse_number(value, "depth")?)
                .is_some(),
            _ => return Err(ParseError::syntax(format!("unknown choose key {key:?}"))),
        };
        if duplicate {
            return Err(ParseError::syntax(format!("repeated choose key {key:?}")));
        }
    }
    Ok(limits)
}

impl fmt::Display for Command {
    /// Writes the canonical form, which parses back to the same command.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Protocol { version } => write!(f, "protocol {version}"),
            Self::Rules(rules) => {
                write!(f, "rules topology={} komi={}", rules.topology, rules.komi)
            }
            Self::NewGame => f.write_str("newgame"),
            Self::Position { moves } => {
                f.write_str("position moves")?;
                write_moves(f, moves)
            }
            Self::Play(mv) => write!(f, "play {mv}"),
            Self::Choose(limits) => {
                f.write_str("choose")?;
                if let Some(time) = limits.move_time {
                    write!(f, " movetime {}", time.as_millis())?;
                }
                if let Some(depth) = limits.depth {
                    write!(f, " depth {depth}")?;
                }
                Ok(())
            }
            Self::Eval => f.write_str("eval"),
            Self::Legal => f.write_str("legal"),
            Self::Show => f.write_str("show"),
            Self::Quit => f.write_str("quit"),
        }
    }
}
