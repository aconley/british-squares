//! Replies sent by a player.

use std::fmt;

use bsq_core::Move;

use crate::text::{Tokens, expect, finish, parse_moves, parse_number, parse_value, write_moves};
use crate::{ErrorKind, ParseError};

/// An evaluation, in points from the first player's point of view after komi:
/// positive favors the first player.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Score {
    /// The proven final margin under perfect play (`+2 exact`).
    Exact(i16),
    /// A heuristic estimate, which may be fractional and must be finite
    /// (`+0.7 est`).
    Estimate(f32),
}

impl Score {
    fn parse(tokens: &mut Tokens<'_>) -> Result<Self, ParseError> {
        let value = expect(tokens, "score value")?;
        if !value.starts_with(['+', '-']) {
            return Err(ParseError::syntax(format!(
                "score {value:?} needs an explicit + or - sign"
            )));
        }
        match expect(tokens, "`exact` or `est`")? {
            "exact" => Ok(Self::Exact(parse_number(value, "exact score")?)),
            "est" => {
                let estimate: f32 = parse_number(value, "estimated score")?;
                if estimate.is_finite() {
                    Ok(Self::Estimate(estimate))
                } else {
                    Err(ParseError::syntax(format!("score {value:?} is not finite")))
                }
            }
            other => Err(ParseError::syntax(format!(
                "invalid score kind {other:?}: expected exact or est"
            ))),
        }
    }
}

impl fmt::Display for Score {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Exact(points) => write!(f, "{points:+} exact"),
            Self::Estimate(points) => write!(f, "{points:+} est"),
        }
    }
}

/// Progress reported while searching; each is one `info` line.
#[derive(Clone, Debug, PartialEq)]
pub enum Info {
    /// `info depth <n>`: the plies searched so far.
    Depth(u32),
    /// `info nodes <n>`: positions searched so far.
    Nodes(u64),
    /// `info time <ms>`: milliseconds spent so far.
    Time(u64),
    /// `info score <score>`: the evaluation so far.
    Score(Score),
    /// `info pv <move>...`: the best line found so far, best move first.
    Pv(Vec<Move>),
}

/// One line sent by a player. See the [crate documentation](crate) for the
/// syntax of each.
#[derive(Clone, Debug, PartialEq)]
pub enum Reply {
    /// `ok`.
    Ok,
    /// `error <kind> [detail]`.
    Error {
        /// What went wrong.
        kind: ErrorKind,
        /// Free text on one line: it must not contain a line break (printing
        /// asserts this in debug builds). Parsing collapses runs of whitespace to one
        /// space and trims the ends, so only text already in that form
        /// survives a print and parse unchanged.
        detail: Option<String>,
    },
    /// `protocol <version>`: the engine's version.
    Protocol {
        /// The version the engine speaks.
        version: u32,
    },
    /// `info ...`, a progress line.
    Info(Info),
    /// `bestmove <move>`.
    BestMove(Move),
    /// `resign`: the player gives up the game instead of choosing a move.
    Resign,
    /// `score <value> exact|est`.
    Score(Score),
    /// `legal <move>...`.
    Legal(Vec<Move>),
    /// `board <text>`, a progress line carrying one line of the board
    /// drawing. The text starts after the single space following `board`
    /// and is kept verbatim, so it may begin with spaces. It must not contain
    /// a line break (printing asserts this in debug builds); a bare `board`
    /// is an empty line.
    Board(String),
}

impl Reply {
    /// Whether this line ends the reply to a command. `info` and `board`
    /// lines are progress and are followed by more lines.
    pub fn is_terminal(&self) -> bool {
        !matches!(self, Self::Info(_) | Self::Board(_))
    }

    /// Parses one line, without its line terminator; a trailing `\r` is
    /// ignored.
    pub fn parse(line: &str) -> Result<Self, ParseError> {
        let line = line.strip_suffix('\r').unwrap_or(line).trim_start();
        // `board` text is verbatim, so it must be taken before tokenizing.
        // Only a space separates it from the word: `board\tx` is an unknown
        // reply, not a board line.
        if let Some(text) = line.strip_prefix("board")
            && (text.is_empty() || text.starts_with(' '))
        {
            let text = text.strip_prefix(' ').unwrap_or(text);
            return Ok(Self::Board(text.to_owned()));
        }
        let mut tokens = line.split_whitespace();
        let word = expect(&mut tokens, "reply")?;
        let reply = match word {
            "ok" => Self::Ok,
            "error" => {
                let kind = expect(&mut tokens, "error kind")?;
                let kind = ErrorKind::from_word(kind)
                    .ok_or_else(|| ParseError::syntax(format!("unknown error kind {kind:?}")))?;
                let detail = tokens.collect::<Vec<_>>().join(" ");
                return Ok(Self::Error {
                    kind,
                    detail: Some(detail).filter(|d| !d.is_empty()),
                });
            }
            "protocol" => Self::Protocol {
                version: parse_number(expect(&mut tokens, "version")?, "version")?,
            },
            "info" => return parse_info(tokens).map(Self::Info),
            "bestmove" => Self::BestMove(parse_value(expect(&mut tokens, "move")?)?),
            "resign" => Self::Resign,
            "score" => Self::Score(Score::parse(&mut tokens)?),
            "legal" => return Ok(Self::Legal(parse_moves(tokens)?)),
            other => return Err(ParseError::syntax(format!("unknown reply {other:?}"))),
        };
        finish(tokens)?;
        Ok(reply)
    }
}

fn parse_info(mut tokens: Tokens<'_>) -> Result<Info, ParseError> {
    let key = expect(&mut tokens, "info key")?;
    let info = match key {
        "depth" => Info::Depth(parse_number(expect(&mut tokens, "depth")?, "depth")?),
        "nodes" => Info::Nodes(parse_number(expect(&mut tokens, "nodes")?, "nodes")?),
        "time" => Info::Time(parse_number(expect(&mut tokens, "time")?, "time")?),
        "score" => Info::Score(Score::parse(&mut tokens)?),
        "pv" => return Ok(Info::Pv(parse_moves(tokens)?)),
        other => return Err(ParseError::syntax(format!("unknown info key {other:?}"))),
    };
    finish(tokens)?;
    Ok(info)
}

impl fmt::Display for Reply {
    /// Writes the canonical form, which parses back to the same reply.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Ok => f.write_str("ok"),
            Self::Error { kind, detail } => {
                debug_assert!(detail.as_deref().is_none_or(|d| !d.contains(['\n', '\r'])));
                write!(f, "error {}", kind.as_str())?;
                match detail {
                    Some(detail) => write!(f, " {detail}"),
                    None => Ok(()),
                }
            }
            Self::Protocol { version } => write!(f, "protocol {version}"),
            Self::Info(info) => {
                f.write_str("info ")?;
                match info {
                    Info::Depth(depth) => write!(f, "depth {depth}"),
                    Info::Nodes(nodes) => write!(f, "nodes {nodes}"),
                    Info::Time(ms) => write!(f, "time {ms}"),
                    Info::Score(score) => write!(f, "score {score}"),
                    Info::Pv(moves) => {
                        f.write_str("pv")?;
                        write_moves(f, moves)
                    }
                }
            }
            Self::BestMove(mv) => write!(f, "bestmove {mv}"),
            Self::Resign => f.write_str("resign"),
            Self::Score(score) => write!(f, "score {score}"),
            Self::Legal(moves) => {
                f.write_str("legal")?;
                write_moves(f, moves)
            }
            Self::Board(text) => {
                debug_assert!(!text.contains(['\n', '\r']));
                write!(f, "board {text}")
            }
        }
    }
}
