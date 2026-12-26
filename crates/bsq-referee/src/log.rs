//! The JSON Lines game log. The schema is documented on
//! [`GameRecord::to_json_line`].

use std::fmt;
use std::time::Duration;

use bsq_core::{Move, Rules, Side};
use bsq_players::SearchLimits;
use serde::{Deserialize, Serialize};

use crate::{GameRecord, Termination};

/// The log format version written in the `v` key.
const FORMAT_VERSION: u32 = 1;

/// The serialized shape of a [`GameRecord`]; see the module docs.
#[derive(Serialize, Deserialize)]
struct LogLine {
    v: u32,
    first: String,
    second: String,
    topology: String,
    komi: i8,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    movetime_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    depth: Option<u32>,
    moves: Vec<String>,
    winner: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    margin: Option<i16>,
    termination: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    move_micros: Option<Vec<u64>>,
}

/// A log line that [`GameRecord::from_json_line`] could not read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LogParseError(String);

impl fmt::Display for LogParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "bad log line: {}", self.0)
    }
}

impl std::error::Error for LogParseError {}

impl GameRecord {
    /// The record as one JSON object without line breaks (no trailing
    /// newline), for a JSON Lines log. Per-move times are included only if
    /// `with_times` is set. The keys:
    /// | key | type | meaning |
    /// |---|---|---|
    /// | `v` | integer | format version, currently 1 |
    /// | `first`, `second` | string | player names; built-ins carry their seed (`random:9`) so the whole series can be reproduced |
    /// | `topology` | string | `plane` or `torus` |
    /// | `komi` | integer | the komi |
    /// | `movetime_ms`, `depth` | integer | the search limits; each present only if set |
    /// | `moves` | strings | legal moves played, `a1` to `e5` or `pass` |
    /// | `winner` | string or null | `first`, `second`, or `null` for a draw (always present) |
    /// | `margin` | integer | first minus second minus komi; present only for a normal ending |
    /// | `termination` | string | `normal`, `resigned`, `illegal-move` or `player-failure` |
    /// | `reason` | string | what went wrong; present only for an abnormal ending |
    /// | `move_micros` | integers | microseconds taken per move; present only if times were requested |
    pub fn to_json_line(&self, with_times: bool) -> String {
        let line = LogLine {
            v: FORMAT_VERSION,
            first: self.first.clone(),
            second: self.second.clone(),
            topology: self.rules.topology.to_string(),
            komi: self.rules.komi,
            movetime_ms: self.limits.move_time.map(|t| t.as_millis() as u64),
            depth: self.limits.depth,
            moves: self.moves.iter().map(Move::to_string).collect(),
            winner: self.winner.map(|side| match side {
                Side::First => "first".to_owned(),
                Side::Second => "second".to_owned(),
            }),
            margin: self.margin,
            termination: self.termination.to_string(),
            reason: self.reason.clone(),
            move_micros: with_times.then(|| self.move_micros.clone()),
        };
        serde_json::to_string(&line).expect("a log line always serializes")
    }

    /// Reads a line written by [`to_json_line`](Self::to_json_line). If the
    /// line has no `move_micros`, the record's `move_micros` is empty.
    pub fn from_json_line(line: &str) -> Result<Self, LogParseError> {
        let bad = |message: String| LogParseError(message);
        let raw: LogLine = serde_json::from_str(line).map_err(|e| bad(e.to_string()))?;
        if raw.v != FORMAT_VERSION {
            return Err(bad(format!("unsupported format version {}", raw.v)));
        }
        let topology = raw
            .topology
            .parse()
            .map_err(|_| bad(format!("unknown topology {:?}", raw.topology)))?;
        let moves = raw
            .moves
            .iter()
            .map(|m| m.parse().map_err(|_| bad(format!("invalid move {m:?}"))))
            .collect::<Result<_, _>>()?;
        let winner = match raw.winner.as_deref() {
            None => None,
            Some("first") => Some(Side::First),
            Some("second") => Some(Side::Second),
            Some(other) => return Err(bad(format!("unknown winner {other:?}"))),
        };
        let termination = match raw.termination.as_str() {
            "normal" => Termination::Normal,
            "resigned" => Termination::Resigned,
            "illegal-move" => Termination::IllegalMove,
            "player-failure" => Termination::PlayerFailure,
            other => return Err(bad(format!("unknown termination {other:?}"))),
        };
        Ok(Self {
            first: raw.first,
            second: raw.second,
            rules: Rules {
                topology,
                komi: raw.komi,
            },
            limits: SearchLimits {
                move_time: raw.movetime_ms.map(Duration::from_millis),
                depth: raw.depth,
            },
            moves,
            move_micros: raw.move_micros.unwrap_or_default(),
            winner,
            margin: raw.margin,
            termination,
            reason: raw.reason,
        })
    }
}
