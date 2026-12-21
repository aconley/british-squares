//! Error kinds and the error from parsing a line.

use std::error::Error;
use std::fmt;

/// The kind of failure named by an `error` reply.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ErrorKind {
    /// The move is not legal in the current position (`illegal`).
    Illegal,
    /// The first word is not a command (`unknown-command`).
    UnknownCommand,
    /// The command is known but its arguments are malformed (`syntax`).
    Syntax,
    /// The protocol version is not supported (`version`).
    Version,
    /// The command is well formed but the game is over, so it cannot be done:
    /// `choose` or `play` after the game has ended (`game-over`).
    GameOver,
    /// The command is well formed but this player cannot do it: `eval` to a
    /// player that cannot evaluate positions (`unsupported`).
    Unsupported,
    /// The player behind the engine broke down, for example a crashed
    /// subprocess or closed input (`failed`). The detail says why. A
    /// resignation is not an error but [`Reply::Resign`](crate::Reply::Resign).
    Failed,
}

impl ErrorKind {
    /// The word used in the protocol.
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Illegal => "illegal",
            Self::UnknownCommand => "unknown-command",
            Self::Syntax => "syntax",
            Self::Version => "version",
            Self::GameOver => "game-over",
            Self::Unsupported => "unsupported",
            Self::Failed => "failed",
        }
    }

    pub(crate) fn from_word(word: &str) -> Option<Self> {
        [
            Self::Illegal,
            Self::UnknownCommand,
            Self::Syntax,
            Self::Version,
            Self::GameOver,
            Self::Unsupported,
            Self::Failed,
        ]
        .into_iter()
        .find(|kind| kind.as_str() == word)
    }
}

/// The error from parsing a line that is not a valid command or reply.
///
/// An engine answers a bad command line with [`ParseError::to_reply`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParseError {
    kind: ErrorKind,
    detail: String,
}

impl ParseError {
    pub(crate) fn syntax(detail: impl Into<String>) -> Self {
        Self {
            kind: ErrorKind::Syntax,
            detail: detail.into(),
        }
    }

    pub(crate) fn unknown_command(word: &str) -> Self {
        Self {
            kind: ErrorKind::UnknownCommand,
            detail: word.to_owned(),
        }
    }

    /// [`ErrorKind::UnknownCommand`] if a command line starts with a word that
    /// is not a command, otherwise [`ErrorKind::Syntax`]. Parsing a reply never
    /// gives `UnknownCommand`.
    pub fn kind(&self) -> ErrorKind {
        self.kind
    }

    /// The `error` reply that reports this failure to the controller.
    pub fn to_reply(&self) -> crate::Reply {
        crate::Reply::Error {
            kind: self.kind,
            detail: Some(self.detail.clone()).filter(|d| !d.is_empty()),
        }
    }
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.kind.as_str(), self.detail)
    }
}

impl Error for ParseError {}
