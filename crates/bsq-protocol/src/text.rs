//! Token-level helpers shared by command and reply parsing.

use std::fmt::{self, Display, Write};
use std::str::{FromStr, SplitWhitespace};

use bsq_core::Move;

use crate::ParseError;

/// Writes each move preceded by a space.
pub(crate) fn write_moves(f: &mut fmt::Formatter<'_>, moves: &[Move]) -> fmt::Result {
    for &mv in moves {
        f.write_char(' ')?;
        write!(f, "{mv}")?;
    }
    Ok(())
}

/// Parses a value that explains its own failure, such as a [`Move`].
pub(crate) fn parse_value<T>(token: &str) -> Result<T, ParseError>
where
    T: FromStr,
    T::Err: Display,
{
    token
        .parse()
        .map_err(|err| ParseError::syntax(format!("{err}")))
}

pub(crate) fn parse_moves(tokens: Tokens<'_>) -> Result<Vec<Move>, ParseError> {
    tokens.map(parse_value).collect()
}

/// Parses a number, naming `what` it is in the error.
pub(crate) fn parse_number<T: FromStr>(token: &str, what: &str) -> Result<T, ParseError> {
    token
        .parse()
        .map_err(|_| ParseError::syntax(format!("invalid {what} {token:?}")))
}

/// The rest of a line, one whitespace-separated token at a time.
pub(crate) type Tokens<'a> = SplitWhitespace<'a>;

/// The next token, or a syntax error saying that `what` is missing.
pub(crate) fn expect<'a>(tokens: &mut Tokens<'a>, what: &str) -> Result<&'a str, ParseError> {
    tokens
        .next()
        .ok_or_else(|| ParseError::syntax(format!("missing {what}")))
}

/// Fails if any token is left.
pub(crate) fn finish(mut tokens: Tokens<'_>) -> Result<(), ParseError> {
    match tokens.next() {
        None => Ok(()),
        Some(extra) => Err(ParseError::syntax(format!("unexpected {extra:?}"))),
    }
}
