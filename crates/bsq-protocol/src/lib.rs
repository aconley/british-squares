//! The text protocol that every British Squares player speaks, modelled on
//! GTP (Go) and UCI (chess). This module documentation is the specification;
//! [`Command`] and [`Reply`] are its typed form.
//!
//! # Lines
//!
//! The protocol is line based. A controller (referee, UI server) writes one
//! [`Command`] per line and reads [`Reply`] lines back. Everything is
//! lowercase, and tokens are separated by any amount of spaces or tabs, so
//! `parse` ignores extra whitespace; it also ignores a trailing `\r` on any
//! line, so CRLF input works. Printing always uses single spaces. Squares are
//! `a1` to `e5` (columns `a` to `e`, rows 1 to 5), and a move is a square or
//! `pass`.
//!
//! # Commands
//!
//! | Command | Meaning |
//! | --- | --- |
//! | `protocol 1` | Handshake: the version the controller speaks |
//! | `rules topology=plane komi=2` | Set the variant (`plane` or `torus`) and komi, and start a new empty game; both keys required, in either order |
//! | `newgame` | Start an empty game under the current rules |
//! | `position moves c2 b4 pass` | Set the position by playing the moves from the empty board; the list may be empty |
//! | `play d4` | Apply one move |
//! | `choose`, `choose movetime 500`, `choose depth 8`, `choose movetime 500 depth 8` | Search and choose a move; each limit is optional, in either order |
//! | `eval` | Report the evaluation of the position |
//! | `legal` | List the legal moves |
//! | `show` | Draw the board as text |
//! | `quit` | Exit; no reply |
//!
//! `choose` only chooses: it does not play the move, so the controller sends the
//! `bestmove` back as `play` (as in UCI). An engine ignores blank lines
//! without replying, so a controller may use them as separators.
//!
//! The center rule is not a command key: it follows from the topology.
//!
//! Before any `rules` command an engine plays British Squares: the plane with
//! komi 2 ([`Rules::BRITISH_SQUARES`](bsq_core::Rules::BRITISH_SQUARES)).
//! An engine may need to get ready for a variant, so send `rules` first and allow
//! it more time than other commands.
//!
//! `rules` sets the variant and also starts a new empty game, so it discards
//! the current position; `newgame` restarts under the rules already set.
//!
//! # Replies
//!
//! | Reply | Meaning |
//! | --- | --- |
//! | `ok` | The command succeeded and has nothing to report |
//! | `error <kind> [detail]` | The command failed; kinds are listed below, and the optional detail is free text on one line |
//! | `protocol 1` | The version the engine speaks, answering the handshake |
//! | `info depth 6`, `info nodes 1200`, `info time 35`, `info score +2 exact`, `info pv a1 b2` | Progress while searching; one key per line, `time` in milliseconds |
//! | `bestmove d2` | The move chosen by `choose` |
//! | `resign` | The player gives up the game instead of choosing a move, answering `choose` (as GTP's `= resign`) |
//! | `score +2 exact`, `score +0.7 est` | The evaluation, answering `eval` |
//! | `legal a1 a2 pass` | The legal moves, answering `legal` |
//! | `board <text>` | One line of the board drawing, answering `show` |
//!
//! `board` is followed by exactly one space and then the text, which is kept
//! verbatim (so it may start with spaces or contain tabs, but not line breaks);
//! a bare `board` is an empty drawing line. Any other separator, such as
//! `board<TAB>x`, is not a board line and is rejected as an unknown reply.
//!
//! The error kinds are `illegal` (a move that is not legal in the position),
//! `unknown-command` (the first word is not a command), `syntax` (a known command
//! with bad arguments), `version` (an unsupported protocol version), `game-over`
//! (a well-formed `choose` or `play` after the game has ended), `unsupported` (a
//! well-formed command this player cannot do, such as `eval` to a player that
//! cannot evaluate) and `failed` (the player behind the engine broke down; the
//! detail says why). A resignation is not an error: it is the `resign` reply.
//! The detail must not contain line breaks.
//!
//! A player failure while handling `rules`, `newgame` or `position` is
//! deferred: the command still answers `ok`, and the next `choose` answers
//! `error failed` with the reason. A later `rules`, `newgame` or `position`
//! that succeeds clears it.
//!
//! Scores are in points from the first player's point of view, after komi
//! (positive favors the first player), written with an explicit sign. `exact`
//! scores are whole numbers proven by search to the end of the game; `est`
//! scores come from a heuristic and may be fractional.
//!
//! # Replies end with a terminal line
//!
//! Each command gets zero or more *progress* lines (`info`, `board`) followed
//! by exactly one *terminal* line, after which the reader may send the next
//! command. [`Reply::is_terminal`] tells them apart. So `choose` ends at
//! `bestmove`, `resign` or `error`, and `show`, whose output spans several
//! lines, is a run of `board` lines closed by `ok`. Every line parses on its
//! own. Only `quit` gets no reply.
//!
//! # Versions
//!
//! The first command should be `protocol <version>`. An engine that does not
//! speak that version answers `error version`; otherwise it answers
//! `protocol <its version>`. New keys and commands bump [`PROTOCOL_VERSION`],
//! and parsing rejects anything it does not know rather than ignoring it.

mod command;
mod error;
mod reply;
mod text;

pub use command::{ChooseLimits, Command};
pub use error::{ErrorKind, ParseError};
pub use reply::{Info, Reply, Score};

/// The protocol version this crate implements.
pub const PROTOCOL_VERSION: u32 = 1;
