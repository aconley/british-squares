//! The state of a game and the rules for moving.

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};
use serde_with::{DeserializeFromStr, SerializeDisplay};

use crate::{Bitboard, Rules, Square};

/// One of the two players: `first` or `second` in JSON and other data.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Side {
    /// The player who moves first.
    First = 0,
    /// The player who moves second and receives the komi.
    Second = 1,
}

impl Side {
    /// The opponent of this side.
    #[inline]
    pub const fn other(self) -> Self {
        match self {
            Self::First => Self::Second,
            Self::Second => Self::First,
        }
    }
}

/// One turn. In JSON and other data, it is the text that it prints as.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, SerializeDisplay, DeserializeFromStr)]
pub enum Move {
    /// Put a piece on the square.
    Place(Square),
    /// Do nothing, which is allowed only when no placement is.
    Pass,
}

impl fmt::Display for Move {
    /// Writes the square's name (`c2`) or `pass`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Place(square) => write!(f, "{square}"),
            Self::Pass => f.write_str("pass"),
        }
    }
}

/// The error from parsing a string that is neither a square nor `pass`.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("invalid move {input:?}: expected a1 to e5 or pass")]
pub struct ParseMoveError {
    input: String,
}

impl FromStr for Move {
    type Err = ParseMoveError;

    /// Parses `pass` or a lowercase square name such as `c2`.
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        if s == "pass" {
            return Ok(Self::Pass);
        }
        s.parse().map(Self::Place).map_err(|_| ParseMoveError {
            input: s.to_owned(),
        })
    }
}

/// The result of a finished game, after komi.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Outcome {
    /// The side that won.
    Win(Side),
    /// Neither side won.
    Draw,
}

/// The error from playing a move that the rules do not allow.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("illegal move: {0}")]
pub struct IllegalMove(pub Move);

/// The pieces on the board and whose turn it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Position {
    rules: Rules,
    /// `pieces[side as usize]` holds `side`'s pieces.
    pieces: [Bitboard; 2],
    /// `blocked[side as usize]` holds the squares orthogonally next to a piece
    /// of `side.other()`, where `side` may not place. Kept up to date by `play`
    /// so that finding the legal moves takes constant time.
    blocked: [Bitboard; 2],
    to_move: Side,
}

impl Position {
    /// The empty board at the start of a game.
    pub const fn new(rules: Rules) -> Self {
        Self {
            rules,
            pieces: [Bitboard::EMPTY; 2],
            blocked: [Bitboard::EMPTY; 2],
            to_move: Side::First,
        }
    }

    /// The settings of this game.
    #[inline]
    pub const fn rules(&self) -> Rules {
        self.rules
    }

    /// The side whose turn it is.
    #[inline]
    pub const fn to_move(&self) -> Side {
        self.to_move
    }

    /// The squares holding `side`'s pieces.
    #[inline]
    pub const fn pieces(&self, side: Side) -> Bitboard {
        self.pieces[side as usize]
    }

    /// The squares where the side to move may place a piece.
    #[inline]
    pub fn legal_placements(&self) -> Bitboard {
        let mut squares = self.open_squares(self.to_move);
        // The rule is checked first: it is fixed for the game, so the branch
        // is well predicted, and most variants never look at the pieces. The
        // first player moves first, so their board is empty only then.
        if self.rules.center_first_move_forbidden() && self.pieces(Side::First).is_empty() {
            squares.remove(Square::CENTER);
        }
        squares
    }

    /// Whether the side to move may play `mv`. Passing is legal only when no
    /// placement is and the game is not over.
    #[inline]
    pub fn is_legal(&self, mv: Move) -> bool {
        match mv {
            Move::Place(square) => self.legal_placements().contains(square),
            Move::Pass => self.legal_placements().is_empty() && !self.is_over(),
        }
    }

    /// Makes a move and hands the turn to the other side. An illegal move
    /// leaves the position unchanged.
    #[inline]
    pub fn play(&mut self, mv: Move) -> Result<(), IllegalMove> {
        if !self.is_legal(mv) {
            return Err(IllegalMove(mv));
        }
        self.play_unchecked(mv);
        Ok(())
    }

    /// Makes a move without checking that it is legal, for callers such as
    /// search and the solver that only play moves taken from
    /// [`legal_placements`](Self::legal_placements) and cannot afford the
    /// check. An illegal move is not memory-unsafe, but leaves a position the
    /// rules could never reach, so later answers about it are meaningless.
    /// Debug builds check legality and panic on an illegal move.
    #[inline]
    pub fn play_unchecked(&mut self, mv: Move) {
        debug_assert!(self.is_legal(mv), "illegal move: {mv:?}");
        let opponent = self.to_move.other();
        if let Move::Place(square) = mv {
            self.pieces[self.to_move as usize].insert(square);
            self.blocked[opponent as usize] |= self.rules.topology.neighbors(square);
        }
        self.to_move = opponent;
    }

    /// The position after `mv`, which must be legal: see
    /// [`play_unchecked`](Self::play_unchecked).
    #[inline]
    #[must_use]
    pub fn after(&self, mv: Move) -> Self {
        let mut after = *self;
        after.play_unchecked(mv);
        after
    }

    /// Whether neither side can place another piece.
    #[inline]
    pub fn is_over(&self) -> bool {
        self.open_squares(Side::First).is_empty() && self.open_squares(Side::Second).is_empty()
    }

    /// The first player's pieces minus the second's, minus komi. Positive
    /// favors the first player. This is the final score once the game is over.
    #[inline]
    pub fn margin(&self) -> i16 {
        let first = self.pieces(Side::First).count() as i16;
        let second = self.pieces(Side::Second).count() as i16;
        first - second - i16::from(self.rules.komi)
    }

    /// The result, or `None` while the game is still going.
    #[inline]
    pub fn outcome(&self) -> Option<Outcome> {
        self.is_over().then(|| match self.margin().signum() {
            1 => Outcome::Win(Side::First),
            -1 => Outcome::Win(Side::Second),
            _ => Outcome::Draw,
        })
    }

    /// The image of this position under a symmetry of the board. `pieces` is the
    /// image of both players' pieces, which the caller already has from choosing
    /// the symmetry; `image` applies the symmetry to a set of squares.
    #[inline]
    pub(crate) fn image(
        &self,
        pieces: [Bitboard; 2],
        image: impl Fn(Bitboard) -> Bitboard,
    ) -> Self {
        Self {
            pieces,
            blocked: self.blocked.map(image),
            ..*self
        }
    }

    /// The empty squares not next to `side`'s opponent. These are the squares
    /// where `side` could place if it were its turn, except that the rule about
    /// the first move is left out; see [`legal_placements`](Self::legal_placements).
    #[inline]
    pub fn open_squares(&self, side: Side) -> Bitboard {
        let occupied = self.pieces(Side::First) | self.pieces(Side::Second);
        !(occupied | self.blocked[side as usize])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn move_text_round_trips_for_every_square_and_pass() {
        let moves = Square::all().map(Move::Place).chain([Move::Pass]);
        for mv in moves {
            assert_eq!(mv.to_string().parse(), Ok(mv));
        }
        assert_eq!(Move::Pass.to_string(), "pass");
        assert_eq!(place("c2").to_string(), "c2");
    }

    fn is_rejected(text: &str) -> bool {
        text.parse::<Move>().is_err()
    }

    #[test]
    fn move_parsing_rejects_uppercase() {
        assert!(is_rejected("A1"));
        assert!(is_rejected("Pass"));
        assert!(is_rejected("PASS"));
    }

    #[test]
    fn move_parsing_rejects_squares_off_the_board() {
        assert!(is_rejected("f1"));
        assert!(is_rejected("a6"));
        assert!(is_rejected("a0"));
    }

    #[test]
    fn move_parsing_rejects_a_misspelled_pass() {
        assert!(is_rejected("pas"));
        assert!(is_rejected("passs"));
    }

    #[test]
    fn move_parsing_rejects_surrounding_whitespace() {
        assert!(is_rejected("pass "));
        assert!(is_rejected(" a1"));
    }

    #[test]
    fn move_parsing_rejects_the_empty_string() {
        assert!(is_rejected(""));
    }

    #[test]
    fn a_move_parse_error_names_the_input() {
        let err = "f1".parse::<Move>().unwrap_err();
        assert_eq!(
            err.to_string(),
            "invalid move \"f1\": expected a1 to e5 or pass"
        );
    }

    fn place(name: &str) -> Move {
        Move::Place(name.parse().unwrap())
    }

    fn squares(names: &[&str]) -> Bitboard {
        Bitboard::from_squares(names.iter().map(|name| name.parse().unwrap()))
    }

    fn after(rules: Rules, moves: &[&str]) -> Position {
        let mut position = Position::new(rules);
        for name in moves {
            position.play(place(name)).unwrap();
        }
        position
    }

    /// Plays the lowest legal placement, or passes, until the game ends, and
    /// counts the passes. Tests of passing, scoring and finished games need a
    /// complete game; this one is deterministic and cheap, and on the
    /// standard board it happens to need a pass, so those tests can rely on
    /// one occurring.
    fn finish(mut position: Position) -> (Position, usize) {
        let mut passes = 0;
        while !position.is_over() {
            let mv = match position.legal_placements().iter().next() {
                Some(square) => Move::Place(square),
                None => {
                    passes += 1;
                    Move::Pass
                }
            };
            position.play(mv).unwrap();
        }
        (position, passes)
    }

    #[test]
    fn the_opening_move_may_not_take_the_center() {
        let start = Position::new(Rules::BRITISH_SQUARES);
        assert_eq!(start.to_move(), Side::First);
        assert_eq!(start.legal_placements().count(), 24);
        assert!(!start.is_legal(place("c3")));
    }

    #[test]
    fn the_torus_allows_any_opening_move() {
        let start = Position::new(Rules::BRITISH_DONUTS);
        assert_eq!(start.legal_placements(), Bitboard::FULL);
    }

    #[test]
    fn the_center_opens_after_the_first_move() {
        let second = after(Rules::BRITISH_SQUARES, &["a1"]);
        assert!(second.is_legal(place("c3")));
    }

    #[test]
    fn a_piece_blocks_its_orthogonal_neighbors_but_not_diagonals() {
        let position = after(Rules::BRITISH_SQUARES, &["b2"]);
        let blocked = squares(&["b2", "a2", "c2", "b1", "b3"]);
        assert_eq!(position.legal_placements(), !blocked);
    }

    #[test]
    fn a_piece_does_not_block_its_own_side() {
        let position = after(Rules::BRITISH_SQUARES, &["b2", "e5"]);
        assert!(position.is_legal(place("b3")), "own neighbor");
        assert!(!position.is_legal(place("e4")), "opponent's neighbor");
    }

    #[test]
    fn play_unchecked_matches_play_on_legal_moves() {
        let mut checked = Position::new(Rules::BRITISH_SQUARES);
        let mut unchecked = checked;
        for name in ["b2", "d4", "a5", "e1"] {
            checked.play(place(name)).unwrap();
            unchecked.play_unchecked(place(name));
            assert_eq!(checked, unchecked);
        }
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "illegal move")]
    fn play_unchecked_panics_on_illegal_moves_in_debug_builds() {
        Position::new(Rules::BRITISH_SQUARES).play_unchecked(place("c3"));
    }

    #[test]
    fn a_pass_hands_the_turn_to_a_side_that_can_move() {
        let mut position = Position::new(Rules::BRITISH_SQUARES);
        while let Some(square) = position.legal_placements().iter().next() {
            position.play(Move::Place(square)).unwrap();
        }
        let stuck = position.to_move();
        position.play(Move::Pass).unwrap();
        assert_eq!(position.to_move(), stuck.other());
        assert!(!position.legal_placements().is_empty());
    }

    #[test]
    fn an_illegal_move_changes_nothing() {
        let mut position = after(Rules::BRITISH_SQUARES, &["b2"]);
        let before = position;
        for mv in [place("b2"), place("b3"), Move::Pass] {
            assert_eq!(position.play(mv), Err(IllegalMove(mv)));
            assert_eq!(position, before);
        }
    }

    #[test]
    fn illegal_move_names_the_move() {
        assert_eq!(IllegalMove(place("b3")).to_string(), "illegal move: b3");
        assert_eq!(IllegalMove(Move::Pass).to_string(), "illegal move: pass");
    }

    #[test]
    fn a_finished_game_allows_nothing() {
        let (mut position, passes) = finish(Position::new(Rules::BRITISH_SQUARES));
        assert!(passes > 0, "this line of play should need a pass");
        assert!(position.legal_placements().is_empty());
        assert_eq!(position.play(Move::Pass), Err(IllegalMove(Move::Pass)));
        assert!(position.outcome().is_some());
    }

    #[test]
    fn margin_subtracts_komi_and_decides_the_outcome() {
        let (position, _) = finish(Position::new(Rules::BRITISH_SQUARES));
        let first = position.pieces(Side::First).count() as i16;
        let second = position.pieces(Side::Second).count() as i16;
        let difference = first - second;

        for (komi, outcome) in [
            (difference - 1, Outcome::Win(Side::First)),
            (difference, Outcome::Draw),
            (difference + 1, Outcome::Win(Side::Second)),
        ] {
            let mut scored = position;
            scored.rules.komi = komi as i8;
            assert_eq!(scored.margin(), difference - komi);
            assert_eq!(scored.outcome(), Some(outcome));
        }
    }

    #[test]
    fn an_unfinished_game_has_no_outcome() {
        assert_eq!(Position::new(Rules::BRITISH_SQUARES).outcome(), None);
    }

    #[test]
    fn extreme_komi_does_not_overflow() {
        let rules = Rules {
            komi: i8::MIN,
            ..Rules::BRITISH_SQUARES
        };
        assert_eq!(after(rules, &["a1"]).margin(), 129);
    }
}
