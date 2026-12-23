//! What the neural net sees of a position.

use bsq_core::{Bitboard, Position, Side, Square};

/// A position as the neural net sees it: from the point of view of the player to
/// move.
///
/// The net is never told which side that is, because it makes no difference: with
/// the pieces swapped and the komi negated, the game is the same for the second
/// player as for the first. So whatever the net learns playing one side, it
/// knows for the other too.
///
/// The net reads this as [`PLANES`](Self::PLANES) planes of 5x5 numbers, one
/// number for each square:
///
/// | plane | holds |
/// |---|---|
/// | 0 | 1 where the player to move has a piece, else 0 |
/// | 1 | 1 where the opponent has a piece, else 0 |
/// | 2 | 1 where the player to move may place a piece, else 0 |
/// | 3 | 1 where the opponent could place a piece if it were its turn, else 0 |
/// | 4 | the points that the player to move gets from komi, on every square |
///
/// Planes 2 and 3 follow from the others and the rules, but working them out
/// would cost the net layers. They also carry the rule against opening in the
/// center. The komi is negative for the first player, who gives the points
/// away. It is not scaled here; that is up to the net.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NetInput {
    pub(crate) own_pieces: Bitboard,
    pub(crate) opponent_pieces: Bitboard,
    pub(crate) own_open: Bitboard,
    pub(crate) opponent_open: Bitboard,
    pub(crate) komi: i8,
}

impl NetInput {
    /// How many planes the net reads.
    pub const PLANES: usize = 5;

    /// Describes `position` to the net.
    pub fn new(position: &Position) -> Self {
        let side = position.to_move();
        let opponent = side.other();
        let komi = position.rules().komi;
        Self {
            own_pieces: position.pieces(side),
            opponent_pieces: position.pieces(opponent),
            own_open: position.legal_placements(),
            opponent_open: position.open_squares(opponent),
            komi: match side {
                Side::First => -komi,
                Side::Second => komi,
            },
        }
    }

    /// The numbers that the net reads: the planes in the order above, each with
    /// its squares in the order of [`Square::index`], so row by row from `a1`.
    pub fn planes(&self) -> [[f32; Square::COUNT]; Self::PLANES] {
        let plane = |set: Bitboard| {
            let mut plane = [0.0; Square::COUNT];
            for square in set {
                plane[square.index()] = 1.0;
            }
            plane
        };
        [
            plane(self.own_pieces),
            plane(self.opponent_pieces),
            plane(self.own_open),
            plane(self.opponent_open),
            [f32::from(self.komi); Square::COUNT],
        ]
    }
}

#[cfg(test)]
mod tests {
    use bsq_core::{Move, Rules};

    use super::*;

    fn after(rules: Rules, moves: &str) -> Position {
        let mut position = Position::new(rules);
        for mv in moves.split_whitespace() {
            position.play(mv.parse::<Move>().unwrap()).unwrap();
        }
        position
    }

    fn squares(names: &str) -> Bitboard {
        Bitboard::from_squares(names.split_whitespace().map(|name| name.parse().unwrap()))
    }

    #[test]
    fn a_position_is_seen_by_the_player_to_move() {
        // X has played a1 and O has played c3.
        let x_to_move = NetInput::new(&after(Rules::BRITISH_SQUARES, "a1 c3"));
        assert_eq!(x_to_move.own_pieces, squares("a1"));
        assert_eq!(x_to_move.opponent_pieces, squares("c3"));
        assert_eq!(x_to_move.own_open, !squares("a1 c3 b3 d3 c2 c4"));
        assert_eq!(x_to_move.opponent_open, !squares("a1 c3 b1 a2"));
        assert_eq!(x_to_move.komi, -2);

        let o_to_move = NetInput::new(&after(Rules::BRITISH_SQUARES, "a1"));
        assert_eq!(o_to_move.own_pieces, Bitboard::EMPTY);
        assert_eq!(o_to_move.opponent_pieces, squares("a1"));
        assert_eq!(o_to_move.komi, 2);
    }

    #[test]
    fn swapping_the_players_and_the_komi_changes_nothing() {
        // On both sides the player to move has c3 and the opponent has a1. In the
        // first game X is to move; in the second O is, so X has an extra piece,
        // on e5, which is left out of the comparison.
        let with_komi = |komi| Rules {
            komi,
            ..Rules::BRITISH_DONUTS
        };
        let x_to_move = NetInput::new(&after(with_komi(3), "c3 a1"));
        let o_to_move = NetInput::new(&after(with_komi(-3), "a1 c3 e5"));
        assert_eq!(x_to_move.own_pieces, o_to_move.own_pieces);
        assert_eq!(x_to_move.komi, o_to_move.komi);
        assert_eq!(
            x_to_move.opponent_open - squares("e5"),
            o_to_move.opponent_open
        );
    }

    #[test]
    fn the_center_is_closed_to_the_first_move_on_the_plane_only() {
        let center_is_open = |rules| {
            NetInput::new(&Position::new(rules))
                .own_open
                .contains(Square::CENTER)
        };
        assert!(!center_is_open(Rules::BRITISH_SQUARES));
        assert!(center_is_open(Rules::BRITISH_DONUTS));
    }

    #[test]
    fn planes_are_laid_out_as_documented() {
        let planes = NetInput::new(&after(Rules::BRITISH_SQUARES, "b1 e5")).planes();
        let only = |index| {
            let mut plane = [0.0; Square::COUNT];
            plane[index] = 1.0;
            plane
        };
        // b1 is square 1, and e5 is square 24.
        assert_eq!(planes[0], only(1));
        assert_eq!(planes[1], only(24));
        // X may not place on either piece, or next to e5 (d5 is 23, e4 is 19).
        for (index, &value) in planes[2].iter().enumerate() {
            let closed = [1, 24, 23, 19].contains(&index);
            assert_eq!(value, if closed { 0.0 } else { 1.0 }, "{index}");
        }
        // O may not place on either piece, or next to b1 (a1, c1 and b2).
        for (index, &value) in planes[3].iter().enumerate() {
            let closed = [1, 24, 0, 2, 6].contains(&index);
            assert_eq!(value, if closed { 0.0 } else { 1.0 }, "{index}");
        }
        assert_eq!(planes[4], [-2.0; Square::COUNT]);
    }
}
