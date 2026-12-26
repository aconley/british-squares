//! The settings that pick a variant, and which squares are adjacent.

use serde_with::{DeserializeFromStr, SerializeDisplay};

use crate::{Bitboard, Square};

/// How the edges of the board behave. The text form, also in JSON and other data, is
/// `plane` or `torus`.
#[derive(
    Clone,
    Copy,
    Debug,
    PartialEq,
    Eq,
    Hash,
    SerializeDisplay,
    DeserializeFromStr,
    strum::Display,
    strum::EnumString,
)]
#[strum(
    serialize_all = "lowercase",
    parse_err_ty = ParseTopologyError,
    parse_err_fn = ParseTopologyError::new
)]
pub enum Topology {
    /// The edges are walls, as in British Squares.
    Plane,
    /// Opposite edges are joined, as in British Donuts.
    Torus,
}

impl Topology {
    /// The squares orthogonally adjacent to `square`.
    #[inline]
    pub(crate) fn neighbors(self, square: Square) -> Bitboard {
        match self {
            Self::Plane => PLANE_NEIGHBORS[square.index()],
            Self::Torus => TORUS_NEIGHBORS[square.index()],
        }
    }

    /// The squares orthogonally adjacent to at least one of `squares`. They can
    /// include some of `squares` themselves.
    #[inline]
    pub fn neighbors_of_all(self, squares: Bitboard) -> Bitboard {
        // Cycling all the way round but one is cycling by one the other way.
        let right = squares.cycle_columns(1);
        let left = squares.cycle_columns(Square::SIDE - 1);
        let up = squares.cycle_rows(1);
        let down = squares.cycle_rows(Square::SIDE - 1);
        match self {
            // On the flat board, whatever wrapped around has arrived on the edge
            // that nothing can reach by moving in that direction.
            Self::Plane => (right - COLUMN_A) | (left - COLUMN_E) | (up - ROW_1) | (down - ROW_5),
            Self::Torus => right | left | up | down,
        }
    }
}

/// The error from parsing a string that is neither `plane` nor `torus`.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("invalid topology {input:?}: expected plane or torus")]
pub struct ParseTopologyError {
    input: String,
}

impl ParseTopologyError {
    fn new(input: &str) -> Self {
        Self {
            input: input.to_owned(),
        }
    }
}

/// The settings of one game.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Rules {
    /// Which squares are adjacent.
    pub topology: Topology,
    /// Points given to the second player: subtracted from the first player's
    /// margin at the end of the game.
    pub komi: i8,
}

impl Rules {
    /// The standard game: flat board, no opening in the center, and a komi of
    /// 2, which makes perfect play a draw.
    pub const BRITISH_SQUARES: Self = Self {
        topology: Topology::Plane,
        komi: 2,
    };

    /// The torus variant: edges joined and any opening move. The komi of 2
    /// makes perfect play a draw here too.
    pub const BRITISH_DONUTS: Self = Self {
        topology: Topology::Torus,
        komi: 2,
    };

    /// Whether the first move of the game may not take the center square.
    /// This is the traditional rule on the flat board, where the center is
    /// special; on the torus every square is alike, so it has no meaning.
    #[inline]
    pub const fn center_first_move_forbidden(self) -> bool {
        match self.topology {
            Topology::Plane => true,
            Topology::Torus => false,
        }
    }
}

const PLANE_NEIGHBORS: [Bitboard; Square::COUNT] = neighbor_table(Topology::Plane);
const TORUS_NEIGHBORS: [Bitboard; Square::COUNT] = neighbor_table(Topology::Torus);

const COLUMN_A: Bitboard = Bitboard::column(0);
const COLUMN_E: Bitboard = Bitboard::column(Square::SIDE - 1);
const ROW_1: Bitboard = Bitboard::row(0);
const ROW_5: Bitboard = Bitboard::row(Square::SIDE - 1);

/// A move of one square on the torus: how far to go up in column and row, going round
/// the edge if need be.
struct Step {
    cols: usize,
    rows: usize,
}

/// One step right, left, up and down. Going round all the way but one is going back
/// by one.
const STEPS: [Step; 4] = [
    Step { cols: 1, rows: 0 },
    Step {
        cols: Square::SIDE - 1,
        rows: 0,
    },
    Step { cols: 0, rows: 1 },
    Step {
        cols: 0,
        rows: Square::SIDE - 1,
    },
];

const fn neighbor_table(topology: Topology) -> [Bitboard; Square::COUNT] {
    let mut table = [Bitboard::EMPTY; Square::COUNT];
    let mut index = 0;
    // `while`, not `for`: `for` loops are not allowed in `const fn`.
    while index < Square::COUNT {
        table[index] = neighbors_of_one(topology, Square::from_index(index).unwrap());
        index += 1;
    }
    table
}

const fn neighbors_of_one(topology: Topology, square: Square) -> Bitboard {
    let mut neighbors = Bitboard::EMPTY;
    let mut step = 0;
    // `while`, not `for`: `for` loops are not allowed in `const fn`.
    while step < STEPS.len() {
        let col = (square.col() + STEPS[step].cols) % Square::SIDE;
        let row = (square.row() + STEPS[step].rows) % Square::SIDE;
        // Only going round the edge leads further away than the next column or row.
        let went_round = col.abs_diff(square.col()) > 1 || row.abs_diff(square.row()) > 1;
        if matches!(topology, Topology::Torus) || !went_round {
            neighbors.insert(Square::from_col_row(col, row).unwrap());
        }
        step += 1;
    }
    neighbors
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    proptest! {
        #[test]
        fn neighbors_of_a_set_are_the_neighbors_of_its_squares(bits in 0..1u32 << Square::COUNT) {
            let squares = Bitboard::from_bits(bits);
            for topology in [Topology::Plane, Topology::Torus] {
                let mut expected = Bitboard::EMPTY;
                for square in squares {
                    expected |= topology.neighbors(square);
                }
                prop_assert_eq!(topology.neighbors_of_all(squares), expected);
            }
        }
    }

    #[test]
    fn topology_text_round_trips() {
        for topology in [Topology::Plane, Topology::Torus] {
            assert_eq!(topology.to_string().parse(), Ok(topology));
        }
        assert_eq!(Topology::Plane.to_string(), "plane");
        assert_eq!(Topology::Torus.to_string(), "torus");
    }

    fn is_rejected(text: &str) -> bool {
        text.parse::<Topology>().is_err()
    }

    #[test]
    fn topology_parsing_rejects_uppercase() {
        assert!(is_rejected("Plane"));
        assert!(is_rejected("TORUS"));
    }

    #[test]
    fn topology_parsing_rejects_other_words() {
        assert!(is_rejected("sphere"));
        assert!(is_rejected("plan"));
        assert!(is_rejected("planes"));
    }

    #[test]
    fn topology_parsing_rejects_surrounding_whitespace() {
        assert!(is_rejected(" plane"));
        assert!(is_rejected("torus\n"));
    }

    #[test]
    fn topology_parsing_rejects_the_empty_string() {
        assert!(is_rejected(""));
    }

    #[test]
    fn a_topology_parse_error_names_the_input() {
        let err = "sphere".parse::<Topology>().unwrap_err();
        assert_eq!(
            err.to_string(),
            "invalid topology \"sphere\": expected plane or torus"
        );
    }

    fn square(name: &str) -> Square {
        name.parse().unwrap()
    }

    #[test]
    fn plane_neighbors_stop_at_the_edges() {
        for (name, neighbors) in [
            ("a1", &["b1", "a2"][..]),
            ("e1", &["d1", "e2"]),
            ("a5", &["a4", "b5"]),
            ("e5", &["e4", "d5"]),
            ("c1", &["b1", "d1", "c2"]),
            ("c3", &["b3", "d3", "c2", "c4"]),
        ] {
            let expected = Bitboard::from_squares(neighbors.iter().map(|n| square(n)));
            assert_eq!(Topology::Plane.neighbors(square(name)), expected, "{name}");
        }
    }

    #[test]
    fn torus_neighbors_wrap_around_the_edges() {
        for (name, neighbors) in [
            ("a1", ["b1", "e1", "a2", "a5"]),
            ("e5", ["d5", "a5", "e4", "e1"]),
            ("c3", ["b3", "d3", "c2", "c4"]),
        ] {
            let expected = Bitboard::from_squares(neighbors.iter().map(|n| square(n)));
            assert_eq!(Topology::Torus.neighbors(square(name)), expected, "{name}");
        }
    }

    #[test]
    fn adjacency_is_symmetric_and_orthogonal() {
        for topology in [Topology::Plane, Topology::Torus] {
            let distance = |x: usize, y: usize| match topology {
                Topology::Plane => x.abs_diff(y),
                Topology::Torus => x.abs_diff(y).min(Square::SIDE - x.abs_diff(y)),
            };
            for a in Square::all() {
                for b in Square::all() {
                    let adjacent = distance(a.col(), b.col()) + distance(a.row(), b.row()) == 1;
                    assert_eq!(topology.neighbors(a).contains(b), adjacent, "{a} {b}");
                }
            }
        }
    }
}
