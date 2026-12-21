//! The settings that pick a variant, and which squares are adjacent.

use std::error::Error;
use std::fmt;
use std::str::FromStr;

use crate::symmetry::Shift;
use crate::{Bitboard, Square};

/// How the edges of the board behave.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Topology {
    /// The edges are walls, as in British Squares.
    Plane,
    /// Opposite edges are joined, as in British Donuts.
    Torus,
}

impl Topology {
    /// The shifts that move the board onto itself, keeping the adjacency of
    /// squares: on the torus, where opposite edges are joined, all 25; on the
    /// flat board, whose edges are walls, only [`Shift::NONE`]. Every one of
    /// them can follow any of the eight rotations and reflections, so these
    /// pick out the board's symmetries.
    #[inline]
    pub(crate) fn shifts(self) -> &'static [Shift] {
        match self {
            Self::Plane => &[Shift::NONE],
            Self::Torus => &Shift::ALL,
        }
    }

    /// The squares orthogonally adjacent to `square`.
    #[inline]
    pub(crate) fn neighbors(self, square: Square) -> Bitboard {
        match self {
            Self::Plane => PLANE_NEIGHBORS[square.index()],
            Self::Torus => TORUS_NEIGHBORS[square.index()],
        }
    }
}

impl fmt::Display for Topology {
    /// Writes `plane` or `torus`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Plane => "plane",
            Self::Torus => "torus",
        })
    }
}

/// The error from parsing a string that is neither `plane` nor `torus`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParseTopologyError {
    input: String,
}

impl fmt::Display for ParseTopologyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "invalid topology {:?}: expected plane or torus",
            self.input
        )
    }
}

impl Error for ParseTopologyError {}

impl FromStr for Topology {
    type Err = ParseTopologyError;

    /// Parses exactly `plane` or `torus`.
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "plane" => Ok(Self::Plane),
            "torus" => Ok(Self::Torus),
            _ => Err(ParseTopologyError {
                input: s.to_owned(),
            }),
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

    /// The torus variant: edges joined and any opening move. The komi of 0 is
    /// provisional until the exact solver finds the fair value.
    pub const BRITISH_DONUTS: Self = Self {
        topology: Topology::Torus,
        komi: 0,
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

/// A column and row one step from a square, possibly off the board.
struct Step {
    col: usize,
    row: usize,
}

const fn neighbor_table(topology: Topology) -> [Bitboard; Square::COUNT] {
    let mut table = [Bitboard::EMPTY; Square::COUNT];
    let mut index = 0;
    // `while`, not `for`, throughout: `for` loops are not allowed in `const fn`.
    while index < Square::COUNT {
        let square = Square::from_index(index).unwrap();
        let (col, row) = (square.col(), square.row());
        let steps = match topology {
            // Stepping off the low edge wraps to a huge number, which
            // `from_col_row` rejects like any other square off the board.
            Topology::Plane => [
                Step {
                    col: col.wrapping_sub(1),
                    row,
                },
                Step { col: col + 1, row },
                Step {
                    col,
                    row: row.wrapping_sub(1),
                },
                Step { col, row: row + 1 },
            ],
            // Adding SIDE - 1 steps back by one, around the edge if need be.
            Topology::Torus => [
                Step {
                    col: (col + Square::SIDE - 1) % Square::SIDE,
                    row,
                },
                Step {
                    col: (col + 1) % Square::SIDE,
                    row,
                },
                Step {
                    col,
                    row: (row + Square::SIDE - 1) % Square::SIDE,
                },
                Step {
                    col,
                    row: (row + 1) % Square::SIDE,
                },
            ],
        };
        let mut step = 0;
        while step < steps.len() {
            if let Some(neighbor) = Square::from_col_row(steps[step].col, steps[step].row) {
                table[index].insert(neighbor);
            }
            step += 1;
        }
        index += 1;
    }
    table
}

#[cfg(test)]
mod tests {
    use super::*;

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
