//! The rotations and reflections of the board, and the canonical form they
//! give: one representative for all positions that are the same up to symmetry.

use crate::{Bitboard, Position, Side, Square};

/// One of the eight symmetries of the square board: four rotations, and the
/// four reflections.
///
/// Every symmetry is built from up to three primitive [`Reflection`]s, applied
/// in order: transposing (a reflection across the `a1`-`e5` diagonal),
/// mirroring the columns, and mirroring the rows. Rotations are
/// counterclockwise as seen with row 5 at the top, the way boards are drawn
/// here.
///
/// The doc comment of each variant says where it sends `a1` and `b1`, which
/// together pin down the symmetry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PlaneSymmetry {
    /// Leaves everything where it is: a1 stays a1, b1 stays b1.
    Identity,
    /// A quarter turn counterclockwise: a1 goes to e1, b1 to e2. Transpose,
    /// then mirror the columns.
    Rotate90,
    /// A half turn: a1 goes to e5, b1 to d5. Mirror the columns, then the rows.
    Rotate180,
    /// A quarter turn clockwise (three counterclockwise): a1 goes to a5, b1 to
    /// a4. Transpose, then mirror the rows.
    Rotate270,
    /// Reflects left to right: a1 goes to e1, b1 to d1. Mirror the columns.
    MirrorColumns,
    /// Reflects top to bottom: a1 goes to a5, b1 to b5. Mirror the rows.
    MirrorRows,
    /// Reflects across the diagonal from a1 to e5: a1 stays, b1 goes to a2.
    /// Transpose.
    Transpose,
    /// Reflects across the diagonal from e1 to a5: a1 goes to e5, b1 to e4.
    /// Transpose, then mirror the columns, then the rows.
    AntiTranspose,
}

impl PlaneSymmetry {
    /// Every symmetry, starting with [`PlaneSymmetry::Identity`].
    pub(crate) const ALL: [PlaneSymmetry; 8] = [
        PlaneSymmetry::Identity,
        PlaneSymmetry::Rotate90,
        PlaneSymmetry::Rotate180,
        PlaneSymmetry::Rotate270,
        PlaneSymmetry::MirrorColumns,
        PlaneSymmetry::MirrorRows,
        PlaneSymmetry::Transpose,
        PlaneSymmetry::AntiTranspose,
    ];

    /// The reflections that make up this symmetry, in the order they apply.
    const fn reflections(self) -> &'static [Reflection] {
        use Reflection::{MirrorColumns, MirrorRows, Transpose};
        match self {
            PlaneSymmetry::Identity => &[],
            PlaneSymmetry::Rotate90 => &[Transpose, MirrorColumns],
            PlaneSymmetry::Rotate180 => &[MirrorColumns, MirrorRows],
            PlaneSymmetry::Rotate270 => &[Transpose, MirrorRows],
            PlaneSymmetry::MirrorColumns => &[MirrorColumns],
            PlaneSymmetry::MirrorRows => &[MirrorRows],
            PlaneSymmetry::Transpose => &[Transpose],
            PlaneSymmetry::AntiTranspose => &[Transpose, MirrorColumns, MirrorRows],
        }
    }

    /// Where this symmetry sends `square`. Written for clarity, not speed; the
    /// code that runs is the table lookup in [`PlaneSymmetry::apply`].
    const fn move_square(self, square: Square) -> Square {
        let reflections = self.reflections();
        let mut moved = square;
        let mut step = 0;
        // `while`, not `for`: `for` loops are not allowed in `const fn`.
        while step < reflections.len() {
            moved = reflections[step].move_square(moved);
            step += 1;
        }
        moved
    }

    /// The image of a set of squares, found by moving each square. This is the
    /// definition that [`PlaneSymmetry::apply`] must agree with.
    #[cfg(test)]
    fn apply_square_by_square(self, set: Bitboard) -> Bitboard {
        Bitboard::from_squares(set.iter().map(|square| self.move_square(square)))
    }

    /// The image of a set of squares, by table lookup. See [`ROW_IMAGES`].
    #[inline]
    pub(crate) fn apply(self, set: Bitboard) -> Bitboard {
        let rows = &ROW_IMAGES[self as usize];
        let mut image = Bitboard::EMPTY;
        for (row, images) in rows.iter().enumerate() {
            image |= images[set.row_pattern(row)];
        }
        image
    }
}

/// The images of every possible row under every symmetry, which is what
/// actually runs when a board is transformed.
///
/// [`PlaneSymmetry::move_square`] defines the symmetries plainly, by moving one
/// square at a time, but that is slow: a board has up to 25 squares to move.
/// Because a symmetry sends each square to a fixed place, the image of a board
/// is the union of the images of its squares, and those can be worked out ahead
/// of time. Squares are grouped by row to keep the table small: a row has only
/// five squares, so only 32 possible patterns, and five lookups cover the
/// board.
///
/// `ROW_IMAGES[symmetry][row][pattern]` is the image under `symmetry` of the
/// squares of row `row` (zero is row 1) that `pattern` selects, where bit `c`
/// of `pattern` stands for column `c`. For example, `PlaneSymmetry::Rotate180`
/// sends row 1 into row 5 with the columns reversed, so for `row` 0 and
/// `pattern` `0b00011` (a1 and b1) the entry is the set of e5 and d5. The image
/// of a whole board is the union of its five rows' entries.
///
/// The table is computed at compile time from [`PlaneSymmetry::move_square`],
/// so it cannot disagree with the definition of the symmetries.
static ROW_IMAGES: [[[Bitboard; 1 << Square::SIDE]; Square::SIDE]; PlaneSymmetry::ALL.len()] =
    row_images();

const fn row_images() -> [[[Bitboard; 1 << Square::SIDE]; Square::SIDE]; PlaneSymmetry::ALL.len()] {
    let mut table =
        [[[Bitboard::EMPTY; 1 << Square::SIDE]; Square::SIDE]; PlaneSymmetry::ALL.len()];
    // `while`, not `for`, throughout: `for` loops are not allowed in `const
    // fn`.
    let mut t = 0;
    while t < PlaneSymmetry::ALL.len() {
        let mut index = 0;
        while index < Square::COUNT {
            let square = Square::from_index(index).unwrap();
            let image = Bitboard::from_square(PlaneSymmetry::ALL[t].move_square(square));
            let (row, col) = (square.row(), square.col());
            // Every pattern of this row that includes this square gets the
            // square's image added.
            let mut pattern = 0;
            while pattern < 1 << Square::SIDE {
                if pattern & (1 << col) != 0 {
                    table[t][row][pattern] = Bitboard::union(table[t][row][pattern], image);
                }
                pattern += 1;
            }
            index += 1;
        }
        t += 1;
    }
    table
}

/// A primitive reflection of the board: the building block of every
/// [`PlaneSymmetry`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Reflection {
    /// Swaps each square's column and row: a reflection across the `a1`-`e5`
    /// diagonal.
    Transpose,
    /// Reflects left to right: column `a` swaps with `e`, `b` with `d`.
    MirrorColumns,
    /// Reflects top to bottom: row 1 swaps with 5, 2 with 4.
    MirrorRows,
}

impl Reflection {
    /// Where this reflection sends `square`.
    const fn move_square(self, square: Square) -> Square {
        let (col, row) = (square.col(), square.row());
        let last = Square::SIDE - 1;
        let (col, row) = match self {
            Reflection::Transpose => (row, col),
            Reflection::MirrorColumns => (last - col, row),
            Reflection::MirrorRows => (col, last - row),
        };
        Square::from_col_row(col, row).unwrap()
    }
}

impl Position {
    /// The representative of this position among its rotations and
    /// reflections. Two positions have the same canonical form exactly when a
    /// symmetry maps one onto the other.
    ///
    /// The representative is the image whose first player's pieces, then
    /// second player's pieces, have the smallest [`Bitboard::bits`].
    ///
    /// Each candidate is one of the eight symmetries. The second player's
    /// board is turned only for candidates whose first-player image is no
    /// larger than the best so far.
    pub fn canonical(&self) -> Self {
        let (first, second) = (self.pieces(Side::First), self.pieces(Side::Second));
        let mut best = PlaneSymmetry::Identity;
        let mut best_key = (first.bits(), second.bits());
        // The identity is the starting candidate.
        for symmetry in PlaneSymmetry::ALL.into_iter().skip(1) {
            let first_bits = symmetry.apply(first).bits();
            // The second player's image matters only if this one is no larger.
            if first_bits > best_key.0 {
                continue;
            }
            let key = (first_bits, symmetry.apply(second).bits());
            if key < best_key {
                (best, best_key) = (symmetry, key);
            }
        }
        self.map_boards(|set| best.apply(set))
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;
    use crate::{Move, Rules, Topology};

    fn square(name: &str) -> Square {
        name.parse().unwrap()
    }

    /// Any set of squares.
    fn any_bitboard() -> impl Strategy<Value = Bitboard> {
        (0..1u32 << Square::COUNT).prop_map(|bits| {
            Bitboard::from_squares(Square::all().filter(|s| bits & (1 << s.index()) != 0))
        })
    }

    /// Any symmetry.
    fn any_plane_symmetry() -> impl Strategy<Value = PlaneSymmetry> {
        prop::sample::select(PlaneSymmetry::ALL.to_vec())
    }

    /// A position reached by legal play. Each entry of `choices` picks among
    /// the legal placements at that point (a pass if there are none); play
    /// stops early when the game ends.
    fn any_position() -> impl Strategy<Value = Position> {
        prop::collection::vec(any::<usize>(), 0..30).prop_map(|choices| {
            let mut position = Position::new(Rules::BRITISH_SQUARES);
            for choice in choices {
                if position.is_over() {
                    break;
                }
                let legal: Vec<Square> = position.legal_placements().iter().collect();
                let mv = if legal.is_empty() {
                    Move::Pass
                } else {
                    Move::Place(legal[choice % legal.len()])
                };
                position.play(mv).unwrap();
            }
            position
        })
    }

    fn symmetry_position(symmetry: PlaneSymmetry, position: &Position) -> Position {
        position.map_boards(|set| symmetry.apply_square_by_square(set))
    }

    /// Where `symmetry` sends each square, in index order.
    fn images(symmetry: PlaneSymmetry) -> Vec<Square> {
        Square::all().map(|s| symmetry.move_square(s)).collect()
    }

    #[test]
    fn each_symmetry_moves_squares_as_documented() {
        // (symmetry, where a1 goes, where b1 goes); c3, the center, never
        // moves.
        let expected = [
            (PlaneSymmetry::Identity, "a1", "b1"),
            (PlaneSymmetry::Rotate90, "e1", "e2"),
            (PlaneSymmetry::Rotate180, "e5", "d5"),
            (PlaneSymmetry::Rotate270, "a5", "a4"),
            (PlaneSymmetry::MirrorColumns, "e1", "d1"),
            (PlaneSymmetry::MirrorRows, "a5", "b5"),
            (PlaneSymmetry::Transpose, "a1", "a2"),
            (PlaneSymmetry::AntiTranspose, "e5", "e4"),
        ];
        for (symmetry, a1, b1) in expected {
            assert_eq!(
                symmetry.move_square(square("a1")),
                square(a1),
                "{symmetry:?}"
            );
            assert_eq!(
                symmetry.move_square(square("b1")),
                square(b1),
                "{symmetry:?}"
            );
            assert_eq!(
                symmetry.move_square(square("c3")),
                square("c3"),
                "{symmetry:?}"
            );
            let set = Bitboard::from_squares([square("a1"), square("b1")]);
            let image = Bitboard::from_squares([square(a1), square(b1)]);
            assert_eq!(symmetry.apply_square_by_square(set), image, "{symmetry:?}");
        }
    }

    /// This also shows that the eight symmetries are distinct.
    #[test]
    fn a_square_off_the_diagonals_reaches_all_eight_images() {
        let b1 = square("b1");
        let reached: std::collections::HashSet<Square> = PlaneSymmetry::ALL
            .iter()
            .map(|&t| t.move_square(b1))
            .collect();
        let expected = ["b1", "e2", "d5", "a4", "d1", "b5", "a2", "e4"].map(square);
        assert_eq!(reached, expected.into_iter().collect());
    }

    #[test]
    fn reflections_move_squares_by_coordinates() {
        let moved = |reflection: Reflection, from: &str| reflection.move_square(square(from));
        // Transpose swaps column and row: b1 (column 1, row 0) to a2.
        assert_eq!(moved(Reflection::Transpose, "b1"), square("a2"));
        assert_eq!(moved(Reflection::Transpose, "d4"), square("d4"));
        assert_eq!(moved(Reflection::MirrorColumns, "b3"), square("d3"));
        assert_eq!(moved(Reflection::MirrorColumns, "c3"), square("c3"));
        assert_eq!(moved(Reflection::MirrorRows, "b2"), square("b4"));
        assert_eq!(moved(Reflection::MirrorRows, "a3"), square("a3"));
    }

    #[test]
    fn each_reflection_undoes_itself() {
        for reflection in [
            Reflection::Transpose,
            Reflection::MirrorColumns,
            Reflection::MirrorRows,
        ] {
            for square in Square::all() {
                let once = reflection.move_square(square);
                assert_eq!(reflection.move_square(once), square, "{reflection:?}");
            }
        }
    }

    #[test]
    fn transposing_turns_a_row_into_a_column() {
        let row_one = Bitboard::from_squares(Square::all().filter(|s| s.row() == 0));
        let column_a = Bitboard::from_squares(Square::all().filter(|s| s.col() == 0));
        assert_eq!(PlaneSymmetry::Transpose.apply(row_one), column_a);
    }

    #[test]
    fn all_lists_the_symmetries_in_discriminant_order() {
        for (i, symmetry) in PlaneSymmetry::ALL.iter().enumerate() {
            assert_eq!(*symmetry as usize, i);
        }
    }

    #[test]
    fn four_quarter_turns_make_a_full_turn() {
        for square in Square::all() {
            let turned = (0..4).fold(square, |s, _| PlaneSymmetry::Rotate90.move_square(s));
            assert_eq!(turned, square);
        }
    }

    #[test]
    fn mirror_symmetries_undo_themselves() {
        for symmetry in [
            PlaneSymmetry::Rotate180,
            PlaneSymmetry::MirrorColumns,
            PlaneSymmetry::MirrorRows,
            PlaneSymmetry::Transpose,
            PlaneSymmetry::AntiTranspose,
        ] {
            for square in Square::all() {
                assert_eq!(
                    symmetry.move_square(symmetry.move_square(square)),
                    square,
                    "{symmetry:?}"
                );
            }
        }
    }

    #[test]
    fn openings_reduce_to_five_distinct_kinds_of_square() {
        let openings: std::collections::HashSet<Position> = Position::new(Rules::BRITISH_SQUARES)
            .legal_placements()
            .iter()
            .map(|square| {
                let mut position = Position::new(Rules::BRITISH_SQUARES);
                position.play(Move::Place(square)).unwrap();
                position.canonical()
            })
            .collect();
        // Corners, two kinds of edge square, diagonal and edge neighbors of
        // the center.
        assert_eq!(openings.len(), 5);
    }

    #[test]
    fn plane_symmetries_are_closed_under_composition_and_have_inverses() {
        let identity: Vec<Square> = Square::all().collect();
        for a in PlaneSymmetry::ALL {
            let has_inverse = PlaneSymmetry::ALL
                .iter()
                .any(|&b| Square::all().all(|s| b.move_square(a.move_square(s)) == s));
            assert!(has_inverse, "{a:?}");
            for b in PlaneSymmetry::ALL {
                let both: Vec<Square> = identity
                    .iter()
                    .map(|&s| b.move_square(a.move_square(s)))
                    .collect();
                assert!(
                    PlaneSymmetry::ALL.iter().any(|c| images(*c) == both),
                    "{a:?} then {b:?}"
                );
            }
        }
    }

    #[test]
    fn symmetries_preserve_plane_adjacency() {
        for symmetry in PlaneSymmetry::ALL {
            for square in Square::all() {
                assert_eq!(
                    symmetry.apply(Topology::Plane.neighbors(square)),
                    Topology::Plane.neighbors(symmetry.move_square(square)),
                    "{symmetry:?} {square}"
                );
            }
        }
    }

    proptest! {
        #[test]
        fn the_cached_images_agree_with_apply(symmetry in any_plane_symmetry(), set in any_bitboard()) {
            prop_assert_eq!(symmetry.apply(set), symmetry.apply_square_by_square(set));
        }

        #[test]
        fn every_image_has_the_same_canonical_form(position in any_position()) {
            let canonical = position.canonical();
            for symmetry in PlaneSymmetry::ALL {
                prop_assert_eq!(symmetry_position(symmetry, &position).canonical(), canonical);
            }
        }

        #[test]
        fn the_canonical_form_is_the_smallest_image(position in any_position()) {
            let canonical = position.canonical();
            let key = |p: &Position| (p.pieces(Side::First).bits(), p.pieces(Side::Second).bits());
            let smallest = PlaneSymmetry::ALL
                .iter()
                .map(|&t| symmetry_position(t, &position))
                .min_by_key(key)
                .unwrap();
            prop_assert_eq!(canonical, smallest);
            prop_assert_eq!(canonical.canonical(), canonical);
            prop_assert_eq!(canonical.to_move(), position.to_move());
        }

        #[test]
        fn legal_placements_move_with_the_position(
            symmetry in any_plane_symmetry(),
            position in any_position(),
        ) {
            prop_assert_eq!(
                symmetry_position(symmetry, &position).legal_placements(),
                symmetry.apply(position.legal_placements()),
            );
        }
    }
}
