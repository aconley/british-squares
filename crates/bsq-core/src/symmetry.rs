//! The symmetries of the board, and the canonical form they give: one
//! representative for all positions that are the same up to symmetry.
//!
//! A flat board has the eight symmetries of a square, the [`PlaneSymmetry`]s. A
//! torus has those too, and can also be [`Shift`]ed any number of columns and
//! rows (opposite edges are joined, so nothing falls off), which gives 25 times
//! as many: 200 [`TorusSymmetry`]s, each a shift followed by a plane symmetry.

use crate::board_pair::BoardPair;
use crate::{Bitboard, Position, Side, Square, Topology};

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

    /// Where this symmetry sends `square`. This defines the symmetry; whole sets
    /// of squares go through the faster table lookup in
    /// [`PlaneSymmetry::apply`].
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

    /// The symmetry that undoes this one: the opposite turn for a quarter turn,
    /// and for all the others the symmetry itself.
    const fn inverse(self) -> Self {
        match self {
            PlaneSymmetry::Rotate90 => PlaneSymmetry::Rotate270,
            PlaneSymmetry::Rotate270 => PlaneSymmetry::Rotate90,
            _ => self,
        }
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

/// A cyclic shift of the torus: every column moves `cols` places to the right
/// and every row `rows` places up, and whatever passes an edge comes back in
/// at the opposite one. A flat board has no such symmetry, since its edges are
/// walls.
///
/// A shift is the same as sending `a1` to the square `cols` columns and `rows`
/// rows away. Both counts are less than 5; zero for both is no shift at all.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Shift {
    cols: u8,
    rows: u8,
}

impl Shift {
    /// Moves nothing.
    pub(crate) const NONE: Shift = Shift { cols: 0, rows: 0 };

    /// The shift that brings `square` to the center of the board.
    #[inline]
    const fn to_center(square: Square) -> Self {
        let center = Square::CENTER;
        // Adding SIDE keeps the difference from going below zero.
        Shift {
            cols: ((center.col() + Square::SIDE - square.col()) % Square::SIDE) as u8,
            rows: ((center.row() + Square::SIDE - square.row()) % Square::SIDE) as u8,
        }
    }

    /// The shift that undoes this one.
    const fn inverse(self) -> Self {
        let side = Square::SIDE as u8;
        Shift {
            cols: (side - self.cols) % side,
            rows: (side - self.rows) % side,
        }
    }

    /// Where this shift sends `square`.
    const fn move_square(self, square: Square) -> Square {
        let col = (square.col() + self.cols as usize) % Square::SIDE;
        let row = (square.row() + self.rows as usize) % Square::SIDE;
        Square::from_col_row(col, row).unwrap()
    }

    /// The image of a set of squares: the columns shift first, then the rows.
    /// The order does not matter, since the two never interfere.
    ///
    /// Both halves are bit tricks, explained at [`Bitboard::cycle_columns`]
    /// (rotate the five bits of every row) and [`Bitboard::cycle_rows`]
    /// (rotate the 25 bits of the board by five bits per row).
    #[inline]
    pub(crate) const fn apply(self, set: Bitboard) -> Bitboard {
        set.cycle_columns(self.cols as usize)
            .cycle_rows(self.rows as usize)
    }
}

/// A symmetry of the board: a way to move all 25 squares at once that keeps
/// neighbors next to each other. [`Position::canonical_with_symmetry`] returns
/// the one it used, so that a caller can translate moves between a position and
/// its canonical form.
///
/// It is a cyclic shift of the columns and rows, then a rotation or
/// reflection. Every one of the torus's 200 symmetries can be written this
/// way. The flat board's eight are the ones that do not shift, so the same type
/// serves both boards.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TorusSymmetry {
    shift: Shift,
    plane: PlaneSymmetry,
}

impl TorusSymmetry {
    /// Where this symmetry sends `square`: from a square of the position to the
    /// matching square of its canonical form.
    #[inline]
    pub const fn move_square(self, square: Square) -> Square {
        self.plane.move_square(self.shift.move_square(square))
    }

    /// The square that this symmetry sends to `square`: from a square of the
    /// canonical form back to the matching square of the position. Undoes
    /// [`TorusSymmetry::move_square`].
    #[inline]
    pub const fn move_square_back(self, square: Square) -> Square {
        let unturned = self.plane.inverse().move_square(square);
        self.shift.inverse().move_square(unturned)
    }

    /// The image of a set of squares: the shift is applied first, then the plane
    /// symmetry (by table lookup, see [`PlaneSymmetry::apply`]).
    #[inline]
    fn apply(self, set: Bitboard) -> Bitboard {
        self.plane.apply(self.shift.apply(set))
    }
}

impl Position {
    /// The representative of this position among its images under the board's
    /// symmetries: the rotations and reflections, and on the torus also the
    /// shifts. Two positions under the same rules have the same canonical form
    /// exactly when a symmetry carries one to the other.
    ///
    /// Which image is the representative is not part of the interface. See
    /// [`Position::canonical_with_symmetry`] to learn how it was reached.
    #[inline]
    pub fn canonical(&self) -> Self {
        self.canonical_with_symmetry().0
    }

    /// The [canonical form](Position::canonical) of this position, and a
    /// symmetry that turns this position into it. For a position that is itself
    /// symmetric there are several; which one is returned is unspecified.
    pub fn canonical_with_symmetry(&self) -> (Self, TorusSymmetry) {
        let (first, second) = (self.pieces(Side::First), self.pieces(Side::Second));
        // Each arm makes its own image, so that the compiler sees that the flat
        // board's shift is none and leaves it out, which is about 20% faster.
        match self.rules().topology {
            Topology::Plane => {
                let (pieces, plane) = BoardPair::new(first, second).smallest_plane_image();
                let shift = Shift::NONE;
                let symmetry = TorusSymmetry { shift, plane };
                let canonical = self.image(pieces.boards(), |set| symmetry.apply(set));
                (canonical, symmetry)
            }
            Topology::Torus => {
                let (pieces, symmetry) = canonical_torus_image(first, second);
                let canonical = self.image(pieces.boards(), |set| symmetry.apply(set));
                (canonical, symmetry)
            }
        }
    }
}

/// The canonical form of a position on the torus, given by both players'
/// pieces, and a symmetry that leads to it.
///
/// Rather than compare all 200 images, this compares only those that bring one
/// of the [`anchors`] to the center. The rotations and reflections leave the
/// center in place, so each anchor gives eight images: shift the anchor to the
/// center, then take the smallest [`BoardPair`] among the plane symmetries.
/// The smallest over all anchors is the canonical form. Moving the position by
/// a symmetry moves its anchors along, so every image of the position compares
/// the same candidates.
#[inline]
fn canonical_torus_image(first: Bitboard, second: Bitboard) -> (BoardPair, TorusSymmetry) {
    anchors(first, second)
        .iter()
        .map(|anchor| {
            let shift = Shift::to_center(anchor);
            let centered = BoardPair::new(shift.apply(first), shift.apply(second));
            let (image, plane) = centered.smallest_plane_image();
            (image, TorusSymmetry { shift, plane })
        })
        .min_by_key(|&(image, _)| image)
        .expect("there is at least one anchor")
}

/// A few squares of a torus position, picked by a rule that depends only on how
/// the pieces lie relative to each other, not on where they are: the anchors of
/// a moved position are the anchors of the original, moved the same way. Never
/// empty.
///
/// Each player's pieces are split into those with a piece of the same player
/// next to them and those without. The smallest of these four groups that is
/// not empty holds the anchors; in random games that is fewer than two squares
/// on average. On the empty board, where all squares are alike, any square will
/// do.
#[inline]
fn anchors(first: Bitboard, second: Bitboard) -> Bitboard {
    let mut smallest = Bitboard::from_square(Square::CENTER);
    let mut smallest_count = usize::MAX;
    for pieces in [first, second] {
        let last = Square::SIDE - 1;
        // Shifting by `last` is shifting back by one.
        let beside_a_piece = pieces.cycle_columns(1)
            | pieces.cycle_columns(last)
            | pieces.cycle_rows(1)
            | pieces.cycle_rows(last);
        for group in [pieces & beside_a_piece, pieces - beside_a_piece] {
            let count = group.count();
            if count != 0 && count < smallest_count {
                (smallest, smallest_count) = (group, count);
            }
        }
    }
    smallest
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;
    use crate::{Move, Rules};

    /// All 25 shifts of the torus, row by row, starting with [`Shift::NONE`].
    fn all_shifts() -> Vec<Shift> {
        Square::all()
            .map(|square| Shift {
                cols: square.col() as u8,
                rows: square.row() as u8,
            })
            .collect()
    }

    /// Every symmetry of a board with this topology: each shift it allows,
    /// followed by each plane symmetry.
    fn symmetries(topology: Topology) -> Vec<TorusSymmetry> {
        let shifts = match topology {
            Topology::Plane => vec![Shift::NONE],
            Topology::Torus => all_shifts(),
        };
        shifts
            .iter()
            .flat_map(|&shift| PlaneSymmetry::ALL.map(|plane| TorusSymmetry { shift, plane }))
            .collect()
    }

    const VARIANTS: [Rules; 2] = [Rules::BRITISH_SQUARES, Rules::BRITISH_DONUTS];

    fn square(name: &str) -> Square {
        name.parse().unwrap()
    }

    /// Generates boards uniformly from all 2^25 sets of squares. Proptest
    /// shrinks a failing case toward smaller bit patterns, so toward fewer
    /// squares, mostly in the low rows.
    fn any_bitboard() -> impl Strategy<Value = Bitboard> {
        (0..1u32 << Square::COUNT).prop_map(|bits| {
            Bitboard::from_squares(Square::all().filter(|s| bits & (1 << s.index()) != 0))
        })
    }

    /// Picks one of the eight plane symmetries. A failing case shrinks toward
    /// [`PlaneSymmetry::Identity`], the first in [`PlaneSymmetry::ALL`].
    fn any_plane_symmetry() -> impl Strategy<Value = PlaneSymmetry> {
        prop::sample::select(PlaneSymmetry::ALL.to_vec())
    }

    /// Picks one of the 25 torus shifts. A failing case shrinks toward
    /// [`Shift::NONE`], the first in [`all_shifts`].
    fn any_shift() -> impl Strategy<Value = Shift> {
        prop::sample::select(all_shifts())
    }

    /// Picks one of the 200 torus symmetries, which include the flat board's
    /// eight (those with no shift).
    fn any_torus_symmetry() -> impl Strategy<Value = TorusSymmetry> {
        prop::sample::select(symmetries(Topology::Torus))
    }

    /// A position of either variant reached by legal play. Each entry of
    /// `choices` picks among the legal placements at that point (a pass if
    /// there are none); play stops early when the game ends.
    fn any_position() -> impl Strategy<Value = Position> {
        let rules = prop::sample::select(VARIANTS.to_vec());
        (rules, prop::collection::vec(any::<usize>(), 0..30)).prop_map(|(rules, choices)| {
            let mut position = Position::new(rules);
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

    fn symmetry_position(symmetry: TorusSymmetry, position: &Position) -> Position {
        let pieces = [Side::First, Side::Second].map(|side| symmetry.apply(position.pieces(side)));
        position.image(pieces, |set| symmetry.apply(set))
    }

    /// Where `symmetry` sends each square, in index order.
    fn images(symmetry: PlaneSymmetry) -> Vec<Square> {
        Square::all().map(|s| symmetry.move_square(s)).collect()
    }

    /// Where `symmetry` sends each square, in index order.
    fn symmetry_images(symmetry: TorusSymmetry) -> Vec<Square> {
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
    fn openings_reduce_to_the_distinct_kinds_of_square() {
        // Flat: the corner, two kinds of edge square, and the diagonal and
        // straight neighbors of the center. On a torus every square is alike.
        for (rules, kinds) in VARIANTS.into_iter().zip([5, 1]) {
            let openings: std::collections::HashSet<Position> = Position::new(rules)
                .legal_placements()
                .iter()
                .map(|square| {
                    let mut position = Position::new(rules);
                    position.play(Move::Place(square)).unwrap();
                    position.canonical()
                })
                .collect();
            assert_eq!(openings.len(), kinds, "{rules:?}");
        }
    }

    #[test]
    fn shifts_move_squares_as_documented() {
        let shift = Shift { cols: 2, rows: 1 };
        // a1 moves two columns and one row; e5 wraps around both edges.
        assert_eq!(shift.move_square(square("a1")), square("c2"));
        assert_eq!(shift.move_square(square("e5")), square("b1"));
        let set = Bitboard::from_squares([square("a1"), square("e5")]);
        assert_eq!(
            shift.apply(set),
            Bitboard::from_squares([square("c2"), square("b1")])
        );
        assert_eq!(Shift::NONE.apply(set), set);
    }

    #[test]
    fn to_center_brings_each_square_to_the_center() {
        for square in Square::all() {
            assert_eq!(Shift::to_center(square).move_square(square), Square::CENTER);
        }
        assert_eq!(Shift::to_center(Square::CENTER), Shift::NONE);
    }

    #[test]
    fn moving_a_square_back_undoes_every_symmetry() {
        for symmetry in symmetries(Topology::Torus) {
            for square in Square::all() {
                let moved = symmetry.move_square(square);
                assert_eq!(symmetry.move_square_back(moved), square, "{symmetry:?}");
            }
        }
    }

    fn squares(names: &[&str]) -> Bitboard {
        Bitboard::from_squares(names.iter().map(|name| square(name)))
    }

    #[test]
    fn anchors_can_be_the_pieces_that_stand_alone() {
        // a1 and e1 touch around the edge of the torus, so c3 is a smaller
        // group, and smaller than the second player's two.
        let first = squares(&["a1", "e1", "c3"]);
        assert_eq!(anchors(first, squares(&["b4", "d5"])), squares(&["c3"]));
    }

    #[test]
    fn anchors_can_be_the_pieces_that_touch() {
        let first = squares(&["a1", "e1"]);
        let second = squares(&["b2", "d2", "c4"]);
        assert_eq!(anchors(first, second), first);
    }

    #[test]
    fn anchors_can_be_the_second_players_pieces() {
        assert_eq!(
            anchors(squares(&["a1", "e1"]), squares(&["c4"])),
            squares(&["c4"])
        );
    }

    #[test]
    fn a_symmetric_torus_position_has_one_canonical_form() {
        // The two pairs of pieces trade places under a half turn and a shift,
        // so several symmetries lead to the canonical form.
        let mut position = Position::new(Rules::BRITISH_DONUTS);
        for name in ["a1", "c1", "a3", "c3"] {
            position.play(Move::Place(square(name))).unwrap();
        }
        let images: std::collections::HashSet<Position> = symmetries(Topology::Torus)
            .into_iter()
            .map(|symmetry| symmetry_position(symmetry, &position))
            .collect();
        assert!(images.len() < 200, "the position should be symmetric");
        for image in images {
            assert_eq!(image.canonical(), position.canonical());
        }
    }

    #[test]
    fn the_empty_board_has_one_anchor() {
        assert_eq!(anchors(Bitboard::EMPTY, Bitboard::EMPTY).count(), 1);
    }

    #[test]
    fn each_topology_has_its_number_of_distinct_symmetries() {
        for (topology, count) in [(Topology::Plane, 8), (Topology::Torus, 200)] {
            let symmetries = symmetries(topology);
            assert_eq!(symmetries.len(), count, "{topology:?}");
            let maps: std::collections::HashSet<Vec<Square>> =
                symmetries.iter().map(|&s| symmetry_images(s)).collect();
            assert_eq!(maps.len(), count, "{topology:?}: all different");
        }
    }

    /// Every symmetry moves a set square by square (it maps each bit on its
    /// own and takes unions), so checking single squares checks every set.
    #[test]
    fn every_symmetry_moves_each_square_by_its_coordinates() {
        for symmetry in symmetries(Topology::Torus) {
            for square in Square::all() {
                assert_eq!(
                    symmetry.apply(Bitboard::from_square(square)),
                    Bitboard::from_square(symmetry.move_square(square)),
                    "{symmetry:?} {square}"
                );
            }
        }
    }

    #[test]
    fn torus_and_plane_symmetries_are_closed_under_composition_and_have_inverses() {
        for topology in [Topology::Plane, Topology::Torus] {
            let all: std::collections::HashSet<Vec<Square>> = symmetries(topology)
                .into_iter()
                .map(symmetry_images)
                .collect();
            let identity: Vec<Square> = Square::all().collect();
            // A finite set of permutations closed under composition is a
            // group, so this also gives the inverses; check them anyway.
            for first in &all {
                for second in &all {
                    let both: Vec<Square> = first.iter().map(|s| second[s.index()]).collect();
                    assert!(all.contains(&both), "{topology:?}");
                }
                let has_inverse = all.iter().any(|other| {
                    first
                        .iter()
                        .map(|s| other[s.index()])
                        .eq(identity.iter().copied())
                });
                assert!(has_inverse, "{topology:?}");
            }
        }
    }

    #[test]
    fn symmetries_preserve_adjacency() {
        for topology in [Topology::Plane, Topology::Torus] {
            for symmetry in symmetries(topology) {
                for square in Square::all() {
                    assert_eq!(
                        symmetry.apply(topology.neighbors(square)),
                        topology.neighbors(symmetry.move_square(square)),
                        "{topology:?} {symmetry:?} {square}"
                    );
                }
            }
        }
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
        fn shifting_agrees_with_moving_each_square(shift in any_shift(), set in any_bitboard()) {
            let expected = Bitboard::from_squares(set.iter().map(|s| shift.move_square(s)));
            prop_assert_eq!(shift.apply(set), expected);
        }

        #[test]
        fn symmetries_agree_with_moving_each_square(
            symmetry in any_torus_symmetry(),
            set in any_bitboard(),
        ) {
            let expected = Bitboard::from_squares(set.iter().map(|s| symmetry.move_square(s)));
            prop_assert_eq!(symmetry.apply(set), expected);
        }

        #[test]
        fn the_cached_images_agree_with_apply(
            symmetry in any_plane_symmetry(),
            set in any_bitboard(),
        ) {
            prop_assert_eq!(symmetry.apply(set), symmetry.apply_square_by_square(set));
        }

        #[test]
        fn every_image_has_the_same_canonical_form(position in any_position()) {
            let canonical = position.canonical();
            for symmetry in symmetries(position.rules().topology) {
                prop_assert_eq!(symmetry_position(symmetry, &position).canonical(), canonical);
            }
        }

        #[test]
        fn anchors_move_with_the_pieces(
            symmetry in any_torus_symmetry(),
            position in any_position(),
        ) {
            let [first, second] = [Side::First, Side::Second].map(|side| position.pieces(side));
            // On the empty board the anchor is fixed instead.
            prop_assume!(!first.is_empty());
            prop_assert_eq!(
                anchors(symmetry.apply(first), symmetry.apply(second)),
                symmetry.apply(anchors(first, second)),
            );
        }

        #[test]
        fn the_symmetry_turns_the_position_into_its_canonical_form(position in any_position()) {
            let (canonical, symmetry) = position.canonical_with_symmetry();
            prop_assert!(symmetries(position.rules().topology).contains(&symmetry));
            prop_assert_eq!(symmetry_position(symmetry, &position), canonical);
            prop_assert_eq!(position.canonical(), canonical);
        }

        #[test]
        fn a_canonical_form_is_its_own_canonical_form(position in any_position()) {
            let canonical = position.canonical();
            prop_assert_eq!(canonical.canonical(), canonical);
        }

        #[test]
        fn legal_placements_move_with_the_position(
            choice in any::<prop::sample::Index>(),
            position in any_position(),
        ) {
            let symmetry = *choice.get(&symmetries(position.rules().topology));
            prop_assert_eq!(
                symmetry_position(symmetry, &position).legal_placements(),
                symmetry.apply(position.legal_placements()),
            );
        }
    }
}
