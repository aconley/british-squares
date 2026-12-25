//! Training data: what the net should have said about positions from finished
//! games.

use std::io::{self, Write};

use bsq_core::{Bitboard, Position, Square};

use crate::NetInput;

/// A position with what the net should learn from it. It comes from a finished
/// self-play game, or from perfect play as an experiment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrainingRecord {
    pub(crate) input: NetInput,
    pub(crate) policy: [f32; Square::COUNT],
    /// The pieces of the player to move when the game ended.
    pub(crate) own_pieces_at_end: Bitboard,
    /// The opponent's pieces when the game ended.
    pub(crate) opponent_pieces_at_end: Bitboard,
}

impl TrainingRecord {
    /// Records that `policy` says how good the placements in `position` are, and that
    /// the game ended in `end`. In self-play, `policy` is how the search spread its
    /// simulations.
    ///
    /// `policy` holds a share for each square, in the order of
    /// [`Square::index`], adding up to 1. There is no share for a pass: a player
    /// passes only when it has no other move, so there is nothing to learn, and
    /// such positions should not be recorded.
    pub fn new(position: &Position, policy: [f32; Square::COUNT], end: &Position) -> Self {
        let side = position.to_move();
        Self {
            input: NetInput::new(position),
            policy,
            own_pieces_at_end: end.pieces(side),
            opponent_pieces_at_end: end.pieces(side.other()),
        }
    }

    /// Writes the fields in the order and format that [`FIELDS`] gives.
    fn write(&self, out: &mut impl Write) -> io::Result<()> {
        for set in [
            self.input.own_pieces,
            self.input.opponent_pieces,
            self.input.own_open,
            self.input.opponent_open,
        ] {
            out.write_all(&set.bits().to_le_bytes())?;
        }
        out.write_all(&self.input.komi.to_le_bytes())?;
        for share in self.policy {
            out.write_all(&share.to_le_bytes())?;
        }
        for set in [self.own_pieces_at_end, self.opponent_pieces_at_end] {
            out.write_all(&set.bits().to_le_bytes())?;
        }
        Ok(())
    }
}

/// The fields of a record as a NumPy data type. `<u4` is a little-endian unsigned
/// 4-byte integer, `i1` a signed byte, and `<f4` a little-endian 4-byte float.
const FIELDS: &str = "[('own_pieces', '<u4'), ('opponent_pieces', '<u4'), \
                      ('own_open', '<u4'), ('opponent_open', '<u4'), ('komi', 'i1'), \
                      ('policy', '<f4', (25,)), \
                      ('own_pieces_at_end', '<u4'), ('opponent_pieces_at_end', '<u4')]";

/// Writes `records` as a `.npy` file, which `numpy.load` reads as an array with
/// named fields.
///
/// | field | type | meaning |
/// |---|---|---|
/// | `own_pieces` | `uint32` | the squares with pieces of the player to move |
/// | `opponent_pieces` | `uint32` | the squares with pieces of the opponent |
/// | `own_open` | `uint32` | the squares where the player to move may place |
/// | `opponent_open` | `uint32` | the squares where the opponent could place if it were its turn |
/// | `komi` | `int8` | the points that the player to move gets from komi |
/// | `policy` | 25 `float32` | the share of the search that went to each square, or in perfect play the same share for each correct one |
/// | `own_pieces_at_end` | `uint32` | the squares with pieces of the player to move when the game ended |
/// | `opponent_pieces_at_end` | `uint32` | the squares with pieces of the opponent when the game ended |
///
/// In a set of squares, bit `i` stands for the square with [`Square::index`] `i`,
/// so bit 0 is `a1` and bit 24 is `e5`. The first five fields are the planes of
/// [`NetInput`], in the same order.
///
/// The last two say who won each square, and so also who won the game: the player
/// to move did if its pieces at the end, minus the opponent's, plus `komi` is
/// positive. If that is 0, the game was a draw.
///
/// The file does not say which variant the games were played in, so keep the
/// variants in separate places.
///
/// `out` gets many small writes, so give it a [`BufWriter`](std::io::BufWriter)
/// and not a bare file.
pub fn write_records(out: &mut impl Write, records: &[TrainingRecord]) -> io::Result<()> {
    // We write the format ourselves because it takes only a few lines. The `npyz`
    // crate would do it too, but brings in 17 packages, mostly to read files.
    //
    // The format is described at
    // https://numpy.org/doc/stable/reference/generated/numpy.lib.format.html.
    // After a magic string, the version (1.0) and the length of the header comes
    // the header, a Python dictionary in text form.
    const BEFORE_HEADER: usize = 10;
    let mut header = format!(
        "{{'descr': {FIELDS}, 'fortran_order': False, 'shape': ({},), }}",
        records.len()
    );
    // The header ends with a line break, after enough spaces to start the data at
    // a multiple of 64 bytes.
    let unpadded = BEFORE_HEADER + header.len() + 1;
    let spaces = unpadded.next_multiple_of(64) - unpadded;
    header.extend(std::iter::repeat_n(' ', spaces));
    header.push('\n');

    out.write_all(b"\x93NUMPY\x01\x00")?;
    let header_length = u16::try_from(header.len()).expect("the header is a few hundred bytes");
    out.write_all(&header_length.to_le_bytes())?;
    out.write_all(header.as_bytes())?;
    for record in records {
        record.write(out)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use bsq_core::{Move, Rules, Side};

    use super::*;

    /// How many bytes [`FIELDS`] says a record takes.
    const RECORD_BYTES: usize = 4 * 4 + 1 + 25 * 4 + 2 * 4;

    fn after(moves: &str) -> Position {
        let mut position = Position::new(Rules::BRITISH_SQUARES);
        for mv in moves.split_whitespace() {
            position.play(mv.parse::<Move>().unwrap()).unwrap();
        }
        position
    }

    const WHOLE_GAME: &str = "e2 c5 e4 d1 c2 a3 b4 d3 a5 d5 a1 pass b1 pass b2";

    /// A record of the position after `moves`, from a game that ended like
    /// `WHOLE_GAME`.
    fn record(moves: &str) -> TrainingRecord {
        let end = after(WHOLE_GAME);
        let mut policy = [0.0; Square::COUNT];
        policy[2] = 0.25;
        policy[24] = 0.75;
        TrainingRecord::new(&after(moves), policy, &end)
    }

    /// Splits a file into its header and its data.
    fn split(file: &[u8]) -> (&str, &[u8]) {
        assert_eq!(&file[..8], b"\x93NUMPY\x01\x00");
        let length = usize::from(u16::from_le_bytes([file[8], file[9]]));
        let (header, data) = file[10..].split_at(length);
        (std::str::from_utf8(header).unwrap(), data)
    }

    #[test]
    fn the_final_board_is_seen_by_the_player_to_move() {
        let end = after(WHOLE_GAME);
        let (x, o) = (end.pieces(Side::First), end.pieces(Side::Second));
        let x_to_move = record("");
        assert_eq!(x_to_move.own_pieces_at_end, x);
        assert_eq!(x_to_move.opponent_pieces_at_end, o);
        let o_to_move = record("a1");
        assert_eq!(o_to_move.own_pieces_at_end, o);
        assert_eq!(o_to_move.opponent_pieces_at_end, x);
    }

    #[test]
    fn a_file_has_a_header_that_numpy_can_read() {
        for count in [0, 1, 10, 1000] {
            let mut file = Vec::new();
            write_records(&mut file, &vec![record("a1"); count]).unwrap();
            let (header, data) = split(&file);
            assert!(header.starts_with("{'descr': [('own_pieces', '<u4'), "));
            assert!(header.contains(&format!("'shape': ({count},)")));
            assert!(header.ends_with('\n'));
            assert_eq!((file.len() - data.len()) % 64, 0);
            assert_eq!(data.len(), count * RECORD_BYTES);
        }
    }

    #[test]
    fn a_record_holds_the_documented_fields_in_order() {
        let mut file = Vec::new();
        // O is to move, with X on a1.
        write_records(&mut file, &[record("a1")]).unwrap();
        let (_, data) = split(&file);
        let word = |start: usize| u32::from_le_bytes(data[start..start + 4].try_into().unwrap());
        const FULL: u32 = (1 << 25) - 1;
        assert_eq!(word(0), 0, "O has no pieces");
        assert_eq!(word(4), 1, "X has a1");
        // Square 1 is b1, and square 5 is a2.
        assert_eq!(word(8), FULL & !(1 | 1 << 1 | 1 << 5), "O's open squares");
        assert_eq!(word(12), FULL & !1, "X's open squares");
        assert_eq!(data[16] as i8, 2, "komi");
        let share = |square: usize| f32::from_bits(word(17 + 4 * square));
        assert_eq!((share(0), share(2), share(24)), (0.0, 0.25, 0.75));
        let end = after(WHOLE_GAME);
        assert_eq!(word(117), end.pieces(Side::Second).bits(), "O at the end");
        assert_eq!(word(121), end.pieces(Side::First).bits(), "X at the end");
    }
}
