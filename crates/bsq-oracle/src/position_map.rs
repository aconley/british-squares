//! A hash table from positions to values.

use bsq_core::{Position, Side, Square};

/// Names a position up to symmetry: positions of the same variant have equal
/// keys exactly when a symmetry of the board carries one to the other and the
/// same side is to move.
///
/// Packs the [canonical form](Position::canonical) into 51 bits: from the
/// lowest, the second player's pieces, the first player's, and the side to
/// move. The rules are left out, so keys from different variants must not be
/// mixed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PositionKey(u64);

impl PositionKey {
    /// Number of bits in a key.
    pub(crate) const BITS: usize = 2 * Square::COUNT + 1;

    #[inline]
    pub(crate) fn new(position: &Position) -> Self {
        let canonical = position.canonical();
        let first = u64::from(canonical.pieces(Side::First).bits());
        let second = u64::from(canonical.pieces(Side::Second).bits());
        let to_move = canonical.to_move() as u64;
        Self(((to_move << Square::COUNT | first) << Square::COUNT) | second)
    }

    /// The 51 bits of the key.
    pub(crate) const fn bits(self) -> u64 {
        self.0
    }

    /// The key with these bits. Bits past the 51st are ignored.
    pub(crate) const fn from_bits(bits: u64) -> Self {
        Self(bits & ((1 << Self::BITS) - 1))
    }
}

/// A map from positions, taken up to symmetry, to values.
///
/// It is an open-addressing hash table: all entries lie in one array of slots,
/// and a key whose slot is taken goes in the next free one. Keys and values sit
/// in separate arrays so that a small value needs no padding. Entries are never
/// removed.
pub(crate) struct PositionMap<V> {
    /// The key in each slot, or [`FREE`]. The length is a power of two.
    keys: Vec<u64>,
    /// The value in each slot; meaningless where the slot is free.
    values: Vec<V>,
    len: usize,
}

/// Marks a free slot. Not a key, since those have only 51 bits.
const FREE: u64 = u64::MAX;

impl<V: Copy + Default> PositionMap<V> {
    pub(crate) fn new() -> Self {
        Self::with_slots(1 << 10)
    }

    /// An empty map that can take `len` positions without growing.
    pub(crate) fn with_capacity(len: usize) -> Self {
        // Growth starts at three quarters full, see `insert`.
        Self::with_slots((len / 3 * 4 + 4).next_power_of_two())
    }

    /// An empty map with `slots` slots, a power of two.
    fn with_slots(slots: usize) -> Self {
        Self {
            keys: vec![FREE; slots],
            values: vec![V::default(); slots],
            len: 0,
        }
    }

    /// Number of positions in the map.
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// Every position in the map and its value, in no particular order.
    pub(crate) fn iter(&self) -> impl Iterator<Item = (PositionKey, V)> {
        let slots = self.keys.iter().zip(&self.values);
        slots
            .filter(|&(&key, _)| key != FREE)
            .map(|(&key, &value)| (PositionKey(key), value))
    }

    #[inline]
    pub(crate) fn get(&self, key: PositionKey) -> Option<V> {
        let slot = self.find(key);
        (self.keys[slot] != FREE).then(|| self.values[slot])
    }

    /// Stores `value` for `key`, replacing any earlier value.
    #[inline]
    pub(crate) fn insert(&mut self, key: PositionKey, value: V) {
        // Searches grow long as a table fills up, so keep a quarter free.
        if self.len >= self.keys.len() / 4 * 3 {
            self.grow();
        }
        let slot = self.find(key);
        if self.keys[slot] == FREE {
            self.keys[slot] = key.0;
            self.len += 1;
        }
        self.values[slot] = value;
    }

    /// The slot that holds `key`, or the free slot where it belongs.
    #[inline]
    fn find(&self, key: PositionKey) -> usize {
        // Fibonacci hashing: multiplying by 2^64 divided by the golden ratio
        // spreads the key over the high bits, which pick the slot.
        const MULTIPLIER: u64 = 0x9e37_79b9_7f4a_7c15;
        let bits = self.keys.len().trailing_zeros();
        let mut slot = (key.0.wrapping_mul(MULTIPLIER) >> (u64::BITS - bits)) as usize;
        while self.keys[slot] != key.0 && self.keys[slot] != FREE {
            slot = (slot + 1) & (self.keys.len() - 1);
        }
        slot
    }

    /// Moves every entry to a table twice as large.
    #[cold]
    fn grow(&mut self) {
        let mut larger = Self::with_slots(2 * self.keys.len());
        for (&key, &value) in self.keys.iter().zip(&self.values) {
            if key != FREE {
                larger.insert(PositionKey(key), value);
            }
        }
        *self = larger;
    }
}

#[cfg(test)]
mod tests {
    use bsq_core::{Move, Rules};

    use super::*;

    fn key_after(rules: Rules, moves: &[&str]) -> PositionKey {
        let mut position = Position::new(rules);
        for mv in moves {
            position.play(mv.parse().unwrap()).unwrap();
        }
        PositionKey::new(&position)
    }

    #[test]
    fn symmetric_positions_share_a_key() {
        let rules = Rules::BRITISH_SQUARES;
        assert_eq!(
            key_after(rules, &["a1", "c2"]),
            key_after(rules, &["e5", "c4"])
        );
    }

    #[test]
    fn different_positions_have_different_keys() {
        let rules = Rules::BRITISH_SQUARES;
        assert_ne!(key_after(rules, &["a1"]), key_after(rules, &["b1"]));
        // The same squares, with the players' pieces exchanged.
        assert_ne!(
            key_after(rules, &["a1", "c2"]),
            key_after(rules, &["c2", "a1"])
        );
    }

    #[test]
    fn the_side_to_move_is_part_of_the_key() {
        // This game leaves the second player stuck, and passing changes nothing but the side to move.
        let mut position = Position::new(Rules::BRITISH_SQUARES);
        while let Some(square) = position.legal_placements().iter().next() {
            position.play(Move::Place(square)).unwrap();
        }
        let before = PositionKey::new(&position);
        position.play(Move::Pass).unwrap();
        assert_ne!(PositionKey::new(&position), before);
    }

    /// Enough keys to make the table grow several times. The low ones are dense
    /// and the high ones differ only in their top bits.
    fn many_keys() -> impl Iterator<Item = u64> {
        (0..5000).chain((1..5000).map(|n| n << 38))
    }

    #[test]
    fn entries_survive_growth() {
        let mut map = PositionMap::new();
        for key in many_keys() {
            map.insert(PositionKey(key), key);
        }
        assert_eq!(map.len(), many_keys().count());
        for key in many_keys() {
            assert_eq!(map.get(PositionKey(key)), Some(key));
        }
    }

    #[test]
    fn a_search_past_the_last_slot_continues_at_the_first() {
        // Key 0 belongs in slot 0. The two others share a slot, the last one.
        let last = (1..).map(PositionKey);
        let mut map = PositionMap::with_slots(4);
        let last: Vec<PositionKey> = last.filter(|&key| map.find(key) == 3).take(2).collect();
        for (key, value) in [(PositionKey(0), 1), (last[0], 2), (last[1], 3)] {
            map.insert(key, value);
        }
        assert_eq!(map.keys.len(), 4);
        assert_eq!(map.get(last[1]), Some(3));
        assert_eq!(map.get(PositionKey(0)), Some(1));
    }

    #[test]
    fn an_absent_key_has_no_value() {
        let mut map = PositionMap::new();
        assert_eq!(map.get(PositionKey(0)), None);
        map.insert(PositionKey(1), 0);
        assert_eq!(map.get(PositionKey(0)), None);
    }

    #[test]
    fn inserting_again_replaces_the_value() {
        let mut map = PositionMap::new();
        map.insert(PositionKey(7), 1);
        map.insert(PositionKey(7), 2);
        assert_eq!(map.get(PositionKey(7)), Some(2));
        assert_eq!(map.len(), 1);
    }
}
