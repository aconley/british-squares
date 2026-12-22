//! A hash table from positions to values.

use bsq_core::PositionKey;

/// A map from positions, taken up to symmetry, to values.
///
/// It is an open-addressing hash table: all entries lie in one array of slots,
/// and a key whose slot is taken goes in the next free one. Keys and values sit
/// in separate arrays so that a small value needs no padding. Entries are never
/// removed.
///
/// Two positions whose keys have the same slot are both kept, and never taken for
/// each other: a slot holds the whole key, which describes the position completely.
//
// This is not a `HashMap` because of its size. For the solver's values, a slot takes
// 9 bytes here and 17 there. Solving British Squares takes 231 MB with this table,
// and 420 MB and 10 to 20% more time with a `HashMap`, depending on its hash function.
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
            .map(|(&key, &value)| (PositionKey::from_bits(key), value))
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
            self.keys[slot] = key.bits();
            self.len += 1;
        }
        self.values[slot] = value;
    }

    /// The slot that holds `key`, or the free slot where it belongs.
    #[inline]
    fn find(&self, key: PositionKey) -> usize {
        let mut slot = key.slot(self.keys.len().trailing_zeros());
        while self.keys[slot] != key.bits() && self.keys[slot] != FREE {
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
                larger.insert(PositionKey::from_bits(key), value);
            }
        }
        *self = larger;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Enough keys to make the table grow several times. The low ones are dense
    /// and the high ones differ only in their top bits.
    fn many_keys() -> impl Iterator<Item = u64> {
        (0..5000).chain((1..5000).map(|n| n << 38))
    }

    #[test]
    fn entries_survive_growth() {
        let mut map = PositionMap::new();
        for key in many_keys() {
            map.insert(PositionKey::from_bits(key), key);
        }
        assert_eq!(map.len(), many_keys().count());
        for key in many_keys() {
            assert_eq!(map.get(PositionKey::from_bits(key)), Some(key));
        }
    }

    #[test]
    fn a_search_past_the_last_slot_continues_at_the_first() {
        // Key 0 belongs in slot 0. The two others share a slot, the last one.
        let last = (1..1000).map(PositionKey::from_bits);
        let mut map = PositionMap::with_slots(4);
        let last: Vec<PositionKey> = last.filter(|&key| map.find(key) == 3).take(2).collect();
        for (key, value) in [(PositionKey::from_bits(0), 1), (last[0], 2), (last[1], 3)] {
            map.insert(key, value);
        }
        assert_eq!(map.keys.len(), 4);
        assert_eq!(map.get(last[1]), Some(3));
        assert_eq!(map.get(PositionKey::from_bits(0)), Some(1));
    }

    #[test]
    fn an_absent_key_has_no_value() {
        let mut map = PositionMap::new();
        assert_eq!(map.get(PositionKey::from_bits(0)), None);
        map.insert(PositionKey::from_bits(1), 0);
        assert_eq!(map.get(PositionKey::from_bits(0)), None);
    }

    #[test]
    fn inserting_again_replaces_the_value() {
        let mut map = PositionMap::new();
        map.insert(PositionKey::from_bits(7), 1);
        map.insert(PositionKey::from_bits(7), 2);
        assert_eq!(map.get(PositionKey::from_bits(7)), Some(2));
        assert_eq!(map.len(), 1);
    }
}
