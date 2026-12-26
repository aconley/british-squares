//! A hash table from positions to values.

use std::collections::HashMap;

use bsq_core::PositionKey;
use rustc_hash::FxBuildHasher;

/// A map from positions, taken up to symmetry, to values.
///
/// Two positions are never taken for each other, even if their hashes are equal: the
/// map holds the whole key, which describes the position completely.
pub(crate) struct PositionMap<V>(HashMap<PackedKey, V, FxBuildHasher>);

/// The bits of a [`PositionKey`], without the alignment of a `u64`. Next to a value
/// of one byte, that saves 7 of every 17 bytes in the solver's table.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
#[repr(Rust, packed)]
struct PackedKey(u64);

impl<V: Copy> PositionMap<V> {
    pub(crate) fn new() -> Self {
        Self(HashMap::default())
    }

    /// An empty map that can take `len` positions without growing.
    pub(crate) fn with_capacity(len: usize) -> Self {
        Self(HashMap::with_capacity_and_hasher(len, FxBuildHasher))
    }

    /// Number of positions in the map.
    pub(crate) fn len(&self) -> usize {
        self.0.len()
    }

    /// Every position in the map and its value, in no particular order.
    pub(crate) fn iter(&self) -> impl Iterator<Item = (PositionKey, V)> {
        self.0
            .iter()
            .map(|(&PackedKey(bits), &value)| (PositionKey::from_bits(bits), value))
    }

    #[inline]
    pub(crate) fn get(&self, key: PositionKey) -> Option<V> {
        self.0.get(&PackedKey(key.bits())).copied()
    }

    /// Stores `value` for `key`, replacing any earlier value.
    #[inline]
    pub(crate) fn insert(&mut self, key: PositionKey, value: V) {
        self.0.insert(PackedKey(key.bits()), value);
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
