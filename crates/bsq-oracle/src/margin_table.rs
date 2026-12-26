//! A hash table of margins that several threads can fill together.
//!
//! The table is one array of 64-bit words, a power of two of them. Each word is
//! either 0, for an empty slot, or a whole entry:
//!
//! | Bits | Content |
//! | --- | --- |
//! | 0 to 50 | The [`PositionKey`] |
//! | 51 | Always 1, so that no entry looks like an empty slot |
//! | 52 to 55 | Always 0 |
//! | 56 to 63 | The margin, in two's complement |
//!
//! [`PositionKey::slot`] says where to look for a key first. If another key is
//! there, the next slot is tried, and so on. For example, if the keys A and B both
//! start at slot 5 and A came first, then A is in slot 5 and B in slot 6. Looking
//! for B finds A in slot 5 and goes on to slot 6. Looking for a third key C that
//! starts at slot 5 passes both and reaches slot 7. That one is empty, so C is not
//! in the table: it would have been put there.
//!
//! This stays right while other threads add entries, without any locks:
//!
//! - An entry is written in one step, so nobody ever sees half of one.
//! - A slot is filled only if it is still empty, which the processor checks in the
//!   same step (`compare_exchange`). So two threads can't both take it.
//! - Entries are never changed or removed, so a key stays where it was put.
//!
//! A thread may miss an entry that another thread is just adding. It then works the
//! margin out again, gets the same one, and finds the key there when it adds it.

use std::sync::atomic::{AtomicU64, Ordering};

use bsq_core::PositionKey;

use crate::game_tree::Memo;

/// The bit that tells an entry from an empty slot.
const OCCUPIED: u64 = 1 << PositionKey::BITS;

/// Where the margin starts in an entry. Tablebase files happen to use the same
/// place, but don't have to.
const MARGIN_SHIFT: u32 = 56;

/// A position in a [`MarginTable`] and its margin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PositionMargin {
    pub(crate) key: PositionKey,
    pub(crate) margin: i8,
}

/// A map from positions, taken up to symmetry, to margins. It can be shared by
/// threads that add to it at the same time.
pub(crate) struct MarginTable {
    slots: Vec<AtomicU64>,
}

impl MarginTable {
    /// An empty table with room for at least `positions` positions. It does not
    /// grow.
    pub(crate) fn with_capacity(positions: usize) -> Self {
        // At most two thirds full: the fuller the table, the longer the searches
        // for a key. There are always two slots or more, as `PositionKey::slot`
        // needs.
        let slots = (positions + positions / 2 + 2).next_power_of_two();
        Self {
            slots: (0..slots).map(|_| AtomicU64::new(0)).collect(),
        }
    }

    /// Every position in the table and its margin, in no particular order.
    pub(crate) fn iter(&self) -> impl Iterator<Item = PositionMargin> {
        self.slots
            .iter()
            .map(|slot| slot.load(Ordering::Relaxed))
            .filter(|&entry| entry != 0)
            .map(|entry| PositionMargin {
                key: PositionKey::from_bits(entry),
                margin: margin_in(entry),
            })
    }

    /// The margin stored for `key`.
    #[inline]
    pub(crate) fn get_margin(&self, key: PositionKey) -> Option<i8> {
        // `Relaxed` is enough here and in `insert_margin`, because an entry says all
        // there is to know: nothing else has to be visible to other threads before it.
        self.slots_for(key)
            .map(|slot| slot.load(Ordering::Relaxed))
            .take_while(|&entry| entry != 0)
            .find(|&entry| PositionKey::from_bits(entry) == key)
            .map(margin_in)
    }

    /// Stores `margin` for `key`. If the key is already there, its margin stays as
    /// it is.
    ///
    /// # Panics
    ///
    /// Panics if the table is full.
    #[inline]
    pub(crate) fn insert_margin(&self, key: PositionKey, margin: i8) {
        let entry = key.bits() | OCCUPIED | u64::from(margin as u8) << MARGIN_SHIFT;
        for slot in self.slots_for(key) {
            match slot.compare_exchange(0, entry, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => return,
                Err(other) if PositionKey::from_bits(other) == key => return,
                Err(_) => {}
            }
        }
        panic!("the table is full");
    }

    /// Every slot, in the order in which to look for `key`.
    #[inline]
    fn slots_for(&self, key: PositionKey) -> impl Iterator<Item = &AtomicU64> {
        let first = key.slot(self.slots.len().trailing_zeros());
        // The number of slots is a power of two, so this wraps around at the end.
        let mask = self.slots.len() - 1;
        (0..self.slots.len()).map(move |step| &self.slots[(first + step) & mask])
    }
}

/// The margin in an entry.
#[inline]
fn margin_in(entry: u64) -> i8 {
    (entry >> MARGIN_SHIFT) as i8
}

/// For a shared reference, so that every thread can have its own.
impl Memo<i8> for &MarginTable {
    #[inline]
    fn recall(&self, key: PositionKey) -> Option<i8> {
        self.get_margin(key)
    }

    #[inline]
    fn remember(&mut self, key: PositionKey, value: i8) {
        self.insert_margin(key, value);
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::thread;

    use proptest::prelude::*;

    use super::*;

    fn key(bits: u64) -> PositionKey {
        PositionKey::from_bits(bits)
    }

    proptest! {
        /// The table has little room to spare, so that many keys share a slot and
        /// some searches wrap around at the end.
        #[test]
        fn the_table_holds_what_was_put_in(
            entries in prop::collection::hash_map(0..1u64 << PositionKey::BITS, any::<i8>(), 0..200),
        ) {
            let table = MarginTable::with_capacity(entries.len());
            for (&bits, &margin) in &entries {
                table.insert_margin(key(bits), margin);
            }
            for (&bits, &margin) in &entries {
                prop_assert_eq!(table.get_margin(key(bits)), Some(margin));
            }
            prop_assert_eq!(table.iter().count(), entries.len());
            let listed: HashMap<u64, i8> = table
                .iter()
                .map(|entry| (entry.key.bits(), entry.margin))
                .collect();
            prop_assert_eq!(listed, entries);
        }
    }

    #[test]
    fn an_absent_key_has_no_margin() {
        let table = MarginTable::with_capacity(1);
        assert_eq!(table.get_margin(key(0)), None);
        table.insert_margin(key(1), 0);
        assert_eq!(table.get_margin(key(0)), None);
    }

    #[test]
    fn an_entry_whose_other_bits_are_all_zero_is_not_an_empty_slot() {
        let table = MarginTable::with_capacity(1);
        table.insert_margin(key(0), 0);
        assert_eq!(table.get_margin(key(0)), Some(0));
    }

    #[test]
    fn a_key_is_stored_once() {
        let table = MarginTable::with_capacity(2);
        table.insert_margin(key(7), -3);
        table.insert_margin(key(7), -3);
        assert_eq!(table.iter().count(), 1);
    }

    #[test]
    #[should_panic(expected = "full")]
    fn a_full_table_takes_no_more() {
        let table = MarginTable::with_capacity(0);
        for bits in 0..100 {
            table.insert_margin(key(bits), 0);
        }
    }

    /// Every thread adds every key, so that they race for the same slots.
    #[test]
    fn threads_can_add_the_same_keys_at_once() {
        const KEYS: u64 = 20_000;
        let margin = |bits: u64| (bits % 51) as i8 - 25;
        let table = MarginTable::with_capacity(KEYS as usize);
        thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    for bits in 0..KEYS {
                        table.insert_margin(key(bits), margin(bits));
                        assert_eq!(table.get_margin(key(bits)), Some(margin(bits)));
                    }
                });
            }
        });
        assert_eq!(table.iter().count(), KEYS as usize);
        for entry in table.iter() {
            assert_eq!(entry.margin, margin(entry.key.bits()));
        }
    }
}
