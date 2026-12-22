//! The transposition table: what the search has learned about positions, so that
//! it need not search a position again when other moves lead to it.
//!
//! A search with a window (see [`search`](crate::search)) often finds only a bound
//! on a position's value. A later search of the same position can still use that,
//! if its own window makes the bound enough. For example, "worth 3 or more" settles
//! a search where 2 is already too good for the opponent to allow, but not one that
//! has to tell 3 from 5. So each [`Entry`] says what kind of value it has and how
//! deep the search was, and [`Entry::answers`] decides whether it is enough.

use bsq_core::{PositionKey, Square};

use crate::evaluation::Evaluation;

/// What the value of an [`Entry`] says about its position.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Bound {
    /// The position is worth this value.
    Equal,
    /// The position is worth this value or more.
    AtLeast,
    /// The position is worth this value or less.
    AtMost,
}

/// What a search found out about one position.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Entry {
    pub(crate) value: Evaluation,
    pub(crate) bound: Bound,
    /// How many plies the search looked ahead.
    pub(crate) depth: u8,
    /// The best placement, or the one that proved the bound. It belongs to the
    /// canonical form of the position.
    pub(crate) best: Square,
}

impl Entry {
    /// Whether this entry settles a search of its position for `depth` plies with
    /// this window, so that `value` can be its result.
    #[inline]
    pub(crate) fn answers(&self, depth: u32, alpha: i16, beta: i16) -> bool {
        // An exact value stays right however far ahead one looks.
        let deep_enough = self.value.exact || u32::from(self.depth) >= depth;
        deep_enough
            && match self.bound {
                Bound::Equal => true,
                Bound::AtLeast => self.value.centipoints >= beta,
                Bound::AtMost => self.value.centipoints <= alpha,
            }
    }
}

/// What is known about positions under the same rules.
///
/// The table has a fixed size. When two positions compete for a slot, the newer
/// one wins, and the search has to work out the older one again if it comes back to
/// it. The two are never taken for each other: a slot holds the whole key, which
/// describes the position completely.
pub(crate) struct Table {
    slots: Vec<Option<Slot>>,
}

/// The table has two to this power slots, which takes 1 MiB. A full search of
/// British Squares looks at half as many positions, and is not faster with a
/// larger table.
const SLOT_BITS: u32 = 16;

#[derive(Clone, Copy)]
struct Slot {
    key: PositionKey,
    entry: Entry,
}

impl Table {
    pub(crate) fn new() -> Self {
        Self {
            slots: vec![None; 1 << SLOT_BITS],
        }
    }

    /// What is known about the position with this key, if anything.
    #[inline]
    pub(crate) fn get(&self, key: PositionKey) -> Option<Entry> {
        let slot = self.slots[key.slot(SLOT_BITS)]?;
        (slot.key == key).then_some(slot.entry)
    }

    /// Stores `entry`, in place of whatever has its slot.
    #[inline]
    pub(crate) fn insert(&mut self, key: PositionKey, entry: Entry) {
        let index = key.slot(SLOT_BITS);
        self.slots[index] = Some(Slot { key, entry });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(centipoints: i16, bound: Bound, depth: u8, exact: bool) -> Entry {
        Entry {
            value: Evaluation { centipoints, exact },
            bound,
            depth,
            best: Square::CENTER,
        }
    }

    #[test]
    fn a_colliding_position_replaces_the_older_one() {
        let old = PositionKey::from_bits(1);
        // About one key in 65,000 shares the slot. The limit ends the test if none do.
        let new = (2..1_000_000)
            .map(PositionKey::from_bits)
            .find(|&key| key.slot(SLOT_BITS) == old.slot(SLOT_BITS))
            .expect("some key shares the slot");
        let mut table = Table::new();
        table.insert(old, entry(1, Bound::Equal, 1, false));
        assert_eq!(table.get(new), None);
        table.insert(new, entry(2, Bound::Equal, 1, false));
        assert_eq!(table.get(new), Some(entry(2, Bound::Equal, 1, false)));
        assert_eq!(table.get(old), None);
    }

    #[test]
    fn a_shallow_entry_answers_only_if_it_is_exact() {
        assert!(!entry(0, Bound::Equal, 3, false).answers(4, -10, 10));
        assert!(entry(0, Bound::Equal, 4, false).answers(4, -10, 10));
        assert!(entry(0, Bound::Equal, 3, true).answers(4, -10, 10));
    }

    #[test]
    fn a_bound_answers_only_if_the_value_is_outside_the_window() {
        let at_least = |centipoints| entry(centipoints, Bound::AtLeast, 5, true);
        assert!(at_least(10).answers(4, -10, 10));
        assert!(!at_least(9).answers(4, -10, 10));
        assert!(!at_least(-10).answers(4, -10, 10));
        let at_most = |centipoints| entry(centipoints, Bound::AtMost, 5, true);
        assert!(at_most(-10).answers(4, -10, 10));
        assert!(!at_most(-9).answers(4, -10, 10));
        assert!(!at_most(10).answers(4, -10, 10));
    }

    #[test]
    fn a_slot_takes_sixteen_bytes() {
        assert_eq!(size_of::<Option<Slot>>(), 16);
    }
}
