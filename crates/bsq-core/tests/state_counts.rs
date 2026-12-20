//! Counts the whole game tree and compares it with the published solution
//! (<https://nullprogram.com/blog/2020/10/19/>). Slow without optimization, so
//! run it with `cargo test --release -- --ignored`.

use bsq_core::{Move, Position, Rules};
use rustc_hash::FxHashMap;

/// Returns the number of complete games from `position`, filling `seen` with
/// every canonical position reachable from it.
fn playouts(position: Position, seen: &mut FxHashMap<Position, u64>) -> u64 {
    let key = position.canonical();
    if let Some(&count) = seen.get(&key) {
        return count;
    }
    let count = if position.is_over() {
        1
    } else if position.legal_placements().is_empty() {
        let mut next = position;
        next.play(Move::Pass).unwrap();
        playouts(next, seen)
    } else {
        position
            .legal_placements()
            .iter()
            .map(|square| {
                let mut next = position;
                next.play(Move::Place(square)).unwrap();
                playouts(next, seen)
            })
            .sum()
    };
    seen.insert(key, count);
    count
}

#[test]
#[ignore = "walks about 8.7 million canonical positions, covering about 4.2 quadrillion games; run with `cargo test --release -- --ignored`"]
fn plane_counts_match_the_published_solution() {
    // Fx is a fast hash with no protection against adversarial keys, which is
    // fine here and much cheaper than the standard library's default.
    let mut seen = FxHashMap::default();
    let total = playouts(Position::new(Rules::BRITISH_SQUARES), &mut seen);
    let terminal = seen.keys().filter(|position| position.is_over()).count();
    // Source: Chris Wellons, "Solving 'British Square'", 2020,
    // <https://nullprogram.com/blog/2020/10/19/>. In order: playouts (complete
    // games), canonical states (distinct positions up to symmetry), and
    // terminal states (canonical positions where the game is over).
    assert_eq!(
        (total, seen.len(), terminal),
        (4_233_789_642_926_592, 8_659_987, 6_955)
    );
}
