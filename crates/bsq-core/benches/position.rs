//! Benchmarks of the operations a search runs at every node: generating and
//! playing moves, and finding the canonical form. Run them with
//! `cargo bench -p bsq-core`.
//!
//! Each benchmark goes once through the same fixed list of positions, and
//! Criterion reports the time per position as a throughput in elements per
//! second.

use std::hint::black_box;

use bsq_core::{Move, Position, Rules};
use criterion::{Criterion, Throughput};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::seq::IteratorRandom;

const GAMES: usize = 100;

const VARIANTS: [(&str, Rules); 2] = [
    ("squares", Rules::BRITISH_SQUARES),
    ("donuts", Rules::BRITISH_DONUTS),
];

/// Every position, from the empty board to the finished game, of [`GAMES`] games of random moves. The seed
/// is fixed, so that every run measures the same positions.
fn sample_positions(rules: Rules) -> Vec<Position> {
    let mut rng = StdRng::seed_from_u64(1);
    let mut positions = Vec::new();
    for _ in 0..GAMES {
        let mut position = Position::new(rules);
        positions.push(position);
        while !position.is_over() {
            let square = position.legal_placements().iter().choose(&mut rng);
            position.play_unchecked(square.map_or(Move::Pass, Move::Place));
            positions.push(position);
        }
    }
    positions
}

/// Generates the legal placements of each position and plays every one of them.
/// Passes are left out.
fn play_every_move(c: &mut Criterion) {
    let mut group = c.benchmark_group("play_every_move");
    for (name, rules) in VARIANTS {
        let positions = sample_positions(rules);
        group.throughput(Throughput::Elements(positions.len() as u64));
        group.bench_function(name, |b| {
            b.iter(|| {
                for position in black_box(&positions) {
                    for square in position.legal_placements() {
                        let mut next = *position;
                        next.play_unchecked(Move::Place(square));
                        black_box(next);
                    }
                }
            });
        });
    }
    group.finish();
}

fn canonical(c: &mut Criterion) {
    let mut group = c.benchmark_group("canonical");
    for (name, rules) in VARIANTS {
        let positions = sample_positions(rules);
        group.throughput(Throughput::Elements(positions.len() as u64));
        group.bench_function(name, |b| {
            b.iter(|| {
                for position in black_box(&positions) {
                    black_box(position.canonical());
                }
            });
        });
    }
    group.finish();
}

fn main() {
    let mut criterion = Criterion::default().configure_from_args();
    play_every_move(&mut criterion);
    canonical(&mut criterion);
    criterion.final_summary();
}
