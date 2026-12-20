//! Checks move generation against a second, deliberately naive implementation.

use bsq_core::{Move, Position, Rules, Square};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::seq::IndexedRandom;

/// 0 is empty, 1 and 2 are the two players.
type Grid = [[u8; 5]; 5];

fn naive_moves(grid: &Grid, player: u8) -> Vec<(usize, usize)> {
    let empty_board = grid.iter().flatten().all(|&cell| cell == 0);
    let mut moves = Vec::new();
    for row in 0..5 {
        for col in 0..5 {
            let next_to_opponent = (0..5).any(|r: usize| {
                (0..5).any(|c: usize| {
                    r.abs_diff(row) + c.abs_diff(col) == 1 && grid[r][c] == 3 - player
                })
            });
            let center_opening = empty_board && (row, col) == (2, 2);
            if grid[row][col] == 0 && !next_to_opponent && !center_opening {
                moves.push((col, row));
            }
        }
    }
    moves
}

/// Number of move sequences of length `depth`, or shorter ones that end the
/// game.
fn naive_count(grid: &mut Grid, player: u8, depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }
    let moves = naive_moves(grid, player);
    if moves.is_empty() {
        if naive_moves(grid, 3 - player).is_empty() {
            return 1;
        }
        return naive_count(grid, 3 - player, depth - 1);
    }
    let mut total = 0;
    for (col, row) in moves {
        grid[row][col] = player;
        total += naive_count(grid, 3 - player, depth - 1);
        grid[row][col] = 0;
    }
    total
}

fn count(position: Position, depth: u32) -> u64 {
    if depth == 0 || position.is_over() {
        return 1;
    }
    let placements = position.legal_placements();
    let moves: Vec<Move> = if placements.is_empty() {
        vec![Move::Pass]
    } else {
        placements.iter().map(Move::Place).collect()
    };
    moves
        .into_iter()
        .map(|mv| {
            let mut next = position;
            next.play(mv).unwrap();
            count(next, depth - 1)
        })
        .sum()
}

#[test]
fn shallow_move_trees_match() {
    for depth in 1..=5 {
        let expected = naive_count(&mut [[0; 5]; 5], 1, depth);
        let actual = count(Position::new(Rules::BRITISH_SQUARES), depth);
        assert_eq!(actual, expected, "depth {depth}");
    }
}

#[test]
fn legal_moves_match_throughout_random_games() {
    // A fixed seed keeps the games repeatable.
    let mut rng = StdRng::seed_from_u64(1);
    for _ in 0..2000 {
        let mut position = Position::new(Rules::BRITISH_SQUARES);
        let mut grid = [[0; 5]; 5];
        let mut player = 1;
        let mut turns = 0;
        while !position.is_over() {
            // At most 25 placements, each with at most one pass before it.
            turns += 1;
            assert!(turns <= 50, "the game should have ended");
            let expected: Vec<Square> = naive_moves(&grid, player)
                .into_iter()
                .map(|(col, row)| Square::from_col_row(col, row).unwrap())
                .collect();
            let actual: Vec<Square> = position.legal_placements().iter().collect();
            assert_eq!(actual, expected);
            let mv = match actual.choose(&mut rng) {
                Some(&square) => {
                    grid[square.row()][square.col()] = player;
                    Move::Place(square)
                }
                None => Move::Pass,
            };
            position.play(mv).unwrap();
            player = 3 - player;
        }
        assert!(naive_moves(&grid, 1).is_empty() && naive_moves(&grid, 2).is_empty());
    }
}
