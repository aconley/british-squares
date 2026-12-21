//! Runs the `bsq-oracle` program on British Donuts, which is quick to solve.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::LazyLock;

/// A tablebase of British Donuts, written by `solve`.
static TABLE: LazyLock<PathBuf> = LazyLock::new(|| {
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join("donuts.table");
    let output = oracle(&[
        "solve",
        "--rules",
        "donuts",
        "--out",
        path.to_str().unwrap(),
    ]);
    assert!(output.status.success(), "{output:?}");
    path
});

fn oracle(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_bsq-oracle"))
        .args(args)
        .output()
        .unwrap()
}

fn query(moves: &[&str]) -> Output {
    let table = ["query", "--table", TABLE.to_str().unwrap()];
    oracle(&[&table, moves].concat())
}

fn stdout(output: Output) -> String {
    assert!(output.status.success(), "{output:?}");
    String::from_utf8(output.stdout).unwrap()
}

#[test]
fn query_shows_the_margin_of_each_move() {
    let expected = "\
5 . . . . .
4 . . . . .
3 . . . . .
2 . . O . .
1 X . . . .
  a b c d e

X to move. Perfect play ends with X minus O at +3 before komi.
After each legal move:

5  +0  +1  +2  +3  -1
4  +0  +3  +1  +1  +2
3  +0  +2   .  +1  +3
2  +0   .   .   .  -1
1   .  +0   .  +1  +0
    a   b   c   d   e
";
    assert_eq!(stdout(query(&["a1", "c2"])), expected);
}

#[test]
fn query_says_when_the_game_is_over() {
    let report = stdout(query(&[
        "a1", "c1", "e1", "b2", "d2", "a3", "e2", "b3", "d3", "a4", "c4", "e4", "b5", "d5",
    ]));
    assert!(
        report.ends_with("The game is over: X minus O is +0 before komi.\n"),
        "{report}"
    );
}

#[test]
fn query_says_when_a_player_must_pass() {
    let report = stdout(query(&[
        "d1", "b5", "a4", "c4", "e4", "c3", "a1", "b3", "d2", "b2", "c1",
    ]));
    assert!(
        report.ends_with("O has no legal placement and must pass.\n"),
        "{report}"
    );
}

#[test]
fn query_rejects_an_illegal_move() {
    let output = query(&["a1", "a2"]);
    assert_eq!(output.status.code(), Some(2));
    let error = String::from_utf8(output.stderr).unwrap();
    assert_eq!(error, "bsq-oracle: illegal move: a2\n");
}

#[test]
fn query_rejects_a_file_that_is_not_a_tablebase() {
    let output = oracle(&[
        "query",
        "--table",
        concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml"),
    ]);
    assert_eq!(output.status.code(), Some(2));
    let error = String::from_utf8(output.stderr).unwrap();
    assert!(error.ends_with("not a tablebase file\n"), "{error}");
}
