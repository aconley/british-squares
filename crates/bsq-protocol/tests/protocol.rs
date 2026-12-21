//! Parsing and printing of protocol lines, through the public API only.

use bsq_core::{Move, Rules, Square, Topology};
use std::time::Duration;

use bsq_protocol::{ChooseLimits, Command, ErrorKind, Info, Reply, Score};
use proptest::prelude::*;

fn sq(name: &str) -> Move {
    Move::Place(name.parse::<Square>().unwrap())
}

fn command(line: &str) -> Command {
    Command::parse(line).unwrap_or_else(|e| panic!("{line:?}: {e}"))
}

fn reply(line: &str) -> Reply {
    Reply::parse(line).unwrap_or_else(|e| panic!("{line:?}: {e}"))
}

fn command_error(line: &str) -> ErrorKind {
    Command::parse(line).expect_err(line).kind()
}

fn arb_move() -> impl Strategy<Value = Move> {
    prop_oneof![
        1 => Just(Move::Pass),
        9 => (0..Square::COUNT).prop_map(|i| Move::Place(Square::from_index(i).unwrap())),
    ]
}

fn arb_moves() -> impl Strategy<Value = Vec<Move>> {
    prop::collection::vec(arb_move(), 0..30)
}

fn arb_score() -> impl Strategy<Value = Score> {
    prop_oneof![
        any::<i16>().prop_map(Score::Exact),
        // Any finite float, including negative zero and subnormals.
        any::<f32>()
            .prop_filter("finite", |x| x.is_finite())
            .prop_map(Score::Estimate),
    ]
}

fn arb_command() -> impl Strategy<Value = Command> {
    prop_oneof![
        any::<u32>().prop_map(|version| Command::Protocol { version }),
        (any::<bool>(), any::<i8>()).prop_map(|(torus, komi)| Command::Rules(Rules {
            topology: if torus {
                Topology::Torus
            } else {
                Topology::Plane
            },
            komi,
        })),
        Just(Command::NewGame),
        arb_moves().prop_map(|moves| Command::Position { moves }),
        arb_move().prop_map(Command::Play),
        (any::<Option<u64>>(), any::<Option<u32>>()).prop_map(|(millis, depth)| {
            Command::Choose(ChooseLimits {
                move_time: millis.map(Duration::from_millis),
                depth,
            })
        }),
        Just(Command::Eval),
        Just(Command::Legal),
        Just(Command::Show),
        Just(Command::Quit),
    ]
}

fn arb_kind() -> impl Strategy<Value = ErrorKind> {
    prop_oneof![
        Just(ErrorKind::Illegal),
        Just(ErrorKind::UnknownCommand),
        Just(ErrorKind::Syntax),
        Just(ErrorKind::Version),
        Just(ErrorKind::GameOver),
        Just(ErrorKind::Unsupported),
        Just(ErrorKind::Failed),
    ]
}

fn arb_reply() -> impl Strategy<Value = Reply> {
    prop_oneof![
        Just(Reply::Ok),
        (
            arb_kind(),
            prop::option::of("[!-~]+( [!-~]+){0,3}".prop_map(String::from))
        )
            .prop_map(|(kind, detail)| Reply::Error { kind, detail }),
        any::<u32>().prop_map(|version| Reply::Protocol { version }),
        any::<u32>().prop_map(|d| Reply::Info(Info::Depth(d))),
        any::<u64>().prop_map(|n| Reply::Info(Info::Nodes(n))),
        any::<u64>().prop_map(|t| Reply::Info(Info::Time(t))),
        arb_score().prop_map(|s| Reply::Info(Info::Score(s))),
        arb_moves().prop_map(|m| Reply::Info(Info::Pv(m))),
        arb_move().prop_map(Reply::BestMove),
        Just(Reply::Resign),
        arb_score().prop_map(Reply::Score),
        arb_moves().prop_map(Reply::Legal),
        // Verbatim text: anything without a line break, spaces included.
        "[ -~]{0,30}".prop_map(Reply::Board),
    ]
}

proptest! {
    #[test]
    fn command_print_then_parse_round_trips(cmd in arb_command()) {
        prop_assert_eq!(Command::parse(&cmd.to_string()), Ok(cmd));
    }

    #[test]
    fn reply_print_then_parse_round_trips(r in arb_reply()) {
        prop_assert_eq!(Reply::parse(&r.to_string()), Ok(r));
    }

    #[test]
    fn printed_lines_have_no_line_breaks(cmd in arb_command(), r in arb_reply()) {
        prop_assert!(!cmd.to_string().contains(['\n', '\r']));
        prop_assert!(!r.to_string().contains(['\n', '\r']));
    }

    #[test]
    fn parsing_arbitrary_text_never_panics(line in "\\PC{0,40}") {
        let _ = Command::parse(&line);
        let _ = Reply::parse(&line);
    }
}

#[test]
fn parsing_ignores_extra_whitespace() {
    assert_eq!(
        command("  \trules   komi=2\ttopology=plane \r"),
        Command::Rules(Rules::BRITISH_SQUARES)
    );
    assert_eq!(
        command("position   moves c2  pass "),
        Command::Position {
            moves: vec![sq("c2"), Move::Pass]
        }
    );
}

#[test]
fn rules_has_no_center_key() {
    assert_eq!(
        command("rules topology=torus komi=-1"),
        Command::Rules(Rules {
            topology: Topology::Torus,
            komi: -1
        })
    );
    assert_eq!(
        command_error("rules topology=plane center=forbidden komi=2"),
        ErrorKind::Syntax
    );
}

#[test]
fn position_may_be_empty() {
    assert_eq!(
        command("position moves"),
        Command::Position { moves: vec![] }
    );
    assert_eq!(command_error("position"), ErrorKind::Syntax);
    assert_eq!(command_error("position c2"), ErrorKind::Syntax);
}

#[test]
fn choose_accepts_any_subset_of_limits_in_either_order() {
    let choose = |millis: Option<u64>, depth| {
        Command::Choose(ChooseLimits {
            move_time: millis.map(Duration::from_millis),
            depth,
        })
    };
    assert_eq!(command("choose"), choose(None, None));
    assert_eq!(command("choose movetime 500"), choose(Some(500), None));
    assert_eq!(command("choose depth 8"), choose(None, Some(8)));
    assert_eq!(
        command("choose depth 8 movetime 500"),
        choose(Some(500), Some(8))
    );
    assert_eq!(
        choose(Some(500), Some(8)).to_string(),
        "choose movetime 500 depth 8"
    );
}

#[test]
fn malformed_commands_are_rejected_with_the_right_kind() {
    for line in ["", "   ", "Quit", "PLAY a1", "dance"] {
        assert_eq!(command_error(line), ErrorKind::UnknownCommand, "{line:?}");
    }
    for line in [
        "protocol",
        "protocol one",
        "protocol -1",
        "rules topology=plane",
        "rules komi=2",
        "rules topology=sphere komi=2",
        "rules topology=plane komi=2 komi=3",
        "rules topology=plane komi=200",
        "rules topology=plane komi",
        "play",
        "play f1",
        "play a6",
        "play A1",
        "play a1 b2",
        "position moves a1 z9",
        "choose fast",
        "choose movetime",
        "choose movetime 5 movetime 6",
        "choose depth -1",
        "choose depth 1.5",
        "newgame now",
        "quit please",
    ] {
        assert_eq!(command_error(line), ErrorKind::Syntax, "{line:?}");
    }
}

#[test]
fn parse_error_converts_to_an_error_reply() {
    let err = Command::parse("dance now").unwrap_err();
    assert_eq!(err.to_reply().to_string(), "error unknown-command dance");
    let err = Command::parse("play f1").unwrap_err();
    assert!(err.to_reply().to_string().starts_with("error syntax "));
    assert!(err.to_string().contains("f1"));
}

#[test]
fn replies_parse_from_documented_examples() {
    assert_eq!(reply("ok"), Reply::Ok);
    assert_eq!(
        reply("error illegal"),
        Reply::Error {
            kind: ErrorKind::Illegal,
            detail: None
        }
    );
    assert_eq!(
        reply("error syntax  bad   move x"),
        Reply::Error {
            kind: ErrorKind::Syntax,
            detail: Some("bad move x".into())
        }
    );
    assert_eq!(reply("protocol 1"), Reply::Protocol { version: 1 });
    assert_eq!(reply("bestmove d2"), Reply::BestMove(sq("d2")));
    assert_eq!(reply("bestmove pass"), Reply::BestMove(Move::Pass));
    assert_eq!(reply("resign"), Reply::Resign);
    assert_eq!(Reply::Resign.to_string(), "resign");
    assert_eq!(reply("score +2 exact"), Reply::Score(Score::Exact(2)));
    assert_eq!(reply("score -3 exact"), Reply::Score(Score::Exact(-3)));
    assert_eq!(reply("score +0.7 est"), Reply::Score(Score::Estimate(0.7)));
    assert_eq!(
        reply("legal a1 a2 pass"),
        Reply::Legal(vec![sq("a1"), sq("a2"), Move::Pass])
    );
    assert_eq!(reply("legal"), Reply::Legal(vec![]));
    assert_eq!(
        reply("info pv a1 b2"),
        Reply::Info(Info::Pv(vec![sq("a1"), sq("b2")]))
    );
    assert_eq!(reply("info depth 6"), Reply::Info(Info::Depth(6)));
    assert_eq!(
        reply("info score -1.5 est"),
        Reply::Info(Info::Score(Score::Estimate(-1.5)))
    );
}

#[test]
fn scores_print_with_an_explicit_sign() {
    assert_eq!(Score::Exact(0).to_string(), "+0 exact");
    assert_eq!(Score::Exact(2).to_string(), "+2 exact");
    assert_eq!(Score::Estimate(0.7).to_string(), "+0.7 est");
    assert_eq!(Score::Estimate(-2.0).to_string(), "-2 est");
}

#[test]
fn malformed_replies_are_rejected() {
    for line in [
        "",
        "OK",
        "ok now",
        "error",
        "error bogus",
        "protocol",
        "bestmove",
        "bestmove f1",
        "resign now",
        "resigned",
        "score 2 exact",
        "score +2",
        "score +2 sure",
        "score +0.5 exact",
        "score +nan est",
        "score +inf est",
        "info",
        "info nodes",
        "info nodes -1",
        "info speed 3",
        "info depth 3 4",
        "legal a1 x",
        "boards x",
        "frobnicate",
    ] {
        assert!(Reply::parse(line).is_err(), "{line:?}");
    }
}

#[test]
fn a_show_reply_is_board_lines_closed_by_ok() {
    let lines = [
        "board 5 . . . . .",
        "board 4 . . . . .",
        "board 3 . . X . .",
        "board 2 . . . O .",
        "board 1 . . . . .",
        "board   a b c d e",
        "ok",
    ];
    let replies: Vec<Reply> = lines.iter().map(|l| reply(l)).collect();
    let (last, progress) = replies.split_last().unwrap();
    assert!(last.is_terminal());
    assert!(progress.iter().all(|r| !r.is_terminal()));
    // Leading spaces of the text survive: the text starts after one space.
    assert_eq!(replies[5], Reply::Board("  a b c d e".into()));
    assert_eq!(replies[5].to_string(), lines[5]);
    assert_eq!(reply("board"), Reply::Board(String::new()));
}

#[test]
fn board_text_is_verbatim_after_one_space() {
    assert_eq!(reply("board"), Reply::Board(String::new()));
    assert_eq!(reply("board "), Reply::Board(String::new()));
    assert_eq!(reply("board x"), Reply::Board("x".into()));
    assert_eq!(reply("board  x "), Reply::Board(" x ".into()));
    assert_eq!(reply("board a\tb"), Reply::Board("a\tb".into()));
    // Only a space separates the text; a tab makes it an unknown reply.
    assert!(Reply::parse("board\tx").is_err());
    assert!(Reply::parse("board\t").is_err());
}

#[test]
fn a_trailing_carriage_return_is_ignored_on_every_line() {
    assert_eq!(reply("board\r"), Reply::Board(String::new()));
    assert_eq!(reply("board x\r"), Reply::Board("x".into()));
    assert_eq!(reply("board  x \r"), Reply::Board(" x ".into()));
    assert_eq!(reply("ok\r"), Reply::Ok);
    assert_eq!(reply("bestmove d2\r"), Reply::BestMove(sq("d2")));
    assert_eq!(command("quit\r"), Command::Quit);
    assert_eq!(command("play d4\r"), Command::Play(sq("d4")));
}

#[test]
fn every_error_kind_parses_and_prints() {
    for (word, kind) in [
        ("illegal", ErrorKind::Illegal),
        ("unknown-command", ErrorKind::UnknownCommand),
        ("syntax", ErrorKind::Syntax),
        ("version", ErrorKind::Version),
        ("game-over", ErrorKind::GameOver),
        ("unsupported", ErrorKind::Unsupported),
        ("failed", ErrorKind::Failed),
    ] {
        let expected = Reply::Error { kind, detail: None };
        assert_eq!(reply(&format!("error {word}")), expected);
        assert_eq!(expected.to_string(), format!("error {word}"));
    }
}

#[test]
fn only_info_and_board_are_progress_lines() {
    assert!(reply("bestmove a1").is_terminal());
    assert!(reply("resign").is_terminal());
    assert!(reply("score +1 exact").is_terminal());
    assert!(reply("legal").is_terminal());
    assert!(reply("protocol 1").is_terminal());
    assert!(reply("error illegal").is_terminal());
    assert!(!reply("info nodes 5").is_terminal());
}
