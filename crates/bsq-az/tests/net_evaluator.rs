//! Runs nets from Rust: compares the answers of a net with random weights with
//! PyTorch's, and lets the trained nets in `nets/` play.
//!
//! These tests need the Python packages in `trainer/`, so they only run when asked
//! to: `cargo test -p bsq-az --test net_evaluator -- --ignored`.

use std::{
    fs,
    num::NonZeroU32,
    path::{Path, PathBuf},
    process::Command,
    sync::LazyLock,
};

use bsq_az::{AlphaZeroPlayer, Device, Evaluator, NetEvaluator, NetInput, OnnxRuntime};
use bsq_core::{Outcome, Position, Rules, Side, Square, Topology};
use bsq_players::{Game, Player, RandomPlayer, SearchLimits};

/// Runs a Python program in `trainer/`, and returns what it prints.
fn python(arguments: &[&str]) -> String {
    let trainer = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../trainer");
    let output = Command::new("uv")
        .args(["run", "--locked", "--directory"])
        .arg(trainer)
        .arg("python")
        .args(arguments)
        // Python finds the package from there, wherever the program itself is.
        .env("PYTHONPATH", ".")
        .output()
        .expect("uv should be installed");
    let errors = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{errors}");
    String::from_utf8(output.stdout).unwrap().trim().to_owned()
}

/// The tests of one file share a process, and so the library.
static RUNTIME: LazyLock<OnnxRuntime> = LazyLock::new(|| {
    let library = python(&["-m", "bsq_trainer.onnx_runtime"]);
    OnnxRuntime::load(Path::new(&library)).unwrap()
});

/// Every position of a few random games in which the player to move has a choice.
fn positions(rules: Rules) -> Vec<Position> {
    let mut player = RandomPlayer::new(0);
    let mut positions = Vec::new();
    for komi in -3..=3 {
        let mut game = Game::new(Rules { komi, ..rules });
        while let Some(mv) = player.choose_move(&game, &SearchLimits::default()).unwrap() {
            if !game.position().legal_placements().is_empty() {
                positions.push(*game.position());
            }
            game.play(mv).unwrap();
        }
    }
    positions
}

fn inputs(rules: Rules) -> Vec<NetInput> {
    positions(rules).iter().map(NetInput::new).collect()
}

fn read_floats(path: &Path) -> Vec<f32> {
    let bytes = fs::read(path).unwrap();
    let (floats, _) = bytes.as_chunks();
    floats.iter().copied().map(f32::from_le_bytes).collect()
}

/// A net with random weights, and what PyTorch answers with it.
struct Reference {
    net: PathBuf,
    /// 25 logits for each position.
    policy: Vec<f32>,
    /// The chances of a win, a draw and a loss for each position.
    result: Vec<f32>,
}

fn reference(name: &str, rules: &str, inputs: &[NetInput]) -> Reference {
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    fs::create_dir_all(&folder).unwrap();
    let planes: Vec<u8> = inputs
        .iter()
        .flat_map(|input| input.planes().into_iter().flatten())
        .flat_map(f32::to_le_bytes)
        .collect();
    fs::write(folder.join("planes"), planes).unwrap();
    python(&["tests/judge_positions.py", rules, folder.to_str().unwrap()]);
    Reference {
        net: folder.join("net.onnx"),
        policy: read_floats(&folder.join("policy")),
        result: read_floats(&folder.join("result")),
    }
}

fn check_answers(name: &str, rules: Rules) {
    let positions = positions(rules);
    let inputs: Vec<_> = positions.iter().map(NetInput::new).collect();
    let reference = reference(name, name, &inputs);
    let mut evaluator = NetEvaluator::load(&RUNTIME, &reference.net, Device::Cpu).unwrap();
    let judgments = evaluator.evaluate(&inputs).unwrap();
    assert_eq!(judgments.len(), positions.len());
    assert_eq!(reference.policy.len(), positions.len() * Square::COUNT);

    for (index, (position, judgment)) in positions.iter().zip(&judgments).enumerate() {
        let logits = &reference.policy[index * Square::COUNT..][..Square::COUNT];
        let legal = position.legal_placements();
        let total: f32 = legal
            .iter()
            .map(|square| logits[square.index()].exp())
            .sum();
        for square in Square::all() {
            let expected = if legal.contains(square) {
                logits[square.index()].exp() / total
            } else {
                0.0
            };
            let share = judgment.policy[square.index()];
            assert!((share - expected).abs() < 1e-5, "{share} {expected}");
        }
        let result = &reference.result[index * 3..][..3];
        let expected = result[0] - result[2];
        assert!(
            (judgment.value - expected).abs() < 1e-5,
            "{judgment:?} {expected}"
        );
    }
}

#[test]
#[ignore = "needs the Python packages in trainer/"]
fn answers_match_pytorch_on_squares() {
    check_answers("squares", Rules::BRITISH_SQUARES);
}

#[test]
#[ignore = "needs the Python packages in trainer/"]
fn answers_match_pytorch_on_donuts() {
    check_answers("donuts", Rules::BRITISH_DONUTS);
}

#[test]
#[ignore = "needs the Python packages in trainer/"]
fn a_net_with_random_weights_plays_a_legal_game() {
    let reference = reference("game", "squares", &inputs(Rules::BRITISH_SQUARES));
    let evaluator = NetEvaluator::load(&RUNTIME, &reference.net, Device::Cpu).unwrap();
    let simulations = NonZeroU32::new(50).unwrap();
    let mut player = AlphaZeroPlayer::new(evaluator, Topology::Plane, simulations);
    let mut game = Game::new(Rules::BRITISH_SQUARES);
    while let Some(mv) = player.choose_move(&game, &SearchLimits::default()).unwrap() {
        game.play(mv).unwrap();
    }
    assert!(game.is_over());
}

#[test]
#[ignore = "needs the Python packages in trainer/"]
fn a_net_knows_which_variant_it_is_for() {
    for (name, rules) in [
        ("squares", Rules::BRITISH_SQUARES),
        ("donuts", Rules::BRITISH_DONUTS),
    ] {
        let reference = reference(&format!("variant-{name}"), name, &inputs(rules));
        let evaluator = NetEvaluator::load(&RUNTIME, &reference.net, Device::Cpu).unwrap();
        assert_eq!(evaluator.topology(), rules.topology);
    }
}

/// Lets a net from `nets/` play against random moves, five times on each side. It
/// would lose some of these games if the program no longer gave it the inputs that it
/// was trained with.
fn check_trained_net(file: &str, rules: Rules) {
    let net = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../nets")
        .join(file);
    let evaluator = NetEvaluator::load(&RUNTIME, &net, Device::Cpu).unwrap();
    assert_eq!(evaluator.topology(), rules.topology);
    let simulations = NonZeroU32::new(50).unwrap();
    let mut trained = AlphaZeroPlayer::new(evaluator, rules.topology, simulations);
    let mut random = RandomPlayer::new(0);
    for round in 0..10 {
        let side = if round % 2 == 0 {
            Side::First
        } else {
            Side::Second
        };
        let mut game = Game::new(rules);
        while !game.is_over() {
            let player: &mut dyn Player = if game.position().to_move() == side {
                &mut trained
            } else {
                &mut random
            };
            let mv = player.choose_move(&game, &SearchLimits::default()).unwrap();
            game.play(mv.unwrap()).unwrap();
        }
        assert_ne!(
            game.outcome(),
            Some(Outcome::Win(side.other())),
            "round {round}"
        );
    }
}

#[test]
#[ignore = "needs the Python packages in trainer/"]
fn the_trained_net_for_squares_does_not_lose_to_random_moves() {
    check_trained_net("squares.onnx", Rules::BRITISH_SQUARES);
}

#[test]
#[ignore = "needs the Python packages in trainer/"]
fn the_trained_net_for_donuts_does_not_lose_to_random_moves() {
    check_trained_net("donuts.onnx", Rules::BRITISH_DONUTS);
}
