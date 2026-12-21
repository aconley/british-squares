//! Plays the built binary against a built-in player through the referee.

use std::time::Duration;

use bsq_core::Rules;
use bsq_players::Game;
use bsq_referee::{Termination, play_game, player_from_spec};

#[test]
fn a_real_engine_subprocess_plays_a_legal_game() {
    let timeout = Duration::from_secs(10);
    for rules in [Rules::BRITISH_SQUARES, Rules::BRITISH_DONUTS] {
        let spec = format!(
            "cmd:{} --player greedy --seed 5",
            env!("CARGO_BIN_EXE_bsq-engine")
        );
        let mut engine = player_from_spec(&spec, 0, timeout).unwrap();
        let mut random = player_from_spec("random", 2, timeout).unwrap();
        let record = play_game(engine.as_mut(), random.as_mut(), rules, &Default::default());
        assert_eq!(
            record.termination,
            Termination::Normal,
            "{:?}",
            record.reason
        );
        assert!(!record.moves.is_empty());
        assert!(
            Game::from_moves(rules, record.moves.iter().copied())
                .unwrap()
                .is_over()
        );
    }
}
