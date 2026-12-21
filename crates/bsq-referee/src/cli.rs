//! Options shared by the subcommands.

use std::time::Duration;

use bsq_core::Rules;
use bsq_players::SearchLimits;
use clap::{Args, ValueEnum};

/// The default slack for subprocess replies, in seconds.
pub const DEFAULT_TIMEOUT_SECS: u64 = 5;

/// The options that say which game is played and how hard players may think.
#[derive(Args)]
pub struct GameOptions {
    /// The rules to play by.
    #[arg(long = "rules", value_name = "RULES", value_enum, default_value_t = RulesPreset::Squares)]
    preset: RulesPreset,

    /// Komi, overriding the default of the chosen rules.
    #[arg(long, value_name = "K", allow_negative_numbers = true)]
    komi: Option<i8>,

    /// Time limit per move, in milliseconds.
    #[arg(long, value_name = "MS")]
    movetime: Option<u64>,

    /// Search depth limit, in plies.
    #[arg(long, value_name = "D")]
    depth: Option<u32>,
}

impl GameOptions {
    /// The chosen rules, with `--komi` replacing their default komi if given.
    pub fn rules(&self) -> Rules {
        let rules = self.preset.rules();
        Rules {
            komi: self.komi.unwrap_or(rules.komi),
            ..rules
        }
    }

    /// The search limits from `--movetime` and `--depth`.
    pub fn limits(&self) -> SearchLimits {
        SearchLimits {
            move_time: self.movetime.map(Duration::from_millis),
            depth: self.depth,
        }
    }
}

/// A named set of rules, chosen with `--rules`.
#[derive(Clone, Copy, ValueEnum)]
enum RulesPreset {
    /// British Squares: a plane board, komi 2.
    Squares,
    /// British Donuts: a torus board, komi 0.
    Donuts,
}

impl RulesPreset {
    fn rules(self) -> Rules {
        match self {
            Self::Squares => Rules::BRITISH_SQUARES,
            Self::Donuts => Rules::BRITISH_DONUTS,
        }
    }
}
