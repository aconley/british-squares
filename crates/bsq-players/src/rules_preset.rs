use bsq_core::Rules;
use clap::ValueEnum;

/// A named set of rules, for the `--rules` option of the programs. The help of the
/// command line shows the descriptions below.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum RulesPreset {
    /// British Squares: a plane board, komi 2.
    Squares,
    /// British Donuts: a torus board, komi 2.
    Donuts,
}

impl RulesPreset {
    /// The rules with this name.
    pub fn rules(self) -> Rules {
        match self {
            Self::Squares => Rules::BRITISH_SQUARES,
            Self::Donuts => Rules::BRITISH_DONUTS,
        }
    }
}
