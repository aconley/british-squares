//! What every move is worth under perfect play, looked up in the exact solution of
//! the game.
//!
//! Solving British Squares takes about ten seconds, so it happens only when the
//! browser first asks for an analysis, and on another thread. Until then, the
//! analysis says that the game is being solved. A solution is kept while the server
//! runs, and the `perfect` engine uses the same one.

use bsq_core::{Move, Position, Topology};
use bsq_oracle::Solution;
use tokio::task::JoinSet;

use crate::message::{Analysis, AsString, MoveValue};

/// Analyzes the games of one browser, while that is turned on.
#[derive(Default)]
pub struct Analyst {
    is_on: bool,
    /// The solutions that are ready.
    solutions: Vec<&'static Solution>,
    /// The variants asked for so far, whether or not they are solved yet.
    requested: Vec<Topology>,
    /// The solutions being computed.
    solving: JoinSet<&'static Solution>,
}

impl Analyst {
    /// Turns the analysis on or off.
    pub fn set_on(&mut self, on: bool) {
        self.is_on = on;
    }

    /// What each move in `position` is worth, or `None` if the analysis is off.
    /// Starts to solve the game if that has not been done; [`solved`](Self::solved)
    /// then tells when to ask again.
    pub fn analyze(&mut self, position: &Position) -> Option<Analysis> {
        if !self.is_on {
            return None;
        }
        let topology = position.rules().topology;
        let solution = self.solutions.iter().find(|s| s.topology() == topology);
        if let Some(solution) = solution {
            return Some(look_up(position, solution));
        }
        if !self.requested.contains(&topology) {
            self.requested.push(topology);
            self.solving
                .spawn_blocking(move || Solution::shared(topology));
        }
        Some(Analysis::Solving)
    }

    /// Waits until a game has been solved. Waits forever if none is being solved.
    /// Nothing is lost if the future is dropped before it completes.
    pub async fn solved(&mut self) {
        match self.solving.join_next().await {
            Some(solution) => self.solutions.push(solution.expect("the solver finishes")),
            None => std::future::pending().await,
        }
    }
}

/// Looks up `position` and what follows from each placement.
fn look_up(position: &Position, solution: &Solution) -> Analysis {
    let final_margin = |position: &Position| {
        let before_komi = solution
            .margin_before_komi(position)
            .expect("the solution holds every position of its variant");
        i16::from(before_komi) - i16::from(position.rules().komi)
    };
    let moves = position.legal_placements().iter().map(|square| {
        let mut after = *position;
        after.play_unchecked(Move::Place(square));
        MoveValue {
            square: AsString(square),
            margin: final_margin(&after),
        }
    });
    Analysis::Solved {
        margin: final_margin(position),
        moves: moves.collect(),
    }
}
