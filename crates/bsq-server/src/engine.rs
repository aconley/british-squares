//! Engines that choose moves on their own threads, so that a slow one never
//! blocks the server.

use std::panic::{self, AssertUnwindSafe};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use bsq_core::Move;
use bsq_players::{Game, Player, PlayerError, SearchLimits};
use bsq_referee::player_from_spec;
use tokio::sync::mpsc::UnboundedSender;

/// How long an external engine may take to answer beyond its move time.
const REPLY_TIMEOUT: Duration = Duration::from_secs(5);

/// An engine the browser can choose.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngineOption {
    /// What the browser calls it.
    pub name: String,
    /// How to run it, as [`player_from_spec`] reads it.
    pub spec: String,
}

impl EngineOption {
    /// Builds the player, with a seed that differs from game to game unless
    /// the spec fixes one.
    pub fn build(&self) -> Result<Box<dyn Player>, String> {
        let since_epoch = SystemTime::now().duration_since(UNIX_EPOCH);
        let seed = since_epoch.map_or(0, |time| time.as_nanos() as u64);
        player_from_spec(&self.spec, seed, REPLY_TIMEOUT)
    }
}

/// A position for an engine to move in.
struct Request {
    revision: u64,
    game: Game,
    least_time: Duration,
}

/// An engine's answer to [`EngineThread::request_move`].
pub struct Answer {
    /// The `revision` of the request.
    pub revision: u64,
    /// What the player returned.
    pub choice: Result<Option<Move>, PlayerError>,
}

/// One engine playing one game on its own thread. Dropping this ends the
/// thread, and the engine with it, once the move in progress is answered.
pub struct EngineThread {
    requests: mpsc::Sender<Request>,
}

impl EngineThread {
    /// Starts `engine`, which gets `limits` for each move.
    pub fn start(
        engine: EngineOption,
        limits: SearchLimits,
        answers: UnboundedSender<Answer>,
    ) -> Self {
        let (requests, incoming) = mpsc::channel::<Request>();
        thread::spawn(move || {
            let mut player = None;
            while let Ok(mut request) = incoming.recv() {
                // Only the newest position matters: a later one means that
                // the earlier was undone.
                while let Ok(newer) = incoming.try_recv() {
                    request = newer;
                }
                let start = Instant::now();
                let choice = choose_move(&mut player, || engine.build(), &request.game, &limits);
                thread::sleep(request.least_time.saturating_sub(start.elapsed()));
                let revision = request.revision;
                if answers.send(Answer { revision, choice }).is_err() {
                    return;
                }
            }
        });
        Self { requests }
    }

    /// Asks for a move in `game`. The [`Answer`] arrives on the channel given
    /// to [`start`](Self::start), marked with `revision`, after
    /// `least_time` or more. A search already in progress is not interrupted,
    /// so the engine turns to this one after it.
    pub fn request_move(&self, revision: u64, game: Game, least_time: Duration) {
        let request = Request {
            revision,
            game,
            least_time,
        };
        self.requests
            .send(request)
            .expect("the thread runs until `self` is dropped");
    }
}

/// Asks `player` for a move, building it first if there is none. A player
/// that fails or panics is dropped, because it may be unusable, so the next
/// call starts with a new one.
fn choose_move(
    player: &mut Option<Box<dyn Player>>,
    build: impl FnOnce() -> Result<Box<dyn Player>, String>,
    game: &Game,
    limits: &SearchLimits,
) -> Result<Option<Move>, PlayerError> {
    // Taking the player out means that a panic drops it, so nothing it left
    // half done is seen again; that is what `AssertUnwindSafe` asserts.
    let taken = player.take();
    let attempt = AssertUnwindSafe(|| {
        let mut current = match taken {
            Some(current) => current,
            None => {
                let mut new = build().map_err(PlayerError::Failed)?;
                new.new_game(game.rules())?;
                new
            }
        };
        let choice = current.choose_move(game, limits);
        Ok((current, choice))
    });
    let (current, choice) = panic::catch_unwind(attempt)
        .unwrap_or_else(|_| Err(PlayerError::Failed("the engine crashed".to_owned())))?;
    if !matches!(choice, Err(PlayerError::Failed(_))) {
        *player = Some(current);
    }
    choice
}

#[cfg(test)]
mod tests {
    use bsq_core::Rules;
    use bsq_players::GreedyPlayer;

    use super::*;

    struct PanickingPlayer;

    impl Player for PanickingPlayer {
        fn name(&self) -> &str {
            "panicking"
        }

        fn choose_move(
            &mut self,
            _game: &Game,
            _limits: &SearchLimits,
        ) -> Result<Option<Move>, PlayerError> {
            panic!("a bug in the engine");
        }
    }

    #[test]
    fn a_player_that_panics_has_failed_and_is_replaced() {
        let game = Game::new(Rules::BRITISH_SQUARES);
        let limits = SearchLimits::default();
        let mut player = None;
        let crashed = choose_move(
            &mut player,
            || Ok(Box::new(PanickingPlayer)),
            &game,
            &limits,
        );
        assert!(matches!(crashed, Err(PlayerError::Failed(_))));
        let choice = choose_move(
            &mut player,
            || Ok(Box::new(GreedyPlayer::new(0))),
            &game,
            &limits,
        );
        assert!(matches!(choice, Ok(Some(_))));
    }
}
