use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, Command as Process, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::thread;
use std::time::{Duration, Instant};

use bsq_core::{Move, Rules};
use bsq_players::{Game, Player, PlayerError, Score, SearchLimits, SearchReport};
use bsq_protocol::{ChooseLimits, Command, Info, PROTOCOL_VERSION, Reply};

/// The least time an engine gets to answer `rules`, because it may first have to
/// get ready for the variant, as the perfect player does by solving it.
const SETUP_TIMEOUT: Duration = Duration::from_secs(60);

/// An engine running as a child process, driven over its stdin and stdout
/// with the [protocol](bsq_protocol).
///
/// A subprocess can die, send nonsense or stop answering; each of these is
/// a [`PlayerError::Failed`] with the reason. After the first failure the
/// child is killed and every later call fails with the same error. An
/// engine that answers `choose` with `resign` has resigned: that is
/// [`PlayerError::Resigned`], and the engine stays usable.
///
/// Replies are read on a helper thread and waited for with a timeout, so a
/// stuck engine cannot hang the referee. On drop the engine gets `quit` and
/// is reaped.
///
/// `reply_timeout` bounds the handshake and every command that does no
/// searching, except that `rules` gets at least [`SETUP_TIMEOUT`]; `choose` is
/// allowed the move time plus `reply_timeout`, or unlimited time if the limits
/// give no move time.
#[derive(Debug)]
pub(crate) struct SubprocessPlayer {
    name: String,
    child: Child,
    stdin: Option<ChildStdin>,
    replies: Receiver<Result<Reply, String>>,
    failure: Option<String>,
    reply_timeout: Duration,
    /// What the engine said while it carried out the last command.
    progress: Progress,
}

/// The latest `info` line of each kind, if there was one. The best line of play
/// (`info pv`) is left out, since nothing uses it.
#[derive(Debug, Default)]
struct Progress {
    depth: Option<u32>,
    nodes: Option<u64>,
    time: Option<Duration>,
    score: Option<Score>,
}

impl Progress {
    fn update(&mut self, info: Info) {
        match info {
            Info::Depth(depth) => self.depth = Some(depth),
            Info::Nodes(nodes) => self.nodes = Some(nodes),
            Info::Time(millis) => self.time = Some(Duration::from_millis(millis)),
            Info::Score(score) => {
                let (points, exact) = match score {
                    bsq_protocol::Score::Exact(points) => (f32::from(points), true),
                    bsq_protocol::Score::Estimate(points) => (points, false),
                };
                self.score = Some(Score { points, exact });
            }
            Info::Pv(_) => {}
        }
    }

    /// The whole report, or `None` if any part of it is missing.
    fn report(&self) -> Option<SearchReport> {
        Some(SearchReport {
            depth: self.depth?,
            nodes: self.nodes?,
            time: self.time?,
            score: self.score?,
        })
    }
}

impl SubprocessPlayer {
    /// Starts `program` with `args` and performs the `protocol 1` handshake.
    /// The player is called `name` in logs.
    pub(crate) fn spawn(
        name: String,
        program: &str,
        args: &[String],
        reply_timeout: Duration,
    ) -> Result<Self, String> {
        let mut child = Process::new(program)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|e| format!("cannot start {program:?}: {e}"))?;
        let stdin = child.stdin.take();
        let stdout = child.stdout.take().expect("stdout is piped");
        let (sender, replies) = mpsc::channel();
        thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                let item = match line {
                    Ok(line) if line.trim().is_empty() => continue,
                    Ok(line) => Reply::parse(&line).map_err(|e| format!("bad reply {line:?}: {e}")),
                    Err(e) => Err(format!("cannot read engine output: {e}")),
                };
                if sender.send(item).is_err() {
                    return;
                }
            }
            let _ = sender.send(Err("engine closed its output".to_owned()));
        });
        let mut player = Self {
            name,
            child,
            stdin,
            replies,
            failure: None,
            reply_timeout,
            progress: Progress::default(),
        };
        let version = Command::Protocol {
            version: PROTOCOL_VERSION,
        };
        match player.exchange(&version, Some(reply_timeout)) {
            Ok(Reply::Protocol { version }) if version == PROTOCOL_VERSION => Ok(player),
            Ok(other) => {
                Err(player.fail_message(format!("handshake failed: engine replied `{other}`")))
            }
            Err(_) => Err(player
                .failure
                .clone()
                .expect("a failed exchange is recorded")),
        }
    }

    /// Sends `command` and returns the terminal reply, keeping what `info`
    /// lines before it say in `progress`. Without a `timeout` it waits as long as the engine lives.
    fn exchange(
        &mut self,
        command: &Command,
        timeout: Option<Duration>,
    ) -> Result<Reply, PlayerError> {
        self.progress = Progress::default();
        if let Some(failure) = &self.failure {
            return Err(PlayerError::Failed(failure.clone()));
        }
        let Some(stdin) = self.stdin.as_mut() else {
            return Err(self.fail("engine input is closed".to_owned()));
        };
        if let Err(e) = writeln!(stdin, "{command}").and_then(|()| stdin.flush()) {
            return Err(self.fail(format!("cannot write to engine: {e}")));
        }
        let deadline = timeout.map(|t| Instant::now() + t);
        loop {
            let received = match deadline {
                Some(deadline) => self
                    .replies
                    .recv_timeout(deadline.saturating_duration_since(Instant::now())),
                None => self
                    .replies
                    .recv()
                    .map_err(|_| RecvTimeoutError::Disconnected),
            };
            match received {
                Ok(Ok(reply)) if reply.is_terminal() => return Ok(reply),
                Ok(Ok(Reply::Info(info))) => self.progress.update(info),
                Ok(Ok(_board)) => {}
                Ok(Err(message)) => return Err(self.fail(message)),
                Err(RecvTimeoutError::Timeout) => {
                    let limit = timeout.unwrap_or_default();
                    return Err(self.fail(format!("no reply to `{command}` within {limit:?}")));
                }
                Err(RecvTimeoutError::Disconnected) => {
                    return Err(self.fail("engine closed its output".to_owned()));
                }
            }
        }
    }

    /// Records the first failure, kills the child, and returns the error
    /// that every later call will return too.
    fn fail(&mut self, message: String) -> PlayerError {
        PlayerError::Failed(self.fail_message(message))
    }

    /// Like [`fail`](Self::fail), but returns the bare message.
    fn fail_message(&mut self, message: String) -> String {
        let message = self.failure.get_or_insert(message).clone();
        let _ = self.child.kill();
        message
    }
}

impl Player for SubprocessPlayer {
    fn name(&self) -> &str {
        &self.name
    }

    /// Sets the rules and starts a new game, as `rules ...` does.
    fn new_game(&mut self, rules: Rules) -> Result<(), PlayerError> {
        let timeout = self.reply_timeout.max(SETUP_TIMEOUT);
        match self.exchange(&Command::Rules(rules), Some(timeout))? {
            Reply::Ok => Ok(()),
            other => Err(self.fail(format!("`rules` was answered with `{other}`"))),
        }
    }

    /// Asks the engine for a move in `game`: sends the whole move list with
    /// `position moves`, then `choose` with `limits`, and waits for
    /// `bestmove`. The move is not checked for
    /// legality. A finished game gives `Ok(None)` without asking the engine.
    fn choose_move(
        &mut self,
        game: &Game,
        limits: &SearchLimits,
    ) -> Result<Option<Move>, PlayerError> {
        if game.is_over() {
            self.progress = Progress::default();
            return Ok(None);
        }
        let position = Command::Position {
            moves: game.moves().to_vec(),
        };
        match self.exchange(&position, Some(self.reply_timeout))? {
            Reply::Ok => {}
            other => return Err(self.fail(format!("`position` was answered with `{other}`"))),
        }
        let choose = Command::Choose(ChooseLimits {
            move_time: limits.move_time,
            depth: limits.depth,
        });
        let timeout = limits.move_time.map(|t| t + self.reply_timeout);
        match self.exchange(&choose, timeout)? {
            Reply::BestMove(mv) => Ok(Some(mv)),
            Reply::Resign => Err(PlayerError::Resigned),
            other => Err(self.fail(format!("`choose` was answered with `{other}`"))),
        }
    }

    /// Needs the engine to send `info` lines with a depth, nodes, a time and a
    /// score.
    fn last_search(&self) -> Option<SearchReport> {
        self.progress.report()
    }
}

impl Drop for SubprocessPlayer {
    fn drop(&mut self) {
        if self.failure.is_none()
            && let Some(mut stdin) = self.stdin.take()
        {
            let _ = writeln!(stdin, "{}", Command::Quit);
        }
        // Closing stdin also ends an engine that missed the `quit`.
        self.stdin = None;
        let deadline = Instant::now() + Duration::from_millis(500);
        while Instant::now() < deadline {
            if matches!(self.child.try_wait(), Ok(Some(_))) {
                return;
            }
            thread::sleep(Duration::from_millis(5));
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
