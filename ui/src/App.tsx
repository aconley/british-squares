import { useEffect, useState } from "react";
import { Board } from "./Board";
import { MoveList } from "./MoveList";
import type { Analysis, Evaluation, GameState, Side } from "./messages";
import { sideName, VARIANT_NAMES } from "./names";
import { defaultGame, SetupForm } from "./SetupForm";
import { useServer } from "./useServer";

export function App() {
  const { status, welcome, game, error, send, reconnect } = useServer();
  const isOpen = status === "open";
  const [showControl, setShowControl] = useState(false);
  const [showValues, setShowValues] = useState(false);

  // Keep the server's setting in step with the checkbox, also on a new connection.
  useEffect(() => {
    if (game && showValues !== (game.analysis !== null)) {
      send({ type: "analyze", on: showValues });
    }
  }, [game, showValues, send]);

  // Start a game as soon as the server is ready.
  useEffect(() => {
    if (welcome && !game) send(defaultGame(welcome));
  }, [welcome, game, send]);

  return (
    <main>
      <h1>{VARIANT_NAMES[game?.topology ?? "plane"]}</h1>
      {error && <p role="alert">{error}</p>}
      {status === "connecting" && <p>Connecting…</p>}
      {status === "closed" && (
        <p role="alert">
          The server is not answering{game && ", and the game is lost"}.{" "}
          <button type="button" onClick={reconnect}>
            Reconnect
          </button>
        </p>
      )}
      <div className="columns">
        {game && (
          <section aria-label="Game">
            <p className="status" role="status">
              {describeStatus(game)}
            </p>
            <Board
              game={game}
              showControl={showControl}
              showValues={showValues}
              onPlay={isOpen ? (square) => send({ type: "play", square }) : undefined}
            />
            <Score game={game} />
            <label className="toggle">
              <input
                type="checkbox"
                checked={showControl}
                onChange={(event) => setShowControl(event.target.checked)}
              />
              Show who controls each square
            </label>
            {showControl && (
              <p className="hint">
                Only X can still place on the blue squares, and only O on the red ones.
              </p>
            )}
            <label className="toggle">
              <input
                type="checkbox"
                checked={showValues}
                onChange={(event) => setShowValues(event.target.checked)}
              />
              Show what each move is worth
            </label>
            {showValues && game.analysis && game.status.kind !== "finished" && (
              <p className="hint">{describeAnalysis(game, game.analysis)}</p>
            )}
            {/* Closed at first, because it gives away how you are doing. It
                stays as you left it while the page is open. */}
            <details>
              <summary>Engine's evaluation</summary>
              <p>{describeEvaluation(game.evaluation)}</p>
            </details>
            <button
              type="button"
              disabled={!isOpen || !game.can_undo}
              onClick={() => send({ type: "undo" })}
            >
              Undo
            </button>
          </section>
        )}
        <aside>
          {/* Reconnecting resets the form, since the server may offer other engines. */}
          {welcome && <SetupForm welcome={welcome} isEnabled={isOpen} onStart={send} />}
          {game && (
            <section aria-label="Moves">
              <MoveList moves={game.moves} />
            </section>
          )}
        </aside>
      </div>
    </main>
  );
}

function describeStatus(game: GameState): string {
  const { status, to_move, margin } = game;
  const mover = describeSide(game, to_move);
  const opponent = describeSide(game, otherSide(to_move));
  switch (status.kind) {
    case "human_turn":
      return `${describeLastMove(game)}${mover} to move.`;
    case "engine_turn":
      return `${describeLastMove(game)}${mover} is thinking…`;
    case "finished":
      return status.winner
        ? `${describeSide(game, status.winner)} wins by ${Math.abs(margin)}.`
        : "The game is a draw.";
    case "engine_resigned":
      return `${mover} resigned. ${opponent} wins.`;
    case "engine_failed":
      return `${mover} failed: ${status.reason}.`;
  }
}

/** What an engine expects, in words. */
function describeEvaluation(evaluation: Evaluation | null): string {
  if (!evaluation) return "The engine has not given one.";
  const { points, exact } = evaluation;
  const size = Math.abs(points);
  const leader = sideName(points > 0 ? "first" : "second");
  if (exact) return describePerfectPlay(points);
  return points === 0
    ? "The game looks even."
    : `${leader} seems to be ahead by about ${size}.`;
}

/** How the game ends with this final margin if nobody makes a mistake. */
function describePerfectPlay(margin: number): string {
  if (margin === 0) return "With best play, the game is a draw.";
  const winner = sideName(margin > 0 ? "first" : "second");
  return `With best play, ${winner} wins by ${Math.abs(margin)}.`;
}

/** What the numbers on the board mean. */
function describeAnalysis(game: GameState, analysis: Analysis): string {
  if (analysis.kind === "solving") {
    return "Solving the game. This can take about ten seconds, but only once.";
  }
  const mover = sideName(game.to_move);
  return `${describePerfectPlay(analysis.margin)} Each number is how many points ${mover} wins by after that move, if both sides then play perfectly. A minus means that ${mover} loses. The best moves are green.`;
}

/** A sentence about the move just made, or nothing if a human placed a piece. */
function describeLastMove(game: GameState): string {
  const move = game.moves.at(-1);
  const side = otherSide(game.to_move);
  if (move === "pass") {
    return `${describeSide(game, side)} has no legal square and passes. `;
  }
  if (move === undefined || game.players[side] === "human") return "";
  return `${describeSide(game, side)} played ${move}. `;
}

/** `X`, or `X (greedy)` if an engine plays that side. */
function describeSide({ players }: GameState, side: Side): string {
  const player = players[side];
  return player === "human" ? sideName(side) : `${sideName(side)} (${player.engine})`;
}

function otherSide(side: Side): Side {
  return side === "first" ? "second" : "first";
}

/** The pieces each side has, with the komi if there is any. */
function Score({ game }: { game: GameState }) {
  const { pieces, komi } = game;
  const sign = komi < 0 ? "−" : "+";
  return (
    <p className="score">
      X {pieces.first.length}, O {pieces.second.length}
      {komi !== 0 && ` ${sign} ${Math.abs(komi)} komi`}
    </p>
  );
}
