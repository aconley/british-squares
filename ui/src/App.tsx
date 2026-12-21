import { useEffect } from "react";
import { Board } from "./Board";
import type { GameState, Side, Variant } from "./messages";
import { sideName, VARIANT_NAMES } from "./names";
import { useServer } from "./useServer";

export function App() {
  const { status, welcome, game, error, send, reconnect } = useServer();

  // Start a game as soon as the server is ready.
  useEffect(() => {
    const defaultVariant = welcome?.variants[0];
    if (defaultVariant && !game) send(newGame(defaultVariant));
  }, [welcome, game, send]);

  return (
    <main>
      <h1>{VARIANT_NAMES[game?.topology ?? "plane"]}</h1>
      <nav aria-label="New game">
        {welcome?.variants.map((variant) => (
          <button
            type="button"
            key={variant.topology}
            disabled={status !== "open"}
            onClick={() => send(newGame(variant))}
          >
            New {VARIANT_NAMES[variant.topology]} game
          </button>
        ))}
      </nav>
      {game && (
        <>
          <p className="status" role="status">
            {describeStatus(game)}
          </p>
          <Board
            game={game}
            onPlay={
              status === "open" ? (square) => send({ type: "play", square }) : undefined
            }
          />
          <Score game={game} />
        </>
      )}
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
    </main>
  );
}

/** A game of `variant` between two people at this browser. */
function newGame({ topology, default_komi }: Variant) {
  return {
    type: "new_game",
    topology,
    komi: default_komi,
    first: "human",
    second: "human",
  } as const;
}

function describeStatus({ status, to_move, moves, margin }: GameState): string {
  const mover = sideName(to_move);
  const opponent = sideName(otherSide(to_move));
  switch (status.kind) {
    case "human_turn":
      return moves.at(-1) === "pass"
        ? `${opponent} has no legal square and passes. ${mover} to move.`
        : `${mover} to move.`;
    case "engine_turn":
      return `${mover} is thinking…`;
    case "finished":
      return status.winner
        ? `${sideName(status.winner)} wins by ${Math.abs(margin)}.`
        : "The game is a draw.";
    case "engine_resigned":
      return `${mover} resigned. ${opponent} wins.`;
    case "engine_failed":
      return `${mover}'s engine failed: ${status.reason}.`;
  }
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
