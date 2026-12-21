import { cleanup, render, screen, within } from "@testing-library/react";
import { userEvent } from "@testing-library/user-event";
import { act, StrictMode } from "react";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { App } from "./App";
import type { GameState, ServerMessage, Welcome } from "./messages";

/** Stands in for the browser's WebSocket, with the test as the server. */
class FakeSocket extends EventTarget {
  static opened: FakeSocket[] = [];
  sent: unknown[] = [];

  constructor(readonly url: string) {
    super();
    FakeSocket.opened.push(this);
  }

  send(text: string) {
    this.sent.push(JSON.parse(text));
  }

  isClosed = false;

  close() {
    this.isClosed = true;
  }

  receive(message: ServerMessage) {
    const event = new MessageEvent("message", { data: JSON.stringify(message) });
    act(() => void this.dispatchEvent(event));
  }

  drop() {
    act(() => void this.dispatchEvent(new Event("close")));
  }
}

const WELCOME: Welcome = {
  type: "welcome",
  engines: ["greedy"],
  variants: [
    { topology: "plane", default_komi: 2 },
    { topology: "torus", default_komi: 0 },
  ],
};

/** The game after 1. a1 c3, with a shortened `legal` unless overridden. */
function state(changes: Partial<GameState> = {}): GameState {
  return {
    type: "state",
    topology: "plane",
    komi: 2,
    players: { first: "human", second: "human" },
    moves: ["a1", "c3"],
    pieces: { first: ["a1"], second: ["c3"] },
    margin: -2,
    to_move: "first",
    legal: ["b1", "e5"],
    can_undo: true,
    status: { kind: "human_turn" },
    ...changes,
  };
}

/** Renders the app connected to a server that has sent `game`. */
function renderGame(game: GameState): FakeSocket {
  render(<App />);
  const socket = lastSocket();
  socket.receive(WELCOME);
  socket.receive(game);
  return socket;
}

function lastSocket(): FakeSocket {
  const socket = FakeSocket.opened.at(-1);
  if (!socket) throw new Error("the app has not connected");
  return socket;
}

beforeEach(() => {
  FakeSocket.opened = [];
  vi.stubGlobal("WebSocket", FakeSocket);
});

afterEach(cleanup);

test("connecting starts a game of the default variant between two humans", () => {
  render(<App />);
  lastSocket().receive(WELCOME);
  expect(lastSocket().url).toBe(`ws://${location.host}/ws`);
  expect(lastSocket().sent).toEqual([
    { type: "new_game", topology: "plane", komi: 2, first: "human", second: "human" },
  ]);
});

test("a variant's button starts a game with its own komi", async () => {
  const socket = renderGame(state());
  await userEvent.click(screen.getByRole("button", { name: "New British Donuts game" }));
  expect(socket.sent.at(-1)).toMatchObject({ topology: "torus", komi: 0 });
});

test("clicking a legal square plays it", async () => {
  const socket = renderGame(state());
  await userEvent.click(screen.getByRole("button", { name: "Play e5" }));
  expect(socket.sent.at(-1)).toEqual({ type: "play", square: "e5" });
});

test("a legal square can be played from the keyboard", async () => {
  const socket = renderGame(state());
  screen.getByRole("button", { name: "Play b1" }).focus();
  await userEvent.keyboard("{Enter}");
  expect(socket.sent.at(-1)).toEqual({ type: "play", square: "b1" });
});

test("only legal squares can be played", () => {
  renderGame(state());
  const playable = screen.getAllByRole("button", { name: /^Play/ });
  expect(playable.map((square) => square.getAttribute("aria-label"))).toEqual([
    "Play b1",
    "Play e5",
  ]);
});

test("each side's pieces are shown on their squares", () => {
  renderGame(state());
  expect(screen.getByRole("img", { name: "a1: X" })).toBeDefined();
  expect(screen.getByRole("img", { name: "c3: O, last move" })).toBeDefined();
  expect(screen.getByRole("img", { name: "c4: empty" })).toBeDefined();
});

test("the plane board has 25 squares, with a1 at the bottom left", () => {
  renderGame(state());
  const board = within(screen.getByRole("group", { name: "Board" }));
  expect(board.getAllByText(/^[a-e][1-5]$/)).toHaveLength(25);
  const a1 = screen.getByRole("img", { name: "a1: X" });
  expect(a1.getAttribute("transform")).toBe("translate(0 400)");
});

test("the torus board repeats each edge square beyond the opposite edge", () => {
  renderGame(state({ topology: "torus" }));
  const board = within(screen.getByRole("group", { name: "Board" }));
  const placesOf = (square: string) =>
    board
      .getAllByText(square)
      .map((label) => label.parentElement?.getAttribute("transform"))
      .sort();
  expect(placesOf("c3")).toEqual(["translate(200 200)"]);
  expect(placesOf("a3")).toEqual(["translate(0 200)", "translate(500 200)"]);
  expect(placesOf("c1")).toEqual(["translate(200 -100)", "translate(200 400)"]);
  expect(placesOf("a1")).toHaveLength(3);
});

test("a torus square drawn more than once is one button", () => {
  renderGame(state({ topology: "torus", legal: ["b1", "e5"] }));
  expect(screen.getAllByRole("button", { name: /^Play/ })).toHaveLength(2);
  expect(screen.getAllByRole("img", { name: /^a1/ })).toHaveLength(1);
});

test("a square keeps the keyboard focus after it is played", async () => {
  const socket = renderGame(state());
  screen.getByRole("button", { name: "Play b1" }).focus();
  await userEvent.keyboard("{Enter}");
  const pieces = { first: ["a1", "b1"], second: ["c3"] };
  socket.receive(state({ moves: ["a1", "c3", "b1"], pieces, legal: ["e5"] }));
  expect(document.activeElement).toBe(
    screen.getByRole("img", { name: "b1: X, last move" }),
  );
});

test.each<[string, Partial<GameState>]>([
  ["X to move.", {}],
  [
    "O has no legal square and passes. X to move.",
    { moves: ["a1", "c3", "e5", "pass"], to_move: "first" },
  ],
  ["O is thinking…", { to_move: "second", status: { kind: "engine_turn" } }],
  ["O wins by 3.", { margin: -3, status: { kind: "finished", winner: "second" } }],
  ["The game is a draw.", { margin: 0, status: { kind: "finished", winner: null } }],
  ["O resigned. X wins.", { to_move: "second", status: { kind: "engine_resigned" } }],
  [
    "O's engine failed: it crashed.",
    { to_move: "second", status: { kind: "engine_failed", reason: "it crashed" } },
  ],
])("the status line says: %s", (text, changes) => {
  renderGame(state(changes));
  expect(screen.getByRole("status").textContent).toBe(text);
});

test.each([
  [2, "X 1, O 1 + 2 komi"],
  [-1, "X 1, O 1 − 1 komi"],
  [0, "X 1, O 1"],
])("with a komi of %i the score is: %s", (komi, text) => {
  renderGame(state({ komi }));
  expect(screen.getByText(text)).toBeDefined();
});

test("an error is shown until the next state", () => {
  const socket = renderGame(state());
  socket.receive({ type: "error", message: "illegal move: c3" });
  expect(screen.getByRole("alert").textContent).toBe("illegal move: c3");
  socket.receive(state());
  expect(screen.queryByRole("alert")).toBeNull();
});

test("nothing can be played after losing the server", () => {
  renderGame(state()).drop();
  expect(screen.queryByRole("button", { name: /^Play/ })).toBeNull();
  const newGame = screen.getByRole<HTMLButtonElement>("button", { name: /Donuts/ });
  expect(newGame.disabled).toBe(true);
});

test("a connection that has been replaced is closed and ignored", () => {
  // StrictMode replaces the first connection at once.
  render(
    <StrictMode>
      <App />
    </StrictMode>,
  );
  const [replaced, current] = FakeSocket.opened;
  expect(FakeSocket.opened).toHaveLength(2);
  expect(replaced?.isClosed).toBe(true);
  current?.receive(WELCOME);
  current?.receive(state());
  replaced?.drop();
  expect(screen.queryByRole("alert")).toBeNull();
  expect(current?.sent).toHaveLength(1);
});

test("after losing the server, reconnecting starts a new game", async () => {
  const lost = renderGame(state());
  lost.drop();
  await userEvent.click(screen.getByRole("button", { name: "Reconnect" }));
  expect(lastSocket()).not.toBe(lost);
  expect(screen.queryByRole("alert")).toBeNull();
  lastSocket().receive(WELCOME);
  expect(lastSocket().sent).toHaveLength(1);
});
