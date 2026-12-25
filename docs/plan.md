# British Squares implementation plan

Written 2026-12-20. Source of truth for scope; update it when plans change.

## Overview

We build a Rust engine for British Squares and its torus variant, British Donuts, in six stages. It starts as a live alpha-beta searcher and ends as an AlphaZero-style self-play agent, with a separate TypeScript UI. It is a learning project on the 5x5 board only.

- The 5x5 game has about 8.66 million distinct positions once symmetry is removed, and it is solved as a first-player win by 2 ([solver write-up](https://nullprogram.com/blog/2020/10/19/)).
- So we can build a perfect **oracle** (a full memoized solve). It tests and grades players, shows what each move is worth, and is also offered as a separate `perfect` player. The engines we build and train never use it, except for one experiment (commit 33).
- The classical engine searches live on every move: alpha-beta with a transposition table that is rebuilt each game.
- The AlphaZero agent trains in PyTorch and plays in Rust on CPU, Apple CoreML or CUDA.

## Game rules and variants

Both variants share one rules engine. Only adjacency, symmetry and the first-move rule differ, and they are set by a rules config.

| Rule | British Squares (plane) | British Donuts (torus) |
| --- | --- | --- |
| Board | 5x5 | 5x5, edges wrap around |
| Placement | Not orthogonally next to an opponent's piece; diagonal is fine | Same, with wrap-around neighbours |
| First move | Not the center | No restriction (every square is equivalent) |
| Passing and end | A player with no legal move passes; the game ends when neither can move | Same |
| Score | First player's pieces minus second player's, minus komi | Same |
| Komi | Variable, default +2 to the second player (perfect play is a draw) | Same: the oracle shows that perfect play is a draw here too |
| Symmetries | 8 (rotations and reflections) | 200 (25 shifts x 8) |
| Outcome | Win, draw or loss | Same |

The config is `Rules { topology: Plane | Torus, komi: i8 }`. The center rule follows from the topology (`Rules::center_first_move_forbidden()`): on for the plane, off for the torus. Integer komi allows draws, and a half-point komi could be added later if needed.

## Architecture and workspace layout

One Cargo workspace holds the rules core, the players and the tools. Every player talks to the outside through the same protocol, and the UI and the trainer live outside Rust.

Dependency sketch: web UI -> server (JSON over a WebSocket); server and referee -> players, either built in or an engine (protocol); engine uses search and az; az <-> trainer (games out, ONNX net in); oracle grades via referee; az, search and oracle all depend on core.

The engine binary loads the alpha-beta search, the AlphaZero player or the perfect player. The perfect player is the only one that looks moves up in the oracle: alpha-beta and AlphaZero must find theirs without it. Apart from the experiment in commit 33, the oracle only grades them.

| Part | Kind | Language | Role |
| --- | --- | --- | --- |
| `core` | library | Rust | Rules, bitboards, move generation, symmetries and canonical form, rules config. No dependencies. |
| `search` | library | Rust | Live alpha-beta: transposition table, move ordering, iterative deepening, heuristic evaluation |
| `oracle` | library and CLI | Rust | Full memoized solve and tablebase, for tests, grading, the perfect player and the analysis view |
| `az` | library | Rust | MCTS, self-play, ONNX inference through `ort` |
| `engine` | binary | Rust | Speaks the protocol and wraps any player |
| `referee` | binary | Rust | Runs matches, logs games, rates players, grades against the oracle |
| `server` | binary | Rust | Runs games for the web UI over a WebSocket: owns the game and runs the engines, built in or as subprocesses |
| `trainer` | package | Python | PyTorch training, ONNX export |
| `ui` | web app | TypeScript | Board, game setup, analysis view |

Crate names carry a `bsq-` prefix (`core` is `bsq-core`, and so on).

## Engine protocol

Engines speak a line-based text protocol, modelled on GTP (Go) and UCI (chess), over stdin/stdout. Inside Rust, every player (built in, an engine subprocess, or the human at the terminal) implements the `Player` trait, whose methods can fail or resign, so the referee drives them all the same way.

Squares are named `a1` to `e5` (columns a to e, rows 1 to 5), plus `pass`.

| Command | Reply | Purpose |
| --- | --- | --- |
| `protocol 1` | `protocol 1` or `error version` | Version handshake |
| `rules topology=plane komi=2` | `ok` | Set the variant (`plane` or `torus`) and komi, and start a new empty game; the center rule follows from the topology. Before any `rules`, British Squares (plane, komi 2) is in force |
| `newgame` | `ok` | Empty board |
| `position moves c2 b4 ...` | `ok` | Set a position from a move list (may be empty) |
| `play d4` / `play pass` | `ok`, `error illegal` or `error game-over` | Apply one move |
| `choose`, `choose movetime 500`, `choose depth 8` (or both) | `info ...` lines, then `bestmove d2`, or `resign` (or `error game-over`, or `error failed` if the player broke down) | Search and choose a move; the move is not played, the controller sends it back as `play` |
| `eval` | `score +2 exact`, `score +0.7 est` or `error unsupported` | Report the engine's evaluation, from the first player's point of view |
| `legal` | `legal a1 a2 ...` | List legal moves |
| `show` | `board ...` lines, then `ok` | Board as text, for debugging |
| `quit` | none | Exit |

Every command gets zero or more progress lines (`info`, `board`) and one terminal line (`ok`, `error <kind> [detail]`, `protocol`, `bestmove`, `resign`, `score` or `legal`), so a reader always knows when a reply has ended. Blank lines are ignored and get no reply. The full syntax is the module documentation of `bsq-protocol`.

Messages carry a version handshake so a controller and an engine can change separately. The web UI does not use this protocol: it exchanges whole-game JSON messages with the server, specified in the `message` module of `bsq-server`.

## Staged milestones

Six stages, each ending with something we can run or measure. Both variants go through every stage together.

1. **Rules core.** Bitboards (one 25-bit mask per player plus side to move), legal move masks for plane and torus, passing and game end, the 8 and 200 symmetries with a canonical form, and the rules config.
   - Done when: unit tests pass, and plane counts match the write-up: 4,233,789,642,926,592 playouts, 8,659,987 canonical states, 6,955 terminal states.
2. **Protocol, referee, simple players and the UI.** Engine binary that speaks the protocol, a referee that runs and logs matches, and random, greedy and terminal human players.
   - Done when: a human can play a full game against greedy in the terminal and in the browser. The TypeScript UI (commits 10 to 12) ships here.
3. **Oracle.** Full memoized solve for any variant and komi, written to disk as a tablebase. Tests, grading and the perfect player use it. Tablebases are generated by whoever needs them, not kept in the repository: solving takes seconds, and the British Squares file is 66 MiB.
   - Done when: it reproduces +2 and the opening-move grid from the write-up, and reports the value of Donuts, which sets the Donuts default komi.
4. **Live alpha-beta engine.** Negamax with alpha-beta, a transposition table kept for one game and keyed on the canonical board, move ordering, iterative deepening with time and depth limits, and a heuristic evaluation (for example, squares only one side can still use) for cut-off nodes.
   - Done when: at full depth it agrees with the oracle on sampled positions, and depth limits give clear difficulty levels.
5. **Evaluation harness.** Engine-vs-engine matches with ratings, plus grading against the oracle (blunder rate, average points lost per move). The TypeScript UI already exists by this point (stage 2).
   - Done when: we have a table of each player's strength, graded against the oracle.
6. **AlphaZero.** Self-play, training and play, described in the next section.
   - Done when: the net, with search, plays near-perfectly by oracle grading on both variants, on a laptop CPU.

## Commit plan

The work splits into 34 commits. Each one is a single logical change, and most land at 200 to 400 lines of code, not counting tests. A few are smaller where nothing else belongs with them. Line counts are estimates. Every commit adds its own tests and leaves the build green.

| # | Stage | Commit | What it contains | Est. lines |
| --- | --- | --- | --- | --- |
| 1 | Core | Workspace and board types | Cargo workspace, CI (fmt, clippy, test), `Square` and `Bitboard` types, `a1` to `e5` parsing and printing, board display | 200 |
| 2 | Core | Rules and move generation | `Rules` config, plane adjacency, legal move masks, place and pass, game end, scoring with komi, center rule | 300 |
| 3 | Core | Plane symmetries | The 8 rotations and reflections, each defined square by square from three reflections and cached as per-row lookup tables; canonical form as the smallest image (the symmetries stay private until another crate needs them) | 200 |
| 4 | Core | Torus topology | Wrap-around adjacency, the 25 shifts combined with the 8 symmetries, torus canonical form | 200 |
| 5 | Players | Game record and simple players | `Game` (history, undo, result), `Player` trait, random and greedy players | 250 |
| 6 | Players | Protocol messages | Command and reply types, parsing and printing, version handshake, error replies | 300 |
| 7 | Players | Engine binary | Stdin/stdout protocol loop that wraps any `Player`, options for choosing the player | 200 |
| 8 | Players | Referee | Matches between in-process or subprocess players, legality checks, game logs as JSON lines, CLI | 350 |
| 9 | Players | Terminal human player | Board drawn in the terminal, move entry, play against any engine | 250 |
| 10 | UI | WebSocket server | Owns the game and runs the engines for each connection; JSON actions in, whole game states out | 300 |
| 11 | UI | Board app | TypeScript app (React, Vite), served by the server, board for plane and torus, human vs human through the server | 350 |
| 12 | UI | Game setup and history | Choose human or engine for each side, komi and variant, move list, undo; a slower pace for engine moves that do not follow a human's | 350 |
| 13 | Oracle | Benchmarks and faster canonical form | Criterion benchmarks for move generation and `canonical` on both variants; cheaper canonicalization (both boards reflected together in one integer, torus shifts limited to those that center one of a few anchor pieces); expose which symmetry `canonical` chose, which the transposition table and training data need | 300 |
| 14 | Oracle | Exact solver | Open-addressing hash table, memoized exact-margin solve, playout and state counts (checked against the write-up) | 300 |
| 15 | Oracle | Tablebase and oracle CLI | Tablebase file format, solve and query commands, opening grid, Donuts default komi of +2 from its value | 300 |
| 16 | Oracle | Perfect player | A `perfect` player for the engine, the referee and the browser UI, chosen explicitly; solves the variant when a game starts; among equally good moves prefers those after which most replies are mistakes, then picks at random from a seed | 200 |
| 17 | Alpha-beta | Alpha-beta search | Fixed-depth negamax with alpha-beta that takes any `Heuristic`, tested with made-up ones; exact scores once neither side can affect the other; a piece count as the first heuristic | 250 |
| 18 | Alpha-beta | Square-control heuristic | A `Heuristic` that counts safe squares, other open squares and the turn, with weights fitted to the oracle | 100 |
| 19 | Alpha-beta | Transposition table and move ordering | Table of bounds keyed on the canonical board, where the newest entry wins; best move from the table first, then by the heuristic. A full search from the empty board turns out to take only milliseconds | 300 |
| 20 | Alpha-beta | Iterative deepening and time control | Deepening loop, time and depth limits, `info` lines, and `easy`, `medium` and `hard` players for the engine, the referee and the browser UI, which differ in how far ahead they look (1 ply, 5 plies, no limit); the UI shows how the engine expects the game to end | 300 |
| 21 | UI | Control view | A checkbox that colors the empty squares where only one side can still place; the server works them out | 80 |
| 22 | Evaluation | Grading and ratings | Grading against the oracle (blunder rate, points lost per move), round-robin tournaments, Elo table | 300 |
| 23 | AlphaZero | Encoding and records | What the net sees of a position (including komi), and the file of training records that self-play writes and the trainer reads | 150 |
| 24 | AlphaZero | MCTS | PUCT search behind an `Evaluator` trait, with a uniform evaluator for tests | 350 |
| 25 | AlphaZero | Net and its export | Python package, residual net with circular padding for the torus, four heads, ONNX export | 200 |
| 26 | AlphaZero | Run the net from Rust | `ort` evaluator, batching positions, check that Rust and PyTorch outputs match | 250 |
| 27 | AlphaZero | Self-play | Many games side by side on one thread that share batches for the net, noise at the root, sampled openings, random komi, writing records | 250 |
| 28 | AlphaZero | Training | Examples from the self-play files, turned by random symmetries; losses for the four outputs | 200 |
| 29 | AlphaZero | Training loop | Rounds of play, train, export and grade against the oracle, with settings for the experiments, that can be interrupted | 350 |
| 30 | AlphaZero | Training on a rented GPU | Self-play and grading on an NVIDIA GPU, and a script that runs the training at Modal | 150 |
| 31 | AlphaZero | Transformer | A second design for the net, chosen in the settings of a run | 150 |
| 32 | AlphaZero | AlphaZero player | MCTS player in the engine binary, which the UI and the referee run as a program with the net to use | 200 |
| 33 | AlphaZero | Learning from perfect play | An experiment: solved positions in place of self-play as a teacher, chosen in the settings of a run | 200 |
| 34 | UI | Analysis view | Oracle value for every legal move, shown on the board | 300 |

## AlphaZero design

The agent is MCTS guided by a small convolutional net, trained by self-play. Each variant gets its own net. Self-play and play run in Rust, and training runs in PyTorch.

**Net.** A small residual CNN on the 5x5 board. Donuts uses circular padding, so the convolutions wrap exactly like the torus. As an experiment, a transformer can take the place of the convolutions. Its attention learns weights for the relative places of two squares, which also wrap on the torus.

- Inputs: own pieces, opponent pieces, squares each side may still use, and a constant plane holding komi.
- Policy head: 25 outputs, one for each square, illegal moves masked out. A pass needs none, because a player passes only when it has no other move.
- Value head: win/draw/loss probabilities. MCTS uses this.
- Ownership head (auxiliary): for each square, the chance that each player holds it at the end of the game, or nobody does. It gives 25 training signals per position instead of one, and the score is just the number of squares each side holds.
- Score head (auxiliary): a probability distribution over the final margin before komi, about 51 bins. It gives a denser training signal, and W/D/L at any komi can be read from it. With margin and komi both counted for the player to move, P(win) = P(margin + komi > 0).

**Handling variable komi.** A net trained at one komi is miscalibrated at another, because it learned "win probability given +2". The fix, as in KataGo, is to make komi an input and draw it from a range around the fair value (about ±4) in each self-play game. The policy then learns how to play when it needs a bigger or smaller margin.

**Training loop.** Rust self-play writes games to disk, the PyTorch trainer reads a window of recent games and exports a new net, which plays the next games. As in AlphaZero, the new net does not have to beat the old one first: that would take as long as playing the games to learn from, and grading against the oracle shows if something goes wrong. Each position is stored once. The trainer's data loader turns it by a random one of the 8 (plane) or 200 (torus) symmetries each time it is used.

**Inference.** The net is exported to ONNX and run in Rust with ONNX Runtime (`ort`). The library comes from the `onnxruntime` Python package, so nothing is downloaded while Rust builds. It runs on the CPU at first; Apple CoreML and CUDA can follow if they turn out to be faster. A 5x5 net is small enough that CPU play on a laptop should be fine. The best net for each variant is kept in the repository, in `nets/`.

**Experiments.** Every run is graded against the oracle, at several komi values.

- Baseline: fixed komi, no score head.
- Then: komi input with random komi, plus the score head.
- Then: the ownership head, to see how much it speeds up learning.
- Compare: a deeper search in self-play, larger nets, and a transformer with as many weights as a convolutional net.
- Compare: a net that learns from perfect play instead of self-play, to see how much faster it learns and how far it gets. The positions for the grade are left out of its training data, apart from the first two moves of a game.
- Compare: accuracy at the training komi and at other komi values.
- Compare: the net alone against the net with 50, 200 and 800 simulations, to see how much the search adds on such a small board.

## UI

A TypeScript web app (React, built with Vite, board drawn in SVG) connects over a WebSocket to a small local server. The server owns the game: the browser sends actions and draws the whole state that comes back, so the rules exist only in Rust. Engines run natively in the server or as subprocesses, so neural-net inference stays native and fast.

- First version (stage 2): a board for either variant, setting up a game (human or engine on each side, komi), and move history with undo.
- With the alpha-beta engine (commit 20): engine level and an evaluation display.
- Control view (commit 21): a checkbox that shows which side controls each empty square.
- Analysis view (commit 34): a checkbox that shows the oracle's value for every legal move, for learning and debugging. The server solves the game when this is first turned on.
- Possible later: a Mac desktop app with Tauri, or the alpha-beta engine compiled to WASM so the page runs with no server.

## Open items

- Repository: aconley/british-squares (private, MIT), developed with jj, one PR per planned commit.
- Heuristic evaluation for the alpha-beta engine: start simple and tune it in stage 5.
- Komi range for self-play: ±4 around the fair value is a starting guess.
- GPU for training: rented by the second at Modal, because self-play spends over 94% of its time in the net. NVIDIA only: ONNX Runtime does not run on TPUs. The Python tools and packages are managed with `uv`.
