# British Squares

British Squares engine in Rust: rules core, live alpha-beta search, and AlphaZero-style self-play. Includes the torus variant British Donuts.

## Play in the browser

With Rust and a current [Node.js](https://nodejs.org) (24 or later, with npm 11.10 or later) installed:

```sh
npm --prefix ui ci
npm --prefix ui run build
cargo run --release -p bsq-server
```

Then open <http://localhost:8080>. To play against another program that speaks the engine protocol, offer it to the page with `cargo run --release -p bsq-server -- --engine "NAME=cmd:<command line>"`; `--help` lists the other options.

While working on the page, leave the server running and use `npm run dev` in `ui/`, which reloads as you edit.

## Engines

`easy`, `medium` and `hard` search for their moves while you play, looking one move ahead, five moves (counting both sides'), and as far as the time allows. `hard` usually sees to the end of the game, so it plays perfectly. The page can show how the engine expects the game to end: open "Engine's evaluation" below the board.

Tick "Show who controls each square" below the board to color the empty squares where only one side can still place: blue for X, and red for O.

`greedy` leaves you as few legal squares as it can, `random` plays anything, and `perfect` looks its moves up in the solved game. Every engine can also be played in the terminal, for example with `cargo run --release -p bsq-referee -- play --opponent medium`.

## Comparing engines

`bsq-referee tournament` plays every engine against every other, rates them, and grades their moves against perfect play:

```sh
cargo run --release -p bsq-referee -- tournament random greedy easy medium hard perfect
```

On British Squares, with 100 games between every two engines, this takes about half a minute and prints:

```text
player       Elo   wins  draws  losses  mistakes  points lost/move
perfect:5   +315    304    196       0      0.0%             0.000
hard:4      +267    250    250       0      0.0%             0.000
medium:3    +173    218    201      81      6.4%             0.098
easy:2       +26    147    164     189     10.8%             0.160
greedy:1     -78    130     85     285     18.2%             0.253
random:0    -703      1      4     495     52.0%             0.881
```

A mistake is a move that gives points away compared with perfect play. Elo depends on who else is playing, so compare ratings only within one table. Two engines that never make a mistake can still differ in Elo: `perfect` prefers moves that are hard to answer correctly, so it beats the weaker engines more often than `hard` does.

## Perfect play

`bsq-oracle` solves either variant completely. The first player wins both by 2, which is why the second player gets a komi of 2.

```sh
cargo run --release -p bsq-oracle -- solve --rules donuts --out target/donuts.table
cargo run --release -p bsq-oracle -- query --table target/donuts.table a1 b2
```

`query` shows the position after the given moves, its result under perfect play, and the result of each move from there.

The `perfect` engine plays from the same solution and never gives a point away. Choose it in the browser, or as an opponent in the terminal with `cargo run --release -p bsq-referee -- play --opponent perfect`. It solves the game itself when the first game starts, which takes about ten seconds for British Squares.

## The neural net

An engine that learns by playing against itself is being built. Its net is defined and trained in Python, in `trainer/`, which needs [uv](https://docs.astral.sh/uv/) 0.11 or later. This installs PyTorch and the other packages (over 5 GB on Linux, where they include GPU support), and writes a net with random weights to `trainer/untrained.onnx`:

```sh
uv run --directory trainer python -m bsq_trainer.export --rules squares untrained.onnx
```
