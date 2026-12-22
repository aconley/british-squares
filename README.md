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

## Perfect play

`bsq-oracle` solves either variant completely. The first player wins both by 2, which is why the second player gets a komi of 2.

```sh
cargo run --release -p bsq-oracle -- solve --rules donuts --out target/donuts.table
cargo run --release -p bsq-oracle -- query --table target/donuts.table a1 b2
```

`query` shows the position after the given moves, its result under perfect play, and the result of each move from there.

The `perfect` engine plays from the same solution and never gives a point away. Choose it in the browser, or as an opponent in the terminal with `cargo run --release -p bsq-referee -- play --opponent perfect`. It solves the game itself when the first game starts, which takes about ten seconds for British Squares.
