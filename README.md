# British Squares

British Squares engine in Rust: rules core, live alpha-beta search, and AlphaZero-style self-play. Includes the torus variant British Donuts.

## Play in the browser

With Rust and a current [Node.js](https://nodejs.org) (22 or 24) installed:

```sh
(cd ui && npm ci && npm run build)
cargo run --release -p bsq-server
```

Then open <http://localhost:8080>. While working on the page, leave the server running and use `npm run dev` in `ui/`, which reloads as you edit.
