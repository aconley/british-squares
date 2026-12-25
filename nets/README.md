# Trained nets

The last net of the best training run so far for each variant, to play against with the engine `alphazero`. [Playing against a trained net](../README.md#playing-against-a-trained-net) in the main README shows how.

| Net | Variant | Settings of its training run | Rounds | Mistakes, net alone | Mistakes, 100 simulations | Mistakes, 800 simulations |
| --- | --- | --- | --- | --- | --- | --- |
| `squares.onnx` | British Squares | [`squares-more-search.toml`](../trainer/configs/squares-more-search.toml) | 275 | 4.0% | 1.8% | 0.6% |
| `donuts.onnx` | British Donuts | [`donuts-more-search.toml`](../trainer/configs/donuts-more-search.toml) | 200 | 3.1% | 0.1% | 0.05% |

A mistake gives away a win or a draw. The shares are of 2,000 positions from random games, at different komis, in which a move can be such a mistake. `bsq-az grade` measures them with the exact solution. They can't be compared with the tournament table in the main README, which counts every lost point as a mistake. The engine uses 800 simulations unless told otherwise.

Git keeps every version of these files forever, so replace a net only with one that is clearly better, and update the table. Nets from other runs stay in `trainer/runs`, which git ignores.
