"""Turns the positions from self-play into examples for the net to learn from.

The positions with perfect play, for the setting `teacher`, have the same form.

The Rust program writes each position once, with sets of squares packed into
integers; `write_records` in `crates/bsq-az/src/record.rs` describes the file. This
unpacks them, and works out from the final board what the net should have said.

It also shows the net each position turned or mirrored at random. That changes
nothing about who wins, so one position teaches the net about 8 on the flat board.
With joined edges the board can be shifted too, which makes 200.
"""

from collections.abc import Iterable
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
import torch
from torch import Tensor

from bsq_trainer.net import BOARD_SIZE, SQUARE_COUNT, RulesPreset

Records = npt.NDArray[np.void]
"""Positions from self-play: an array with the fields that `write_records` in Rust
describes."""


class Examples(NamedTuple):
    """A batch of positions, and what the net should say about them.

    The classes are numbers from 0, in the order that `net.py` gives.
    """

    planes: Tensor
    """What the net sees: shape (batch, 5, 5, 5)."""
    policy: Tensor
    """The share of the search that went to each square: shape (batch, 25). In perfect
    play, the correct squares have equal shares."""
    result: Tensor
    """Win, draw or loss: shape (batch,)."""
    score: Tensor
    """The class of the final margin: shape (batch,)."""
    ownership: Tensor
    """The class of the owner of each square: shape (batch, 5, 5)."""


def load_records(files: Iterable[Path]) -> Records:
    """Reads all positions from the given self-play files."""
    return np.concatenate([np.load(file) for file in files])


def symmetries(rules: RulesPreset) -> npt.NDArray[np.int64]:
    """The ways to move a board that leave the game the same.

    Each row is one of them, and says for each square of the moved board which square
    of the original it shows.
    """
    board = np.arange(SQUARE_COUNT).reshape(BOARD_SIZE, BOARD_SIZE)
    turned = [np.rot90(side, turns) for side in (board, board.T) for turns in range(4)]
    if rules is RulesPreset.SQUARES:
        moved = turned
    else:
        moved = [
            np.roll(side, (rows, columns), axis=(0, 1))
            for side in turned
            for rows in range(BOARD_SIZE)
            for columns in range(BOARD_SIZE)
        ]
    return np.stack(moved).reshape(-1, SQUARE_COUNT)


def make_examples(records: Records, views: npt.NDArray[np.int64]) -> Examples:
    """Unpacks `records`, showing each through its row of `views`.

    Args:
        records: The positions.
        views: A symmetry for each position, as in `symmetries`.
    """

    def squares(field: str) -> npt.NDArray[Any]:
        """A set of squares as ones and zeros, moved by the symmetry."""
        bits = (records[field][:, None] >> np.arange(SQUARE_COUNT, dtype=np.uint32)) & 1
        return np.take_along_axis(bits, views, axis=1)

    batch = len(records)
    komi = records["komi"].astype(np.int64)
    planes = np.stack(
        [
            squares("own_pieces"),
            squares("opponent_pieces"),
            squares("own_open"),
            squares("opponent_open"),
            np.broadcast_to(komi[:, None], (batch, SQUARE_COUNT)),
        ],
        axis=1,
    )
    own = squares("own_pieces_at_end").astype(np.int64)
    opponent = squares("opponent_pieces_at_end").astype(np.int64)
    margin = (own - opponent).sum(axis=1)
    boards = (BOARD_SIZE, BOARD_SIZE)
    return Examples(
        planes=torch.from_numpy(planes.astype(np.float32).reshape(batch, -1, *boards)),
        policy=torch.from_numpy(np.take_along_axis(records["policy"], views, axis=1)),
        # A positive margin after komi is a win, which is class 0.
        result=torch.from_numpy(1 - np.sign(margin + komi)),
        # The classes start at a margin of -25.
        score=torch.from_numpy(margin + SQUARE_COUNT),
        # The player to move is class 0, the opponent 1, and nobody 2.
        ownership=torch.from_numpy((2 - 2 * own - opponent).reshape(batch, *boards)),
    )
