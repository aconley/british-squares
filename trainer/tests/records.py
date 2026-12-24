"""Self-play records for the tests, made without the Rust program."""

import numpy as np

from bsq_trainer.self_play_examples import Records

FIELDS = [
    ("own_pieces", "<u4"),
    ("opponent_pieces", "<u4"),
    ("own_open", "<u4"),
    ("opponent_open", "<u4"),
    ("komi", "i1"),
    ("policy", "<f4", (25,)),
    ("own_pieces_at_end", "<u4"),
    ("opponent_pieces_at_end", "<u4"),
]


def bits(*squares: int) -> int:
    return sum(1 << square for square in squares)


def one_record(komi: int = 0) -> Records:
    """The player to move has a1 (0) and the opponent e2 (9).

    The search liked b1 (1) and c4 (17), and at the end the player to move also has
    those two.
    """
    policy = np.zeros(25)
    policy[[1, 17]] = [0.25, 0.75]
    record = (
        bits(0),
        bits(9),
        bits(1, 17, 24),
        bits(3, 17),
        komi,
        policy,
        bits(0, 1, 17),
        bits(9),
    )
    return np.array([record], dtype=FIELDS)
