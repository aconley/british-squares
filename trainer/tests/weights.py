"""Random weights for tests."""

import torch

from bsq_trainer.net import BoardNet


def fill_empty_weights(net: BoardNet) -> None:
    """Gives random values to weights that start at zero.

    The blocks of a new transformer change nothing, so they would go untested.
    """
    for weights in net.parameters():
        if not weights.any():
            torch.nn.init.normal_(weights, std=0.5)
