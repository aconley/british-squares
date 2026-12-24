"""Trains the net on positions from self-play.

The net learns to give the answers that it should have given: the moves that the
search preferred, and how the game ended. For each of its four outputs, the loss is
the cross-entropy, which is lowest when the net's probabilities match the examples.
"""

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional

from bsq_trainer.net import BoardNet, NetOutput
from bsq_trainer.self_play_examples import Examples, Records, make_examples, symmetries

OWN_OPEN_PLANE = 2


@dataclass(frozen=True)
class LossWeights:
    """How much the outputs count that only exist to teach.

    The policy and the result count 1 each. A weight of 0 turns an output off, to
    find out what it is good for.
    """

    score: float = 0.3
    ownership: float = 0.3


@dataclass(frozen=True)
class Losses:
    """The loss of each output, averaged over the positions."""

    policy: float
    result: float
    score: float
    ownership: float


def train(
    net: BoardNet,
    optimizer: torch.optim.Optimizer,
    records: Records,
    steps: int,
    batch_size: int,
    weights: LossWeights,
    rng: np.random.Generator,
) -> Losses:
    """Improves `net` in `steps` steps, each on `batch_size` random positions.

    Returns the average losses along the way.
    """
    net.train()
    device = net.input_scale.device
    all_views = symmetries(net.rules)
    totals = torch.zeros(4, device=device)
    for _ in range(steps):
        batch = records[rng.integers(len(records), size=batch_size)]
        views = all_views[rng.integers(len(all_views), size=batch_size)]
        examples = Examples(*(part.to(device) for part in make_examples(batch, views)))
        losses = _losses(net(examples.planes), examples)
        policy, result, score, ownership = losses
        loss = policy + result + weights.score * score + weights.ownership * ownership
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        totals += losses.detach()
    return Losses(*(totals / steps).tolist())


def _losses(output: NetOutput, examples: Examples) -> Tensor:
    """The losses for the policy, the result, the score and the ownership."""
    # Only legal placements take part in the softmax, as when the net is used.
    illegal = examples.planes[:, OWN_OPEN_PLANE].flatten(1) == 0
    policy = output.policy.masked_fill(illegal, -1e9)
    return torch.stack(
        [
            functional.cross_entropy(policy, examples.policy),
            functional.cross_entropy(output.result, examples.result),
            functional.cross_entropy(output.score, examples.score),
            functional.cross_entropy(output.ownership, examples.ownership),
        ]
    )
