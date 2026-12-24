"""The neural net that judges positions for the tree search.

The net sees the board as five 5x5 planes of numbers, the way a picture has a
plane for each color. Layers of small filters turn them into features of each
square, and four small outputs, called heads, read their answers off those
features:

- **policy**: how promising a placement on each square looks;
- **result**: whether the player to move will win, draw or lose;
- **score**: by how many squares they will win or lose, before komi;
- **ownership**: who will hold each square at the end.

Play needs only the first two. The other two exist to teach: the game's result is
a single answer for the whole board, while the final board says which squares were
won and lost. A net that has to predict it learns features that help the result
too.

Everything is from the point of view of the player to move, so there is no input
for whose turn it is.
"""

from enum import StrEnum
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional

BOARD_SIZE = 5
SQUARE_COUNT = BOARD_SIZE * BOARD_SIZE

INPUT_PLANES = 5
"""The planes that `NetInput::planes` in the Rust crate `bsq-az` writes, in this order:
own pieces, opponent's pieces, squares open to the player to move, squares open to
the opponent, and the komi for the player to move on every square."""

KOMI_PLANE = 4
KOMI_SCALE = 5.0
"""The komi is divided by this, to bring it to about the size of the other planes,
which hold zeros and ones."""

RESULTS = 3
"""Win, draw and loss, in this order."""

MARGINS = 2 * SQUARE_COUNT + 1
"""The final margins from -25 to 25, in this order."""

OWNERS = 3
"""The player to move, the opponent, and nobody, in this order."""


class RulesPreset(StrEnum):
    """The variants, named as on the command line of the Rust programs."""

    SQUARES = "squares"
    DONUTS = "donuts"


class NetOutput(NamedTuple):
    """The answers for a batch of positions.

    All are logits: a softmax over the last dimension turns them into
    probabilities. For ownership it is dimension 1.
    """

    policy: Tensor
    """Shape (batch, 25), in the order of `Square::index`: a1, b1, ... e5. The net
    also gives illegal placements a number, which has to be left out."""
    result: Tensor
    """Shape (batch, 3)."""
    score: Tensor
    """Shape (batch, 51)."""
    ownership: Tensor
    """Shape (batch, 3, 5, 5)."""


class BoardNet(nn.Module):
    """A small residual net for one variant.

    The variants need separate nets, because the edges of the Donuts board are
    joined. The filters there wrap around the edges, exactly like the rules do, so
    a shifted position gets the shifted features.
    """

    def __init__(self, rules: RulesPreset, channels: int = 64, blocks: int = 6) -> None:
        """Creates a net with random weights.

        Args:
            rules: The variant to play.
            channels: How many features the net keeps for each square.
            blocks: How many residual blocks it has, with two layers each.
        """
        super().__init__()
        self.rules = rules
        self.trunk = nn.Sequential(
            _neighborhood_layer(rules, INPUT_PLANES, channels),
            nn.BatchNorm2d(channels),
            # Learned a little better than ReLU on positions with known results, and
            # runs about as fast.
            nn.SiLU(),
            *(_ResidualBlock(rules, channels) for _ in range(blocks)),
        )
        self.policy = nn.Sequential(nn.Conv2d(channels, 1, kernel_size=1), nn.Flatten())
        self.ownership = nn.Conv2d(channels, OWNERS, kernel_size=1)
        # The result and the score depend on the whole board, so they share a layer
        # that sees all of it.
        self.summary = nn.Sequential(
            nn.Flatten(), nn.Linear(channels * SQUARE_COUNT, channels), nn.SiLU()
        )
        self.result = nn.Linear(channels, RESULTS)
        self.score = nn.Linear(channels, MARGINS)

        scale = torch.ones(INPUT_PLANES, 1, 1)
        scale[KOMI_PLANE] = 1 / KOMI_SCALE
        self.register_buffer("input_scale", scale, persistent=False)
        self.input_scale: Tensor

    def forward(self, planes: Tensor) -> NetOutput:
        """Judges a batch of positions, given as planes of shape (batch, 5, 5, 5)."""
        features = self.trunk(planes * self.input_scale)
        summary = self.summary(features)
        return NetOutput(
            policy=self.policy(features),
            result=self.result(summary),
            score=self.score(summary),
            ownership=self.ownership(features),
        )


class _ResidualBlock(nn.Module):
    """Two layers that compute a change to their input, instead of a new value.

    Each block only has to learn what to add to what is already known, which makes a
    deep net much easier to train.
    """

    def __init__(self, rules: RulesPreset, channels: int) -> None:
        super().__init__()
        self.change = nn.Sequential(
            _neighborhood_layer(rules, channels, channels),
            nn.BatchNorm2d(channels),
            nn.SiLU(),
            _neighborhood_layer(rules, channels, channels),
            nn.BatchNorm2d(channels),
        )

    def forward(self, features: Tensor) -> Tensor:
        return functional.silu(features + self.change(features))


def _neighborhood_layer(rules: RulesPreset, inputs: int, outputs: int) -> nn.Conv2d:
    """A layer in which each square sees itself and the eight squares around it."""
    # The batch normalization that follows adds its own bias.
    if rules is RulesPreset.DONUTS:
        return _WrappingConv2d(inputs, outputs, kernel_size=3, bias=False)
    # Beyond the edge there is nothing.
    return nn.Conv2d(inputs, outputs, kernel_size=3, padding=1, bias=False)


class _WrappingConv2d(nn.Conv2d):
    """A layer of 3x3 filters for a board whose opposite edges are joined.

    PyTorch can do this itself, with `padding_mode="circular"`. But ONNX Runtime
    pads on a single processor core, which makes the whole net about half as fast.
    """

    def forward(self, features: Tensor) -> Tensor:
        # Surround the board with a copy of the opposite edges, which makes it 7x7,
        # by looking up for each of the 49 squares which of the 25 it shows.
        around = torch.arange(-1, BOARD_SIZE + 1, device=features.device) % BOARD_SIZE
        squares = (around[:, None] * BOARD_SIZE + around).flatten()
        size = BOARD_SIZE + 2
        wrapped = features.flatten(2).index_select(2, squares)
        return super().forward(wrapped.reshape(-1, self.in_channels, size, size))
