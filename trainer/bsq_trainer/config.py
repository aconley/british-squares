"""The settings of a training run, read from a TOML file.

Each experiment has its own file in `configs/`. A file only has to name the settings
that differ from the defaults below, except for the variant.
"""

import tomllib
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, NonNegativeFloat, PositiveFloat, PositiveInt

from bsq_trainer.net import RulesPreset


class Config(BaseModel):
    """The settings of a run."""

    # Unknown names are errors, so that a misspelled setting is not just ignored.
    model_config = ConfigDict(extra="forbid", frozen=True)

    # The variant to learn.
    rules: RulesPreset

    # The size of the net: how many features it keeps for each square, and how many
    # residual blocks it has.
    channels: PositiveInt = 32
    blocks: PositiveInt = 4

    # How many games to play in each round.
    games: PositiveInt = 500
    # How many of them to play at the same time, which decides how many positions the net
    # judges at once. A graphics card needs many to be fast.
    parallel_games: PositiveInt = 128
    # How many positions to look at for each move.
    simulations: PositiveInt = 100
    # How far the komi of a game may be from 2, up or down. No margin is over 25.
    komi_spread: int = Field(default=4, ge=0, le=25)

    # How many rounds of games to learn from: the latest ones.
    window: PositiveInt = 10
    # How often to train on each position, on average.
    uses: PositiveInt = 8
    # How many positions to train on in each step.
    batch_size: PositiveInt = 256
    learning_rate: PositiveFloat = 1e-3
    # How much it counts to predict the final margin, and the owner of each square.
    # The moves and the result count 1 each.
    score_weight: NonNegativeFloat = 0.3
    ownership_weight: NonNegativeFloat = 0.3

    # Picks the random choices.
    seed: int = Field(default=0, ge=0)


def read_config(file: Path) -> Config:
    """Reads and checks a TOML file."""
    with file.open("rb") as toml:
        return Config.model_validate(tomllib.load(toml))
