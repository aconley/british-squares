"""Teaches a net to play by letting it play against itself, over and over.

Each round has four steps:

1. **Play.** The current net plays games against itself, guided by a tree search,
   which finds better moves than the net alone.
2. **Train.** The net learns from the games of the last few rounds to suggest what
   the search found, and to expect the results that the games had. Older games were
   played by worse nets, so they are left out.
3. **Export.** The better net is saved for the next round.
4. **Grade.** The net is measured against the exact solution. That is only for us to
   see how it does. Nothing learns from this.

As an experiment, the setting `teacher = "perfect-play"` replaces the first step: the
net gets positions with the moves and results of perfect play, from the exact solution.
The net, the training and the grade stay the same, so that the two ways to learn can be
compared.

The Rust program `bsq-az` plays and grades, and this program runs it. Everything
about a run is kept in one folder:

- `config.json`: the settings;
- `nets/`: the net after each round; `0000.onnx` has random weights;
- `games/`: the positions from each round, starting with `0001.npy`;
- `log.jsonl`: the losses and grades of each round, one line of JSON for each;
- `checkpoint.pt`: what is needed to go on with an interrupted run.

`bsq_trainer.config` explains the settings. Running the program again on the same
folder goes on where it stopped.
"""

import argparse
import dataclasses
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from bsq_trainer.config import Config, Teacher, read_config
from bsq_trainer.export import export_net
from bsq_trainer.net import BoardNet
from bsq_trainer.onnx_runtime import cuda_library_folders, library_path
from bsq_trainer.self_play_examples import load_records
from bsq_trainer.self_train import Losses, LossWeights, train

REPOSITORY = Path(__file__).parents[2]


def learn(folder: Path, config: Config, rounds: int, device: str) -> None:
    """Goes on with the run in `folder`, or starts it, until it has had `rounds` rounds."""
    run = _Run(folder, config, device)
    if run.rounds_done >= rounds:
        print(f"{folder} has had {run.rounds_done} rounds already. Raise --rounds for more.")
    while run.rounds_done < rounds:
        run.do_round()


class _Run:
    """A run and everything in its folder."""

    def __init__(self, folder: Path, config: Config, device: str) -> None:
        """Starts the run, or gets ready to go on after its last finished round."""
        self.folder = folder
        self.config = config
        self.device = device
        for name in ("nets", "games"):
            (folder / name).mkdir(parents=True, exist_ok=True)
        self._check_config()

        torch.manual_seed(config.seed)
        net = BoardNet(config.rules, config.channels, config.blocks, config.design)
        self.net = net.to(device)
        self.optimizer = torch.optim.AdamW(net.parameters(), lr=config.learning_rate)
        self.rounds_done = 0
        self.checkpoint = folder / "checkpoint.pt"
        if self.checkpoint.exists():
            self._load_checkpoint()
        else:
            export_net(net, self._net_file(0))
        self.log = folder / "log.jsonl"
        self._forget_unfinished_round()

    def do_round(self) -> None:
        """Plays, trains, exports and grades once, as the module documentation explains."""
        this_round = self.rounds_done + 1
        start = time.monotonic()
        self._play(this_round)
        played = time.monotonic()
        new_positions = len(np.load(self._games_file(this_round), mmap_mode="r"))
        losses = self._train(this_round, new_positions)
        export_net(self.net, self._net_file(this_round))
        trained = time.monotonic()

        entry = {
            "round": this_round,
            "positions": new_positions,
            "losses": dataclasses.asdict(losses),
            "mistakes": self._grade(this_round),
            "seconds": {"play": round(played - start), "train": round(trained - played)},
        }
        with self.log.open("a") as log:
            log.write(json.dumps(entry) + "\n")
        _report(entry)
        self.rounds_done = this_round
        self._save_checkpoint()

    def _check_config(self) -> None:
        """Saves the settings of a new run, or checks that an old one had the same."""
        file = self.folder / "config.json"
        if not file.exists():
            file.write_text(self.config.model_dump_json(indent=2) + "\n")
        elif Config.model_validate_json(file.read_text()) != self.config:
            raise SystemExit(f"{file} has other settings. Use the same ones, or another folder.")

    def _load_checkpoint(self) -> None:
        state = torch.load(self.checkpoint, map_location=self.device, weights_only=True)
        self.net.load_state_dict(state["net"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.rounds_done = state["rounds"]

    def _save_checkpoint(self) -> None:
        state = {
            "net": self.net.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "rounds": self.rounds_done,
        }
        # Written under another name first, so that stopping now loses nothing.
        partial = self.checkpoint.with_suffix(".partial")
        torch.save(state, partial)
        os.replace(partial, self.checkpoint)

    def _forget_unfinished_round(self) -> None:
        """Drops the line of a round that was interrupted before its checkpoint."""
        if self.log.exists():
            lines = self.log.read_text().splitlines(keepends=True)
            self.log.write_text("".join(lines[: self.rounds_done]))

    def _play(self, this_round: int) -> None:
        config = self.config
        if config.teacher is Teacher.SELF_PLAY:
            how_to_play = [
                "self-play",
                *self._net_options(this_round - 1),
                f"--simulations={config.simulations}",
                f"--parallel-games={config.parallel_games}",
            ]
        else:
            how_to_play = [
                "perfect-play",
                f"--rules={config.rules}",
                f"--random-moves={config.random_moves}",
            ]
        _run_bsq_az(
            *how_to_play,
            f"--komi-spread={config.komi_spread}",
            f"--games={config.games}",
            # Different for each round, and for runs with different seeds.
            f"--seed={config.seed * 1_000_000 + this_round}",
            f"--out={self._games_file(this_round)}",
        )

    def _train(self, this_round: int, new_positions: int) -> Losses:
        """Trains the net on the games of the last few rounds."""
        config = self.config
        first = max(1, this_round + 1 - config.window)
        return train(
            self.net,
            self.optimizer,
            load_records(self._games_file(i) for i in range(first, this_round + 1)),
            steps=max(1, config.uses * new_positions // config.batch_size),
            batch_size=config.batch_size,
            weights=LossWeights(config.score_weight, config.ownership_weight),
            rng=np.random.default_rng([config.seed, this_round]),
        )

    def _grade(self, this_round: int) -> dict[str, float]:
        """The share of mistakes without and with a search.

        It uses the same positions and simulations whatever the settings of the run, so
        that the grades of different runs can be compared.
        """
        grade: dict[str, float] = json.loads(_run_bsq_az("grade", *self._net_options(this_round)))
        return grade

    def _net_options(self, after_round: int) -> list[str]:
        """The options that playing and grading have in common."""
        return [
            f"--net={self._net_file(after_round)}",
            f"--rules={self.config.rules}",
            f"--onnx-runtime={library_path()}",
            # On a Mac, only the training uses the graphics card (mps).
            f"--device={'cuda' if self.device == 'cuda' else 'cpu'}",
        ]

    def _net_file(self, after_round: int) -> Path:
        return self.folder / "nets" / f"{after_round:04}.onnx"

    def _games_file(self, in_round: int) -> Path:
        return self.folder / "games" / f"{in_round:04}.npy"


def _run_bsq_az(*arguments: str) -> str:
    """Runs the Rust program, after building it if necessary."""
    manifest = f"--manifest-path={REPOSITORY / 'Cargo.toml'}"
    cargo = ["cargo", "run", manifest, "--quiet", "--release", "--locked", "--package=bsq-az"]
    # Where Linux looks for the libraries that ONNX Runtime loads to use a graphics card.
    libraries = [*map(str, cuda_library_folders()), os.environ.get("LD_LIBRARY_PATH", "")]
    environment = os.environ | {"LD_LIBRARY_PATH": ":".join(filter(None, libraries))}
    return subprocess.run(
        [*cargo, "--", *arguments],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
        env=environment,
    ).stdout


def _report(entry: dict[str, Any]) -> None:
    losses, mistakes = entry["losses"], entry["mistakes"]
    print(
        f"round {entry['round']}: "
        f"policy loss {losses['policy']:.3f}, result loss {losses['result']:.3f}, "
        f"mistakes {mistakes['without_search']:.1%} alone, {mistakes['with_search']:.1%} searching",
        flush=True,
    )


def main() -> None:
    """Reads the command line, and runs."""
    parser = argparse.ArgumentParser(
        description="Teach a net to play by letting it play against itself.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("folder", type=Path, help="where to keep everything about the run")
    parser.add_argument("--config", type=Path, required=True, help="a TOML file with the settings")
    parser.add_argument("--rounds", type=int, default=30, help="how many rounds to run in all")
    parser.add_argument(
        "--device",
        default="cpu",
        choices=["cpu", "mps", "cuda"],
        help="what runs the net; with mps, only for training",
    )
    args = parser.parse_args()
    try:
        config = read_config(args.config)
    except (OSError, ValueError) as error:
        raise SystemExit(f"cannot use {args.config}: {error}") from None
    learn(args.folder, config, args.rounds, args.device)


if __name__ == "__main__":
    main()
