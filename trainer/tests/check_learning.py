"""Checks that a net learns to play from nothing, with each teacher.

This takes too long for a unit test, one or two minutes, and needs the Rust program,
so it runs on its own: `python -m tests.check_learning`.
"""

import json
import tempfile
from pathlib import Path

from bsq_trainer.config import Config, Teacher
from bsq_trainer.learn import learn
from bsq_trainer.net import RulesPreset


def check(teacher: Teacher) -> None:
    config = Config(
        rules=RulesPreset.DONUTS,
        teacher=teacher,
        channels=16,
        blocks=2,
        games=100,
        simulations=50,
    )
    with tempfile.TemporaryDirectory() as name:
        folder = Path(name)
        # In two parts, to check that an interrupted run goes on.
        learn(folder, config, rounds=1, device="cpu")
        learn(folder, config, rounds=3, device="cpu")
        log = [json.loads(line) for line in (folder / "log.jsonl").read_text().splitlines()]
    assert [entry["round"] for entry in log] == [1, 2, 3]
    # Without learning anything, it gets about half of the positions wrong.
    mistakes = log[-1]["mistakes"]
    assert mistakes["without_search"] < 0.35, mistakes
    assert mistakes["with_search"] < 0.2, mistakes


def main() -> None:
    for teacher in Teacher:
        check(teacher)


if __name__ == "__main__":
    main()
