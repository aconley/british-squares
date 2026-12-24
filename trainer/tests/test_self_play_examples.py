from pathlib import Path

import numpy as np
import pytest

from bsq_trainer.net import RulesPreset
from bsq_trainer.self_play_examples import load_records, make_examples, symmetries
from tests.records import one_record

UNCHANGED = np.arange(25)[None]


def neighbors(rules: RulesPreset) -> set[tuple[int, int]]:
    """All pairs of squares that touch, by the rules of the variant."""
    pairs = set()
    for square in range(25):
        row, column = divmod(square, 5)
        for down, right in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            near = (row + down, column + right)
            if rules is RulesPreset.DONUTS or (0 <= near[0] < 5 and 0 <= near[1] < 5):
                pairs.add((square, near[0] % 5 * 5 + near[1] % 5))
    return pairs


@pytest.mark.parametrize(("rules", "count"), [(RulesPreset.SQUARES, 8), (RulesPreset.DONUTS, 200)])
def test_symmetries_are_different_and_keep_neighbors(rules: RulesPreset, count: int) -> None:
    views = symmetries(rules)
    assert len({tuple(view) for view in views}) == len(views) == count
    pairs = neighbors(rules)
    for view in views:
        assert {(view[a], view[b]) for a, b in pairs} == pairs


def test_planes_are_in_the_order_that_the_net_expects() -> None:
    planes = make_examples(one_record(komi=-2), UNCHANGED).planes[0].flatten(1)
    expected = [[0], [9], [1, 17, 24], [3, 17]]
    assert [plane.nonzero().flatten().tolist() for plane in planes[:4]] == expected
    assert planes[4].tolist() == [-2] * 25


@pytest.mark.parametrize(("komi", "result"), [(-3, 2), (-2, 1), (-1, 0)])
def test_result_counts_the_komi_and_the_score_does_not(komi: int, result: int) -> None:
    examples = make_examples(one_record(komi), UNCHANGED)
    assert examples.result.tolist() == [result]
    assert examples.score.tolist() == [25 + 2]


def test_ownership_names_the_owner_of_each_square() -> None:
    ownership = make_examples(one_record(), UNCHANGED).ownership.flatten()
    assert (ownership == 0).nonzero().flatten().tolist() == [0, 1, 17]
    assert (ownership == 1).nonzero().flatten().tolist() == [9]
    assert (ownership == 2).sum() == 21


def test_all_parts_of_an_example_move_together() -> None:
    views = symmetries(RulesPreset.DONUTS)
    records = np.repeat(one_record(), len(views))
    examples = make_examples(records, views)
    original = make_examples(one_record(), UNCHANGED)
    for index, view in enumerate(views):
        assert examples.planes[index].flatten(1).equal(original.planes[0].flatten(1)[:, view])
        assert examples.policy[index].equal(original.policy[0][view])
        assert examples.ownership[index].flatten().equal(original.ownership[0].flatten()[view])
    assert examples.score.tolist() == [27] * len(views)


def test_records_come_from_all_files(tmp_path: Path) -> None:
    files = [tmp_path / "a.npy", tmp_path / "b.npy"]
    for file, komi in zip(files, (1, 2), strict=True):
        np.save(file, one_record(komi))
    assert load_records(files)["komi"].tolist() == [1, 2]
