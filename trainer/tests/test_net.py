import pytest
import torch

from bsq_trainer.net import BoardNet, NetOutput, RulesPreset


def small_net(rules: RulesPreset) -> BoardNet:
    torch.manual_seed(1)
    return BoardNet(rules, channels=8, blocks=2).eval()


def random_planes(batch: int) -> torch.Tensor:
    return torch.randn(batch, 5, 5, 5, generator=torch.Generator().manual_seed(2))


def shift(boards: torch.Tensor) -> torch.Tensor:
    """Moves everything two rows up and one column right, around the edges."""
    return boards.roll((2, 1), dims=(-2, -1))


@pytest.mark.parametrize("rules", RulesPreset)
def test_outputs_have_the_documented_shapes(rules: RulesPreset) -> None:
    output = small_net(rules)(random_planes(7))
    assert [tuple(head.shape) for head in output] == [(7, 25), (7, 3), (7, 51), (7, 3, 5, 5)]


def board_heads(output: NetOutput) -> torch.Tensor:
    """The answers for each square, as boards."""
    return torch.cat([output.policy.reshape(-1, 1, 5, 5), output.ownership], dim=1)


def test_donuts_net_shifts_its_answers_with_the_board() -> None:
    net, planes = small_net(RulesPreset.DONUTS), random_planes(3)
    shifted = board_heads(net(shift(planes)))
    torch.testing.assert_close(shifted, shift(board_heads(net(planes))), atol=1e-5, rtol=0)


def test_wrapping_filters_match_pytorchs_circular_padding() -> None:
    net = small_net(RulesPreset.DONUTS)
    layer = net.trunk[0]
    assert isinstance(layer, torch.nn.Conv2d)
    circular = torch.nn.Conv2d(5, 8, 3, padding=1, padding_mode="circular", bias=False)
    circular.load_state_dict(layer.state_dict())
    planes = random_planes(3)
    torch.testing.assert_close(layer(planes), circular(planes))


def test_squares_net_sees_the_edges() -> None:
    net, planes = small_net(RulesPreset.SQUARES), random_planes(3)
    shifted = board_heads(net(shift(planes)))
    assert not torch.allclose(shifted, shift(board_heads(net(planes))), atol=1e-2)


def test_policy_is_in_row_major_order() -> None:
    # Without blocks, a square sees only its neighbors, so a change on c2 (row 1,
    # column 2, index 7) can't reach the policy further away.
    torch.manual_seed(1)
    net = BoardNet(RulesPreset.SQUARES, channels=8, blocks=0).eval()
    planes = torch.zeros(2, 5, 5, 5)
    planes[1, 0, 1, 2] = 1
    policy = net(planes).policy
    changed = (policy[0] != policy[1]).nonzero().flatten().tolist()
    assert changed == [1, 2, 3, 6, 7, 8, 11, 12, 13]


def test_only_the_komi_is_scaled() -> None:
    net = small_net(RulesPreset.SQUARES)
    seen = []
    net.trunk.register_forward_pre_hook(lambda _, args: seen.append(args[0]))
    net(torch.full((1, 5, 5, 5), 10.0))
    assert seen[0][0, :, 0, 0].tolist() == [10, 10, 10, 10, 2]
