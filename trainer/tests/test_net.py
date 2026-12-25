import math

import pytest
import torch

from bsq_trainer.net import (
    BoardNet,
    NetOutput,
    RulesPreset,
    TrunkDesign,
    _Attention,
    _SquaresAsTokens,
    _steps_between_squares,
    _TransformerBlock,
)
from tests.weights import fill_empty_weights


def small_net(
    rules: RulesPreset, design: TrunkDesign = TrunkDesign.CONVOLUTIONAL, blocks: int = 2
) -> BoardNet:
    torch.manual_seed(1)
    net = BoardNet(rules, channels=8, blocks=blocks, design=design).eval()
    fill_empty_weights(net)
    return net


def random_planes(batch: int) -> torch.Tensor:
    return torch.randn(batch, 5, 5, 5, generator=torch.Generator().manual_seed(2))


def shift(boards: torch.Tensor) -> torch.Tensor:
    """Moves everything two rows up and one column right, around the edges."""
    return boards.roll((2, 1), dims=(-2, -1))


@pytest.mark.parametrize("rules", RulesPreset)
@pytest.mark.parametrize("design", TrunkDesign)
def test_outputs_have_the_documented_shapes(rules: RulesPreset, design: TrunkDesign) -> None:
    output = small_net(rules, design)(random_planes(7))
    assert [tuple(head.shape) for head in output] == [(7, 25), (7, 3), (7, 51), (7, 3, 5, 5)]


def board_heads(output: NetOutput) -> torch.Tensor:
    """The answers for each square, as boards."""
    return torch.cat([output.policy.reshape(-1, 1, 5, 5), output.ownership], dim=1)


@pytest.mark.parametrize("design", TrunkDesign)
def test_donuts_net_shifts_its_answers_with_the_board(design: TrunkDesign) -> None:
    net, planes = small_net(RulesPreset.DONUTS, design), random_planes(3)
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


@pytest.mark.parametrize("design", TrunkDesign)
def test_squares_net_sees_the_edges(design: TrunkDesign) -> None:
    net, planes = small_net(RulesPreset.SQUARES, design), random_planes(3)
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


def test_every_square_of_a_transformer_sees_the_whole_board_in_one_block() -> None:
    net = small_net(RulesPreset.SQUARES, TrunkDesign.TRANSFORMER, blocks=1)
    planes = torch.zeros(2, 5, 5, 5)
    planes[1, 0, 1, 2] = 1
    policy = net(planes).policy
    assert (policy[0] != policy[1]).all()


@pytest.mark.parametrize(
    ("rules", "different"), [(RulesPreset.SQUARES, 81), (RulesPreset.DONUTS, 25)]
)
def test_equal_steps_on_the_board_share_a_number(rules: RulesPreset, different: int) -> None:
    steps = _steps_between_squares(rules)
    assert set(steps.flatten().tolist()) <= set(range(different))
    assert len(set(steps.flatten().tolist())) == different
    # One up and two right, from a1 to c2 and from b2 to d3.
    assert steps[0, 7] == steps[6, 13]
    # The opposite step is another one.
    assert steps[7, 0] != steps[0, 7]
    # One down from a1 leads to a5 around the edge, like from a2 to a1.
    assert (steps[0, 20] == steps[5, 0]) == (rules is RulesPreset.DONUTS)


@pytest.mark.parametrize("rules", RulesPreset)
def test_attention_looks_where_its_place_weights_point(rules: RulesPreset) -> None:
    attention = _Attention(rules, 4)
    with torch.no_grad():
        # All queries and keys are zero, and the values are the features themselves.
        attention.query_key_value.weight.copy_(torch.cat([torch.zeros(8, 4), torch.eye(4)]))
        attention.output.weight.copy_(torch.eye(4))
        # One up, as from a1 to a2.
        attention.place_weights[:, attention.steps[0, 5]] = 100
        tokens = torch.randn(1, 25, 4)
        output = attention(tokens)
    # c2 looks at c3.
    torch.testing.assert_close(output[0, 7], tokens[0, 12])
    # c5 looks at c1 around the edge. Without one, it has nothing to prefer.
    above_c5 = tokens[0, 2] if rules is RulesPreset.DONUTS else tokens[0].mean(0)
    torch.testing.assert_close(output[0, 22], above_c5)


def test_attention_follows_the_formula() -> None:
    attention = _Attention(RulesPreset.SQUARES, 8)
    torch.nn.init.eye_(attention.output.weight)
    torch.nn.init.normal_(attention.place_weights)
    tokens = torch.randn(3, 25, 8)
    query, key, value = (
        part.reshape(3, 25, 4, 2).transpose(1, 2)
        for part in attention.query_key_value(tokens).chunk(3, dim=2)
    )
    fit = query @ key.transpose(2, 3) / math.sqrt(query.shape[3])
    shares = (fit + attention.place_weights[:, attention.steps]).softmax(dim=3)
    expected = shares @ value
    torch.testing.assert_close(attention(tokens), expected.transpose(1, 2).flatten(2))


def test_new_transformer_block_changes_nothing() -> None:
    tokens = torch.randn(3, 25, 8)
    assert torch.equal(_TransformerBlock(RulesPreset.SQUARES, 8)(tokens), tokens)


@pytest.mark.parametrize("rules", RulesPreset)
def test_only_the_squares_variant_tells_empty_squares_apart(rules: RulesPreset) -> None:
    tokens = _SquaresAsTokens(rules, 8)(torch.zeros(1, 5, 5, 5))[0]
    assert len(tokens.unique(dim=0)) == (1 if rules is RulesPreset.DONUTS else 25)


def test_only_the_komi_is_scaled() -> None:
    net = small_net(RulesPreset.SQUARES)
    seen = []
    net.trunk.register_forward_pre_hook(lambda _, args: seen.append(args[0]))
    net(torch.full((1, 5, 5, 5), 10.0))
    assert seen[0][0, :, 0, 0].tolist() == [10, 10, 10, 10, 2]
