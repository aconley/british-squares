import numpy as np
import pytest
import torch

from bsq_trainer.net import BoardNet, NetOutput, RulesPreset, TrunkDesign
from bsq_trainer.self_play_examples import make_examples, symmetries
from bsq_trainer.self_train import Losses, LossWeights, train
from tests.records import one_record


def train_on_one_position(
    weights: LossWeights, steps: int, design: TrunkDesign = TrunkDesign.CONVOLUTIONAL
) -> tuple[BoardNet, Losses]:
    torch.manual_seed(0)
    net = BoardNet(RulesPreset.SQUARES, channels=16, blocks=1, design=design)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.01)
    rng = np.random.default_rng(0)
    train(net, optimizer, one_record(), steps, 32, weights, rng)
    losses = train(net, optimizer, one_record(), 1, 32, weights, rng)
    return net, losses


@pytest.mark.parametrize("design", TrunkDesign)
def test_net_learns_every_output(design: TrunkDesign) -> None:
    _, losses = train_on_one_position(LossWeights(), 150, design)
    # The policy can't get below the entropy of the shares 1/4 and 3/4.
    assert abs(losses.policy - 0.562) < 0.05
    assert losses.result < 0.05
    assert losses.score < 0.05
    assert losses.ownership < 0.1


def test_an_output_with_weight_zero_is_not_trained() -> None:
    _, losses = train_on_one_position(LossWeights(score=0, ownership=0), steps=50)
    assert losses.result < 0.3
    # What pure guessing gives.
    assert losses.score > 3
    assert losses.ownership > 0.8


def test_net_learns_rotated_and_mirrored_positions_too() -> None:
    net, _ = train_on_one_position(LossWeights(), steps=150)
    net.eval()
    every_view = make_examples(one_record().repeat(8), symmetries(RulesPreset.SQUARES))
    with torch.no_grad():
        likeliest = net(every_view.planes).policy.argmax(1)
    assert likeliest.tolist() == every_view.policy.argmax(1).tolist()


def test_illegal_placements_do_not_affect_the_policy_loss() -> None:
    class LikesEverySquareEqually(BoardNet):
        """Has nothing to learn, and so shows the loss for even chances."""

        def forward(self, planes: torch.Tensor) -> NetOutput:
            output = super().forward(planes)
            return output._replace(policy=output.policy * 0)

    net = LikesEverySquareEqually(RulesPreset.SQUARES, channels=16, blocks=1)
    optimizer = torch.optim.AdamW(net.parameters())
    losses = train(net, optimizer, one_record(), 1, 32, LossWeights(), np.random.default_rng(0))
    # Three placements are legal, each with a chance of 1/3 instead of 1/25.
    assert abs(losses.policy - np.log(3)) < 1e-5
