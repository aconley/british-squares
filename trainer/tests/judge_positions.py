"""Judges positions with PyTorch, for the Rust tests to compare with.

Reads `planes` from the given folder, and writes a net with random weights to
`net.onnx`, and its answers for those planes to `policy` and `result`. All but the
net are plain 32-bit floats.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from bsq_trainer.export import export_net
from bsq_trainer.net import BoardNet, RulesPreset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("rules", type=RulesPreset)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()

    torch.manual_seed(0)
    net = BoardNet(args.rules, channels=32, blocks=4)
    planes = torch.from_numpy(np.fromfile(args.folder / "planes", "<f4")).reshape(-1, 5, 5, 5)
    # Seeing the positions in training mode brings the answers into a normal range.
    net(planes)
    export_net(net, args.folder / "net.onnx")
    net.eval()
    with torch.no_grad():
        output = net(planes)
    output.policy.numpy().tofile(args.folder / "policy")
    output.result.softmax(dim=1).numpy().tofile(args.folder / "result")


if __name__ == "__main__":
    main()
