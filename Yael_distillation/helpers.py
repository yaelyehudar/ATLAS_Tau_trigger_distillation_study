"""
Shared pieces used by both scripts: the data, the network inputs, and how
we measure a trigger. Nothing about distillation is in this file.
"""

from pathlib import Path

import numpy as np
import torch

from common import evaluate, get_inputs, load_data, standardise

HERE = Path(__file__).resolve().parent

# The 46 network inputs: 45 core cells (5 layers x 3 x 3) + the EM2 compactness fraction
FEATURES = ["core_tensors", "em2_best_3x3_fraction"]


def load_everything():
    """Load the sample, split it 70 / 10 / 20 by event, and build scaled inputs."""
    data = load_data(HERE / "sample_data", seed=42)
    frame, labels, split = data["frame"], data["labels"], data["split"]
    X, _, _ = standardise(get_inputs(data, FEATURES), split["train"])
    return frame, labels, split, X


@torch.no_grad()
def network_logits(model, X, idx):
    """The network's raw output (before the sigmoid) for the objects idx."""
    model.eval()
    return model.forward_logits(torch.from_numpy(X[idx])).squeeze(1).numpy()


def test_efficiency(model, X, frame, split):
    """
    Tau efficiency on the TEST set with the usual trigger rule:
    an event fires if >= 2 objects pass the cut, and the cut lets
    0.5% of background events fire.
    """
    test = split["test"]
    scores = np.full(len(frame), np.nan)
    scores[test] = network_logits(model, X, test)
    return evaluate(frame, scores, test)["global_efficiency"]
