"""
Knowledge distillation in one short script (no CNN).

  1) NOMINAL   : a small network (8 x 4) learns from the true labels only
                 (1 = tau, 0 = not a tau). This is what we always do.
  2) TEACHER   : the current network (32 x 16) is trained the normal way.
  3) DISTILLED : the SAME small network (8 x 4) learns from the true labels
                 AND from the teacher's scores (e.g. "0.3 = probably not a tau").

The only difference between 1) and 3) is ONE extra line in the loss
(marked with  <-- THE NEW IDEA  below).

Run from this folder:
    python distillation_example.py
It uses the small sample and takes a few minutes on a laptop.
"""

import numpy as np
import torch
import torch.nn.functional as F

from common import evaluate, get_inputs, load_data, standardise
from src.model import DynamicMLP

SMALL = [8, 4]        # the small network we want (417 parameters)
TEACHER = [32, 16]    # the current network, used as the teacher (2,049 parameters)
ALPHA = 0.5           # how much the student listens to the teacher (0 = not at all, 1 = only)
EPOCHS = 10
BATCH = 256
SEEDS = [1, 2, 3]     # try each version with 3 starting points: differences < ~1% are noise

# --------------------------------------------------------------------------
# Data: 45 core cells + EM2 fraction, scaled with the training set
# --------------------------------------------------------------------------
data = load_data("sample_data", seed=42)
frame, labels, split = data["frame"], data["labels"], data["split"]
X, _, _ = standardise(get_inputs(data, ["core_tensors", "em2_best_3x3_fraction"]), split["train"])

X_train = torch.from_numpy(X[split["train"]])
y_train = torch.from_numpy(labels[split["train"]])


# --------------------------------------------------------------------------
# Training. With teacher_scores=None this is the normal (nominal) training.
# --------------------------------------------------------------------------
def train(hidden, seed, teacher_scores=None):
    torch.manual_seed(seed)
    model = DynamicMLP(input_dim=X.shape[1], hidden_layers=hidden)
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(EPOCHS):
        model.train()
        order = torch.randperm(len(X_train))
        for start in range(0, len(order), BATCH):
            rows = order[start:start + BATCH]
            logits = model.forward_logits(X_train[rows]).squeeze(1)

            # Normal training: compare with the true label (0 or 1)
            loss = F.binary_cross_entropy_with_logits(logits, y_train[rows])

            # Distillation: ALSO compare with the teacher's score (between 0 and 1)
            if teacher_scores is not None:                                                     # <-- THE NEW IDEA
                loss_teacher = F.binary_cross_entropy_with_logits(logits, teacher_scores[rows])  # <-- THE NEW IDEA
                loss = (1 - ALPHA) * loss + ALPHA * loss_teacher                                 # <-- THE NEW IDEA

            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
    return model


@torch.no_grad()
def logits_for(model, idx):
    model.eval()
    return model.forward_logits(torch.from_numpy(X[idx])).squeeze(1).numpy()


def test_efficiency(model):
    """Tau efficiency on the test set at 0.5% background rate (the usual trigger rule)."""
    test = split["test"]
    scores = np.full(len(frame), np.nan)
    scores[test] = logits_for(model, test)
    return evaluate(frame, scores, test)["global_efficiency"]


# --------------------------------------------------------------------------
# Step 1: the teacher = the current network, trained the normal way
# --------------------------------------------------------------------------
print("Training the teacher (32 x 16) ...")
teacher = train(TEACHER, seed=0)
print(f"Teacher test efficiency: {test_efficiency(teacher):.1%}\n")

# The teacher's score for every TRAINING object: a number between 0 and 1
teacher_scores = torch.sigmoid(torch.from_numpy(logits_for(teacher, split["train"])))

# --------------------------------------------------------------------------
# Step 2: the small network, 1) nominal and 2) distilled, same seeds
# --------------------------------------------------------------------------
print(f"{'seed':>4} | {'1) nominal 8x4':>15} | {'2) distilled 8x4':>16} | gain")
nominal, distilled = [], []
for seed in SEEDS:
    nominal.append(test_efficiency(train(SMALL, seed)))
    distilled.append(test_efficiency(train(SMALL, seed, teacher_scores=teacher_scores)))
    print(f"{seed:>4} | {nominal[-1]:>15.1%} | {distilled[-1]:>16.1%} | {distilled[-1] - nominal[-1]:+.1%}")

print(f"mean | {np.mean(nominal):>15.1%} | {np.mean(distilled):>16.1%} | "
      f"{np.mean(distilled) - np.mean(nominal):+.1%}")
