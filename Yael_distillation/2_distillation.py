"""
2) DISTILLATION: a network 5 times SMALLER (8 x 4) learns from the true
   labels AND from the scores of the current 32 x 16 network (the "teacher").
   Question: does the small network come close to 1_nominal.py?

   Step A: train the teacher = the current 32 x 16 network, the normal way.
   Step B: train the small network with a loss that mixes
           - the true label (0 or 1), and
           - the teacher's score (a number between 0 and 1).

Compared with 1_nominal.py, the training loop changes in only three lines
of the loss, marked  <-- THE NEW IDEA.

Run:  python 2_distillation.py
"""

import csv

import numpy as np
import torch
import torch.nn.functional as F

from helpers import load_everything, network_logits, test_efficiency
from src.model import DynamicMLP

SMALL = [8, 4]         # the small student network (417 parameters)
TEACHER = [32, 16]     # the current network, as in 1_nominal.py, used as the teacher
ALPHA = 0.5            # how much the small network listens to the teacher: 0 = not at all, 1 = only
EPOCHS = 10
BATCH = 256
SEEDS = [1, 2, 3]

frame, labels, split, X = load_everything()
X_train = torch.from_numpy(X[split["train"]])
y_train = torch.from_numpy(labels[split["train"]])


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

            # Compare the network's output with the true label (0 or 1)
            loss = F.binary_cross_entropy_with_logits(logits, y_train[rows])

            # ALSO compare it with the teacher's score (between 0 and 1)
            if teacher_scores is not None:                                                     # <-- THE NEW IDEA
                loss_teacher = F.binary_cross_entropy_with_logits(logits, teacher_scores[rows])  # <-- THE NEW IDEA
                loss = (1 - ALPHA) * loss + ALPHA * loss_teacher                                 # <-- THE NEW IDEA

            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
    return model


# Step A: the teacher, trained the normal way (no teacher_scores)
print(f"Step A: training the teacher ({TEACHER[0]}x{TEACHER[1]}) ...")
teacher = train(TEACHER, seed=0)
teacher_eff = test_efficiency(teacher, X, frame, split)
print(f"  teacher test efficiency {teacher_eff:.1%}")

# The teacher's score for every TRAINING object, between 0 and 1
teacher_scores = torch.sigmoid(torch.from_numpy(network_logits(teacher, X, split["train"])))

# Step B: the small network, learning from the labels AND the teacher
results = []
print(f"Step B: distillation into a {SMALL[0]}x{SMALL[1]} network (alpha = {ALPHA})")
for seed in SEEDS:
    eff = test_efficiency(train(SMALL, seed, teacher_scores), X, frame, split)
    results.append(eff)
    print(f"  seed {seed}: test efficiency {eff:.1%}")
print(f"  mean   : {np.mean(results):.1%}")

with open("results_distillation.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["seed", "test_efficiency"])
    writer.writerows(zip(SEEDS, results))
    writer.writerow(["teacher", teacher_eff])
print("Saved to results_distillation.csv")
print("Compare with results_nominal.csv (the 32x16 network from 1_nominal.py)")
