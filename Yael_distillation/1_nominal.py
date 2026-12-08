"""
1) NOMINAL: the current trigger network (32 x 16) learns from the true
   labels only (1 = tau, 0 = not a tau). This is the usual way of training,
   and the number to beat.

Run:  python 1_nominal.py
"""

import csv

import numpy as np
import torch
import torch.nn.functional as F

from helpers import load_everything, test_efficiency
from src.model import DynamicMLP

NETWORK = [32, 16]     # the current network (2,049 parameters)
EPOCHS = 10
BATCH = 256
SEEDS = [1, 2, 3]      # 3 starting points: differences of ~1% between seeds are normal

frame, labels, split, X = load_everything()
X_train = torch.from_numpy(X[split["train"]])
y_train = torch.from_numpy(labels[split["train"]])


def train(hidden, seed):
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

            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
    return model


results = []
print(f"Nominal training of the current {NETWORK[0]}x{NETWORK[1]} network")
for seed in SEEDS:
    eff = test_efficiency(train(NETWORK, seed), X, frame, split)
    results.append(eff)
    print(f"  seed {seed}: test efficiency {eff:.1%}")
print(f"  mean   : {np.mean(results):.1%}")

with open("results_nominal.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["seed", "test_efficiency"])
    writer.writerows(zip(SEEDS, results))
print("Saved to results_nominal.csv")
