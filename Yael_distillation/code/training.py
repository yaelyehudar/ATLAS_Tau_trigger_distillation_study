"""
The PyTorch part: the loss and the training loop.

The networks themselves are the project's own classes (src/model.py),
chosen in models.py. They all have a forward_logits() method, which is the
only thing the training loop needs.
"""

import copy
import time

import numpy as np
import torch
import torch.nn.functional as F

from common import evaluate


def pick_device():
    # Override with e.g.  export TAU_DEVICE=cpu   (on a Mac, the small student
    # is much faster on the CPU than on the GPU "mps": each step is too tiny).
    import os
    if os.environ.get("TAU_DEVICE"):
        return torch.device(os.environ["TAU_DEVICE"])
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


# --------------------------------------------------------------------------
# The distillation loss  (the only new idea in this project)
# --------------------------------------------------------------------------
def distillation_loss(student_logits, true_labels, teacher_logits, alpha, temperature):
    """
    loss = (1 - alpha) * BCE(student, true label 0/1)
         +      alpha  * BCE(student, teacher's soft score) * T^2

    alpha = 0  -> ordinary training (this is the baseline)
    alpha = 1  -> learn ONLY from the teacher
    temperature T > 1 makes the teacher's scores softer (closer to 0.5),
    so the student sees more of the teacher's "uncertainty". T = 1 means
    the teacher's normal score. The factor T^2 keeps the size of the
    gradient roughly the same when T changes (standard trick, Hinton 2015).
    """
    hard = F.binary_cross_entropy_with_logits(student_logits, true_labels)
    if alpha == 0.0 or teacher_logits is None:
        return hard

    soft_targets = torch.sigmoid(teacher_logits / temperature)
    soft = F.binary_cross_entropy_with_logits(student_logits / temperature, soft_targets)
    soft = soft * temperature ** 2
    return (1.0 - alpha) * hard + alpha * soft


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
@torch.no_grad()
def predict_logits(model, X, idx, device, batch_size=4096):  # big batches give wrong CNN outputs on the Mac GPU (mps)
    """Network output (before the sigmoid) for the objects `idx`."""
    model.eval()
    out = np.empty(len(idx), dtype=np.float32)
    for start in range(0, len(idx), batch_size):
        rows = idx[start:start + batch_size]
        xb = torch.from_numpy(X[rows]).to(device)
        out[start:start + len(rows)] = model.forward_logits(xb).squeeze(1).cpu().numpy()
    return out


def scores_for(model, X, idx, n_total, device):
    """Full-length score array with NaN everywhere except at `idx`."""
    scores = np.full(n_total, np.nan, dtype=np.float64)
    scores[idx] = predict_logits(model, X, idx, device)
    return scores


# --------------------------------------------------------------------------
# Training loop
# --------------------------------------------------------------------------
def train(
    model,
    X,
    labels,
    frame,
    split,
    teacher_logits=None,
    alpha=0.0,
    temperature=1.0,
    epochs=20,
    learning_rate=1e-3,
    batch_size=256,
    seed=42,
    device=None,
    log=print,
):
    """
    Train `model` on the training objects and keep the epoch with the best
    VALIDATION tau efficiency at 0.5% background-event FPR (the same
    "target_fpr" checkpoint rule as the main project).

    X              : standardised inputs for ALL objects (float32)
    labels         : 0/1 truth labels for ALL objects
    teacher_logits : teacher outputs for ALL objects, or None
    """
    device = device or pick_device()
    model.to(device)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    optimiser = torch.optim.Adam(model.parameters(), lr=learning_rate)
    train_idx = np.asarray(split["train"])
    val_idx = np.asarray(split["validation"])
    n_total = len(labels)

    best = {"efficiency": -1.0, "epoch": -1, "state": None}
    history = []

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        order = rng.permutation(train_idx)
        running, n_seen = 0.0, 0

        for start in range(0, len(order), batch_size):
            rows = order[start:start + batch_size]
            xb = torch.from_numpy(X[rows]).to(device)
            yb = torch.from_numpy(labels[rows]).to(device)
            tb = None
            if teacher_logits is not None and alpha > 0:
                tb = torch.from_numpy(teacher_logits[rows]).to(device)

            logits = model.forward_logits(xb).squeeze(1)
            loss = distillation_loss(logits, yb, tb, alpha, temperature)

            optimiser.zero_grad()
            loss.backward()
            optimiser.step()

            running += loss.item() * len(rows)
            n_seen += len(rows)

        # Validation: tau efficiency at 0.5% background-event FPR.
        val_scores = scores_for(model, X, val_idx, n_total, device)
        val = evaluate(frame, val_scores, val_idx)
        history.append({
            "epoch": epoch,
            "train_loss": running / n_seen,
            "val_efficiency": val["global_efficiency"],
            "val_fpr": val["achieved_fpr"],
        })
        marker = ""
        if val["global_efficiency"] > best["efficiency"]:
            best = {
                "efficiency": val["global_efficiency"],
                "epoch": epoch,
                "state": copy.deepcopy(model.state_dict()),
            }
            marker = "  <- best so far"
        log(
            f"epoch {epoch:3d} | loss {running / n_seen:.4f} | "
            f"val eff {val['global_efficiency']:.4f} @ FPR {val['achieved_fpr']:.4f} | "
            f"{time.time() - t0:.0f}s{marker}"
        )

    model.load_state_dict(best["state"])
    log(f"Using epoch {best['epoch']} (val eff {best['efficiency']:.4f})")
    return model, history, best["epoch"]
