"""
Shared helpers for the distillation study (no PyTorch in this file).

Everything here reuses the main project code (the src/ folder) so that the
teacher, the student and the baseline all see:
  * exactly the same objects and labels,
  * exactly the same 70 / 10 / 20 train / validation / test split (by event),
  * exactly the same trigger definition: an event fires when at least
    2 objects pass the score cut, and the cut is chosen so that only
    0.5% of background events fire.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


# Where is the project code (the src/ folder)? Checked in this order:
#   1. the folder named in the environment variable TAU_PROJECT, if set
#   2. this folder (a copy of src/ is shipped next to these scripts)
#   3. the folder just above this one (when this folder sits inside Tau-Trigger-NN)
#   4. ~/Desktop/Max/Tau-Trigger-NN
def _code_candidates():
    if os.environ.get("TAU_PROJECT"):
        yield Path(os.environ["TAU_PROJECT"]).expanduser()
    yield HERE
    yield HERE.parent
    yield Path.home() / "Desktop" / "Max" / "Tau-Trigger-NN"


def _find_project():
    for folder in _code_candidates():
        if (folder / "src" / "training_data.py").is_file():
            return folder.resolve()
    raise SystemExit(
        "Cannot find the project code (the folder with src/).\n"
        "Set its location, e.g.:  export TAU_PROJECT=~/Desktop/Max/Tau-Trigger-NN"
    )


# Make the project code importable ("from src.... import ...").
PROJECT_ROOT = _find_project()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training_data import TrainingDataCache          # noqa: E402
from src.operating_point import (                       # noqa: E402
    build_event_trigger_scores,
    select_fpr_threshold,
)


# --------------------------------------------------------------------------
# Input sets
# --------------------------------------------------------------------------
# The TEACHER is big and runs offline only, so it can use every input,
# including all 144 cells of the 12x12 EM2 image.
TEACHER_FEATURES = [
    "core_tensors",            # 45 = 5 layers x 3 x 3 core cells
    "core_physics",            # 4  = prongs, TOB pT, relative eta, relative phi
    "em2_all_cells",           # 144 = full 12 x 12 EM2 image
    "em2_best_3x3_fraction",   # 1  = EM2 compactness (best 3x3 / full EM2)
    "em2_normalized_width",    # 1  = EM2 shower width
]

# The STUDENT is the small network (the size used in the trigger).
# Default = the "MLP, CT+F" from the 21/09/2026 talk (46 inputs, 2,049 parameters).
# Other options to try:  core_tensors                     (CT only)
#                        core_tensors em2_all_cells       (CT + full EM2, ~6.6k parameters)
STUDENT_FEATURES = [
    "core_tensors",            # 45 core cells
    "em2_best_3x3_fraction",   # 1  EM2 compactness ("F")
]

TARGET_FPR = 0.005      # 0.5% of background EVENTS may fire the trigger
TRIGGER_OBJECTS = 2     # an event fires if >= 2 objects pass the cut


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def default_data_dir():
    """
    Where is the FULL dataset (a folder with Signal/ and Background/)?
    Checked in this order:
      1. the folder named in the environment variable TAU_DATA, if set
      2. the same places as the code (see above)
    For a quick test, use the small sample instead: add --sample to the scripts.
    """
    candidates = []
    if os.environ.get("TAU_DATA"):
        candidates.append(Path(os.environ["TAU_DATA"]).expanduser())
    candidates += list(_code_candidates())
    for folder in candidates:
        if (folder / "Signal" / "signal_combined.npz").is_file():
            return folder.resolve()
    raise SystemExit(
        "Cannot find the full dataset (a folder with Signal/ and Background/).\n"
        "Either use the small sample (add --sample), or set its location, e.g.:\n"
        "  export TAU_DATA=~/Desktop/Max/Tau-Trigger-NN"
    )


def load_data(data_dir, seed=42, max_events=None):
    """
    Load and align the dataset and build the event-level split.

    Returns a dict with
        frame   : pandas DataFrame, one row per object (CSV columns + inputs)
        labels  : 1 = truth-matched tau, 0 = anything else
        split   : object indices for "train", "validation", "test"
        cache   : the project's feature cache (used by get_inputs)
        dataset : the project's PreparedDataset
    """
    cache = TrainingDataCache(enabled=True, feature_cache_mb=4096)
    dataset = cache.get_dataset(data_dir, max_events, seed)
    split = cache.get_split(dataset, seed)          # 70 / 10 / 20, by event
    return {
        "frame": dataset.frame,
        "labels": np.asarray(dataset.labels, dtype=np.float32),
        "split": {
            "train": split.train,
            "validation": split.validation,
            "test": split.test,
        },
        "cache": cache,
        "dataset": dataset,
    }


def get_inputs(data, feature_names):
    """Return the raw (not yet standardised) input matrix for ALL objects."""
    all_rows = np.arange(len(data["frame"]))
    X = data["cache"].assemble_features(data["dataset"], all_rows, feature_names)
    return np.asarray(X, dtype=np.float64)


def feature_layout(data, feature_names):
    """
    Where each feature sits in the input vector: a list of
    (name, first column, number of columns). A CNN needs this to cut the
    vector back into images, e.g. columns 0-44 -> the 5 x 3 x 3 core.
    """
    layout, start = [], 0
    one_row = np.arange(1)
    for name in feature_names:
        width = data["cache"].assemble_features(data["dataset"], one_row, [name]).shape[1]
        layout.append((name, start, width))
        start += width
    return layout


def standardise(X, train_idx):
    """
    Scale every input to mean 0 and spread 1, using the TRAINING set only
    (the same rule as the main project). Returns the scaled X and the
    (mean, std) so the same scaling can be reused later.
    """
    mean = X[train_idx].mean(axis=0)
    std = X[train_idx].std(axis=0)
    std[std == 0] = 1.0
    return ((X - mean) / std).astype(np.float32), mean, std


# --------------------------------------------------------------------------
# Trigger performance
# --------------------------------------------------------------------------
def _signal_and_background_rows(frame, idx):
    """Split a set of object indices into truth taus and background objects."""
    sub = frame.iloc[idx]
    is_tau = ((sub["Type"] == "Signal") & (sub["signal"] == 1)).to_numpy()
    is_bkg = sub["Type"].isin(["BKG", "Background"]).to_numpy()
    return idx[is_tau], idx[is_bkg]


def calibrate_threshold(frame, scores, bkg_idx, target_fpr=TARGET_FPR):
    """
    Find the score cut such that at most `target_fpr` of background EVENTS
    have >= 2 objects above the cut. Uses the project's own function.
    """
    bkg = frame.iloc[bkg_idx][["eventNumber"]].copy()
    bkg["score"] = scores[bkg_idx].astype(np.float64)
    event_scores, n_events = build_event_trigger_scores(
        bkg, "score", objects=TRIGGER_OBJECTS
    )
    threshold, achieved_fpr = select_fpr_threshold(event_scores, n_events, target_fpr)
    return threshold, achieved_fpr


def evaluate(frame, scores, idx, target_fpr=TARGET_FPR):
    """
    Trigger performance of `scores` on the objects `idx` (e.g. the test set).

    The cut is calibrated on the background events of the same set, as in
    src/evaluate.py, so numbers are comparable with the main study.

    Returns a dict with the threshold, the achieved background-event FPR,
    the global tau efficiency, and per-object pass flags + truth pT (GeV)
    for efficiency-vs-pT curves.
    """
    sig_idx, bkg_idx = _signal_and_background_rows(frame, idx)
    threshold, achieved_fpr = calibrate_threshold(frame, scores, bkg_idx, target_fpr)
    passed = scores[sig_idx].astype(np.float64) >= threshold
    truth_pt_gev = frame.iloc[sig_idx]["truth_pt"].to_numpy(dtype=np.float64) / 1000.0
    return {
        "threshold": float(threshold),
        "achieved_fpr": float(achieved_fpr),
        "global_efficiency": float(passed.mean()) if len(passed) else 0.0,
        "n_taus": int(len(sig_idx)),
        "passed": passed,
        "truth_pt_gev": truth_pt_gev,
    }


def efficiency_vs_pt(passed, truth_pt_gev, bins=None):
    """Binned efficiency with a simple binomial error bar per bin."""
    if bins is None:
        bins = np.arange(10, 125, 5)
    centres, eff, err = [], [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        in_bin = (truth_pt_gev >= lo) & (truth_pt_gev < hi)
        n = in_bin.sum()
        if n == 0:
            continue
        p = passed[in_bin].mean()
        centres.append(0.5 * (lo + hi))
        eff.append(p)
        err.append(np.sqrt(p * (1 - p) / n))
    return np.array(centres), np.array(eff), np.array(err)


def tob_pt_scores(frame):
    """The TOB pT baseline: use the TOB pT itself as the 'score'."""
    return frame["tob_pt"].to_numpy(dtype=np.float64)


def region_efficiencies(passed, truth_pt_gev):
    """Efficiencies in the same pT regions as the talk."""
    regions = {"25-32": (25, 32), "32-40": (32, 40), "40-60": (40, 60), "60-120": (60, 120)}
    out = {}
    for name, (lo, hi) in regions.items():
        m = (truth_pt_gev >= lo) & (truth_pt_gev < hi)
        out[name] = float(passed[m].mean()) if m.any() else float("nan")
    return out


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=float)  # default=float handles numpy numbers
