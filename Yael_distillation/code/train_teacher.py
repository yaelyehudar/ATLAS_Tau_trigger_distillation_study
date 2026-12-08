"""
STEP 1 - Train the TEACHER.

The teacher is a much larger network than the student. Its only job is to
produce good "soft" scores for the student. Choose it with --model
(details in models.py), following Yuval's two suggestions:

  TEST A - same inputs as the student (CT+F), much bigger network:
    cnn_same  (default) large CNN, about 313k parameters
    mlp_same            large MLP, about 53k parameters
  TEST B - richer inputs (also the full 12x12 EM2 image):
    cnn_rich            large CNN, about 143k parameters
    mlp_rich            large MLP, about 91k parameters

Results go to runs/teacher_<model>/:
    teacher_logits.npy   teacher output for EVERY object (used in step 2)
    metrics.json         teacher performance on the test set
    tob_baseline.json    TOB pT baseline on the same test set
    curves.npz           efficiency-vs-pT data for compare.py

Run from the distillation/ folder:
    python train_teacher.py                       # TEST A teacher (full data, GPU recommended)
    python train_teacher.py --model cnn_rich      # TEST B teacher
    python train_teacher.py --sample              # small sample, quick test
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from common import (
    default_data_dir,
    evaluate,
    feature_layout,
    get_inputs,
    load_data,
    region_efficiencies,
    save_json,
    standardise,
    tob_pt_scores,
)
from models import PRESETS, TEACHER_CHOICES, build, is_cnn
from training import count_parameters, pick_device, scores_for, train

HERE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=TEACHER_CHOICES, default="cnn_same")
    p.add_argument("--data-dir", default=None, help="Folder with Signal/ and Background/")
    p.add_argument("--sample", action="store_true",
                   help="Use the small dataset in sample_data/ (quick test)")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--split-seed", type=int, default=42,
                   help="Seed of the train/val/test split. Teacher and students MUST use the same one.")
    p.add_argument("--out", default=None, help="Default: runs/teacher_<model>")
    args = p.parse_args()

    preset = PRESETS[args.model]
    features = preset["features"]
    data_dir = args.data_dir or (HERE / "sample_data" if args.sample else default_data_dir())
    out = Path(args.out) if args.out else HERE / "runs" / f"teacher_{args.model}"
    out.mkdir(parents=True, exist_ok=True)
    device = pick_device()
    print(f"Teacher: {args.model} - {preset['description']}")
    print(f"Data: {data_dir}\nDevice: {device}")

    # 1. Data and inputs ---------------------------------------------------
    data = load_data(data_dir, seed=args.split_seed)
    frame, labels, split = data["frame"], data["labels"], data["split"]
    X, mean, std = standardise(get_inputs(data, features), split["train"])
    layout = feature_layout(data, features)
    print(f"{len(frame)} objects, {X.shape[1]} teacher inputs")

    # 2. Train ---------------------------------------------------------------
    torch.manual_seed(args.split_seed)   # fixed starting weights (reproducible runs)
    model = build(args.model, X.shape[1], layout)
    print(f"{count_parameters(model):,} parameters")
    model, history, best_epoch = train(
        model, X, labels, frame, split,
        epochs=args.epochs, learning_rate=args.lr, batch_size=args.batch_size,
        seed=args.split_seed, device=device,
    )

    # 3. Teacher scores for EVERY object (train, validation and test) --------
    all_idx = np.arange(len(frame))
    teacher_logits = scores_for(model, X, all_idx, len(frame), device).astype(np.float32)
    np.save(out / "teacher_logits.npy", teacher_logits)
    torch.save(model.state_dict(), out / "model_weights.pt")

    # 4. Test-set performance of the teacher and of the TOB pT baseline ------
    test_idx = split["test"]
    teacher_test = evaluate(frame, teacher_logits.astype(np.float64), test_idx)
    tob_test = evaluate(frame, tob_pt_scores(frame), test_idx)

    save_json({
        "name": "teacher",
        "model": args.model,
        "is_cnn": is_cnn(args.model),
        "features": features,
        "parameters": count_parameters(model),
        "best_epoch": best_epoch,
        "split_seed": args.split_seed,
        "n_objects": int(len(frame)),
        "data_dir": str(data_dir),
        "test_global_efficiency": teacher_test["global_efficiency"],
        "test_achieved_fpr": teacher_test["achieved_fpr"],
        "test_regions": region_efficiencies(teacher_test["passed"], teacher_test["truth_pt_gev"]),
        "history": history,
    }, out / "metrics.json")
    save_json({
        "name": "TOB pT baseline",
        "test_global_efficiency": tob_test["global_efficiency"],
        "test_achieved_fpr": tob_test["achieved_fpr"],
        "test_regions": region_efficiencies(tob_test["passed"], tob_test["truth_pt_gev"]),
    }, out / "tob_baseline.json")
    np.savez(out / "curves.npz",
             passed=teacher_test["passed"], truth_pt_gev=teacher_test["truth_pt_gev"],
             tob_passed=tob_test["passed"], tob_truth_pt_gev=tob_test["truth_pt_gev"])

    print(f"\nTEACHER  test efficiency: {teacher_test['global_efficiency']:.4f} "
          f"(FPR {teacher_test['achieved_fpr']:.4f})")
    print(f"TOB pT   test efficiency: {tob_test['global_efficiency']:.4f} "
          f"(FPR {tob_test['achieved_fpr']:.4f})")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
