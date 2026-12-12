"""
STEP 2 - Train the STUDENT (the small network).

Choose the student with --model:
    mlp       (default) the small MLP, 32 x 16, "CT+F" inputs (45 core cells
              + EM2 fraction, 2,049 parameters). Change its inputs with e.g.
              --features core_tensors em2_all_cells
    cnn_e1v4  the E1+V4 CNN from the talk (9,221 parameters)

    --alpha 0     ordinary training on the true 0/1 labels  -> the BASELINE
    --alpha 0.5   half true labels, half teacher scores
    --alpha 1     learn only from the teacher

    --teacher cnn_same   which teacher to learn from (TEST A default; cnn_rich = TEST B)

Run from the distillation/ folder, AFTER train_teacher.py:
    python train_student.py --alpha 0                         # baseline (no teacher)
    python train_student.py --alpha 0.5                       # learns from cnn_same (TEST A)
    python train_student.py --alpha 0.5 --teacher cnn_rich    # learns from cnn_rich (TEST B)
    python train_student.py --alpha 0.5 --temperature 2
Add --sample to use the small test dataset (must match the teacher run).

Each run writes runs/<name>/ with:
    model_weights.pt, config.json    the trained network and its settings
    input_scaling.json               mean / std of each input
    metrics.json, curves.npz         test results for compare.py
"""

import argparse
import json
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
)
from models import PRESETS, STUDENT_CHOICES, TEACHER_CHOICES, build, is_cnn
from training import count_parameters, pick_device, scores_for, train

HERE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--alpha", type=float, default=0.5,
                   help="Weight of the teacher in the loss (0 = baseline, 1 = teacher only)")
    p.add_argument("--temperature", type=float, default=1.0,
                   help="Softens the teacher scores (1 = unchanged)")
    p.add_argument("--model", choices=STUDENT_CHOICES, default="mlp")
    p.add_argument("--teacher", choices=TEACHER_CHOICES, default="cnn_same",
                   help="Teacher to learn from (its run folder is runs/teacher_<name>)")
    p.add_argument("--teacher-dir", default=None, help="Override the teacher's run folder")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--sample", action="store_true", help="Use the small dataset in sample_data/")
    p.add_argument("--features", nargs="+", default=None,
                   help="MLP student only: input features (default: core_tensors em2_best_3x3_fraction)")
    p.add_argument("--hidden", nargs="+", type=int, default=None,
                   help="MLP student only: hidden layers (default: 32 16)")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--split-seed", type=int, default=42)
    p.add_argument("--init-seed", type=int, default=42,
                   help="Seed for the network's starting weights. Try 42, 123, 456.")
    p.add_argument("--name", default=None, help="Run folder name (default built from the settings)")
    p.add_argument("--out-dir", default="runs",
                   help="Folder that holds the run folder (default: runs). "
                        "Relative paths are inside this code folder, e.g. run_full_data/seed_sweep")
    args = p.parse_args()

    if not 0.0 <= args.alpha <= 1.0:
        raise SystemExit("--alpha must be between 0 and 1")
    if args.temperature <= 0:
        raise SystemExit("--temperature must be positive")

    preset = PRESETS[args.model]
    if is_cnn(args.model) and (args.features or args.hidden):
        raise SystemExit("--features and --hidden only apply to the MLP student")
    features = args.features or preset["features"]
    hidden = args.hidden or preset.get("hidden_layers")
    prefix = "student" if args.model == "mlp" else f"student_{args.model}"
    if args.model == "mlp" and list(hidden) != [32, 16]:
        prefix = "student_mlp" + "x".join(str(h) for h in hidden)   # e.g. student_mlp8x4
    teacher = args.teacher if args.alpha > 0 else None
    if args.name:
        name = args.name
    elif teacher is None:
        name = f"{prefix}_baseline_s{args.init_seed}"
    else:
        name = f"{prefix}_from_{teacher}_a{args.alpha:g}_T{args.temperature:g}_s{args.init_seed}"
    out_dir = Path(args.out_dir)
    out = (out_dir if out_dir.is_absolute() else HERE / out_dir) / name
    out.mkdir(parents=True, exist_ok=True)
    data_dir = args.data_dir or (HERE / "sample_data" if args.sample else default_data_dir())
    device = pick_device()
    print(f"Run: {name}\nData: {data_dir}\nDevice: {device}")

    # 1. Data and the student's inputs --------------------------------------
    data = load_data(data_dir, seed=args.split_seed)
    frame, labels, split = data["frame"], data["labels"], data["split"]
    X, mean, std = standardise(get_inputs(data, features), split["train"])
    layout = feature_layout(data, features)
    print(f"{len(frame)} objects, {X.shape[1]} student inputs")

    # 2. Teacher scores (only needed when alpha > 0) -------------------------
    teacher_logits = None
    if args.alpha > 0:
        teacher_dir = Path(args.teacher_dir) if args.teacher_dir else HERE / "runs" / f"teacher_{teacher}"
        if not (teacher_dir / "teacher_logits.npy").exists():
            raise SystemExit(f"No teacher found in {teacher_dir}. "
                             f"Run first:  python train_teacher.py --model {teacher}")
        teacher_info = json.loads((teacher_dir / "metrics.json").read_text())
        teacher_logits = np.load(teacher_dir / "teacher_logits.npy")
        # Safety checks: the teacher must have been run on the same objects and split.
        if len(teacher_logits) != len(frame) or teacher_info["split_seed"] != args.split_seed:
            raise SystemExit(
                "The teacher was trained on different data or a different split.\n"
                f"  teacher: {teacher_info['n_objects']} objects, split seed {teacher_info['split_seed']}\n"
                f"  student: {len(frame)} objects, split seed {args.split_seed}\n"
                "Re-run train_teacher.py with the same --sample / --data-dir / --split-seed."
            )
        print(f"Teacher loaded from {teacher_dir} "
              f"(test eff {teacher_info['test_global_efficiency']:.4f})")

    # 3. Train ---------------------------------------------------------------
    torch.manual_seed(args.init_seed)   # fixed starting weights (reproducible runs)
    model = build(args.model, X.shape[1], layout, hidden_layers=hidden)
    print(f"Student: {args.model}, {count_parameters(model):,} parameters, "
          f"alpha={args.alpha}, T={args.temperature}")
    model, history, best_epoch = train(
        model, X, labels, frame, split,
        teacher_logits=teacher_logits, alpha=args.alpha, temperature=args.temperature,
        epochs=args.epochs, learning_rate=args.lr, batch_size=args.batch_size,
        seed=args.init_seed, device=device,
    )

    # 4. Test-set performance -------------------------------------------------
    test_idx = split["test"]
    test_scores = scores_for(model, X, test_idx, len(frame), device)
    result = evaluate(frame, test_scores, test_idx)

    # 5. Save everything ------------------------------------------------------
    torch.save(model.state_dict(), out / "model_weights.pt")
    # config.json in the main project's format
    config = {"features_to_use": features, "seed": args.split_seed}
    if is_cnn(args.model):
        config["model"] = preset["model"]
    else:
        config["hidden_layers"] = hidden
    save_json(config, out / "config.json")
    save_json({"features": features, "mean": mean.tolist(), "std": std.tolist()},
              out / "input_scaling.json")
    save_json({
        "name": name,
        "alpha": args.alpha,
        "temperature": args.temperature,
        "init_seed": args.init_seed,
        "model": args.model,
        "teacher": teacher,
        "features": features,
        "hidden_layers": hidden,
        "parameters": count_parameters(model),
        "best_epoch": best_epoch,
        "split_seed": args.split_seed,
        "data_dir": str(data_dir),
        "test_global_efficiency": result["global_efficiency"],
        "test_achieved_fpr": result["achieved_fpr"],
        "test_regions": region_efficiencies(result["passed"], result["truth_pt_gev"]),
        "history": history,
    }, out / "metrics.json")
    np.savez(out / "curves.npz", passed=result["passed"], truth_pt_gev=result["truth_pt_gev"])

    print(f"\nSTUDENT test efficiency: {result['global_efficiency']:.4f} "
          f"(FPR {result['achieved_fpr']:.4f})")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
