"""
STEP 3 - Compare teachers, students alpha=0 (no teacher) and distilled students.
Baseline = the TOB pT cut (no network).

Reads every run in runs/ and writes:
    runs/comparison.csv     one row per run
    runs/summary.csv        mean +- spread over seeds, per (student, teacher, alpha, T)
    runs/efficiency_vs_pt.png

All efficiencies are on the TEST set, at 0.5% background-event FPR.

Run from the distillation/ folder:
    python compare.py
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import efficiency_vs_pt  # noqa: E402

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"      # changed with --runs-dir
EXTRA_TEACHERS = []       # teacher folders outside RUNS, added with --teacher-dir
REGIONS = ["25-32", "32-40", "40-60", "60-120"]
TEST_OF = {"cnn_same": "A", "mlp_same": "A", "cnn_rich": "B", "mlp_rich": "B", "mlp": "C"}


def teacher_dirs():
    return sorted(RUNS.glob("teacher_*")) + EXTRA_TEACHERS


def load_runs():
    rows = []
    metrics_files = sorted(RUNS.glob("*/metrics.json")) + [d / "metrics.json" for d in EXTRA_TEACHERS]
    for metrics_file in metrics_files:
        m = json.loads(metrics_file.read_text())
        is_teacher = m["name"] == "teacher"
        teacher = m.get("model") if is_teacher else m.get("teacher")
        row = {
            "run": metrics_file.parent.name,
            "kind": "teacher" if is_teacher else "student",
            "model": m.get("model", "mlp"),
            "teacher": teacher or "-",
            "test": TEST_OF.get(teacher, "-") if teacher else "-",
            "alpha": m.get("alpha", np.nan),
            "temperature": m.get("temperature", np.nan),
            "seed": m.get("init_seed", np.nan),
            "params": m["parameters"],
            "global_eff": m["test_global_efficiency"],
            "fpr": m["test_achieved_fpr"],
        }
        row.update({f"eff_{r}": m["test_regions"][r] for r in REGIONS})
        rows.append(row)
    # The baseline (TOB pT cut) is the same in every teacher folder; take the first.
    for tob_file in [d / "tob_baseline.json" for d in teacher_dirs()
                     if (d / "tob_baseline.json").is_file()][:1]:
        t = json.loads(tob_file.read_text())
        row = {"run": "Baseline: TOB pT cut", "kind": "baseline", "model": "-", "teacher": "-",
               "test": "-", "params": 0,
               "global_eff": t["test_global_efficiency"], "fpr": t["test_achieved_fpr"]}
        row.update({f"eff_{r}": t["test_regions"][r] for r in REGIONS})
        rows.append(row)
    return pd.DataFrame(rows)


def summarise(df):
    """Average the students over seeds."""
    students = df[df.kind == "student"]
    if students.empty:
        return students
    keys = ["model", "params", "test", "teacher", "alpha", "temperature"]
    cols = ["global_eff"] + [f"eff_{r}" for r in REGIONS]
    g = students.groupby(keys)[cols]
    summary = g.mean().add_suffix("_mean").join(g.std().add_suffix("_std"))
    summary["n_seeds"] = students.groupby(keys).size()
    return summary.reset_index().sort_values(keys)


def plot(df):
    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(8, 7.5), sharex=True, gridspec_kw={"height_ratios": [3, 1.3]}
    )

    # Baseline (TOB pT cut) and teachers --------------------------------------------------
    for i, teacher_dir in enumerate(teacher_dirs()):
        c = np.load(teacher_dir / "curves.npz")
        if i == 0:
            x, y, e = efficiency_vs_pt(c["tob_passed"], c["tob_truth_pt_gev"])
            top.errorbar(x, y, e, fmt="s", color="black", ms=4, label="Baseline: TOB pT cut")
        name = teacher_dir.name.replace("teacher_", "")
        x, y, e = efficiency_vs_pt(c["passed"], c["truth_pt_gev"])
        top.errorbar(x, y, e, fmt=":", color="grey", lw=2 if i == 0 else 1.2,
                     label=f"Teacher {name} (test {TEST_OF.get(name, '?')})")

    # Students: one curve per group (first seed, to keep the plot readable).
    # The lower panel compares each distilled student with the student alpha=0
    # student (alpha = 0) of the SAME student model.
    students = df[df.kind == "student"].sort_values(["model", "params", "alpha", "teacher", "temperature", "seed"])
    baseline_curves = {}
    for (model, params, alpha, teacher, temp), group in students.groupby(
            ["model", "params", "alpha", "teacher", "temperature"], sort=True):
        model_key = (model, params)
        model = f"{model} ({params:,} par.)"
        c = np.load(RUNS / group.iloc[0]["run"] / "curves.npz")
        x, y, e = efficiency_vs_pt(c["passed"], c["truth_pt_gev"])
        if alpha == 0:
            label, style = f"Student {model}, alpha=0 (no teacher)", "--"
        else:
            label = (f"Student {model} from {teacher} (test {TEST_OF.get(teacher, '?')}), "
                     f"alpha={alpha:g}, T={temp:g}")
            style = "-"
        line = top.errorbar(x, y, e, fmt=style, lw=1.5, capsize=0, label=label)
        if alpha == 0:
            baseline_curves[model_key] = (x, y)
        elif model_key in baseline_curves:
            bx, by = baseline_curves[model_key]
            common = np.intersect1d(bx, x)
            dy = y[np.isin(x, common)] - by[np.isin(bx, common)]
            bottom.plot(common, dy, style, color=line[0].get_color())

    top.set_ylabel("Tau efficiency")
    top.set_ylim(0, 1.05)
    top.axvline(25, color="lightgrey", lw=1)
    top.legend(fontsize=7, loc="lower right")
    top.set_title("Test set, 0.5% background-event FPR")
    bottom.axhline(0, color="black", lw=1)
    bottom.set_ylabel("Distilled minus\nstudent alpha=0")
    bottom.set_xlabel("Truth tau pT [GeV]")
    fig.tight_layout()
    fig.savefig(RUNS / "efficiency_vs_pt.png", dpi=150)
    print(f"Plot: {RUNS / 'efficiency_vs_pt.png'}")


def main():
    global RUNS
    import argparse
    p = argparse.ArgumentParser(description="Compare the runs in one folder.")
    p.add_argument("--runs-dir", default="runs",
                   help="Folder with the run folders (default: runs). Relative paths are inside "
                        "this code folder, e.g. run_full_data/seed_sweep. Outputs are written there.")
    p.add_argument("--teacher-dir", nargs="*", default=[],
                   help="Extra teacher run folders outside --runs-dir, e.g. run_full_data/teacher_mlp")
    args = p.parse_args()
    to_path = lambda d: Path(d) if Path(d).is_absolute() else HERE / d  # noqa: E731
    RUNS = to_path(args.runs_dir)
    EXTRA_TEACHERS.extend(to_path(d) for d in args.teacher_dir)

    df = load_runs()
    if df.empty:
        raise SystemExit(f"No runs found in {RUNS}. Train a teacher and some students first.")
    df.to_csv(RUNS / "comparison.csv", index=False)
    summary = summarise(df)
    if not summary.empty:
        summary.to_csv(RUNS / "summary.csv", index=False)

    pd.set_option("display.width", 200)
    print("\nAll runs (test set, 0.5% background-event FPR):")
    show = ["run", "kind", "test", "params", "global_eff"] + [f"eff_{r}" for r in REGIONS]
    print(df[show].round(4).to_string(index=False))
    if not summary.empty:
        print("\nStudents averaged over seeds (test A = teacher on same inputs, "
              "test B = teacher on richer inputs, - = no teacher):")
        show = ["model", "params", "test", "teacher", "alpha", "temperature", "global_eff_mean",
                "global_eff_std", "n_seeds"] + [f"eff_{r}_mean" for r in REGIONS]
        print(summary[show].round(4).to_string(index=False))
    plot(df)


if __name__ == "__main__":
    main()
