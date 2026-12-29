"""
Compare students trained with DIFFERENT ALPHA values (Run 7).

compare.py shows one curve per group and only the first seed. This script
compares the alpha values over the same seeds:

  * alpha is CHOSEN on the validation set (mean over seeds),
  * every alpha is compared with the student alpha=0 (no teacher) of the SAME seed
  (baseline = the TOB pT cut, no network)
    (paired gain), globally and in each pT region,
  * the test set is reported for all alphas, and separately for the chosen one.

Reads   */metrics.json and curves.npz in every --runs-dir (e.g. seed_sweep has
        alpha = 0 and 0.5, alpha_sweep has the other alphas)
Writes  <out-dir>/alpha_table.csv            one row per run
        <out-dir>/alpha_summary.csv          mean / std / paired gain per alpha
        <out-dir>/alpha_vs_efficiency.png    efficiency and paired gain vs alpha
        <out-dir>/alpha_efficiency_vs_pt.png efficiency vs pT, one curve per alpha
        <out-dir>/alpha_region_gain.png      paired gain per pT region and alpha

Run from this folder:
    python compare_alpha.py --runs-dir run_full_data/seed_sweep run_full_data/alpha_sweep \
        --seeds 1 42 123 --teacher-dir run_full_data/teacher_mlp --out-dir run_full_data/alpha_sweep
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import efficiency_vs_pt  # noqa: E402

HERE = Path(__file__).resolve().parent
REGIONS = ["25-32", "32-40", "40-60", "60-120"]
EFF_COLS = ["val_eff", "test_eff"] + [f"eff_{r}" for r in REGIONS]
LABELS = {"val_eff": "Validation", "test_eff": "Test (global)",
          **{f"eff_{r}": f"Test {r} GeV" for r in REGIONS}}


def to_path(d):
    return Path(d) if Path(d).is_absolute() else HERE / d


def load_students(run_dirs, seeds, student):
    rows, curves = [], {}
    for runs in run_dirs:
        for metrics_file in sorted(runs.glob("*/metrics.json")):
            m = json.loads(metrics_file.read_text())
            if m.get("name") == "teacher":
                continue
            hidden = "x".join(map(str, m.get("hidden_layers") or [])) or m.get("model", "?")
            name = f"{m.get('model', 'mlp')} {hidden}"
            seed = int(m["init_seed"])
            if (seeds and seed not in seeds) or (student and hidden != student):
                continue
            best = next(h for h in m["history"] if h["epoch"] == m["best_epoch"])
            row = {"run": metrics_file.parent.name, "folder": runs.name, "student": name,
                   "alpha": float(m.get("alpha", 0.0)), "temperature": float(m.get("temperature", 1.0)),
                   "teacher": m.get("teacher") or "-", "seed": seed, "best_epoch": m["best_epoch"],
                   "val_eff": 100 * best["val_efficiency"],
                   "test_eff": 100 * m["test_global_efficiency"],
                   "test_fpr": 100 * m["test_achieved_fpr"]}
            row.update({f"eff_{r}": 100 * m["test_regions"][r] for r in REGIONS})
            rows.append(row)
            c = np.load(metrics_file.parent / "curves.npz")
            curves[(row["alpha"], seed)] = efficiency_vs_pt(c["passed"], c["truth_pt_gev"])
    df = pd.DataFrame(rows)
    if df.empty:
        return df, curves
    if df["student"].nunique() > 1:
        raise SystemExit(f"Several students found {sorted(df['student'].unique())}; "
                         "choose one with --student, e.g. --student 8x4")
    if df["temperature"].nunique() > 1:
        raise SystemExit("Runs with different temperatures found; this script compares alpha at one T.")
    dup = df[df.duplicated(["alpha", "seed"], keep=False)]
    if not dup.empty:
        raise SystemExit(f"The same alpha and seed appear twice:\n{dup[['folder', 'run']]}")
    return df.sort_values(["alpha", "seed"]).reset_index(drop=True), curves


def complete_seeds(df):
    """Keep only seeds that have every alpha, so every alpha is averaged over the same seeds."""
    n_alpha = df["alpha"].nunique()
    counts = df.groupby("seed")["alpha"].nunique()
    full = counts[counts == n_alpha].index
    dropped = sorted(set(df["seed"]) - set(full))
    if dropped:
        print(f"NOTE: seeds {dropped} do not have every alpha yet and are left out.")
    return df[df["seed"].isin(full)].copy()


def summarise(df):
    out = {}
    for col in EFF_COLS:
        table = df.pivot_table(index="seed", columns="alpha", values=col)
        gain = table.sub(table[0.0], axis=0)
        n = len(table)
        out[col] = pd.DataFrame({"mean": table.mean(), "std": table.std(),
                                 "gain": gain.mean(), "gain_std": gain.std(),
                                 "gain_se": gain.std() / np.sqrt(n),
                                 "gain_positive": (gain > 0).sum()})
    return pd.concat(out, axis=1)


def plot_vs_alpha(df, summary, best_alpha, out_file):
    alphas = sorted(df["alpha"].unique())
    seeds = sorted(df["seed"].unique())
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    for col_i, col in enumerate(["val_eff", "test_eff"]):
        table = df.pivot_table(index="seed", columns="alpha", values=col)
        gain = table.sub(table[0.0], axis=0)
        top, bottom = axes[0, col_i], axes[1, col_i]
        for seed in seeds:
            top.plot(alphas, table.loc[seed], "o-", lw=1, alpha=0.5, label=f"seed {seed}")
            bottom.plot(alphas, gain.loc[seed], "o-", lw=1, alpha=0.5)
        s = summary[col]
        top.errorbar(alphas, s["mean"], s["std"], fmt="D-", color="black", lw=2, capsize=5,
                     label="mean +- std over seeds")
        bottom.errorbar(alphas, s["gain"], s["gain_se"], fmt="D-", color="black", lw=2, capsize=5,
                        label="mean +- standard error")
        bottom.axhline(0, color="grey", lw=1)
        for ax in (top, bottom):
            ax.axvline(best_alpha, color="tab:red", ls=":", lw=1.5)
        top.set_title(f"{LABELS[col]} efficiency"
                      + ("  (used to choose alpha)" if col == "val_eff" else ""))
        top.set_ylabel("efficiency [%]")
        bottom.set_ylabel("gain vs alpha = 0, same seed [pp]")
        bottom.set_xlabel("alpha")
        bottom.set_xticks(alphas)
        top.legend(fontsize=7)
        bottom.legend(fontsize=7)
    fig.suptitle(f"Red dotted line: alpha chosen on validation = {best_alpha:g}")
    fig.tight_layout()
    fig.savefig(out_file, dpi=150)
    plt.close(fig)


def plot_pt(df, curves, teacher_dirs, best_alpha, out_file):
    alphas = sorted(df["alpha"].unique())
    seeds = sorted(df["seed"].unique())
    cmap = plt.get_cmap("viridis")
    color = {a: ("black" if a == 0 else cmap(0.15 + 0.75 * i / max(1, len(alphas) - 2)))
             for i, a in enumerate([a for a in alphas if a != 0])} | {0.0: "black"}
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 8), sharex=True,
                                      gridspec_kw={"height_ratios": [3, 1.6]})
    for i, teacher_dir in enumerate(teacher_dirs):
        c = np.load(teacher_dir / "curves.npz")
        if i == 0 and "tob_passed" in c:
            x, y, e = efficiency_vs_pt(c["tob_passed"], c["tob_truth_pt_gev"])
            top.errorbar(x, y, e, fmt="s", color="grey", ms=3, label="Baseline: TOB pT cut")
        x, y, _ = efficiency_vs_pt(c["passed"], c["truth_pt_gev"])
        top.plot(x, y, ":", color="tab:red", lw=2, label=f"Teacher ({teacher_dir.name})")

    mean_curve = {}
    for a in alphas:
        ys = [pd.Series(curves[(a, s)][1], index=curves[(a, s)][0]) for s in seeds]
        mean_curve[a] = pd.concat(ys, axis=1)
        label = "student alpha = 0" if a == 0 else f"alpha = {a:g}"
        if a == best_alpha:
            label += "  <- chosen"
        top.plot(mean_curve[a].index, mean_curve[a].mean(axis=1), "-", color=color[a],
                 lw=2.5 if a in (0, best_alpha) else 1.3, label=label + f"  (mean of {len(seeds)} seeds)")
    for a in alphas:
        if a == 0:
            continue
        d = (mean_curve[a] - mean_curve[0.0]) * 100           # paired: same seed in same column
        mean, se = d.mean(axis=1), d.std(axis=1) / np.sqrt(d.shape[1])
        bottom.plot(mean.index, mean, "-", color=color[a], lw=2.5 if a == best_alpha else 1.3)
        if a == best_alpha:
            bottom.fill_between(mean.index, mean - se, mean + se, color=color[a], alpha=0.2)
    top.set_ylabel("Tau efficiency")
    top.set_ylim(0, 1.05)
    top.axvline(25, color="lightgrey", lw=1)
    top.legend(fontsize=7, loc="lower right")
    top.set_title("Test set, 0.5% background-event FPR")
    bottom.axhline(0, color="black", lw=1)
    bottom.set_ylabel("alpha - student alpha=0,\nsame seed [pp]")
    bottom.set_xlabel("Truth tau pT [GeV]   (band = mean +- standard error, chosen alpha)")
    fig.tight_layout()
    fig.savefig(out_file, dpi=150)
    plt.close(fig)


def plot_region_gain(summary, best_alpha, out_file):
    alphas = [a for a in summary.index if a != 0]
    cols = ["test_eff"] + [f"eff_{r}" for r in REGIONS]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    width = 0.8 / len(alphas)
    for j, a in enumerate(alphas):
        xs = np.arange(len(cols)) + (j - (len(alphas) - 1) / 2) * width
        g = [summary.loc[a, (c, "gain")] for c in cols]
        se = [summary.loc[a, (c, "gain_se")] for c in cols]
        ax.bar(xs, g, width, yerr=se, capsize=3, label=f"alpha = {a:g}" + ("  (chosen)" if a == best_alpha else ""),
               edgecolor="black" if a == best_alpha else None, lw=1.5 if a == best_alpha else 0)
    ax.axhline(0, color="black", lw=1)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([LABELS[c] for c in cols])
    ax.set_ylabel("Test gain vs alpha = 0, same seed [pp]")
    ax.set_title("Paired gain per pT region (error bar = standard error over seeds)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_file, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description="Compare students trained with different alpha.")
    p.add_argument("--runs-dir", nargs="+", required=True,
                   help="Folders with the student runs, e.g. run_full_data/seed_sweep run_full_data/alpha_sweep")
    p.add_argument("--seeds", nargs="*", type=int, default=None,
                   help="Use only these seeds (default: all seeds that have every alpha)")
    p.add_argument("--student", default=None, help="Hidden layers of the student to use, e.g. 8x4")
    p.add_argument("--teacher-dir", nargs="*", default=[], help="Teacher folders to draw as reference")
    p.add_argument("--out-dir", default=None, help="Where to write tables and plots (default: last --runs-dir)")
    args = p.parse_args()

    run_dirs = [to_path(d) for d in args.runs_dir]
    out_dir = to_path(args.out_dir) if args.out_dir else run_dirs[-1]
    out_dir.mkdir(parents=True, exist_ok=True)
    teacher_dirs = [to_path(d) for d in args.teacher_dir]

    df, curves = load_students(run_dirs, set(args.seeds or []), args.student)
    if df.empty:
        raise SystemExit("No student runs found.")
    if 0.0 not in set(df["alpha"]):
        raise SystemExit("No alpha = 0 (student alpha=0) runs found; add the folder that has them to --runs-dir.")
    df = complete_seeds(df)
    if df.empty:
        raise SystemExit("No seed has every alpha yet.")
    seeds = sorted(int(s) for s in df["seed"].unique())
    alphas = sorted(float(a) for a in df["alpha"].unique())
    summary = summarise(df)
    df.to_csv(out_dir / "alpha_table.csv", index=False)
    summary.to_csv(out_dir / "alpha_summary.csv")

    pd.set_option("display.width", 220)
    student = df["student"].iloc[0]
    print(f"Student {student}, T = {df['temperature'].iloc[0]:g}, seeds {seeds}, alphas {alphas}")
    print("Efficiencies in %, gains in percentage points (pp), paired by seed.\n")

    # 1. Choose alpha on validation
    print("=== 1. Validation efficiency (used to choose alpha) ===")
    print(df.pivot_table(index="seed", columns="alpha", values="val_eff").round(2).to_string())
    print()
    print(summary["val_eff"].round(2).to_string())
    best_alpha = float(summary[("val_eff", "mean")].idxmax())
    s = summary.loc[best_alpha, "val_eff"]
    print(f"\n-> alpha chosen on validation: {best_alpha:g} "
          f"(mean {s['mean']:.2f}%, gain vs alpha=0 {s['gain']:+.2f} +- {s['gain_se']:.2f} pp)")
    if best_alpha != 0 and abs(s["gain"]) < 2 * s["gain_se"]:
        print("   Its validation gain is less than 2 standard errors: not clearly better than alpha = 0.")

    # 2. Test results
    print("\n=== 2. Test efficiency per seed ===")
    print(df.pivot_table(index="seed", columns="alpha", values="test_eff").round(2).to_string())
    print("\n=== 3. Test: mean over seeds and paired gain vs alpha = 0, per pT region ===")
    rows = []
    for a in alphas:
        r = {"alpha": a}
        for c in ["test_eff"] + [f"eff_{x}" for x in REGIONS]:
            m = summary.loc[a, c]
            r[LABELS[c]] = f"{m['mean']:.2f}" if a == 0 else \
                f"{m['mean']:.2f} ({m['gain']:+.2f} +- {m['gain_se']:.2f})"
        rows.append(r)
    print(pd.DataFrame(rows).set_index("alpha").to_string())
    print("   format: mean efficiency (gain vs alpha=0 +- standard error)")

    t = summary.loc[best_alpha, "test_eff"]
    print(f"\n=== 4. Chosen alpha = {best_alpha:g} on the test set ===")
    print(f"test efficiency {t['mean']:.2f}% +- {t['std']:.2f} (std over seeds), "
          f"gain vs alpha = 0: {t['gain']:+.2f} +- {t['gain_se']:.2f} pp, "
          f"positive in {int(t['gain_positive'])}/{len(seeds)} seeds")

    plot_vs_alpha(df, summary, best_alpha, out_dir / "alpha_vs_efficiency.png")
    plot_pt(df, curves, teacher_dirs, best_alpha, out_dir / "alpha_efficiency_vs_pt.png")
    plot_region_gain(summary, best_alpha, out_dir / "alpha_region_gain.png")
    print(f"\nTables: {out_dir / 'alpha_table.csv'}, {out_dir / 'alpha_summary.csv'}")
    print(f"Plots:  {out_dir / 'alpha_vs_efficiency.png'}\n"
          f"        {out_dir / 'alpha_efficiency_vs_pt.png'}\n"
          f"        {out_dir / 'alpha_region_gain.png'}")


if __name__ == "__main__":
    main()
