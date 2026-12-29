"""
Compare students SEED BY SEED (compare.py shows only the first seed of each group).

For every student run in one folder (e.g. the Run 6 seed sweep) it shows how much
the result depends on the initialization seed, and the PAIRED gain of each
distilled student over the student alpha=0 (no teacher) with the same seed.
Baseline = the TOB pT cut (no network).

Reads   <runs-dir>/*/metrics.json and curves.npz
Writes  <runs-dir>/seeds_table.csv          one row per run (validation + test)
        <runs-dir>/seeds_gain.csv           paired gain vs alpha = 0, per seed
        <runs-dir>/seeds_efficiency_vs_pt.png
        <runs-dir>/seeds_global.png

Run from this folder:
    python compare_seeds.py --runs-dir run_full_data/seed_sweep --teacher-dir run_full_data/teacher_mlp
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


def to_path(d):
    return Path(d) if Path(d).is_absolute() else HERE / d


def load_students(runs):
    rows, curves = [], {}
    for metrics_file in sorted(runs.glob("*/metrics.json")):
        m = json.loads(metrics_file.read_text())
        if m.get("name") == "teacher":
            continue
        best = next(h for h in m["history"] if h["epoch"] == m["best_epoch"])
        hidden = "x".join(map(str, m.get("hidden_layers") or [])) or m.get("model", "?")
        row = {
            "run": metrics_file.parent.name,
            "student": f"{m.get('model', 'mlp')} {hidden}",
            "alpha": float(m.get("alpha", 0.0)),
            "temperature": float(m.get("temperature", 1.0)),
            "teacher": m.get("teacher") or "-",
            "seed": int(m["init_seed"]),
            "best_epoch": m["best_epoch"],
            "val_eff": best["val_efficiency"],
            "test_eff": m["test_global_efficiency"],
            "test_fpr": m["test_achieved_fpr"],
        }
        row.update({f"eff_{r}": m["test_regions"][r] for r in REGIONS})
        rows.append(row)
        c = np.load(metrics_file.parent / "curves.npz")
        curves[row["run"]] = efficiency_vs_pt(c["passed"], c["truth_pt_gev"])
    return pd.DataFrame(rows), curves


def version(row):
    if row["alpha"] == 0:
        return "student alpha=0"
    return f"from {row['teacher']}, alpha={row['alpha']:g}, T={row['temperature']:g}"


def paired_gains(df):
    """Gain of every distilled run over the student alpha=0 run of the same network and seed (in pp)."""
    base = df[df.alpha == 0].set_index(["student", "seed"])
    cols = ["val_eff", "test_eff"] + [f"eff_{r}" for r in REGIONS]
    out = []
    for _, row in df[df.alpha > 0].iterrows():
        key = (row["student"], row["seed"])
        if key not in base.index:
            continue
        gain = {c: 100 * (row[c] - base.loc[key, c]) for c in cols}
        out.append({"student": row["student"], "version": row["version"], "seed": row["seed"], **gain})
    out = pd.DataFrame(out)
    return out.sort_values(["student", "version", "seed"]).reset_index(drop=True) if not out.empty else out


def plot_pt(df, curves, gains, teacher_dirs, out_file):
    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(9, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1.6]})

    for i, teacher_dir in enumerate(teacher_dirs):
        c = np.load(teacher_dir / "curves.npz")
        if i == 0 and "tob_passed" in c:
            x, y, e = efficiency_vs_pt(c["tob_passed"], c["tob_truth_pt_gev"])
            top.errorbar(x, y, e, fmt="s", color="black", ms=4, label="Baseline: TOB pT cut")
        x, y, _ = efficiency_vs_pt(c["passed"], c["truth_pt_gev"])
        top.plot(x, y, ":", color="grey", lw=2, label=f"Teacher ({teacher_dir.name})")

    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    groups = list(df.groupby(["student", "version"], sort=True))
    base_by_seed = {}
    for k, ((student, ver), group) in enumerate(groups):
        color = colors[k % len(colors)]
        ys = []
        for _, row in group.iterrows():
            x, y, _ = curves[row["run"]]
            top.plot(x, y, "-", color=color, lw=0.8, alpha=0.35)
            ys.append(pd.Series(y, index=x))
            if row["alpha"] == 0:
                base_by_seed[(student, row["seed"])] = pd.Series(y, index=x)
        mean = pd.concat(ys, axis=1).mean(axis=1)
        top.plot(mean.index, mean.values, "-", color=color, lw=2.2,
                 label=f"{student}, {ver}: mean of {len(group)} seeds (thin = each seed)")

    # Lower panel: distilled - student alpha=0, per seed (thin) and mean +- standard error
    for k, ((student, ver), group) in enumerate(groups):
        if group["alpha"].iloc[0] == 0:
            continue
        color = colors[k % len(colors)]
        diffs = []
        for _, row in group.iterrows():
            base = base_by_seed.get((student, row["seed"]))
            if base is None:
                continue
            x, y, _ = curves[row["run"]]
            d = (pd.Series(y, index=x) - base).dropna() * 100
            bottom.plot(d.index, d.values, "-", color=color, lw=0.8, alpha=0.35)
            diffs.append(d)
        if diffs:
            d = pd.concat(diffs, axis=1)
            mean, sem = d.mean(axis=1), d.std(axis=1) / np.sqrt(d.shape[1])
            bottom.plot(mean.index, mean.values, "-", color=color, lw=2.2)
            bottom.fill_between(mean.index, mean - sem, mean + sem, color=color, alpha=0.2)

    top.set_ylabel("Tau efficiency")
    top.set_ylim(0, 1.05)
    top.axvline(25, color="lightgrey", lw=1)
    top.legend(fontsize=7, loc="lower right")
    top.set_title("Test set, 0.5% background-event FPR - every seed")
    bottom.axhline(0, color="black", lw=1)
    bottom.set_ylabel("Distilled - student alpha=0\nsame seed [pp]")
    bottom.set_xlabel("Truth tau pT [GeV]   (band = mean +- standard error over seeds)")
    fig.tight_layout()
    fig.savefig(out_file, dpi=150)
    plt.close(fig)


def plot_global(df, gains, out_file):
    versions = sorted(df["version"].unique(), key=lambda v: (not v.startswith("student alpha=0"), v))
    seeds = sorted(df["seed"].unique())
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.5))

    # Left: test efficiency per seed, one line per seed connecting the versions
    table = df.pivot_table(index="seed", columns="version", values="test_eff")[versions] * 100
    for seed in seeds:
        left.plot(range(len(versions)), table.loc[seed], "o-", alpha=0.7, label=f"seed {seed}")
    left.errorbar(range(len(versions)), table.mean(), table.std(), fmt="D", color="black",
                  ms=7, capsize=6, lw=2, label="mean +- std")
    left.set_xticks(range(len(versions)))
    left.set_xticklabels([v.replace(", ", "\n") for v in versions], fontsize=8)
    left.set_ylabel("Test efficiency [%]")
    left.set_title("Each seed (same seed = same line)")
    left.legend(fontsize=7, ncol=2)

    # Right: paired gain per seed
    if not gains.empty:
        gver = sorted(gains["version"].unique())
        width = 0.8 / len(gver)
        for j, ver in enumerate(gver):
            g = gains[gains.version == ver].set_index("seed").reindex(seeds)["test_eff"]
            xs = np.arange(len(seeds)) + (j - (len(gver) - 1) / 2) * width
            right.bar(xs, g.values, width, label=ver)
            sem = g.std() / np.sqrt(g.notna().sum())
            right.axhline(g.mean(), ls="--", lw=1, color=f"C{j}")
            right.axhspan(g.mean() - sem, g.mean() + sem, color=f"C{j}", alpha=0.12)
        right.axhline(0, color="black", lw=1)
        right.set_xticks(range(len(seeds)))
        right.set_xticklabels([f"seed {s}" for s in seeds])
        right.set_ylabel("Test gain vs student alpha=0, same seed [pp]")
        right.set_title("Paired gain (dashed = mean, band = +- standard error)")
        right.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_file, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description="Compare students seed by seed.")
    p.add_argument("--runs-dir", default="runs",
                   help="Folder with the student run folders, e.g. run_full_data/seed_sweep")
    p.add_argument("--teacher-dir", nargs="*", default=[],
                   help="Teacher run folders to draw as reference, e.g. run_full_data/teacher_mlp")
    args = p.parse_args()
    runs = to_path(args.runs_dir)
    teacher_dirs = sorted(runs.glob("teacher_*")) + [to_path(d) for d in args.teacher_dir]

    df, curves = load_students(runs)
    if df.empty:
        raise SystemExit(f"No student runs found in {runs}.")
    df["version"] = df.apply(version, axis=1)
    gains = paired_gains(df)
    df.drop(columns="version").to_csv(runs / "seeds_table.csv", index=False)
    gains.to_csv(runs / "seeds_gain.csv", index=False)

    pd.set_option("display.width", 200)
    pct = lambda s: (100 * s).round(2)  # noqa: E731
    print(f"Runs in {runs}  (test set, 0.5% background-event FPR, efficiencies in %)\n")
    for student, sdf in df.groupby("student"):
        print(f"=== Student {student} ===")
        print("\nTest efficiency per seed:")
        print(pct(sdf.pivot_table(index="seed", columns="version", values="test_eff")).to_string())
        print("\nValidation efficiency per seed (best epoch):")
        print(pct(sdf.pivot_table(index="seed", columns="version", values="val_eff")).to_string())
        print("\nSpread over seeds:")
        cols = ["val_eff", "test_eff"] + [f"eff_{r}" for r in REGIONS]
        spread = sdf.groupby("version")[cols].agg(["mean", "std", "min", "max"])
        print(pct(spread).T.to_string())
        sg = gains[gains.student == student] if not gains.empty else gains
        if not sg.empty:
            print("\nPaired gain vs student alpha=0 with the same seed [percentage points]:")
            print(sg.drop(columns="student").round(2).to_string(index=False))
            for ver, g in sg.groupby("version"):
                n = len(g)
                print(f"\n{ver}:")
                for c in ["val_eff", "test_eff"] + [f"eff_{r}" for r in REGIONS]:
                    print(f"  {c:12s} mean {g[c].mean():+.2f}  std {g[c].std():.2f}  "
                          f"standard error {g[c].std() / np.sqrt(n):.2f}  "
                          f"positive in {(g[c] > 0).sum()}/{n} seeds")
        print()

    plot_pt(df, curves, gains, teacher_dirs, runs / "seeds_efficiency_vs_pt.png")
    plot_global(df, gains, runs / "seeds_global.png")
    print(f"Plots: {runs / 'seeds_efficiency_vs_pt.png'}\n       {runs / 'seeds_global.png'}")


if __name__ == "__main__":
    main()
