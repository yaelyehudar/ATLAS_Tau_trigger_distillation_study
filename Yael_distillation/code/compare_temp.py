"""
Compare distilled students trained with DIFFERENT TEMPERATURES T (Run 8).

All distilled students use the same alpha (the one chosen in Run 7). Every
student is compared, seed by seed, with:

  * the student alpha=0 (no teacher) of the same seed  -> does distillation help?
  (baseline = the TOB pT cut, no network)
  * the T = 1 student of the same seed                 -> does a temperature help
                                                           beyond plain distillation?

T is CHOSEN on the validation set (mean over seeds); the test set is reported
for all T and separately for the chosen one.

Reads   */metrics.json and curves.npz in every --runs-dir
        (e.g. seed_sweep: alpha = 0, alpha_sweep / seed_sweep: T = 1, temp_sweep: T > 1)
Writes  <out-dir>/temp_table.csv             one row per run
        <out-dir>/temp_summary.csv           mean / std / paired gains per setting
        <out-dir>/temp_vs_efficiency.png     efficiency and paired gain vs T
        <out-dir>/temp_efficiency_vs_pt.png  efficiency vs pT, one curve per T
        <out-dir>/temp_region_gain.png       paired gain per pT region and T

Run from this folder:
    python compare_temp.py --alpha 0.5 \
        --runs-dir run_full_data/seed_sweep run_full_data/alpha_sweep run_full_data/temp_sweep \
        --seeds 1 42 123 --teacher-dir run_full_data/teacher_mlp --out-dir run_full_data/temp_sweep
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
BASE = "student alpha=0"   # setting name of the alpha = 0 runs


def to_path(d):
    return Path(d) if Path(d).is_absolute() else HERE / d


def setting_name(t):
    return f"T={t:g}"


def load_students(run_dirs, alpha, seeds, student):
    """Student alpha=0 runs (no teacher) and distilled runs with the given alpha, any T."""
    rows, curves = [], {}
    for runs in run_dirs:
        for metrics_file in sorted(runs.glob("*/metrics.json")):
            m = json.loads(metrics_file.read_text())
            if m.get("name") == "teacher":
                continue
            a = float(m.get("alpha", 0.0))
            if a != 0 and not np.isclose(a, alpha):
                continue
            hidden = "x".join(map(str, m.get("hidden_layers") or [])) or m.get("model", "?")
            seed = int(m["init_seed"])
            if (seeds and seed not in seeds) or (student and hidden != student):
                continue
            t = float(m.get("temperature", 1.0))
            best = next(h for h in m["history"] if h["epoch"] == m["best_epoch"])
            row = {"run": metrics_file.parent.name, "folder": runs.name,
                   "student": f"{m.get('model', 'mlp')} {hidden}", "alpha": a,
                   "temperature": t, "setting": BASE if a == 0 else setting_name(t),
                   "teacher": m.get("teacher") or "-", "seed": seed, "best_epoch": m["best_epoch"],
                   "val_eff": 100 * best["val_efficiency"],
                   "test_eff": 100 * m["test_global_efficiency"],
                   "test_fpr": 100 * m["test_achieved_fpr"]}
            row.update({f"eff_{r}": 100 * m["test_regions"][r] for r in REGIONS})
            rows.append(row)
            c = np.load(metrics_file.parent / "curves.npz")
            curves[(row["setting"], seed)] = efficiency_vs_pt(c["passed"], c["truth_pt_gev"])
    df = pd.DataFrame(rows)
    if df.empty:
        return df, curves
    if df["student"].nunique() > 1:
        raise SystemExit(f"Several students found {sorted(df['student'].unique())}; "
                         "choose one with --student, e.g. --student 8x4")
    dup = df[df.duplicated(["setting", "seed"], keep=False)]
    if not dup.empty:
        raise SystemExit(f"The same setting and seed appear twice:\n{dup[['folder', 'run', 'setting', 'seed']]}")
    return df, curves


def order(settings):
    temps = sorted(float(s[2:]) for s in settings if s != BASE)
    return ([BASE] if BASE in settings else []) + [setting_name(t) for t in temps]


def complete_seeds(df):
    """Keep only seeds that have the student alpha=0 and every T, so all are averaged over the same seeds."""
    n = df["setting"].nunique()
    counts = df.groupby("seed")["setting"].nunique()
    full = counts[counts == n].index
    dropped = sorted(int(s) for s in set(df["seed"]) - set(full))
    if dropped:
        print(f"NOTE: seeds {dropped} do not have every setting yet and are left out.")
    return df[df["seed"].isin(full)].copy()


def summarise(df, settings):
    out = {}
    for col in EFF_COLS:
        table = df.pivot_table(index="seed", columns="setting", values=col)[settings]
        n = len(table)
        parts = {"mean": table.mean(), "std": table.std()}
        for ref in (BASE, setting_name(1.0)):
            if ref not in table:
                continue
            gain = table.sub(table[ref], axis=0)
            tag = "vs_base" if ref == BASE else "vs_T1"
            parts[f"gain_{tag}"] = gain.mean()
            parts[f"gain_{tag}_se"] = gain.std() / np.sqrt(n)
            parts[f"gain_{tag}_positive"] = (gain > 0).sum()
        out[col] = pd.DataFrame(parts)
    return pd.concat(out, axis=1)


def plot_vs_temp(df, summary, settings, best, out_file):
    temps = [float(s[2:]) for s in settings if s != BASE]
    t_settings = [setting_name(t) for t in temps]
    seeds = sorted(df["seed"].unique())
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    for col_i, col in enumerate(["val_eff", "test_eff"]):
        table = df.pivot_table(index="seed", columns="setting", values=col)
        gain = table.sub(table[BASE], axis=0)
        top, bottom = axes[0, col_i], axes[1, col_i]
        for k, seed in enumerate(seeds):
            line, = top.plot(temps, table.loc[seed, t_settings], "o-", lw=1, alpha=0.5, label=f"seed {seed}")
            top.axhline(table.loc[seed, BASE], color=line.get_color(), ls="--", lw=0.8, alpha=0.5)
            bottom.plot(temps, gain.loc[seed, t_settings], "o-", lw=1, alpha=0.5, color=line.get_color())
        s = summary[col].loc[t_settings]
        top.errorbar(temps, s["mean"], s["std"], fmt="D-", color="black", lw=2, capsize=5,
                     label="mean +- std over seeds")
        top.axhline(summary[col].loc[BASE, "mean"], color="black", ls="--", lw=1.5,
                    label="student alpha = 0 (dashed, mean)")
        bottom.errorbar(temps, s["gain_vs_base"], s["gain_vs_base_se"], fmt="D-", color="black",
                        lw=2, capsize=5, label="mean +- standard error")
        bottom.axhline(0, color="grey", lw=1)
        for ax in (top, bottom):
            ax.axvline(float(best[2:]), color="tab:red", ls=":", lw=1.5)
        top.set_title(f"{LABELS[col]} efficiency" + ("  (used to choose T)" if col == "val_eff" else ""))
        top.set_ylabel("efficiency [%]")
        bottom.set_ylabel("gain vs student alpha=0,\nsame seed [pp]")
        bottom.set_xlabel("temperature T")
        bottom.set_xticks(temps)
        top.legend(fontsize=7)
        bottom.legend(fontsize=7)
    fig.suptitle(f"alpha = {df.loc[df.alpha > 0, 'alpha'].iloc[0]:g}.  "
                 f"Red dotted line: T chosen on validation = {best[2:]}")
    fig.tight_layout()
    fig.savefig(out_file, dpi=150)
    plt.close(fig)


def plot_pt(df, curves, settings, teacher_dirs, best, out_file):
    seeds = sorted(df["seed"].unique())
    t_settings = [s for s in settings if s != BASE]
    cmap = plt.get_cmap("plasma")
    color = {BASE: "black"} | {s: cmap(0.1 + 0.7 * i / max(1, len(t_settings) - 1))
                               for i, s in enumerate(t_settings)}
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 8), sharex=True,
                                      gridspec_kw={"height_ratios": [3, 1.6]})
    for i, teacher_dir in enumerate(teacher_dirs):
        c = np.load(teacher_dir / "curves.npz")
        if i == 0 and "tob_passed" in c:
            x, y, e = efficiency_vs_pt(c["tob_passed"], c["tob_truth_pt_gev"])
            top.errorbar(x, y, e, fmt="s", color="grey", ms=3, label="Baseline: TOB pT cut")
        x, y, _ = efficiency_vs_pt(c["passed"], c["truth_pt_gev"])
        top.plot(x, y, ":", color="tab:green", lw=2, label=f"Teacher ({teacher_dir.name})")

    curves_by = {}
    for s in settings:
        ys = [pd.Series(curves[(s, seed)][1], index=curves[(s, seed)][0]) for seed in seeds]
        curves_by[s] = pd.concat(ys, axis=1)
        label = "student alpha = 0" if s == BASE else s
        if s == best:
            label += "  <- chosen"
        top.plot(curves_by[s].index, curves_by[s].mean(axis=1), "-", color=color[s],
                 lw=2.5 if s in (BASE, best) else 1.3, label=label + f"  (mean of {len(seeds)} seeds)")
    for s in t_settings:
        d = (curves_by[s] - curves_by[BASE]) * 100           # paired: same seed in same column
        mean, se = d.mean(axis=1), d.std(axis=1) / np.sqrt(d.shape[1])
        bottom.plot(mean.index, mean, "-", color=color[s], lw=2.5 if s == best else 1.3, label=s)
        if s == best:
            bottom.fill_between(mean.index, mean - se, mean + se, color=color[s], alpha=0.2)
    top.set_ylabel("Tau efficiency")
    top.set_ylim(0, 1.05)
    top.axvline(25, color="lightgrey", lw=1)
    top.legend(fontsize=7, loc="lower right")
    top.set_title("Test set, 0.5% background-event FPR")
    bottom.axhline(0, color="black", lw=1)
    bottom.set_ylabel("T - student alpha=0,\nsame seed [pp]")
    bottom.set_xlabel("Truth tau pT [GeV]   (band = mean +- standard error, chosen T)")
    bottom.legend(fontsize=7, ncol=len(t_settings))
    fig.tight_layout()
    fig.savefig(out_file, dpi=150)
    plt.close(fig)


def plot_region_gain(summary, settings, best, out_file):
    t_settings = [s for s in settings if s != BASE]
    cols = ["test_eff"] + [f"eff_{r}" for r in REGIONS]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    width = 0.8 / len(t_settings)
    for j, s in enumerate(t_settings):
        xs = np.arange(len(cols)) + (j - (len(t_settings) - 1) / 2) * width
        g = [summary.loc[s, (c, "gain_vs_base")] for c in cols]
        se = [summary.loc[s, (c, "gain_vs_base_se")] for c in cols]
        ax.bar(xs, g, width, yerr=se, capsize=3, label=s + ("  (chosen)" if s == best else ""),
               edgecolor="black" if s == best else None, lw=1.5 if s == best else 0)
    ax.axhline(0, color="black", lw=1)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([LABELS[c] for c in cols])
    ax.set_ylabel("Test gain vs student alpha=0,\nsame seed [pp]")
    ax.set_title("Paired gain per pT region (error bar = standard error over seeds)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_file, dpi=150)
    plt.close(fig)


def fmt_gain(m, tag):
    return f"{m[f'gain_{tag}']:+.2f} +- {m[f'gain_{tag}_se']:.2f}"


def main():
    p = argparse.ArgumentParser(description="Compare distilled students trained with different temperatures.")
    p.add_argument("--alpha", type=float, required=True,
                   help="alpha of the distilled students (the one chosen in Run 7)")
    p.add_argument("--runs-dir", nargs="+", required=True,
                   help="Folders with the runs: the student alpha=0, T = 1 and the new T values")
    p.add_argument("--seeds", nargs="*", type=int, default=None,
                   help="Use only these seeds (default: all seeds that have every setting)")
    p.add_argument("--student", default=None, help="Hidden layers of the student to use, e.g. 8x4")
    p.add_argument("--teacher-dir", nargs="*", default=[], help="Teacher folders to draw as reference")
    p.add_argument("--out-dir", default=None, help="Where to write tables and plots (default: last --runs-dir)")
    args = p.parse_args()
    if args.alpha == 0:
        raise SystemExit("With alpha = 0 the teacher is not used, so the temperature has no effect.")

    run_dirs = [to_path(d) for d in args.runs_dir]
    out_dir = to_path(args.out_dir) if args.out_dir else run_dirs[-1]
    out_dir.mkdir(parents=True, exist_ok=True)
    teacher_dirs = [to_path(d) for d in args.teacher_dir]

    df, curves = load_students(run_dirs, args.alpha, set(args.seeds or []), args.student)
    if df.empty:
        raise SystemExit("No student runs found.")
    if BASE not in set(df["setting"]):
        raise SystemExit("No alpha = 0 (student alpha=0) runs found; add the folder that has them to --runs-dir.")
    if (df["setting"] != BASE).sum() == 0:
        raise SystemExit(f"No distilled runs with alpha = {args.alpha:g} found.")
    df = complete_seeds(df)
    if df.empty:
        raise SystemExit("No seed has every setting yet.")
    settings = order(set(df["setting"]))
    seeds = sorted(int(s) for s in df["seed"].unique())
    has_t1 = setting_name(1.0) in settings
    summary = summarise(df, settings)
    df.to_csv(out_dir / "temp_table.csv", index=False)
    summary.to_csv(out_dir / "temp_summary.csv")

    pd.set_option("display.width", 220)
    print(f"Student {df['student'].iloc[0]}, alpha = {args.alpha:g}, seeds {seeds}, settings {settings}")
    print("Efficiencies in %, gains in percentage points (pp), paired by seed.\n")

    # 1. Choose T on validation
    print("=== 1. Validation efficiency (used to choose T) ===")
    print(df.pivot_table(index="seed", columns="setting", values="val_eff")[settings].round(2).to_string())
    print()
    print(summary["val_eff"].round(2).to_string())
    t_settings = [s for s in settings if s != BASE]
    best = summary.loc[t_settings, ("val_eff", "mean")].idxmax()
    b = summary.loc[best, "val_eff"]
    print(f"\n-> T chosen on validation: {best[2:]} (mean {b['mean']:.2f}%, "
          f"gain vs student alpha=0 {fmt_gain(b, 'vs_base')} pp"
          + (f", gain vs T=1 {fmt_gain(b, 'vs_T1')} pp)" if has_t1 else ")"))
    if has_t1 and best != setting_name(1.0) and abs(b["gain_vs_T1"]) < 2 * b["gain_vs_T1_se"]:
        print("   Its validation gain over T = 1 is less than 2 standard errors: not clearly better than T = 1.")

    # 2. Test results
    print("\n=== 2. Test efficiency per seed ===")
    print(df.pivot_table(index="seed", columns="setting", values="test_eff")[settings].round(2).to_string())
    print("\n=== 3. Test: mean over seeds and paired gain vs student alpha=0, per pT region ===")
    rows = []
    for s in settings:
        r = {"setting": s}
        for c in ["test_eff"] + [f"eff_{x}" for x in REGIONS]:
            m = summary.loc[s, c]
            r[LABELS[c]] = f"{m['mean']:.2f}" if s == BASE else f"{m['mean']:.2f} ({fmt_gain(m, 'vs_base')})"
        rows.append(r)
    print(pd.DataFrame(rows).set_index("setting").to_string())
    print("   format: mean efficiency (gain vs student alpha=0 +- standard error)")
    if has_t1:
        print("\n=== 3b. Test: paired gain vs T = 1 (does the temperature help beyond plain distillation?) ===")
        rows = []
        for s in t_settings:
            if s == setting_name(1.0):
                continue
            r = {"setting": s}
            for c in ["test_eff"] + [f"eff_{x}" for x in REGIONS]:
                r[LABELS[c]] = fmt_gain(summary.loc[s, c], "vs_T1")
            rows.append(r)
        if rows:
            print(pd.DataFrame(rows).set_index("setting").to_string())

    t = summary.loc[best, "test_eff"]
    print(f"\n=== 4. Chosen {best} on the test set ===")
    print(f"test efficiency {t['mean']:.2f}% +- {t['std']:.2f} (std over seeds), "
          f"gain vs student alpha=0 {fmt_gain(t, 'vs_base')} pp "
          f"(positive in {int(t['gain_vs_base_positive'])}/{len(seeds)} seeds)"
          + (f", gain vs T = 1 {fmt_gain(t, 'vs_T1')} pp" if has_t1 else ""))

    plot_vs_temp(df, summary, settings, best, out_dir / "temp_vs_efficiency.png")
    plot_pt(df, curves, settings, teacher_dirs, best, out_dir / "temp_efficiency_vs_pt.png")
    plot_region_gain(summary, settings, best, out_dir / "temp_region_gain.png")
    print(f"\nTables: {out_dir / 'temp_table.csv'}, {out_dir / 'temp_summary.csv'}")
    print(f"Plots:  {out_dir / 'temp_vs_efficiency.png'}\n"
          f"        {out_dir / 'temp_efficiency_vs_pt.png'}\n"
          f"        {out_dir / 'temp_region_gain.png'}")


if __name__ == "__main__":
    main()
